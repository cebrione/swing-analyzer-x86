"""
Golf Swing Analyzer - Full Two-View Analysis

Takes a face-on ("front") and a down-the-line ("back") swing video -- they do NOT
need to be recorded at the same time -- and:

  1. analyzes both through the pose pipeline (overlays, phases, metrics),
  2. blurs the golfer's face by default (pass --no-blur to disable),
  3. auto-zooms/pans both to a standard framing, slows them to slow-mo, and
     phase-syncs them into one side-by-side video (top-of-backswing and impact
     line up across the two clips even though they're different swings),
  4. writes a full written analysis (Markdown): tempo, posture, rotation and
     stability read-outs, the faults it found, what should happen instead, and
     drills to fix each one.

Usage:
    swing full --front face_on.mp4 --back down_the_line.mp4
    swing full --front f.mp4 --back b.mp4 --no-blur

Outputs (in ./output/):
    annotated_<front>.mp4, annotated_<back>.mp4  - per-view overlays
    swing_front_back.mp4                          - synced, slowed side-by-side
    swing_analysis.md                             - the written analysis

NOTE: this is heuristic, single-camera 2D pose analysis (MediaPipe). The numbers
and faults are DIRECTIONAL -- a useful self-check, not a substitute for a coach,
launch monitor, or 3D capture. There is no clubface/ball data.
"""

import argparse
import os

from .analyze import (
    analyze_video, detect_phases, summarize_metrics,
    apply_slow_motion, match_framing, make_side_by_side, downswing_seconds,
    TARGETS, OUTPUT_DIR,
)
from .report_html import build_html_report, MEASURED_ROWS
from .scroll_html import build_scroll_report

# Swing phases, in order, used to structure the report.
PHASES = [("address", "Address"), ("top", "Top of backswing"),
          ("impact", "Impact"), ("release", "Just past impact"),
          ("follow", "Follow-through")]


# ---------------------------------------------------------------------------
# Fault library: each entry inspects a metric and, when it's out of range,
# returns a fault with an explanation, what should happen, and drills to fix it.
# Content is generic, widely-taught swing coaching -- kept deterministic and
# offline (no AI). Face-on metrics drive rotation/sway/tilt; the down-the-line
# view is used to cross-check posture.
# ---------------------------------------------------------------------------

def _severity(value, target, tol):
    """None if within tolerance (a strength), else 'minor' or 'major'."""
    diff = abs(value - target)
    if diff <= tol:
        return None
    return "major" if diff > 2 * tol else "minor"


def assess(summary, view="back"):
    """Return (faults, strengths) for one view.

    Each metric is evaluated only from the view that measures it reliably in 2D:
      front (face-on)  -> arm structure (collapse/chicken-wing), reverse spine,
                          overswing, head sway/height
      back (down-the-line) -> posture, shoulder/hip turn, early extension
    (rotation and forward spine tilt foreshorten badly face-on; sway, head height,
    and arm angles read best face-on — so each view runs only its own checks.)

    faults: list of dicts {severity, phase, view, title, observation, why, fix, drills[]}
    strengths: list of (phase, text) tuples for metrics inside their target range.
    """
    faults, strengths = [], []
    view_metrics = {
        "back": {"spine_angle_address", "shoulder_turn", "hip_turn", "spine_angle_delta"},
        "front": {"head_sway", "head_vertical", "arm_collapse_top", "reverse_spine",
                  "chicken_wing", "overswing", "feet_jump"},
    }.get(view, set())

    def metric(key):
        if key not in view_metrics:
            return None
        v = summary.get(key)
        return v if isinstance(v, (int, float)) else None

    # ===================== ADDRESS =====================
    # ---- Posture: spine tilt at address (down-the-line) ----
    v = metric("spine_angle_address")
    if v is not None:
        v = abs(v)
        t, tol = TARGETS["spine_angle_address"]
        sev = _severity(v, t, tol)
        if sev is None:
            strengths.append(("address", f"Address posture looks solid (~{v:.0f}° forward tilt, target ~{t}°)."))
        else:
            too_upright = v < t
            faults.append({
                "severity": sev, "phase": "address",
                "title": "Address posture / spine tilt",
                "observation": f"Forward tilt at address is ~{v:.0f}° (target ~{t}°) — "
                               + ("standing a little too tall." if too_upright else "bent over too much."),
                "why": "Posture sets the shape of the swing. Too upright tends to flatten the "
                       "swing and cause thin/inconsistent contact; too bent crowds the arms and "
                       "can steepen the downswing.",
                "fix": f"Set an athletic tilt of about {t}° from the hips — back fairly straight, "
                       "weight balanced over the middle of the feet, arms hanging under the shoulders.",
                "drills": [
                    "Club-down-the-spine: hold a club vertically against your back so it touches "
                    "the back of your head, upper back, and tailbone. Hinge from the hips keeping "
                    "all three contact points — that's your posture.",
                    "Hands-slide-thighs: stand tall, then bend from the hips sliding your hands "
                    "down your thighs until your arms hang freely. Add a small knee flex.",
                ],
            })

    # ===================== TOP OF BACKSWING =====================
    # ---- Rotation: shoulder turn ----
    v = metric("shoulder_turn")
    if v is not None:
        t, tol = TARGETS["shoulder_turn_top"]
        sev = _severity(v, t, tol)
        if sev is None:
            strengths.append(("top", f"Good shoulder turn at the top (~{v:.0f}°, target ~{t}°)."))
        elif v < t:
            faults.append({
                "severity": sev, "phase": "top",
                "title": "Restricted shoulder turn",
                "observation": f"Shoulders turned only ~{v:.0f}° at the top (fuller is ~{t}°).",
                "why": "A short shoulder turn stores less coil, so you lose power and tend to "
                       "swing with the arms — often leading to a steep, over-the-top move.",
                "fix": "Make a fuller turn so your lead shoulder gets behind the ball / under your "
                       "chin, while keeping your posture.",
                "drills": [
                    "Cross-arm turn: fold your arms across your chest and turn back until your "
                    "lead shoulder is under your chin and your back faces the target. Feel it 10x.",
                    "Club-across-shoulders: hold a club across the front of your shoulders and turn "
                    "into your trail side until the club points down at the ball line.",
                ],
            })
        else:
            faults.append({
                "severity": sev, "phase": "top",
                "title": "Over-rotated / flat shoulder turn",
                "observation": f"Shoulder turn is very large (~{v:.0f}°, target ~{t}°).",
                "why": "Over-turning can get the swing flat and disconnected, making timing and "
                       "consistent contact harder.",
                "fix": "Keep some width and structure; let the turn be full but controlled rather "
                       "than collapsing the trail arm.",
                "drills": [
                    "Trail-arm width: make backswings keeping a headcover under your lead armpit — "
                    "turn without letting it drop, so the turn stays connected.",
                ],
            })

    # ---- Rotation: hip turn ----
    v = metric("hip_turn")
    if v is not None:
        t, tol = TARGETS["hip_turn_top"]
        sev = _severity(v, t, tol)
        if sev is None:
            strengths.append(("top", f"Hip turn is in a good range (~{v:.0f}°, target ~{t}°)."))
        elif v < t:
            faults.append({
                "severity": sev, "phase": "top",
                "title": "Limited hip turn",
                "observation": f"Hips turned only ~{v:.0f}° (target ~{t}°).",
                "why": "Too little hip turn restricts the backswing and makes it hard to sequence "
                       "the downswing from the ground up, costing speed.",
                "fix": "Allow the hips to turn to about {}°, feeling pressure load into the trail "
                       "heel/glute.".format(t),
                "drills": [
                    "Trail-toe-out: flare your trail foot out ~20° at address to free the hips, and "
                    "feel a fuller turn while keeping the lead heel down.",
                    "Chair-turn: address with a chair/alignment stick just outside the trail hip; "
                    "turn back without bumping it, then feel the hip clear on the way down.",
                ],
            })
        else:
            faults.append({
                "severity": sev, "phase": "top",
                "title": "Hips over-turning (loss of coil)",
                "observation": f"Hips turned a lot (~{v:.0f}°, target ~{t}°).",
                "why": "If the hips spin with the shoulders you lose the separation (coil) that "
                       "creates speed, and you can get stuck or flip at impact.",
                "fix": "Keep the trail knee flexed and resist with the lower body so the shoulders "
                       "out-turn the hips.",
                "drills": [
                    "Trail-knee-brace: keep a slight flex in the trail knee through the backswing; "
                    "feel the shoulders turn against a quieter lower body.",
                ],
            })

    # ---- Separation (X-factor) ----
    st, hp = metric("shoulder_turn"), metric("hip_turn")
    if st is not None and hp is not None:
        xf = st - hp
        if xf < 20:
            faults.append({
                "severity": "minor", "phase": "top",
                "title": "Low shoulder–hip separation (X-factor)",
                "observation": f"Shoulders and hips turned by a similar amount (separation ~{xf:.0f}°).",
                "why": "Separation between the upper and lower body is the 'stretch' that stores "
                       "speed. Little separation usually means an arms-and-shoulders swing.",
                "fix": "Feel the hips begin to turn toward the target while the shoulders are still "
                       "finishing the backswing — that stretch is the source of effortless speed.",
                "drills": [
                    "Pump/transition drill: pause at the top, start the downswing by bumping and "
                    "turning the lead hip while the club still feels 'back'. Do it slowly 10x.",
                ],
            })
        elif xf >= 20:
            strengths.append(("top", f"Reasonable upper/lower separation (~{xf:.0f}° X-factor)."))

    # ---- Arms collapsing at the top (face-on) ----
    v = metric("arm_collapse_top")
    if v is not None:
        if v >= 150:
            strengths.append(("top", f"Lead arm stays extended at the top (~{v:.0f}°) — good width."))
        else:
            faults.append({
                "severity": "major" if v < 125 else "minor", "phase": "top",
                "title": "Arms collapsing at the top",
                "observation": f"The lead arm is bent to ~{v:.0f}° at the top (a connected top is ~160–180°).",
                "why": "When the lead arm folds you lose width, and the swing gets short and steep — "
                       "power leaks out and low-point control suffers.",
                "fix": "Keep the lead arm long and the trail elbow in front — feel width at the top, "
                       "not a big wrap behind you.",
                "drills": [
                    "Width-hold: make backswings with a headcover held under the lead armpit so the "
                    "lead arm can't collapse; turn to a long-armed top.",
                    "Half-to-top: rehearse stopping at a connected, lead-arm-straight top before "
                    "adding speed.",
                ],
            })

    # ---- Reverse spine at the top (face-on) ----
    v = metric("reverse_spine")
    if v is not None:
        if v >= 0.02:
            strengths.append(("top", "Spine tilts away from the target at the top (no reverse spine)."))
        else:
            faults.append({
                "severity": "major" if v < -0.02 else "minor", "phase": "top",
                "title": "Reverse spine at the top",
                "observation": "At the top the upper body leans toward the target — the lead "
                               "shoulder isn't sitting lower than the trail shoulder (reverse-spine look).",
                "why": "Reverse spine loads the lower back and forces a steep, out-to-in downswing — "
                       "a common source of back pain, and of pulls and slices.",
                "fix": "At the top the trail shoulder should be HIGH and the lead shoulder LOW — keep "
                       "your chest tilted away from the target as you turn back.",
                "drills": [
                    "Tilt-away setup: add a slight tilt away from target at address (trail shoulder "
                    "lower) and keep that tilt through the backswing.",
                    "Trail-shoulder-up: rehearse the trail shoulder working up and behind you, not "
                    "toward the target, to the top.",
                ],
            })

    # ---- Overswing (face-on proxy) ----
    v = metric("overswing")
    if v is not None:
        if v > 0.05:
            faults.append({
                "severity": "minor", "phase": "top",
                "title": "Overswing (club past parallel)",
                "observation": "At the top the hands wrap across past the head toward the target — "
                               "the club looks past parallel (overswing).",
                "why": "Overswinging costs control and usually comes with a collapsing lead arm; it "
                       "rarely adds real speed and hurts consistency.",
                "fix": "Shorten the top — let it arrive when your shoulder turn and a long lead arm "
                       "are done, without the hands dropping behind you.",
                "drills": [
                    "Stop-at-parallel: rehearse a shorter top with the lead arm still long and the "
                    "hands in front of the trail shoulder.",
                    "Feet-together: half-swings keep the backswing compact and connected.",
                ],
            })
        else:
            strengths.append(("top", "Backswing length looks controlled (no overswing)."))

    # ---- Head sway (face-on) ----
    v = metric("head_sway")
    if v is not None:
        t, tol = TARGETS["head_sway"]
        sev = _severity(v, t, tol)
        if sev is None:
            strengths.append(("top", "Head stays nicely centered during the backswing."))
        else:
            faults.append({
                "severity": sev, "phase": "top",
                "title": "Head / upper-body sway",
                "observation": "The head slides laterally off the ball during the backswing "
                               f"(sway ~{v:.02f} of frame width; aim under ~{t}).",
                "why": "Swaying moves the low point of the swing around, so contact (fat/thin) and "
                       "strike location get inconsistent.",
                "fix": "Turn around a stable center — the head can move a touch but should mostly "
                       "rotate in place rather than slide away from the target.",
                "drills": [
                    "Headcover-gate: set a headcover just outside your trail ear; make backswings "
                    "without your head bumping into it.",
                    "Feet-together: hit half-shots with your feet together — it forces a centered "
                    "pivot and punishes swaying.",
                ],
            })

    # ===================== IMPACT =====================
    # ---- Vertical head movement (face-on) ----
    v = metric("head_vertical")
    if v is not None:
        t, tol = TARGETS["head_vertical"]
        sev = _severity(v, t, tol)
        if sev is None:
            strengths.append(("impact", "Head stays at a steady height through impact (no lift or dip)."))
        else:
            rose = v < 0
            faults.append({
                "severity": sev, "phase": "impact",
                "title": "Head height change (lift/dip) into impact",
                "observation": (f"The head {'lifts up' if rose else 'drops down'} by "
                                f"~{abs(v):.02f} of frame height from address to impact."),
                "why": ("Standing up through the ball (early extension) pulls the club off line and "
                        "causes thin shots and blocks." if rose else
                        "Dropping into the ball moves the swing's low point and causes fat/thin "
                        "contact."),
                "fix": "Keep your head at a roughly constant height — rotate around a stable spine "
                       "rather than lifting or squatting through impact.",
                "drills": [
                    "Wall-height check: address facing a mirror with a mark level with the top of "
                    "your head; make slow swings keeping your head on that mark.",
                    "Feet-together: half-shots with your feet together groove a centered, level pivot.",
                ],
            })

    # ---- Feet jumping at impact (face-on) ----
    v = metric("feet_jump")
    if v is not None:
        if v <= 0.02:
            strengths.append(("impact", "Feet stay planted through impact (no jumping)."))
        else:
            faults.append({
                "severity": "major" if v > 0.05 else "minor", "phase": "impact",
                "title": "Feet jumping up at impact",
                "observation": f"The feet lift ~{v:.02f} of frame height off the ground into impact.",
                "why": "Pushing up off the ground at impact is a classic sign of early extension and "
                       "of flipping the hands to save the strike — it makes contact and low point "
                       "unpredictable.",
                "fix": "Feel your weight staying down into the ground and your rear-end back as you "
                       "rotate through — post up into a stable lead leg, don't jump.",
                "drills": [
                    "Feet-quiet: hit slow half-shots trying to keep both feet flat until well after "
                    "impact.",
                    "Butt-on-wall: keep your rear touching a wall through impact so you rotate down "
                    "and around instead of jumping up.",
                ],
            })

    # ---- Early extension / keeping posture into impact (down-the-line) ----
    v = metric("spine_angle_delta")
    if v is not None:
        t, tol = TARGETS["spine_angle_impact_delta"]
        sev = _severity(v, t, tol)
        if sev is None:
            strengths.append(("impact", "Spine angle is well maintained from address into impact."))
        else:
            faults.append({
                "severity": sev, "phase": "impact",
                "title": "Loss of posture into impact (early extension)",
                "observation": f"Spine tilt changes by ~{v:.0f}° from address to impact.",
                "why": "Standing up (or diving) through impact throws off the hands and club path, "
                       "causing blocks, hooks, and inconsistent strike.",
                "fix": "Keep your tilt and your rear-end 'back' into impact — hips rotate but the "
                       "chest stays down over the ball a fraction longer.",
                "drills": [
                    "Butt-on-wall: address with your rear lightly touching a wall; keep contact "
                    "through the backswing and into the downswing instead of pushing toward the ball.",
                    "Alignment-stick-in-belt: stick pointing at the ground behind you — keep it "
                    "pointing at roughly the same spot through impact.",
                ],
            })

    # ===================== JUST PAST IMPACT (RELEASE) =====================
    # ---- Chicken wing (face-on) ----
    v = metric("chicken_wing")
    if v is not None:
        if v >= 150:
            strengths.append(("release", "Lead arm extends through the ball (no chicken wing)."))
        else:
            faults.append({
                "severity": "major" if v < 120 else "minor", "phase": "release",
                "title": "Chicken wing (lead arm) just past impact",
                "observation": f"Just past impact the lead arm stays bent (~{v:.0f}°) with the elbow "
                               "pulling out instead of extending.",
                "why": "A chicken wing means the arms stopped releasing — it scoops the strike, leaks "
                       "power, and often sends the ball right (for a right-hander).",
                "fix": "Let the lead arm extend and the forearms rotate through impact so both arms "
                       "are long just past the ball.",
                "drills": [
                    "Extend-through: slow swings feeling both arms reach full extension a foot past "
                    "the ball before they fold.",
                    "Release-not-hold: after impact let the trail forearm cross over the lead — the "
                    "opposite of holding the lead elbow up and out.",
                ],
            })

    for f in faults:
        f["view"] = view
    order = {"major": 0, "minor": 1}
    faults.sort(key=lambda f: order.get(f["severity"], 2))
    return faults, strengths


def combine_views(front, back):
    """Build one metrics dict, taking each metric from the view that actually
    sees it: posture, rotation and spine change read best down-the-line (side on);
    lateral head sway reads best face-on. Falls back to the other view if a value
    is missing.
    """
    def pick(primary, secondary, key):
        v = primary.get(key)
        return v if isinstance(v, (int, float)) else secondary.get(key)

    return {
        # posture / rotation / early-extension -> down-the-line (back)
        "spine_angle_address": pick(back, front, "spine_angle_address"),
        "spine_angle_impact": pick(back, front, "spine_angle_impact"),
        "spine_angle_delta": pick(back, front, "spine_angle_delta"),
        "shoulder_turn": pick(back, front, "shoulder_turn"),
        "hip_turn": pick(back, front, "hip_turn"),
        # lateral sway -> face-on (front)
        "head_sway": pick(front, back, "head_sway"),
    }


def _tempo(phases, fps):
    """Return (backswing_s, downswing_s, ratio_str) or (None, None, None)."""
    if not phases or not fps:
        return None, None, None
    bs = phases.get("backswing_start_frame")
    top = phases.get("top_of_backswing_frame")
    imp = phases.get("impact_frame")
    down = downswing_seconds(phases, fps)
    if bs is None or top is None or down is None or top <= bs:
        return None, down, None
    back = (top - bs) / fps
    ratio = back / down if down else None
    ratio_str = f"{ratio:.1f}:1" if ratio else None
    return back, down, ratio_str


def write_analysis(front_summary, back_summary, front_phases, back_phases,
                   fps_front, fps_back, outputs, out_path):
    # Assess each view on its own strengths: face-on for stability, DTL for structure.
    front_faults, front_strengths = assess(front_summary, "front")
    back_faults, back_strengths = assess(back_summary, "back")

    back_s, down_s, ratio_str = _tempo(front_phases, fps_front)

    L = ["# Full Swing Analysis\n"]

    # ---- Tempo ----
    L.append("## Tempo\n")
    if down_s:
        L.append(f"- Downswing time: **~{down_s:.2f}s**")
    if back_s and ratio_str:
        L.append(f"- Backswing:downswing ratio: **~{ratio_str}** (a smooth ~3:1 is a common target)")
        if 2.4 <= (back_s / down_s) <= 3.6:
            L.append("- Your tempo ratio is in a good window — keep that rhythm.")
        elif (back_s / down_s) < 2.4:
            L.append("- Your downswing is quick relative to the backswing — feel a touch more "
                     "patience from the top (count \"one-two-three\" back, \"one\" down).")
        else:
            L.append("- Your backswing is long relative to the downswing — make sure you're "
                     "accelerating, not decelerating, through the ball.")
    else:
        L.append("- Tempo couldn't be measured reliably (phase detection needs a clean, "
                 "tightly-trimmed single swing).")
    L.append("")

    # ---- Metrics table (front value/target + back value/target) ----
    L.append("## Measured positions\n")
    L.append("| Metric | Front value | Back value | Front target | Back target |")
    L.append("|---|---|---|---|---|")
    for label, skey, unit, ftarget, btarget in MEASURED_ROWS:
        fv, bv = front_summary.get(skey), back_summary.get(skey)
        def fmt(v):
            if not isinstance(v, (int, float)):
                return "—"
            return f"{abs(v):.2f}{unit}" if unit == "" else f"{abs(v):.1f}{unit}"
        L.append(f"| {label} | {fmt(fv)} | {fmt(bv)} | {ftarget or '—'} | {btarget or '—'} |")
    L.append("")

    # ---- Phase-by-phase analysis (both views feed each phase) ----
    all_faults = front_faults + back_faults
    all_strengths = front_strengths + back_strengths  # (phase, text) tuples
    idx = 1
    for key, title in PHASES:
        L.append(f"## {title}\n")
        L.append("_(front + back photos in the HTML report)_\n")
        ph_strengths = [t for (p, t) in all_strengths if p == key]
        ph_faults = sorted((f for f in all_faults if f.get("phase") == key),
                           key=lambda f: 0 if f["severity"] == "major" else 1)
        if ph_strengths:
            L.append("**Looking good**\n")
            L.extend(f"- ✅ {s}" for s in ph_strengths)
            L.append("")
        if not ph_faults:
            L.append("_No faults flagged at this phase._\n")
            continue
        for f in ph_faults:
            tag = "🔴 Priority" if f["severity"] == "major" else "🟡 Minor"
            L.append(f"### {idx}. {f['title']}  ({tag}) — {f['view']} view\n")
            L.append(f"- **What we see:** {f['observation']}")
            L.append(f"- **Why it matters:** {f['why']}")
            L.append(f"- **What should happen:** {f['fix']}")
            L.append("- **Drills:**")
            L.extend(f"  - {d}" for d in f["drills"])
            L.append("")
            idx += 1

    # ---- Practice plan: every fault + its drills, in priority order ----
    L.append("## Suggested practice plan\n")
    plan_faults = sorted(all_faults, key=lambda f: 0 if f["severity"] == "major" else 1)
    if plan_faults:
        L.append("Every drill from above, in priority order — spend most reps at the top:\n")
        for i, f in enumerate(plan_faults, 1):
            names = "; ".join(d.split(":")[0].strip() for d in f.get("drills", [])) or "—"
            tag = "Priority" if f["severity"] == "major" else "minor"
            L.append(f"{i}. **{f['title']}** ({tag}) — drills: {names}")
        L.append("\nGroove one change at a time (top of the list first); film again from both "
                 "angles after a session or two to see if the numbers move toward the targets.")
    else:
        L.append("Maintain with periodic check-ups from both angles.")
    L.append("")

    # ---- Files ----
    L.append("## Files\n")
    L.append(f"- Front (face-on) overlay: `{os.path.basename(outputs['front'])}`")
    L.append(f"- Back (down-the-line) overlay: `{os.path.basename(outputs['back'])}`")
    if outputs.get("side_by_side"):
        L.append(f"- Synced, slowed side-by-side: `{os.path.basename(outputs['side_by_side'])}`")
    L.append("")

    with open(out_path, "w") as fh:
        fh.write("\n".join(L))
    return out_path


def run(front_path, back_path, blur=True, shaft_angle=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Analyzing front (face-on)...")
    front_out, front_frames, fps_front = analyze_video(front_path, view_type="face-on", blur_face=blur)
    front_phases = detect_phases(front_frames, fps_front)
    front_summary = summarize_metrics(front_frames, front_phases)

    print("Analyzing back (down-the-line)...")
    back_out, back_frames, fps_back = analyze_video(back_path, view_type="dtl",
                                                    blur_face=blur, shaft_angle=shaft_angle)
    back_phases = detect_phases(back_frames, fps_back)
    back_summary = summarize_metrics(back_frames, back_phases)

    print("Matching framing (auto-zoom / pan)...")
    match_framing([
        {"path": front_out, "frames_data": front_frames, "phases": front_phases, "label": "Front"},
        {"path": back_out, "frames_data": back_frames, "phases": back_phases, "label": "Back"},
    ])

    print("Slowing down & syncing tempo...")
    _, sbs_fps = apply_slow_motion([
        {"path": front_out, "phases": front_phases, "fps": fps_front, "label": "Front"},
        {"path": back_out, "phases": back_phases, "fps": fps_back, "label": "Back"},
    ])

    print("Building synced side-by-side...")
    sbs, sbs_markers = make_side_by_side(front_out, back_out, out_name="swing_front_back.mp4",
                                         phases_a=front_phases, phases_b=back_phases, out_fps=sbs_fps)

    outputs = {"front": front_out, "back": back_out, "side_by_side": sbs,
               "sbs_markers": sbs_markers}

    print("Writing analysis...")
    report = os.path.join(OUTPUT_DIR, "swing_analysis.md")
    write_analysis(front_summary, back_summary, front_phases, back_phases,
                   fps_front, fps_back, outputs, report)
    outputs["report"] = report

    # HTML report with phase photos + drill drawings (per-view)
    front_faults, front_strengths = assess(front_summary, "front")
    back_faults, back_strengths = assess(back_summary, "back")
    tempo = _tempo(front_phases, fps_front)
    report_html = os.path.join(OUTPUT_DIR, "swing_analysis.html")
    build_html_report(front_faults, front_strengths, back_faults, back_strengths, tempo,
                      front_summary, back_summary, front_phases, back_phases, outputs, report_html)
    outputs["report_html"] = report_html

    # Scroll-synced report: sticky comparison video that scrubs to each phase.
    report_scroll = os.path.join(OUTPUT_DIR, "swing_analysis_scroll.html")
    build_scroll_report(front_faults, front_strengths, back_faults, back_strengths, tempo,
                        front_summary, back_summary, front_phases, back_phases, outputs, report_scroll)
    outputs["report_scroll"] = report_scroll
    return outputs


def build_parser(parser):
    parser.add_argument("--front", required=True, help="Face-on swing video")
    parser.add_argument("--back", required=True, help="Down-the-line swing video (need not be the same swing)")
    parser.add_argument("--no-blur", action="store_true", help="Do NOT blur the face (blur is on by default)")
    parser.add_argument("--shaft-angle", type=float, default=None,
                        help="Shaft angle at address (degrees from horizontal) for the swing-plane "
                             "line on the back view. Omit to approximate it from the forearms.")
    return parser


def run_from_args(args, parser=None):
    outputs = run(args.front, args.back, blur=not args.no_blur, shaft_angle=args.shaft_angle)

    print()
    for key in ("front", "back", "side_by_side", "report", "report_html", "report_scroll"):
        if outputs.get(key):
            print(f"  -> {outputs[key]}")


def main():
    parser = argparse.ArgumentParser(description="Full two-view golf swing analysis + written report")
    build_parser(parser)
    args = parser.parse_args()
    run_from_args(args, parser)


if __name__ == "__main__":
    main()
