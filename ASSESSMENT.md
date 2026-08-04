# Swing Analyzer — Honest Assessment & Limitations

_A candid read on how far to trust this tool. Presentation and measurement
accuracy are two different things, and they don't score the same._

## TL;DR

A **well-built educational / personal-feedback tool** with a polished, product-grade
report — wrapped around measurements that are **rough single-camera estimates, not
professional-grade instrumentation**. Treat every flag as a *prompt to check*, not a
verdict. The main risk is that the polish outruns the accuracy: a beginner can
over-trust a "🔴 Priority" fault that is really a pose-estimation artifact.

## Where it is strong

- **Presentation / UX.** Scroll-synced report, phase-by-phase breakdown, front + back
  photos, drill sketches, per-view targets, tempo. On par with consumer apps
  (V1, OnForm, Hudl Technique). As a deliverable it reads as a real product.
- **Coaching content.** The fault library and drills are sound, conventional golf
  instruction — the kind of advice a competent coach would give for those faults.
- **Engineering discipline.** Deterministic and rule-based, fully offline,
  self-contained output, reproducible. More trustworthy in its behavior than a
  black-box "AI coach" that can hallucinate — it does exactly what the rules say.

## Where it falls short of "professional"

- **Measurements are approximations, sometimes artifacts.** Single-camera 2D pose
  (MediaPipe), no depth, no club or hand tracking. Angles like shoulder/hip turn are
  foreshortened and rough. Observed fragility in practice:
  - Front-view shoulder turn once read ~15.7° — a camera-angle artifact, not a real
    position.
  - "Chicken wing" flipped from a flagged Priority fault to a non-issue purely by
    moving the release frame a few frames. A professional system would not swing
    like that.
- **Thresholds are not validated.** The pass/fail cutoffs (e.g. lead arm ≥150° = good,
  spine ±8°) are reasonable hand-picked defaults, **not** tuned against a labeled
  dataset of good vs. flawed swings. A badge carries less authority than it looks.
- **It infers what it cannot see.** No club tracking, so overswing, flipping, and
  face/path are **proxied** from body motion (feet jumping, arm angles) rather than
  measured. That is a reasoned guess presented as a metric.
- **No human in the loop.** Real analysis is a coach interpreting context — goals,
  ball flight, physical limits. This applies fixed rules to fixed frames.

## The honest bar

The gold standard splits two ways, and this tool is neither:

| Standard | What it does | This tool |
|---|---|---|
| **Launch monitors** (TrackMan, GCQuad) | Measure club & ball directly | ✗ no club/ball data |
| **3D systems** (Sportsbox AI, HackMotion, marker capture) | Measure the body in 3D | ✗ single-camera 2D estimate |
| **This** | 2D pose → heuristic rules → report | "smart practice buddy," not an instrument |

Think of it as a **smart practice buddy that points at obvious tendencies**, not an
instrument you would coach off of.

## How to read a report responsibly

1. **Flags are prompts, not diagnoses.** If a fault is flagged, go look at that phase
   photo/video yourself and confirm it's real before drilling it.
2. **Film consistently.** Face-on square to the target line, down-the-line straight
   behind — off-angle framing is the biggest source of bogus numbers.
3. **Trust rankings over absolute values.** "Your hip turn is less than your shoulder
   turn" is more reliable than "hip turn = 28.8°."
4. **One change at a time**, then re-film both angles and see if the numbers move.

## What it would take to be genuinely professional

- Two synchronized (ideally calibrated) cameras, or a depth/3D capture, to remove
  foreshortening.
- Club/hand tracking (or launch-monitor data) so face/path/flip are measured, not
  proxied.
- Thresholds tuned and validated against a labeled dataset of rated swings.
- A confidence score per metric, and suppression of flags when pose confidence or
  camera angle is poor.
