"""
HTML swing-analysis report builder.

Produces a single self-contained .html file (photos embedded as base64, drill
sketches as inline SVG, CSS inline) so it opens offline and can be shared as one
file. Photos are pulled from the annotated videos at the phase where each fault
shows up; every drill gets a simple schematic drawing.
"""

import base64
import html
import os
import cv2

from analyze_swing import TARGETS


# Which view + swing phase best shows each fault, and the drill sketch id(s) for
# that fault's drills (aligned by order with the drill text in full_analysis).
PHASE_KEY = {
    "address": "address_frame",
    "top": "top_of_backswing_frame",
    "impact": "impact_frame",
    "release": "release_frame",
    "follow": "finish_frame",
    "finish": "finish_frame",
}
PHASES = [("address", "Address"), ("top", "Top of backswing"),
          ("impact", "Impact"), ("release", "Just past impact"),
          ("follow", "Follow-through")]

# Which pose to draw for a fallback drill sketch, per phase.
POSE_FOR_PHASE = {"address": "address", "top": "top", "impact": "address",
                  "release": "release", "follow": "release"}

# Measured-positions table: (label, summary key, unit, front target, back target).
# The target sits under the view that measures the metric reliably; "—" elsewhere.
MEASURED_ROWS = [
    ("Spine tilt @ address", "spine_angle_address", "°", None, "~35° ±8"),
    ("Shoulder turn @ top", "shoulder_turn", "°", None, "~90° ±15"),
    ("Hip turn @ top", "hip_turn", "°", None, "~45° ±12"),
    ("Spine change addr→impact", "spine_angle_delta", "°", None, "~0° ±6"),
    ("Head sway (addr→top)", "head_sway", "", "≤ ~0.05", None),
    ("Head lift/dip (addr→impact)", "head_vertical", "", "≤ ~0.045", None),
    ("Lead arm @ top", "arm_collapse_top", "°", "~160–180°", None),
    ("Chicken wing (lead arm past impact)", "chicken_wing", "°", "~160–180°", None),
]

# Fault title -> drill-sketch ids (view/phase now live on each fault dict).
FAULT_DIAGRAMS = {
    "Address posture / spine tilt": ["posture_club_spine", "posture_hinge"],
    "Restricted shoulder turn": ["turn_cross_arm", "turn_club_shoulders"],
    "Over-rotated / flat shoulder turn": ["turn_arm_width"],
    "Limited hip turn": ["hips_toe_out", "hips_chair"],
    "Hips over-turning (loss of coil)": ["hips_knee_brace"],
    "Low shoulder–hip separation (X-factor)": ["xfactor_pump"],
    "Arms collapsing at the top": ["arm_width_hold", "turn_club_shoulders"],
    "Reverse spine at the top": ["reverse_spine_tilt"],
    "Overswing (club past parallel)": ["overswing_short", "sway_feet_together"],
    "Head / upper-body sway": ["sway_headcover", "sway_feet_together"],
    "Head height change (lift/dip) into impact": ["head_height", "sway_feet_together"],
    "Feet jumping up at impact": ["feet_planted", "ext_butt_wall"],
    "Loss of posture into impact (early extension)": ["ext_butt_wall", "ext_stick_belt"],
    "Chicken wing (lead arm) just past impact": ["chicken_extend"],
}


# --------------------------------------------------------------------------
# Photo extraction (frames from the annotated videos)
# --------------------------------------------------------------------------
_frame_cache = {}


def _frames(video):
    if video not in _frame_cache:
        cap = cv2.VideoCapture(video)
        frs = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frs.append(f)
        cap.release()
        _frame_cache[video] = frs
    return _frame_cache[video]


def _photo(video, idx, width=360):
    frs = _frames(video)
    if not frs:
        return None
    i = max(0, min(int(idx), len(frs) - 1))
    fr = frs[i]
    h, w = fr.shape[:2]
    s = width / w
    fr = cv2.resize(fr, (width, int(h * s)))
    ok, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


# --------------------------------------------------------------------------
# Drill sketches (inline SVG). A reusable golfer (cap+brim for face direction,
# a hands/grip blob, and a rear/seat that sticks out behind) plus per-drill props.
# Golfer faces RIGHT: the ball is on the right, the rear sticks out to the left.
# --------------------------------------------------------------------------
def _head(cx, cy, brim=14):
    """Skin head + red cap dome + a brim pointing right, so the face direction
    (down toward the ball) is obvious."""
    return (f'<circle class="head" cx="{cx}" cy="{cy}" r="12"/>'
            f'<path class="cap" d="M{cx-12} {cy} A12 12 0 0 1 {cx+12} {cy} Z"/>'
            f'<path class="cap" d="M{cx+10} {cy} L{cx+brim} {cy+3} L{cx+8} {cy+5} Z"/>')


def _golfer(pose="address"):
    if pose == "top":  # top of backswing: arms & club up, facing right
        return (
            '<path class="body" d="M116 122 C94 122 92 152 114 150 C127 149 128 134 116 122 Z"/>'  # rear
            '<path class="fig" d="M116 134 L130 92"/>'          # spine
            '<path class="fig" d="M130 92 L139 80"/>'           # neck
            + _head(142, 70)
            + '<path class="fig" d="M130 94 L150 66 L150 46"/>'  # trail arm up
            '<path class="fig" d="M133 96 L151 66"/>'           # lead arm up
            '<circle class="hands" cx="150" cy="47" r="6"/>'    # hands up
            '<path class="club" d="M150 47 L110 30"/>'          # club up & back
            '<path class="fig" d="M116 134 L131 170 L124 210"/>'  # trail leg (knee flexed)
            '<path class="fig" d="M122 135 L137 170 L138 210"/>'  # lead leg
            '<circle class="joint" cx="131" cy="170" r="4"/>'   # trail knee
            '<circle class="joint" cx="137" cy="170" r="4"/>'   # lead knee
            '<path class="fig" d="M124 210 L142 210"/>'
            '<path class="fig" d="M138 210 L156 210"/>')
    if pose == "release":  # just past impact: arms extending toward target
        return (
            '<path class="body" d="M112 120 C90 122 90 150 110 150 C123 149 124 132 112 120 Z"/>'
            '<path class="fig" d="M112 132 L134 96"/>'          # spine
            '<path class="fig" d="M134 96 L143 82"/>'
            + _head(146, 70)
            + '<path class="fig" d="M134 97 L166 120"/>'        # trail arm extended out
            '<path class="fig" d="M137 99 L166 120"/>'          # lead arm long
            '<circle class="hands" cx="167" cy="121" r="6"/>'
            '<path class="club" d="M167 121 L150 58"/>'         # club released up
            '<path class="fig" d="M112 132 L128 168 L120 208"/>'
            '<path class="fig" d="M118 133 L134 168 L136 208"/>'
            '<circle class="joint" cx="128" cy="168" r="4"/>'
            '<circle class="joint" cx="134" cy="168" r="4"/>'
            '<path class="fig" d="M120 208 L138 208"/>'
            '<path class="fig" d="M136 208 L154 208"/>'
            '<circle class="ball" cx="196" cy="208" r="5"/>')
    # address: bent from hips over the ball, facing right
    return (
        '<path class="body" d="M114 120 C90 120 88 152 110 150 C124 149 126 132 114 120 Z"/>'  # rear/seat
        '<path class="fig" d="M114 132 L138 96"/>'          # spine
        '<path class="fig" d="M138 96 L147 82"/>'           # neck
        + _head(150, 70)
        + '<path class="fig" d="M138 97 L150 126"/>'        # trail arm
        '<path class="fig" d="M141 99 L150 126"/>'          # lead arm
        '<circle class="hands" cx="150" cy="127" r="6"/>'   # hands / grip
        '<path class="club" d="M150 127 L192 207"/>'        # shaft to ball
        '<path class="fig" d="M113 132 L129 168 L121 208"/>'  # trail leg (knee flexed forward)
        '<path class="fig" d="M119 133 L135 168 L135 208"/>'  # lead leg
        '<circle class="joint" cx="129" cy="168" r="4"/>'   # trail knee
        '<circle class="joint" cx="135" cy="168" r="4"/>'   # lead knee
        '<path class="fig" d="M121 208 L139 208"/>'         # trail foot
        '<path class="fig" d="M135 208 L153 208"/>'         # lead foot
        '<circle class="ball" cx="192" cy="208" r="5"/>')


def _head_front(cx, cy):
    """Face-on head: skin circle, red cap dome, and a brim across the front."""
    return (f'<circle class="head" cx="{cx}" cy="{cy}" r="12"/>'
            f'<path class="cap" d="M{cx-12} {cy-1} A12 12 0 0 1 {cx+12} {cy-1} Z"/>'
            f'<path class="cap" d="M{cx-13} {cy-1} L{cx+13} {cy-1} L{cx+11} {cy+3} L{cx-13} {cy+3} Z"/>')


def _golfer_front(pose="address"):
    """Face-on (looking at the golfer) stick figure — symmetric, two of everything."""
    legs = ('<path class="fig" d="M104 150 L100 186 L100 214"/>'
            '<path class="fig" d="M136 150 L140 186 L140 214"/>'
            '<circle class="joint" cx="100" cy="186" r="4"/>'
            '<circle class="joint" cx="140" cy="186" r="4"/>'
            '<path class="fig" d="M92 214 L110 214"/>'
            '<path class="fig" d="M130 214 L148 214"/>')
    if pose == "top":  # arms & club up over the trail side (viewer-left for a RH golfer)
        return (
            _head_front(120, 68)
            + '<path class="fig" d="M120 80 L120 94"/>'         # neck
            '<path class="fig" d="M139 100 L101 88"/>'          # shoulders (trail higher)
            '<path class="fig" d="M120 94 L120 150"/>'          # torso
            '<path class="fig" d="M104 150 L136 150"/>'         # hips
            '<path class="fig" d="M139 100 L100 60"/>'          # lead arm up
            '<path class="fig" d="M101 88 L90 54"/>'            # trail arm up
            '<circle class="hands" cx="91" cy="53" r="6"/>'
            '<path class="club" d="M91 53 L124 34"/>'
            + legs)
    if pose == "release":  # arms extending toward the target (viewer-right for a RH golfer)
        return (
            _head_front(120, 70)
            + '<path class="fig" d="M120 82 L120 96"/>'
            '<path class="fig" d="M100 96 L140 96"/>'           # shoulders
            '<path class="fig" d="M120 96 L120 150"/>'          # torso
            '<path class="fig" d="M104 150 L136 150"/>'         # hips
            '<path class="fig" d="M100 96 L144 148"/>'          # trail arm across
            '<path class="fig" d="M140 96 L144 148"/>'          # lead arm long
            '<circle class="hands" cx="146" cy="149" r="6"/>'
            '<path class="club" d="M146 149 L122 60"/>'         # club released up
            + legs)
    # address: facing us, hands low & centred, club down to the ball
    return (
        _head_front(120, 72)
        + '<path class="fig" d="M120 84 L120 96"/>'             # neck
        '<path class="fig" d="M100 96 L140 96"/>'               # shoulders
        '<path class="fig" d="M120 96 L120 150"/>'              # torso
        '<path class="fig" d="M104 150 L136 150"/>'             # hips
        '<path class="fig" d="M100 96 L118 149"/>'              # lead arm
        '<path class="fig" d="M140 96 L122 149"/>'              # trail arm
        '<circle class="hands" cx="120" cy="150" r="6"/>'
        '<path class="club" d="M120 150 L120 208"/>'            # shaft down to ball
        + legs
        + '<circle class="ball" cx="120" cy="211" r="5"/>')


def _svg(inner):
    return ('<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg" '
            'class="drill-svg" role="img">' + inner + "</svg>")


def _svg2(front_inner, back_inner):
    """Two panels in one sketch: face-on golfer (left) and down-the-line (right)."""
    return ('<svg viewBox="0 0 384 200" xmlns="http://www.w3.org/2000/svg" '
            'class="drill-svg" role="img">'
            '<text class="lbl2" x="64" y="15">front</text>'
            '<text class="lbl2" x="268" y="15">back</text>'
            f'<g transform="translate(4,20) scale(0.74)">{front_inner}</g>'
            f'<g transform="translate(196,20) scale(0.74)">{back_inner}</g>'
            "</svg>")


def _default_fig(phase):
    """Fallback two-figure sketch (front + back) when a drill has no bespoke one."""
    pose = POSE_FOR_PHASE.get(phase, "address")
    return _svg2(_golfer_front(pose), _golfer(pose))


DIAGRAMS = {
    # --- posture ---
    "posture_club_spine": _svg2(
        _golfer_front("address"),
        _golfer("address")
        + '<path class="prop" d="M152 56 L106 138"/>'          # club held down the spine
        + '<circle class="dot" cx="152" cy="56" r="4"/>'        # head contact
        + '<circle class="dot" cx="130" cy="96" r="4"/>'        # upper-back contact
        + '<circle class="dot" cx="108" cy="136" r="4"/>'       # tailbone contact
    ),
    "posture_hinge": _svg2(
        _golfer_front("address"),
        _golfer("address")
        + '<path class="arrow" d="M96 118 A30 30 0 0 1 120 148"/>'   # hinge from the hips
        + '<text class="lbl" x="30" y="228">hinge from hips</text>'
    ),
    # --- shoulder turn ---
    "turn_cross_arm": _svg2(
        _golfer_front("top"),
        _golfer("top")
        + '<path class="prop" d="M120 96 L150 104"/>'                # arms folded across chest
        + '<path class="arrow" d="M150 60 A56 56 0 0 1 96 86"/>'     # turn back fully
        + '<text class="lbl" x="30" y="228">full shoulder turn</text>'
    ),
    "turn_club_shoulders": _svg2(
        _golfer_front("address"),
        _golfer("address")
        + '<path class="prop" d="M112 84 L172 100"/>'                # club across the shoulders
        + '<path class="arrow" d="M170 100 A64 64 0 0 1 150 150"/>'  # rotate to ball line
    ),
    "turn_arm_width": _svg2(
        _golfer_front("top"),
        _golfer("top")
        + '<rect class="prop" x="122" y="92" width="18" height="13" rx="3"/>'  # headcover under lead armpit
        + '<text class="lbl" x="46" y="228">keep the width</text>'
    ),
    # --- hips ---
    "hips_toe_out": _svg2(
        _golfer_front("address"),
        _golfer("address")
        + '<path class="prop" d="M124 208 L108 214"/>'              # trail foot flared out
        + '<path class="arrow" d="M138 132 A40 40 0 0 1 100 128"/>'  # freer hip turn
        + '<text class="lbl" x="42" y="228">flare trail foot</text>'
    ),
    "hips_chair": _svg2(
        _golfer_front("address"),
        _golfer("address")
        # a chair standing on the ground beside the trail hip
        + '<path class="prop" d="M54 150 L86 150"/>'                 # seat
        + '<path class="prop" d="M54 150 L54 118"/>'                 # backrest
        + '<path class="prop" d="M56 150 L56 208"/>'                 # back leg
        + '<path class="prop" d="M84 150 L84 208"/>'                 # front leg
        + '<path class="arrow" d="M112 132 A44 44 0 0 1 88 148"/>'   # turn back, don\'t bump it
        + '<text class="lbl" x="38" y="228">don\'t bump it</text>'
    ),
    "hips_knee_brace": _svg2(
        _golfer_front("address"),
        _golfer("address")
        + '<circle class="prop" cx="129" cy="168" r="10"/>'          # trail knee stays flexed
        + '<path class="arrow" d="M138 96 A54 54 0 0 1 150 60"/>'    # shoulders out-turn the hips
        + '<text class="lbl" x="34" y="228">brace the trail knee</text>'
    ),
    # --- x-factor ---
    "xfactor_pump": _svg2(
        _golfer_front("top"),
        _golfer("top")
        + '<path class="arrow" d="M116 134 A34 34 0 0 0 150 150"/>'  # hips start down/forward
        + '<path class="arrow2" d="M150 47 A30 30 0 0 1 116 34"/>'   # club still feels back
        + '<text class="lbl" x="24" y="228">hips down, club back</text>'
    ),
    # --- sway ---
    "sway_headcover": _svg2(
        _golfer_front("top"),
        _golfer("top")
        + '<rect class="prop" x="152" y="60" width="12" height="15" rx="2"/>'  # object beside the head
        + '<path class="barrier" d="M168 44 L168 92"/>'             # gate: don\'t slide into it
        + '<text class="lbl" x="30" y="228">head stays centered</text>'
    ),
    "head_height": _svg2(
        _golfer_front("address"),
        _golfer("address")
        # a fixed height line at the head, with a "stay level" marker
        + '<path class="barrier" d="M96 58 L210 58"/>'             # constant head-height reference
        + '<path class="arrow" d="M150 44 L150 30"/>'              # don't lift
        + '<path class="arrow" d="M150 82 L150 96"/>'              # don't dip
        + '<text class="lbl" x="34" y="228">keep head level</text>'
    ),
    "sway_feet_together": _svg2(
        _golfer_front("address"),
        '<path class="body" d="M120 118 C104 118 102 146 118 145 C130 144 131 128 120 118 Z"/>'  # rear
        '<path class="fig" d="M120 130 L134 92"/>'                   # spine
        '<path class="fig" d="M134 92 L143 80"/>'
        + _head(146, 70)
        + '<path class="fig" d="M134 94 L146 122"/>'
        '<circle class="hands" cx="146" cy="123" r="6"/>'
        '<path class="club" d="M146 123 L184 206"/>'
        '<path class="fig" d="M120 130 L133 166 L125 208"/>'        # feet close together, knees flexed
        '<path class="fig" d="M124 131 L137 166 L133 208"/>'
        '<circle class="joint" cx="133" cy="166" r="4"/>'
        '<circle class="joint" cx="137" cy="166" r="4"/>'
        '<path class="fig" d="M125 208 L141 208"/>'
        '<circle class="ball" cx="186" cy="208" r="5"/>'
        + '<text class="lbl" x="42" y="228">feet together</text>'
    ),
    # --- early extension ---
    "ext_butt_wall": _svg2(
        _golfer_front("address"),
        _golfer("address")
        + '<path class="barrier" d="M82 96 L82 224"/>'              # wall just behind the rear
        + '<path class="arrow2" d="M100 138 L86 138"/>'             # keep the rear touching it
        + '<text class="lbl" x="28" y="228">rear on the wall</text>'
    ),
    "ext_stick_belt": _svg2(
        _golfer_front("address"),
        _golfer("address")
        + '<path class="prop" d="M120 130 L86 168"/>'               # alignment stick through belt
        + '<circle class="dot" cx="86" cy="168" r="4"/>'            # points at a spot behind
        + '<text class="lbl" x="26" y="228">keep it pointing</text>'
    ),
    # --- arm structure / reverse spine / overswing / feet ---
    "arm_width_hold": _svg2(
        _golfer_front("top"),
        _golfer("top")
        + '<rect class="prop" x="122" y="92" width="18" height="13" rx="3"/>'  # headcover under lead armpit
        + '<path class="arrow2" d="M133 95 L152 66"/>'              # keep lead arm long
        + '<text class="lbl" x="34" y="228">keep the lead arm long</text>'
    ),
    "reverse_spine_tilt": _svg2(
        _golfer_front("top"),
        _golfer("top")
        + '<path class="arrow2" d="M118 96 A54 54 0 0 1 150 60"/>'   # trail shoulder up & behind
        + '<text class="lbl" x="24" y="228">tilt away, trail shoulder up</text>'
    ),
    "overswing_short": _svg2(
        _golfer_front("top"),
        _golfer("top")
        + '<path class="barrier" d="M150 47 L118 33"/>'             # club too far (dashed)
        + '<path class="arrow" d="M120 34 L140 44"/>'               # shorten back toward parallel
        + '<text class="lbl" x="40" y="228">shorten the top</text>'
    ),
    "feet_planted": _svg2(
        _golfer_front("address"),
        _golfer("address")
        + '<path class="barrier" d="M100 214 L178 214"/>'           # ground line
        + '<path class="arrow2" d="M124 194 L124 208"/>'            # stay down into the ground
        + '<text class="lbl" x="44" y="228">stay grounded</text>'
    ),
    "chicken_extend": _svg2(
        _golfer_front("release"),
        _golfer("release")
        + '<path class="arrow2" d="M137 99 L166 120"/>'            # let the lead arm extend
        + '<text class="lbl" x="30" y="228">extend the lead arm</text>'
    ),
}


# --------------------------------------------------------------------------
# HTML assembly
# --------------------------------------------------------------------------
_CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  color:#1f2421;background:#eef1ec}
.wrap{max-width:900px;margin:0 auto;padding:24px 18px 60px}
h1{font-size:26px;margin:.2em 0 .1em}
h2{font-size:20px;margin:1.6em 0 .5em;border-bottom:2px solid #cdd6cc;padding-bottom:4px}
.tempo,.card,.plan{background:#fff;border:1px solid #dde3dc;border-radius:12px;padding:16px 18px;margin:12px 0;
  box-shadow:0 1px 2px rgba(0,0,0,.04)}
table{border-collapse:collapse;width:100%;background:#fff;border-radius:12px;overflow:hidden;border:1px solid #dde3dc}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid #eef1ec;font-variant-numeric:tabular-nums}
th{background:#f4f7f2}
.ok{color:#2f8f46}
.strengths li{margin:.2em 0}
.card{display:grid;grid-template-columns:200px 1fr;gap:18px}
.card .photo img{width:100%;border-radius:10px;display:block;border:1px solid #d5ddd4}
.card .photo .cap{font-size:12px;color:#5b665c;text-align:center;margin-top:4px}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:2px 9px;border-radius:20px;margin-left:8px;vertical-align:middle}
.major{background:#fdeae7;color:#c0392b}
.minor{background:#fef6e6;color:#b9770e}
.viewtag{font-size:12px;font-weight:500;color:#5b665c;margin-left:6px}
.card h3{margin:.1em 0 .5em}
.card .row{margin:.35em 0}
.card .row b{color:#2b3a2e}
.drills{margin-top:12px}
.drill{display:grid;grid-template-columns:130px 1fr;gap:14px;align-items:center;
  background:#f7faf5;border:1px solid #e2e9e0;border-radius:10px;padding:10px 12px;margin:8px 0}
.drill-svg{width:100%;height:auto;background:#fbfdf9;border-radius:8px}
.drill .dname{font-weight:600;color:#2b3a2e}
.plan ol{margin:.4em 0 .2em 1.1em}
.files code{background:#f0f3ee;padding:1px 6px;border-radius:5px}
@media(max-width:620px){.card,.drill{grid-template-columns:1fr}.card .photo{max-width:260px}}
"""

# arrowhead markers shared by all inline svgs, plus svg-scoped styling
_SVG_DEFS = """
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0 0 L10 5 L0 10 z" fill="#c0392b"/></marker>
<marker id="ah2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0 0 L10 5 L0 10 z" fill="#2f8f46"/></marker>
</defs></svg>
<style>
.drill-svg .fig{fill:none;stroke:#3a3a3a;stroke-width:5;stroke-linecap:round;stroke-linejoin:round}
.drill-svg .body{fill:#3a3a3a;stroke:none}
.drill-svg .head{fill:#f1d3b0;stroke:#3a3a3a;stroke-width:2}
.drill-svg .cap{fill:#c0392b;stroke:none}
.drill-svg .hands{fill:#c9a13b;stroke:#3a3a3a;stroke-width:2}
.drill-svg .joint{fill:#3a3a3a}
.drill-svg .prop{fill:none;stroke:#2f8f46;stroke-width:4;stroke-linecap:round}
.drill-svg .club{fill:none;stroke:#8a6d2f;stroke-width:4;stroke-linecap:round}
.drill-svg .ball{fill:#fff;stroke:#3a3a3a;stroke-width:2}
.drill-svg .dot{fill:#c0392b}
.drill-svg .arrow{fill:none;stroke:#c0392b;stroke-width:4;stroke-linecap:round;marker-end:url(#ah)}
.drill-svg .arrow2{fill:none;stroke:#2f8f46;stroke-width:4;stroke-linecap:round;marker-end:url(#ah2)}
.drill-svg .barrier{stroke:#7a869a;stroke-width:4;stroke-dasharray:6 6;stroke-linecap:round}
.drill-svg .lbl{fill:#5b665c;font:13px sans-serif}
.drill-svg .lbl2{fill:#2b3a2e;font:13px sans-serif;font-weight:700}
</style>
"""


def _esc(s):
    return html.escape(str(s))


def _phase_photo(view, phase, outputs, front_phases, back_phases):
    video = outputs["front"] if view == "front" else outputs["back"]
    phases = front_phases if view == "front" else back_phases
    idx = (phases or {}).get(PHASE_KEY.get(phase, "top_of_backswing_frame"))
    if idx is None:
        return None
    return _photo(video, idx)


def build_html_report(front_faults, front_strengths, back_faults, back_strengths, tempo,
                      front_summary, back_summary, front_phases, back_phases, outputs, out_path):
    back_s, down_s, ratio_str = tempo
    P = ['<div class="wrap">']
    P.append("<h1>Full Swing Analysis</h1>")

    # tempo
    P.append("<h2>Tempo</h2><div class='tempo'>")
    if down_s:
        P.append(f"<div>Downswing time: <b>~{down_s:.2f}s</b></div>")
    if back_s and ratio_str:
        r = back_s / down_s
        note = ("in a good window — keep that rhythm" if 2.4 <= r <= 3.6
                else "downswing quick vs backswing — add patience from the top" if r < 2.4
                else "backswing long vs downswing — accelerate through the ball")
        P.append(f"<div>Backswing : downswing ratio: <b>~{ratio_str}</b> (target ~3:1) — {note}.</div>")
    if not down_s:
        P.append("<div>Tempo couldn't be measured reliably from this clip.</div>")
    P.append("</div>")

    # positions — a metric's target belongs to the view that measures it reliably,
    # so front-target / back-target are shown separately ("—" = not judged there).
    P.append("<h2>Measured positions</h2>")
    P.append("<table><tr><th>Metric</th><th>Front value</th><th>Back value</th>"
             "<th>Front target</th><th>Back target</th></tr>")
    rows = MEASURED_ROWS
    for label, skey, unit, ftarget, btarget in rows:
        fv, bv = front_summary.get(skey), back_summary.get(skey)
        fs = f"{abs(fv):.2f}{unit}" if unit == "" and isinstance(fv, (int, float)) \
            else (f"{abs(fv):.1f}{unit}" if isinstance(fv, (int, float)) else "—")
        bs2 = f"{abs(bv):.2f}{unit}" if unit == "" and isinstance(bv, (int, float)) \
            else (f"{abs(bv):.1f}{unit}" if isinstance(bv, (int, float)) else "—")
        P.append(f"<tr><td>{_esc(label)}</td><td>{fs}</td><td>{bs2}</td>"
                 f"<td>{_esc(ftarget or '—')}</td><td>{_esc(btarget or '—')}</td></tr>")
    P.append("</table>")

    # ---- phase-by-phase analysis (front + back photos each phase) ----
    all_faults = front_faults + back_faults
    all_strengths = front_strengths + back_strengths  # (phase, text) tuples

    def fault_card(f):
        dias = FAULT_DIAGRAMS.get(f["title"], [])
        badge = f'<span class="badge {f["severity"]}">{"Priority" if f["severity"]=="major" else "Minor"}</span>'
        drills_html = ['<div class="drills">']
        for j, d in enumerate(f.get("drills", [])):
            name, _, how = d.partition(":")
            svg = DIAGRAMS.get(dias[j]) if j < len(dias) else None
            svg = svg or _default_fig(f.get("phase"))  # never leave a drill without a figure
            drills_html.append(
                f'<div class="drill"><div>{svg}</div>'
                f'<div><span class="dname">{_esc(name.strip())}</span> — {_esc(how.strip())}</div></div>')
        drills_html.append("</div>")
        return (
            f'<div class="card" style="grid-template-columns:1fr"><div>'
            f'<h3>{_esc(f["title"])} {badge} '
            f'<span class="viewtag">{_esc(f.get("view",""))} view</span></h3>'
            f'<div class="row"><b>What we see:</b> {_esc(f["observation"])}</div>'
            f'<div class="row"><b>Why it matters:</b> {_esc(f["why"])}</div>'
            f'<div class="row"><b>What should happen:</b> {_esc(f["fix"])}</div>'
            + "".join(drills_html) + "</div></div>")

    for key, title in PHASES:
        P.append(f"<h2>{_esc(title)}</h2>")
        # front + back photo of this phase, side by side
        fimg = _phase_photo("front", key, outputs, front_phases, back_phases)
        bimg = _phase_photo("back", key, outputs, front_phases, back_phases)
        photos = []
        for img, cap in ((fimg, "Front (face-on)"), (bimg, "Back (down-the-line)")):
            if img:
                photos.append(f'<div class="photo"><img src="{img}"/><div class="cap">{_esc(cap)}</div></div>')
        if photos:
            P.append('<div class="card" style="grid-template-columns:1fr 1fr">' + "".join(photos) + "</div>")
        ph_strengths = [t for (p, t) in all_strengths if p == key]
        if ph_strengths:
            P.append("<ul class='strengths'>")
            P.extend(f"<li class='ok'>✅ {_esc(s)}</li>" for s in ph_strengths)
            P.append("</ul>")
        ph_faults = sorted((f for f in all_faults if f.get("phase") == key),
                           key=lambda f: 0 if f["severity"] == "major" else 1)
        if not ph_faults:
            P.append("<p class='sub'>No faults flagged at this phase.</p>")
        else:
            P.extend(fault_card(f) for f in ph_faults)

    # ---- practice plan: every fault + its drills, in priority order ----
    plan_faults = sorted(all_faults, key=lambda f: 0 if f["severity"] == "major" else 1)
    P.append("<h2>Suggested practice plan</h2><div class='plan'>")
    if plan_faults:
        P.append("<div>Every drill from above, in priority order — spend most reps at the top:</div><ol>")
        for f in plan_faults:
            names = "; ".join(d.split(":")[0].strip() for d in f.get("drills", [])) or "—"
            tag = "Priority" if f["severity"] == "major" else "minor"
            P.append(f"<li><b>{_esc(f['title'])}</b> <span class='viewtag'>{tag}</span><br>"
                     f"<span class='sub'>Drills: {_esc(names)}</span></li>")
        P.append("</ol><div>Groove one change at a time (top of the list first); re-film both "
                 "angles after a session or two to see the numbers move toward target.</div>")
    else:
        P.append("<div>Maintain with periodic check-ups from both angles.</div>")
    P.append("</div>")

    # files
    P.append("<h2>Videos</h2><div class='files card' style='grid-template-columns:1fr'>")
    for key, label in (("front", "Front (face-on) overlay"), ("back", "Back (down-the-line) overlay"),
                       ("side_by_side", "Synced, slowed side-by-side")):
        if outputs.get(key):
            P.append(f"<div>{label}: <code>{_esc(os.path.basename(outputs[key]))}</code></div>")
    P.append("</div>")

    P.append("</div>")

    doc = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
           "<meta name='viewport' content='width=device-width,initial-scale=1'>"
           "<title>Swing Analysis</title><style>" + _CSS + "</style></head><body>"
           + _SVG_DEFS + "".join(P) + "</body></html>")
    with open(out_path, "w") as fh:
        fh.write(doc)
    return out_path
