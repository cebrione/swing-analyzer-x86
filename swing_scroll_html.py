"""
Scroll-synced HTML swing report.

Same analysis content as swing_report_html, but instead of static phase photos it
embeds the synced front/back comparison video in a sticky frame on the right. As
the reader scrolls the left column into each phase, the video scrubs (fast-forward
/ rewind) to that phase and pauses there; a "Play full swing" button (and the
native controls) let the reader watch the whole swing at any time.

Self-contained: the video is embedded as a base64 data URI, drill sketches are
inline SVG, CSS/JS inline — one file, opens offline.
"""

import base64
import json
import os

from swing_report_html import (
    PHASES, MEASURED_ROWS, FAULT_DIAGRAMS, DIAGRAMS, _default_fig, _esc,
    _SVG_DEFS,
)


def _video_data_uri(path):
    with open(path, "rb") as fh:
        return "data:video/mp4;base64," + base64.b64encode(fh.read()).decode()


def _fault_card(f):
    dias = FAULT_DIAGRAMS.get(f["title"], [])
    sev = f["severity"]
    badge = f'<span class="badge {sev}">{"Priority" if sev == "major" else "Minor"}</span>'
    drills_html = ['<div class="drills">']
    for j, d in enumerate(f.get("drills", [])):
        name, _, how = d.partition(":")
        svg = DIAGRAMS.get(dias[j]) if j < len(dias) else None
        svg = svg or _default_fig(f.get("phase"))
        drills_html.append(
            f'<div class="drill"><div>{svg}</div>'
            f'<div><span class="dname">{_esc(name.strip())}</span> — {_esc(how.strip())}</div></div>')
    drills_html.append("</div>")
    return (
        '<div class="card">'
        f'<h3>{_esc(f["title"])} {badge} '
        f'<span class="viewtag">{_esc(f.get("view", ""))} view</span></h3>'
        f'<div class="row"><b>What we see:</b> {_esc(f["observation"])}</div>'
        f'<div class="row"><b>Why it matters:</b> {_esc(f["why"])}</div>'
        f'<div class="row"><b>What should happen:</b> {_esc(f["fix"])}</div>'
        + "".join(drills_html) + "</div>")


_CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  color:#1f2421;background:#eef1ec}
h1{font-size:26px;margin:.1em 0 .1em}
.lede{color:#4b564c;margin:.2em 0 0}
h2{font-size:20px;margin:0 0 .5em;border-bottom:2px solid #cdd6cc;padding-bottom:4px}
.tempo,.card,.plan{background:#fff;border:1px solid #dde3dc;border-radius:12px;padding:16px 18px;margin:12px 0;
  box-shadow:0 1px 2px rgba(0,0,0,.04)}
table{border-collapse:collapse;width:100%;background:#fff;border-radius:12px;overflow:hidden;border:1px solid #dde3dc}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid #eef1ec;font-variant-numeric:tabular-nums}
th{background:#f4f7f2}
.ok{color:#2f8f46}
.strengths{margin:.2em 0 .6em;padding-left:1.2em}
.strengths li{margin:.2em 0}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:2px 9px;border-radius:20px;margin-left:8px;vertical-align:middle}
.major{background:#fdeae7;color:#c0392b}
.minor{background:#fef6e6;color:#b9770e}
.viewtag{font-size:12px;font-weight:500;color:#5b665c;margin-left:6px}
.card h3{margin:.1em 0 .5em}
.card .row{margin:.35em 0}
.card .row b{color:#2b3a2e}
.sub{color:#5b665c}
.drills{margin-top:12px}
.drill{display:grid;grid-template-columns:130px 1fr;gap:14px;align-items:center;
  background:#f7faf5;border:1px solid #e2e9e0;border-radius:10px;padding:10px 12px;margin:8px 0}
.drill-svg{width:100%;height:auto;background:#fbfdf9;border-radius:8px}
.drill .dname{font-weight:600;color:#2b3a2e}
.plan ol{margin:.4em 0 .2em 1.1em}
.files code{background:#f0f3ee;padding:1px 6px;border-radius:5px}

/* two-column scrollytelling layout */
.layout{display:grid;grid-template-columns:minmax(0,1fr) clamp(460px,44vw,640px);gap:30px;
  max-width:1400px;margin:0 auto;padding:22px 22px 60px;align-items:start}
.story{min-width:0}
.phase{scroll-margin-top:90px;padding:8px 0 10px;margin:0 0 40px;
  opacity:.5;transition:opacity .35s ease}
.phase.active{opacity:1}
.phase:last-child{margin-bottom:70vh}   /* let the final phase reach the middle band */

/* sticky video frame on the right */
.stage{position:sticky;top:18px}
.frame{background:#0e120f;border:1px solid #cdd6cc;border-radius:14px;overflow:hidden;
  box-shadow:0 4px 16px rgba(0,0,0,.10)}
.frame video{display:block;width:100%;height:auto;max-height:72vh;object-fit:contain;
  background:#0e120f;cursor:pointer}
.ctrls{display:flex;align-items:center;gap:11px;padding:9px 12px 4px;background:#151b16}
.ctrls .pp{border:0;cursor:pointer;background:#2f8f46;color:#fff;width:36px;height:31px;border-radius:8px;
  font-size:13px;line-height:1;display:flex;align-items:center;justify-content:center}
.ctrls .pp:hover{background:#277a3b}
.ctrls .t{font-size:12px;font-variant-numeric:tabular-nums;color:#9fb0a1;min-width:34px}
.track{flex:1;height:9px;background:#33413a;border-radius:6px;position:relative;cursor:pointer}
.track .fill{position:absolute;left:0;top:0;bottom:0;width:0;background:#2f8f46;border-radius:6px}
.track .knob{position:absolute;top:50%;width:15px;height:15px;margin-left:-7px;border-radius:50%;
  background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.4);transform:translateY(-50%);left:0}
.vbar{display:flex;align-items:center;gap:10px;padding:6px 12px 9px;background:#151b16;color:#e7efe6}
.vbar .now{font-weight:600;font-size:14px;letter-spacing:.2px}
.vbar .now small{font-weight:400;color:#9fb0a1}
.playbtn{margin-left:auto;border:0;cursor:pointer;background:#2f8f46;color:#fff;font-weight:600;
  font-size:13px;padding:7px 13px;border-radius:9px}
.playbtn:hover{background:#277a3b}
.dots{display:flex;gap:6px;padding:10px 12px 12px;background:#151b16;flex-wrap:wrap}
.dot{border:0;cursor:pointer;background:#26302700;color:#9fb0a1;border:1px solid #38473a;
  font-size:12px;padding:5px 9px;border-radius:20px;transition:all .2s}
.dot.on{background:#2f8f46;color:#fff;border-color:#2f8f46}
.hint{font-size:12.5px;color:#5b665c;margin:8px 2px 0}

@media(max-width:860px){
  .layout{grid-template-columns:1fr;gap:14px}
  .stage{position:sticky;top:0;z-index:5;margin:0 -20px 6px;padding:0}
  .frame{border-radius:0;border-left:0;border-right:0}
  .phase{opacity:1}
}
@media(max-width:620px){.drill{grid-template-columns:1fr}}
"""


def build_scroll_report(front_faults, front_strengths, back_faults, back_strengths, tempo,
                        front_summary, back_summary, front_phases, back_phases, outputs, out_path):
    back_s, down_s, ratio_str = tempo
    markers = outputs.get("sbs_markers") or {}
    sbs = outputs.get("side_by_side")

    all_faults = front_faults + back_faults
    all_strengths = front_strengths + back_strengths  # (phase, text) tuples

    # ---------- left column: overview + one section per phase ----------
    S = ['<div class="story">']
    S.append("<h1>Full Swing Analysis</h1>")
    S.append("<p class='lede'>Scroll through the swing — the video on the right rewinds and "
             "fast-forwards to each phase as you reach it. Hit <b>Play full swing</b> any time.</p>")

    # Overview phase (tempo + measured positions) — anchored to the start of the clip.
    S.append(f'<section class="phase" data-phase="address" data-t="{markers.get("address", 0)}">')
    S.append("<h2>Overview &amp; tempo</h2>")
    S.append("<div class='tempo'>")
    if down_s:
        S.append(f"<div>Downswing time: <b>~{down_s:.2f}s</b></div>")
    if back_s and down_s and ratio_str:
        r = back_s / down_s
        note = ("in a good window — keep that rhythm" if 2.4 <= r <= 3.6
                else "downswing quick vs backswing — add patience from the top" if r < 2.4
                else "backswing long vs downswing — accelerate through the ball")
        S.append(f"<div>Backswing : downswing ratio: <b>~{ratio_str}</b> (target ~3:1) — {note}.</div>")
    if not down_s:
        S.append("<div>Tempo couldn't be measured reliably from this clip.</div>")
    S.append("</div>")
    S.append("<table><tr><th>Metric</th><th>Front value</th><th>Back value</th>"
             "<th>Front target</th><th>Back target</th></tr>")
    for label, skey, unit, ftarget, btarget in MEASURED_ROWS:
        fv, bv = front_summary.get(skey), back_summary.get(skey)
        fs = f"{abs(fv):.2f}{unit}" if unit == "" and isinstance(fv, (int, float)) \
            else (f"{abs(fv):.1f}{unit}" if isinstance(fv, (int, float)) else "—")
        bs2 = f"{abs(bv):.2f}{unit}" if unit == "" and isinstance(bv, (int, float)) \
            else (f"{abs(bv):.1f}{unit}" if isinstance(bv, (int, float)) else "—")
        S.append(f"<tr><td>{_esc(label)}</td><td>{fs}</td><td>{bs2}</td>"
                 f"<td>{_esc(ftarget or '—')}</td><td>{_esc(btarget or '—')}</td></tr>")
    S.append("</table></section>")

    # One section per swing phase.
    for key, title in PHASES:
        t = markers.get(key, "")
        S.append(f'<section class="phase" data-phase="{key}" data-t="{t}">')
        S.append(f"<h2>{_esc(title)}</h2>")
        ph_strengths = [txt for (p, txt) in all_strengths if p == key]
        if ph_strengths:
            S.append("<ul class='strengths'>")
            S.extend(f"<li class='ok'>✅ {_esc(s)}</li>" for s in ph_strengths)
            S.append("</ul>")
        ph_faults = sorted((f for f in all_faults if f.get("phase") == key),
                           key=lambda f: 0 if f["severity"] == "major" else 1)
        if not ph_faults:
            S.append("<p class='sub'>No faults flagged at this phase.</p>")
        else:
            S.extend(_fault_card(f) for f in ph_faults)
        S.append("</section>")

    # Practice plan (anchored to the finish so the video rests at the end).
    plan_faults = sorted(all_faults, key=lambda f: 0 if f["severity"] == "major" else 1)
    S.append(f'<section class="phase" data-phase="follow" data-t="{markers.get("follow", "")}">')
    S.append("<h2>Suggested practice plan</h2><div class='plan'>")
    if plan_faults:
        S.append("<div>Every drill above, in priority order — spend most reps at the top:</div><ol>")
        for f in plan_faults:
            names = "; ".join(d.split(":")[0].strip() for d in f.get("drills", [])) or "—"
            tag = "Priority" if f["severity"] == "major" else "minor"
            S.append(f"<li><b>{_esc(f['title'])}</b> <span class='viewtag'>{tag}</span><br>"
                     f"<span class='sub'>Drills: {_esc(names)}</span></li>")
        S.append("</ol><div>Groove one change at a time (top of the list first); re-film both "
                 "angles after a session or two to see the numbers move toward target.</div>")
    else:
        S.append("<div>Maintain with periodic check-ups from both angles.</div>")
    S.append("</div></section>")
    S.append("</div>")  # .story

    # ---------- right column: sticky video frame ----------
    phase_labels = dict(PHASES)
    phase_labels["address"] = "Overview"
    dots = "".join(
        f'<button class="dot" data-goto="{key}">{_esc(lbl)}</button>'
        for key, lbl in ([("address", "Overview")] + [(k, l) for k, l in PHASES]))

    if sbs and os.path.exists(sbs):
        video_src = _video_data_uri(sbs)
        stage = (
            '<div class="stage"><div class="frame">'
            f'<video id="sw" src="{video_src}" playsinline preload="auto" '
            'muted></video>'
            '<div class="ctrls">'
            '<button class="pp" id="pp" aria-label="Play/pause">▶</button>'
            '<span class="t" id="tcur">0:00</span>'
            '<div class="track" id="track"><div class="fill" id="fill"></div>'
            '<div class="knob" id="knob"></div></div>'
            '<span class="t" id="tdur">0:00</span></div>'
            '<div class="vbar"><span class="now" id="nowlbl">Overview '
            '<small>— scroll to explore</small></span>'
            '<button class="playbtn" id="playall">▶ Play full swing</button></div>'
            f'<div class="dots">{dots}</div>'
            '</div>'
            '<div class="hint">Front (face-on) · Back (down-the-line), tempo-synced. '
            'Scroll to scrub to a phase; press play to watch it live.</div>'
            '</div>')
    else:
        stage = ('<div class="stage"><div class="hint">Comparison video unavailable '
                 '(need both front and back clips).</div></div>')

    # phase -> label map + marker times for the JS
    labels_js = {"address": "Overview"}
    labels_js.update({k: l for k, l in PHASES})
    js = """
<script>
(function(){
  var v = document.getElementById('sw');
  var nowlbl = document.getElementById('nowlbl');
  var markers = __MARKERS__;      // phase -> seconds on the synced timeline
  var labels  = __LABELS__;       // phase -> display label
  if(!v) return;
  var sections = [].slice.call(document.querySelectorAll('.phase'));
  var dots = [].slice.call(document.querySelectorAll('.dot'));
  var scrubbing = true;  // scroll-drives-video mode; suspended while the user watches
  var raf = null, current = null;

  function setLabel(key, live){
    if(!nowlbl) return;
    nowlbl.innerHTML = (labels[key]||'') + (live? ' <small>— playing</small>' :
      ' <small>— scroll to explore</small>');
  }
  function setActive(key){
    current = key;
    sections.forEach(function(s){ s.classList.toggle('active', s.dataset.phase===key); });
    dots.forEach(function(d){ d.classList.toggle('on', d.dataset.goto===key); });
  }
  function scrubTo(t){
    if(t==='' || t==null || isNaN(+t)) return;
    t = +t;
    if(raf) cancelAnimationFrame(raf);
    try{ v.pause(); }catch(e){}
    var start = v.currentTime, dist = t - start, dur = 420, t0 = null;
    if(Math.abs(dist) < 0.02){ try{ v.currentTime = t; }catch(e){} return; }
    function step(ts){
      if(t0===null) t0 = ts;
      var p = Math.min(1, (ts-t0)/dur);
      var e = p<0.5 ? 2*p*p : 1 - Math.pow(-2*p+2,2)/2;  // easeInOutQuad
      try{ v.currentTime = start + dist*e; }catch(err){}
      if(typeof paintBar==='function') paintBar();
      if(p<1) raf = requestAnimationFrame(step);
    }
    raf = requestAnimationFrame(step);
  }
  function goPhase(key, force){
    setActive(key);
    if(scrubbing || force){ setLabel(key,false); scrubTo(markers[key]); }
  }

  // Active phase = the section crossing the middle band of the viewport.
  var io = new IntersectionObserver(function(entries){
    entries.forEach(function(en){
      if(en.isIntersecting){ goPhase(en.target.dataset.phase, false); }
    });
  }, { rootMargin: '-45% 0px -45% 0px', threshold: 0 });
  sections.forEach(function(s){ io.observe(s); });

  // Dots: jump the page to a phase (scroll handler then scrubs it in).
  dots.forEach(function(d){
    d.addEventListener('click', function(){
      var key = d.dataset.goto;
      var sec = document.querySelector('.phase[data-phase="'+key+'"]');
      if(sec) sec.scrollIntoView({behavior:'smooth', block:'center'});
      scrubbing = true; goPhase(key, true);
    });
  });

  // Two distinct actions, so play/pause never fights the playhead:
  //  * toggle()      — pause / resume RIGHT WHERE YOU ARE (button + tapping video)
  //  * playFromStart — the "Play full swing" button; only this one re-seeks (to 0)
  var playbtn = document.getElementById('playall');
  function toggle(){
    if(v.paused){ scrubbing = false; if(raf) cancelAnimationFrame(raf); v.play(); }
    else { v.pause(); }
  }
  function playFromStart(){
    scrubbing = false;
    if(raf) cancelAnimationFrame(raf);
    try{ v.currentTime = 0; }catch(e){}
    v.play();
  }
  if(playbtn) playbtn.addEventListener('click', playFromStart);
  v.addEventListener('click', toggle);   // tap the video to pause / resume

  // --- custom scrubber / play bar (native controls removed to avoid dimming) ---
  var pp = document.getElementById('pp'), track = document.getElementById('track'),
      fill = document.getElementById('fill'), knob = document.getElementById('knob'),
      tcur = document.getElementById('tcur'), tdur = document.getElementById('tdur');
  function fmt(s){ if(!isFinite(s)||s<0) s=0; var m=Math.floor(s/60), x=Math.floor(s%60);
    return m+':'+(x<10?'0':'')+x; }
  function paintBar(){
    var d = v.duration || +markers['_duration'] || 0;
    var p = d ? Math.max(0, Math.min(1, v.currentTime/d)) : 0;
    if(fill) fill.style.width = (p*100)+'%';
    if(knob) knob.style.left = (p*100)+'%';
    if(tcur) tcur.textContent = fmt(v.currentTime);
    if(tdur) tdur.textContent = fmt(d);
  }
  v.addEventListener('loadedmetadata', paintBar);
  v.addEventListener('timeupdate', paintBar);
  if(pp) pp.addEventListener('click', toggle);
  function seekAt(clientX){
    if(!track) return;
    var r = track.getBoundingClientRect();
    var frac = Math.max(0, Math.min(1, (clientX - r.left)/r.width));
    var d = v.duration || +markers['_duration'] || 0;
    if(raf) cancelAnimationFrame(raf);
    try{ if(d) v.currentTime = frac*d; }catch(e){}
    paintBar();
  }
  var dragging = false;
  if(track){
    track.addEventListener('mousedown', function(e){ dragging=true; seekAt(e.clientX); e.preventDefault(); });
    window.addEventListener('mousemove', function(e){ if(dragging) seekAt(e.clientX); });
    window.addEventListener('mouseup', function(){ dragging=false; });
    track.addEventListener('touchstart', function(e){ seekAt(e.touches[0].clientX); }, {passive:true});
    track.addEventListener('touchmove',  function(e){ seekAt(e.touches[0].clientX); }, {passive:true});
  }

  // Play/pause: watching suspends scroll-scrub; pausing hands control back. Only
  // the compact ▶/❚❚ button flips its icon; "Play full swing" keeps its label.
  v.addEventListener('play',  function(){ scrubbing = false; setLabel(current, true);
    if(pp) pp.innerHTML = '❚❚'; });
  v.addEventListener('pause', function(){ scrubbing = true;  setLabel(current, false);
    if(pp) pp.innerHTML = '▶'; });
  v.addEventListener('ended', function(){ scrubbing = true;  setLabel(current, false);
    if(pp) pp.innerHTML = '▶'; });

  setActive('address');
  paintBar();   // show known duration from markers before the video decodes
})();
</script>
""".replace("__MARKERS__", json.dumps(markers)).replace("__LABELS__", json.dumps(labels_js))

    doc = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
           "<meta name='viewport' content='width=device-width,initial-scale=1'>"
           "<title>Swing Analysis — scroll</title><style>" + _CSS + "</style></head><body>"
           + _SVG_DEFS
           + '<div class="layout">' + "".join(S) + stage + '</div>'
           + js + "</body></html>")
    with open(out_path, "w") as fh:
        fh.write(doc)
    return out_path
