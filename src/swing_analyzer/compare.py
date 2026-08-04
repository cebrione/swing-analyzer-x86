"""
Golf Swing Analyzer - Compare Mode

Runs two swing videos (e.g. same swing with different club builds, or a
before/after) through the same pose-analysis pipeline and diffs the results.

Usage:
    swing compare --a swing_old_shaft.mp4 --b swing_new_shaft.mp4
    swing compare --a swing_old_shaft.mp4 --b swing_new_shaft.mp4 \
        --label-a "Ventus Blue 7X" --label-b "Old shaft"

Either --a or --b may be a YouTube (or other yt-dlp-supported) URL instead of a
local file, so you can compare your swing against a reference video online:
    swing compare --a my_swing.mp4 \
        --b "https://www.youtube.com/watch?v=XXXXXXXXXXX" \
        --label-b "Rory McIlroy driver"

Outputs (in ./output/):
    annotated_<a>.mp4, annotated_<b>.mp4  - per-swing overlays (from analyze_video)
    compare_side_by_side.mp4              - synced side-by-side of the two annotated videos
    compare_report.md                     - metrics diffed side by side
"""

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys

import cv2

from .analyze import (
    analyze_video, detect_phases, summarize_metrics, flag_issues,
    make_side_by_side, apply_slow_motion, match_framing, OUTPUT_DIR,
    body_framing, framing_crop, STANDARD_BODY_FRACTION,
)

DOWNLOAD_DIR = os.path.join(OUTPUT_DIR, "downloads")

_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def is_url(s):
    """True if the input looks like a web URL rather than a local file path."""
    return bool(_URL_RE.match(s.strip()))


def _yt_dlp_cmd():
    """Return the base command to invoke yt-dlp, or None if it isn't installed.

    Prefers running it as a module through the current interpreter
    (`python -m yt_dlp`) so it works even when the venv's bin dir isn't on PATH;
    falls back to a `yt-dlp` executable on PATH.
    """
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    exe = shutil.which("yt-dlp")
    return [exe] if exe else None


def download_video(url, dest_dir=DOWNLOAD_DIR):
    """Download a video from a URL (YouTube etc.) via yt-dlp and return its path.

    Requires yt-dlp (`pip install yt-dlp`). The download is cached by video id
    in dest_dir, so re-running a comparison against the same URL won't
    re-download it.
    """
    base = _yt_dlp_cmd()
    if base is None:
        raise RuntimeError(
            "yt-dlp is required to compare against a URL but is not installed. "
            "Install it with `pip install yt-dlp` (or `brew install yt-dlp`)."
        )

    os.makedirs(dest_dir, exist_ok=True)
    out_template = os.path.join(dest_dir, "%(id)s.%(ext)s")

    # Prefer a single already-muxed mp4 so we don't need ffmpeg to merge streams;
    # fall back to best available if that format isn't offered.
    cmd = base + [
        "-f", "best[ext=mp4]/mp4/best",
        "--no-playlist",
        "-o", out_template,
        "--print", "after_move:filepath",
        "--no-simulate",
    ]
    # YouTube's default web client currently forces SABR streaming, which makes
    # yt-dlp fail with "The page needs to be reloaded." The android client still
    # serves a plain muxed mp4 (format 18) without a PO token, so force it for
    # youtube URLs. Harmless for other sites (the arg is namespaced to youtube).
    if "youtube.com" in url or "youtu.be" in url:
        cmd += ["--extractor-args", "youtube:player_client=android"]
    cmd.append(url)

    print(f"Downloading {url} ...")
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"yt-dlp failed to download {url!r}:\n{e.stderr.strip()}"
        ) from e

    # The last non-empty line of stdout is the final file path (after_move).
    path = next((ln for ln in reversed(result.stdout.splitlines()) if ln.strip()), "")
    path = path.strip()
    if not path or not os.path.exists(path):
        raise RuntimeError(f"yt-dlp reported no output file for {url!r}")
    print(f"  saved to {path}")
    return path


def resolve_source(src):
    """Return a local file path for src, downloading it first if it's a URL."""
    return download_video(src) if is_url(src) else src


def _source_dims(path):
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def _bake_specs(path_a, frames_a, phases_a, label_a, blur_a,
                path_b, frames_b, phases_b, label_b, blur_b):
    """Per-clip (source_path, prezoom_window, label, blur_face) for baked framing.

    Uses the same target as match_framing(): the standard zoom box as a floor,
    raised to the tighter clip so both stay matched to each other.
    """
    fr_a = body_framing(frames_a, phases_a)
    fr_b = body_framing(frames_b, phases_b)
    fracs = [f[0] for f in (fr_a, fr_b) if f]
    target = max([STANDARD_BODY_FRACTION] + fracs) if fracs else STANDARD_BODY_FRACTION
    specs = []
    for path, fr, label, blur in ((path_a, fr_a, label_a, blur_a),
                                  (path_b, fr_b, label_b, blur_b)):
        w, h = _source_dims(path)
        specs.append((path, framing_crop(fr, target, w, h) if fr else None, label, blur))
    return specs


def compare(path_a, path_b, label_a="Swing A", label_b="Swing B", view_type="face-on",
            blur_a=False, blur_b=False, bake_framing=True):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Either side may be a URL (e.g. a YouTube reference swing) — fetch it first.
    path_a = resolve_source(path_a)
    path_b = resolve_source(path_b)

    print(f"Processing {label_a}...")
    out_a, frames_a, fps_a = analyze_video(path_a, view_type=view_type, blur_face=blur_a)
    phases_a = detect_phases(frames_a)
    summary_a = summarize_metrics(frames_a, phases_a)

    print(f"Processing {label_b}...")
    out_b, frames_b, fps_b = analyze_video(path_b, view_type=view_type, blur_face=blur_b)
    phases_b = detect_phases(frames_b)
    summary_b = summarize_metrics(frames_b, phases_b)

    if bake_framing:
        # Re-render with the framing zoom baked in (analyze_video(prezoom=...)),
        # so overlay text/lines are rasterized at the output resolution instead
        # of being magnified afterwards. Costs a second pose pass; pose still
        # runs on the untouched source, so the metrics above are unchanged.
        print("Matching framing (baked in at render time)...")
        for spec in _bake_specs(path_a, frames_a, phases_a, label_a, blur_a,
                                path_b, frames_b, phases_b, label_b, blur_b):
            path, pz, label, blur = spec
            if pz is None:
                print(f"  {label}: already fills the frame — no zoom")
                continue
            print(f"  {label}: zoom baked at crop {pz[2]}x{pz[3]}+{pz[0]}+{pz[1]}")
            out, frames, fps = analyze_video(path, view_type=view_type,
                                             blur_face=blur, prezoom=pz)
            if path == path_a:
                out_a, frames_a, fps_a = out, frames, fps
            else:
                out_b, frames_b, fps_b = out, frames, fps
    else:
        # Auto-zoom: match framing so both golfers fill the frame like the tighter
        # clip (e.g. zoom your swing in to match the pro's framing).
        print("Matching framing (auto-zoom)...")
        match_framing([
            {"path": out_a, "frames_data": frames_a, "phases": phases_a, "label": label_a},
            {"path": out_b, "frames_data": frames_b, "phases": phases_b, "label": label_b},
        ])

    # Slow each clip to slow-mo if it isn't already, and sync both swings to a
    # common playback tempo (retimes the annotated files in place).
    print("Applying slow-motion & syncing tempo...")
    _, sbs_fps = apply_slow_motion([
        {"path": out_a, "phases": phases_a, "fps": fps_a, "label": label_a},
        {"path": out_b, "phases": phases_b, "fps": fps_b, "label": label_b},
    ])

    print("Building synced side-by-side...")
    sbs_path, _ = make_side_by_side(out_a, out_b, out_name="compare_side_by_side.mp4",
                                    phases_a=phases_a, phases_b=phases_b, out_fps=sbs_fps)

    report_path = os.path.join(OUTPUT_DIR, "compare_report.md")
    write_compare_report(label_a, label_b, summary_a, summary_b,
                          flag_issues(summary_a, view_type),
                          flag_issues(summary_b, view_type), report_path)

    return {
        "out_a": out_a, "out_b": out_b, "side_by_side": sbs_path,
        "summary_a": summary_a, "summary_b": summary_b,
        "report": report_path,
    }


def write_compare_report(label_a, label_b, summary_a, summary_b, flags_a, flags_b, out_path):
    keys = sorted(set(summary_a.keys()) | set(summary_b.keys()))

    lines = [f"# Swing Comparison: {label_a} vs {label_b}\n"]
    lines.append(f"| Metric | {label_a} | {label_b} | Difference |")
    lines.append("|---|---|---|---|")
    for k in keys:
        va = summary_a.get(k)
        vb = summary_b.get(k)
        label = k.replace("_", " ").title()
        if va is None or vb is None:
            lines.append(f"| {label} | {va} | {vb} | n/a |")
        else:
            lines.append(f"| {label} | {va:.1f} | {vb:.1f} | {va - vb:+.1f} |")
    lines.append("")

    lines.append(f"## {label_a} — Assessment\n")
    lines.extend(f"- {f}" for f in flags_a)
    lines.append("")

    lines.append(f"## {label_b} — Assessment\n")
    lines.extend(f"- {f}" for f in flags_b)
    lines.append("")

    lines.append("---")
    lines.append("*Same caveats as single-swing analysis apply: 2D single-camera pose "
                  "estimation, heuristic phase detection, no club/ball tracking. Use this "
                  "as a directional diff, not a precise measurement.*")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def build_parser(parser):
    parser.add_argument("--a", required=True,
                        help="First swing: local video path or a YouTube/video URL")
    parser.add_argument("--b", required=True,
                        help="Second swing: local video path or a YouTube/video URL")
    parser.add_argument("--label-a", default=None, help="Label for first swing (e.g. club/shaft name)")
    parser.add_argument("--label-b", default=None, help="Label for second swing")
    parser.add_argument("--view", default="face-on", choices=["face-on", "dtl"],
                         help="Camera view type (affects overlay elements)")
    parser.add_argument("--blur-face", action="store_true",
                        help="Pixelate the face in the first swing (--a) to anonymize it")
    parser.add_argument("--blur-face-b", action="store_true",
                        help="Also pixelate the face in the second swing (--b)")
    parser.add_argument("--no-bake-framing", action="store_true",
                        help="Zoom the annotated file after rendering instead of baking "
                             "the framing in. Skips a second pose pass, but the overlay "
                             "text/lines get magnified and read as smeared.")
    return parser


def run_from_args(args, parser=None):
    # Fall back to a sensible label: "YouTube reference" for URLs, else "Swing A/B".
    label_a = args.label_a or ("YouTube reference" if is_url(args.a) else "Swing A")
    label_b = args.label_b or ("YouTube reference" if is_url(args.b) else "Swing B")

    result = compare(args.a, args.b, label_a, label_b, args.view,
                     blur_a=args.blur_face, blur_b=args.blur_face_b,
                     bake_framing=not args.no_bake_framing)

    print(f"\n  -> {result['out_a']}")
    print(f"  -> {result['out_b']}")
    print(f"  -> {result['side_by_side']}")
    print(f"  -> {result['report']}")


def main():
    parser = argparse.ArgumentParser(description="Compare two golf swing videos")
    build_parser(parser)
    args = parser.parse_args()
    run_from_args(args, parser)


if __name__ == "__main__":
    main()
