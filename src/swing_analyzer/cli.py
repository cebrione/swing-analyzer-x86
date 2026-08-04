"""
Unified CLI for the swing-analyzer toolkit.

    swing analyze --face-on clip.mp4 [--dtl clip2.mp4] [--blur-face]
    swing compare --a old.mp4 --b new.mp4 [--label-a ... --label-b ...]
    swing full --front face_on.mp4 --back down_the_line.mp4
"""

import argparse

from . import analyze, compare, full


def main():
    parser = argparse.ArgumentParser(
        prog="swing",
        description="Golf swing pose analysis toolkit (overlays, phase detection, "
                     "comparisons, written reports). Outputs land in ./output/ "
                     "relative to wherever you run the command.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_analyze = subparsers.add_parser(
        "analyze", help="Analyze one or two swing videos (face-on / down-the-line)")
    analyze.build_parser(p_analyze)
    p_analyze.set_defaults(_run=analyze.run_from_args, _parser=p_analyze)

    p_compare = subparsers.add_parser(
        "compare", help="Diff two swing videos (before/after, or vs. a reference/YouTube clip)")
    compare.build_parser(p_compare)
    p_compare.set_defaults(_run=compare.run_from_args, _parser=p_compare)

    p_full = subparsers.add_parser(
        "full", help="Full two-view analysis: overlays + synced side-by-side + written report")
    full.build_parser(p_full)
    p_full.set_defaults(_run=full.run_from_args, _parser=p_full)

    args = parser.parse_args()
    args._run(args, args._parser)


if __name__ == "__main__":
    main()
