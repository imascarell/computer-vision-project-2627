"""Analyze a recorded clip using the shared detector and tracker."""

import argparse
import json

from .analysis import DEFAULT_WEIGHTS, run_flow_analysis


def main():
    parser = argparse.ArgumentParser(description="Count crossings in a fixed-camera video.")
    commands = parser.add_subparsers(dest="command", required=True)
    analysis = commands.add_parser("analyze", help="Detect and track road users.")
    analysis.add_argument("--video", required=True)
    analysis.add_argument("--config", required=True)
    analysis.add_argument("--output", required=True)
    analysis.add_argument(
        "--method", choices=["background", "hybrid", "yolo", "mog2"], default="hybrid"
    )
    analysis.add_argument("--background", help="Reference image for background or hybrid mode.")
    analysis.add_argument("--weights", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    result = run_flow_analysis(
        args.video,
        args.config,
        args.output,
        args.method,
        background=args.background,
        weights=args.weights,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
