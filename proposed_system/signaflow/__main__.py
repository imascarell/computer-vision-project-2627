"""Run a SignaFlow detector on a video file or a live camera."""

import argparse
import json

from .analysis import DEFAULT_WEIGHTS, read_config, run_flow_analysis
from .background import reconstruct_background


def main():
    parser = argparse.ArgumentParser(
        description="Detect moving objects and count pedestrian crossings."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    background = commands.add_parser(
        "reconstruct", aliases=["reconstruir"], help="Build a reference background."
    )
    analysis = commands.add_parser(
        "analyse", aliases=["analyze", "analizar"], help="Detect, track and count."
    )
    for command in (background, analysis):
        command.add_argument(
            "--video", required=True, help="Local video, or a stream URL with --live."
        )
        command.add_argument(
            "--config", required=True, help="Scene geometry and thresholds in JSON."
        )
        command.add_argument("--output", "--salida", required=True, help="Destination directory.")
    analysis.add_argument(
        "--method",
        "--metodo",
        choices=["background", "mog2", "hybrid", "yolo", "fondo", "hibrido"],
        help="Abbey Road defaults to hybrid in live mode. Files default to MOG2.",
    )
    analysis.add_argument(
        "--background", "--fondo", help="Reference image with matching framing and lighting."
    )
    analysis.add_argument("--weights", "--pesos", default=DEFAULT_WEIGHTS)
    analysis.add_argument(
        "--device", "--dispositivo", choices=["cpu", "cuda", "mps", "auto"], default="cpu",
        help="YOLO inference device (default: cpu). Auto tries NVIDIA CUDA, then Apple MPS, then CPU.",
    )
    analysis.add_argument("--interval", "--intervalo", dest="interval_s", type=float, default=10.0)
    analysis.add_argument("--montage-at", "--montaje-en", dest="montage_s", type=float, default=3.0)
    analysis.add_argument("--live", "--directo", action="store_true")
    analysis.add_argument(
        "--background-sample-seconds", type=float,
        help="Seconds between samples when preparing a live background (default from the scene).",
    )
    display = analysis.add_mutually_exclusive_group()
    display.add_argument(
        "--show",
        "--mostrar",
        action="store_true",
        help="Show the camera and the foreground mask. M toggles the mask. Q exits.",
    )
    display.add_argument(
        "--show-camera",
        action="store_true",
        help="Show the camera with the mask hidden initially. Press M to open the mask.",
    )
    analysis.add_argument(
        "--max-frames", type=int, help="Analysis frames to process after background preparation."
    )
    args = parser.parse_args()
    try:
        if args.command in ("reconstruct", "reconstruir"):
            result = reconstruct_background(args.video, read_config(args.config), args.output)
        else:
            result = run_flow_analysis(
                args.video,
                args.config,
                args.output,
                args.method,
                background=args.background,
                weights=args.weights,
                device=args.device,
                interval_s=args.interval_s,
                montage_s=args.montage_s,
                live=args.live,
                max_frames=args.max_frames,
                show=args.show or args.show_camera,
                show_mask=not args.show_camera,
                background_sample_seconds=args.background_sample_seconds,
            )
    except KeyboardInterrupt:
        parser.exit(130, "Preparation interrupted.\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"SignaFlow: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("live", {}).get("terminal_error"):
        parser.exit(2, "Capture interrupted. Partial results were saved.\n")


if __name__ == "__main__":
    main()
