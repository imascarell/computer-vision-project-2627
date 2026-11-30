"""Draw pretrained COCO detections on one image or one frame of a video."""

import argparse
from pathlib import Path
import sys

import cv2
import torch
from ultralytics import ASSETS, YOLO

# COCO IDs for person, bicycle, car, motorcycle, bus and truck.
ROAD_CLASSES = [0, 1, 2, 3, 5, 7]


def choose_device(requested):
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda:0"
    if requested in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps"
    if requested not in ("auto", "cpu"):
        print(f"{requested.upper()} is unavailable. Using CPU.", file=sys.stderr)
    return "cpu"


def detect(frame, weights, confidence, requested_device):
    device = choose_device(requested_device)
    model = YOLO(str(weights))
    options = {"classes": ROAD_CLASSES, "conf": confidence, "verbose": False}
    try:
        result = model.predict(frame, device=device, **options)[0]
    except (RuntimeError, NotImplementedError):
        if device == "cpu":
            raise
        print(f"{device} inference failed. Retrying on CPU.", file=sys.stderr)
        device = "cpu"
        model = YOLO(str(weights))
        result = model.predict(frame, device=device, **options)[0]
    return result, device


def main():
    parser = argparse.ArgumentParser(description="Inspect YOLO road-user labels on a single frame.")
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=ASSETS / "bus.jpg",
        help="Image or video. Defaults to the bus photo bundled with Ultralytics.",
    )
    parser.add_argument("--weights", type=Path, default=Path("modelos/yolo11n.pt"))
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("detections.jpg"))
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
        help="Choose a processor. The default prefers CUDA or Apple MPS before CPU.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum confidence for showing a box, from 0 to 1.",
    )
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("Confidence must be between 0 and 1.")
    if not args.weights.is_file() or not args.source.is_file():
        parser.error("Check the paths to the source and local weights.")
    if args.source.resolve() == args.output.resolve() or args.frame < 0:
        parser.error("Choose a separate output image and a non-negative frame index.")
    capture = cv2.VideoCapture(str(args.source))
    try:
        if args.frame:
            capture.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        parser.error("Could not read that frame.")
    result, device = detect(frame, args.weights, args.confidence, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), result.plot()):
        parser.error("Could not save the labelled image.")
    print(f"Device: {device}")
    # Inspect individual scores when a distant vehicle is difficult to classify.
    for class_id, confidence in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        print(f"{result.names[int(class_id)]} {confidence:.2f}")
    print(f"{len(result.boxes)} detections saved to {args.output}")


if __name__ == "__main__":
    main()
