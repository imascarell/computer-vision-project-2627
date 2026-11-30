"""Count pedestrian crossings in a local clip with a prepared background."""

import csv
import json
from pathlib import Path

import cv2

from .detectors import Detector, pedestrian_boxes
from .tracking import Tracker

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "modelos" / "yolo11n.pt"


def run_flow_analysis(
    video,
    config,
    output_dir,
    method="hybrid",
    *,
    background=None,
    weights=DEFAULT_WEIGHTS,
    device="cpu",
):
    """Write confirmed crossing events for a fixed camera with stable lighting."""
    scene = json.loads(Path(config).read_text(encoding="utf-8"))
    reference = cv2.imread(str(background)) if background is not None else None
    detector = Detector(method, scene, reference, weights, device)
    tracker = Tracker(scene, method=method)
    capture = cv2.VideoCapture(str(video))
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    frame_count = crossing_count = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or not capture.isOpened():
            raise ValueError(f"Cannot open {video} with a valid frame rate.")
        with (folder / "eventos.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "time_s",
                    "frame",
                    "track_id",
                    "event_type",
                    "line_or_zone",
                    "direction",
                ],
            )
            writer.writeheader()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if list(frame.shape[1::-1]) != scene["size"]:
                    raise ValueError("The video must match the scene dimensions.")
                timestamp = frame_count / fps
                detections, _ = detector.detect(frame, timestamp)
                _, events = tracker.update(pedestrian_boxes(detections), timestamp, frame_count)
                writer.writerows(events)
                crossing_count += sum(event["event_type"] == "crossing" for event in events)
                frame_count += 1
    finally:
        capture.release()
    if not frame_count:
        raise ValueError("The source supplied no frames.")
    return {"frames": frame_count, "crossings": crossing_count}
