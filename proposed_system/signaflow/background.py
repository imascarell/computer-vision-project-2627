"""Estimate the background at the camera's native resolution using temporal medians."""

import json
import math
from pathlib import Path

import cv2
import numpy as np


def polygon_points(points, size):
    """Check pixel coordinates before OpenCV has a chance to clip the polygon."""
    vertices = np.asarray(points)
    if vertices.ndim != 2 or vertices.shape[1:] != (2,) or len(vertices) < 3:
        raise ValueError("A polygon needs at least three [x, y] vertices.")
    if not np.issubdtype(vertices.dtype, np.integer):
        raise ValueError("Polygon coordinates must be integer pixels.")
    if np.any(vertices < 0) or np.any(vertices >= np.asarray(size)):
        raise ValueError(f"Polygon {points} falls outside the image resolution {size}.")
    vertices = vertices.astype(np.int32)
    if cv2.contourArea(vertices) < 1:
        raise ValueError("Polygon area must be at least one square pixel.")
    return vertices


def _frame_numbers(intervals, step, fps, count):
    if not math.isfinite(step) or step <= 0:
        raise ValueError("sample_seconds must be positive and finite.")
    indices = set()
    for start, end in intervals:
        if not (0 <= start < end <= count / fps + 1e-6):
            raise ValueError(f"Interval [{start}, {end}) falls outside the clip of {count / fps:.3f} s.")
        samples = np.arange(start, end, max(step, 1 / fps))
        for value in samples:
            # Round up to the first frame in the half-open interval.
            index = math.ceil(float(value) * fps - 1e-7)
            if index < count and index / fps < end:
                indices.add(index)
    if not indices:
        raise ValueError("The calibration intervals do not contain any frames.")
    return sorted(indices)


def _estimate(capture, numbers, size, rect):
    x, y, w, h = rect
    frames = []
    for number in numbers:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, number):
            raise ValueError(f"The video reader could not seek to frame {number}.")
        ok, frame = capture.read()
        if not ok or (frame.shape[1], frame.shape[0]) != size:
            raise ValueError(f"Frame {number} is missing or its resolution has changed.")
        frames.append(frame[y : y + h, x : x + w].copy())
    return temporal_median(frames)


def temporal_median(frames):
    """Return the per-channel temporal median of equally sized BGR images."""
    # Process rows in bands so full HD samples fit in memory.
    h, w = frames[0].shape[:2]
    result = np.empty((h, w, 3), np.uint8)
    for row in range(0, h, 64):
        band = np.stack([frame[row : row + 64] for frame in frames])
        result[row : row + 64] = np.median(band, axis=0, overwrite_input=True).astype(np.uint8)
    return result


def estimate_background(video, config):
    """Build global and regional backgrounds from one clip using [start, end) seconds."""
    video = Path(video)
    options = config.get("background", {})
    step = float(options.get("sample_seconds", 2))
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open {video}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        size = tuple(
            int(capture.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
        )
        if not math.isfinite(fps) or fps <= 0 or min(*size, count) <= 0:
            raise ValueError("The video must report its resolution, frame rate and frame count.")
        if config.get("size") and tuple(config["size"]) != size:
            raise ValueError(f"Clip resolution {size} differs from the configured geometry {config['size']}.")
        intervals = options.get("intervals", [[0, min(60, count / fps)]])
        numbers = _frame_numbers(intervals, step, fps, count)
        simple = _estimate(capture, numbers, size, (0, 0, *size))
        composed = simple.copy()
        record = {
            "video": str(video.resolve()),
            "scene": config.get("scene"),
            "profile": options.get("profile"),
            "source": options.get("source"),
            "framing": options.get("framing"),
            "size": list(size),
            "fps": fps,
            "frames": count,
            "sample_seconds": step,
            "intervals": intervals,
            "sample_frames": numbers,
            "regions": [],
            "unobservable": config.get("unobservable", []),
        }
        occupied = np.zeros(simple.shape[:2], np.uint8)
        for region in options.get("regions", []):
            points = polygon_points(region["polygon"], size)
            x, y, w, h = cv2.boundingRect(points)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [points - np.asarray([x, y], dtype=np.int32)], 1)
            selected = mask.astype(bool)
            previous = occupied[y : y + h, x : x + w]
            # The last configured region wins where two polygons overlap.
            overlap = int(np.count_nonzero(previous[selected]))
            previous[selected] = 1
            numbers = _frame_numbers(region["intervals"], step, fps, count)
            local = _estimate(capture, numbers, size, (x, y, w, h))
            crop = composed[y : y + h, x : x + w]
            # These differences quantify the edit. A clear view is needed to judge accuracy.
            difference = cv2.absdiff(crop, local)[selected]
            crop[selected] = local[selected]
            record["regions"].append(
                {
                    **region,
                    "sample_frames": numbers,
                    "overlap_pixels": overlap,
                    "mean_absolute_change": float(np.mean(difference)),
                    "fraction_changed_gt10": float(np.mean(np.max(difference, axis=1) > 10)),
                }
            )
    finally:
        capture.release()
    return simple, composed, record


def reconstruct_background(video, config, output_dir):
    """Save both estimates and the indices of their source frames."""
    simple, composed, record = estimate_background(video, config)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, picture in [("background_simple.png", simple), ("background.png", composed)]:
        if not cv2.imwrite(str(destination / name), picture):
            raise OSError(f"Could not write {destination / name}.")
    (destination / "background.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return record
