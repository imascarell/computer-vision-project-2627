"""Sample a live stream and compose a background at its native resolution."""

import math
from numbers import Integral

import cv2
import numpy as np

from .background import polygon_points, temporal_median
from .detectors import SceneGuard


# Keep 180 native BGR samples at Full HD within the raw sample budget.
# Background composition uses additional memory.
SAMPLE_MEMORY_MIB = 1152
SAMPLE_MEMORY_BYTES = SAMPLE_MEMORY_MIB * 1024**2


def collect_samples(frames, size, seconds, step, on_sample=None, *, scene_config=None):
    """Keep the first frame in each sampling interval, without recording video.

    Notify on_sample(image, elapsed_seconds, sample_index) for each retained frame.
    """
    width, height = size
    if not all(isinstance(x, Integral) and x > 0 for x in size):
        raise ValueError("Image resolution must specify positive pixel dimensions.")
    if not all(math.isfinite(x) and x > 0 for x in (seconds, step)):
        raise ValueError("Duration and sampling interval must be positive and finite.")
    capacity = SAMPLE_MEMORY_BYTES // (3 * int(width) * int(height))
    if seconds / step > capacity:
        raise ValueError(
            f"At {width}×{height}, the {SAMPLE_MEMORY_MIB} MiB sample budget holds {capacity} samples. "
            "Increase the sampling interval or shorten the duration."
        )
    expected = math.ceil(seconds / step)
    config = scene_config or {}
    guard = SceneGuard(config)
    samples, times, gaps, rejected = [], [], [], []
    start = previous = bad_since = None
    last_bin = -1
    for frame, timestamp, gap in frames:
        timestamp = float(timestamp)
        if not math.isfinite(timestamp) or (previous is not None and timestamp < previous):
            raise ValueError("Live timestamps must be finite and in chronological order.")
        if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
            raise ValueError(f"The stream must keep its BGR resolution of {width}×{height}.")
        if start is None:
            start = timestamp
        elapsed = timestamp - start
        previous = timestamp
        bucket = math.floor(elapsed / step)
        if gap and samples:
            gaps.append(elapsed)
            if not config.get("static_regions"):
                raise ValueError(
                    "Stream gap with no static regions to verify the view. "
                    "Restart background sampling."
                )
        if elapsed >= seconds and not gap and bad_since is None:
            break
        if bucket == last_bin and not gap and elapsed < seconds:
            continue
        good_scene = guard.check(frame, elapsed)
        if not good_scene:
            rejected.append({"time_s": elapsed, "reason": guard.reason})
            if bad_since is None:
                bad_since = elapsed
            if gap or elapsed - bad_since >= max(2.0, 2 * step) or elapsed >= seconds:
                raise ValueError(
                    f"Scene check failed during sampling ({guard.reason_text}). "
                    "Restart sampling once the camera and light are stable."
                )
        else:
            bad_since = None
            if elapsed >= seconds:
                break
            if bucket != last_bin:
                samples.append(frame.copy())
                times.append(elapsed)
                if on_sample is not None:
                    on_sample(samples[-1], elapsed, len(samples) - 1)
        last_bin = bucket
    else:
        raise ValueError("The stream ended before background sampling finished.")
    if bad_since is not None or len(samples) < min(3, expected):
        raise ValueError("Too few samples with stable framing and lighting to estimate a background.")
    return times, samples, {
        "size": [int(width), int(height)],
        "duration_s": seconds,
        "sample_seconds": step,
        "first_source_time_s": start,
        "sample_count": len(samples),
        "planned_sample_count": expected,
        "sample_times_s": times.copy(),
        "discontinuities_s": gaps,
        "rejected_samples": rejected,
    }


def _mog2_background(crops):
    """Use the MOG2 model from Lab 5 B.3 to estimate the region's recent background."""
    # A short history gives pavement revealed late in calibration a chance to replace
    # an earlier stationary object. A single passing car should not become the reference.
    model = cv2.createBackgroundSubtractorMOG2(history=6, detectShadows=False)
    model.setBackgroundRatio(0.5)
    for crop in crops:
        model.apply(crop)
    return model.getBackgroundImage()


def compose_reference(samples, times, regions, selections, *, simple=None):
    """Overlay regional estimates on the global median.

    A selection is a list of clear sample indices, "mog2" for an adaptive estimate,
    or None for an unobservable region. Missing selections keep the global median.
    Exclusions are returned separately for use by the motion detector.
    """
    if len(samples) == 0 or len(times) != len(samples):
        raise ValueError("Provide one timestamp for each background sample.")
    shape = samples[0].shape
    if (
        len(shape) != 3 or shape[2] != 3
        or any(frame.shape != shape or frame.dtype != np.uint8 for frame in samples)
    ):
        raise ValueError("Samples must be 8-bit BGR images of the same native resolution.")
    if not all(math.isfinite(t) for t in times) or any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("Sample timestamps must be finite and in chronological order.")
    names = [region["name"] for region in regions]
    if len(names) != len(set(names)) or set(selections).difference(names):
        raise ValueError("Each selection must match a unique configured region.")
    if simple is None:
        reference = temporal_median(samples)
    else:
        if simple.shape != shape or simple.dtype != np.uint8:
            raise ValueError("The global median must match the stream's BGR resolution.")
        reference = simple.copy()
    height, width = shape[:2]
    unobservable, records = [], []
    for region in regions:
        name = region["name"]
        points = polygon_points(region["polygon"], (width, height))
        record = {"name": name, "polygon": points.tolist(), "method": "global_median"}
        records.append(record)
        if name not in selections:
            continue
        choice = selections[name]
        if choice is None:
            unobservable.append(points.tolist())
            record["method"] = "unobservable"
            continue
        x, y, w, h = cv2.boundingRect(points)
        selected = np.zeros((h, w), np.uint8)
        cv2.fillPoly(selected, [points - np.asarray([x, y], dtype=np.int32)], 255)
        if isinstance(choice, str) and choice == "mog2":
            local = _mog2_background(frame[y : y + h, x : x + w] for frame in samples)
            record.update(method="mog2_candidate", sample_count=len(samples))
        else:
            if not len(choice) or any(
                not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(samples)
                for i in choice
            ):
                raise ValueError(f"Region {name} needs valid indices of clear samples.")
            indices = sorted(set(map(int, choice)))
            crops = [samples[i][y : y + h, x : x + w] for i in indices]
            local = temporal_median(crops) if len(crops) > 1 else crops[0]
            record.update(
                method="visually_selected_median",
                sample_indices=indices,
                sample_times_s=[float(times[i]) for i in indices],
            )
        cv2.copyTo(local, selected, reference[y : y + h, x : x + w])
    return reference, unobservable, {"regions": records}
