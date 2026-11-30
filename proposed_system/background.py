"""Build a fixed-camera background using clean time intervals for selected regions."""

import argparse
import math

import cv2
import numpy as np


def sample_video(video, seconds, interval):
    """Read the first frame and one frame per interval, in video time."""
    if not all(math.isfinite(x) and x > 0 for x in (seconds, interval)):
        raise ValueError("Duration and sample interval must be positive.")
    capture = cv2.VideoCapture(str(video))
    times = []
    frames = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {video}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The video must report its frame rate.")
        next_sample = 0.0
        for index in range(math.ceil(seconds * fps)):
            ok, frame = capture.read()
            if not ok:
                break
            time_s = index / fps
            if time_s >= next_sample:
                times.append(time_s)
                frames.append(frame)
                next_sample += max(interval, 1 / fps)
    finally:
        capture.release()
    if not frames:
        raise ValueError("The video contains no readable frames.")
    return times, frames


def regional_background(times, frames, regions):
    # Moving objects usually occupy a pixel for fewer than half the samples.
    result = np.median(frames, axis=0).astype(np.uint8)
    height, width = result.shape[:2]
    for x, y, w, h, start, end in regions:
        if not all(float(v).is_integer() for v in (x, y, w, h)):
            raise ValueError("Region coordinates must be whole pixels.")
        x, y, w, h = int(x), int(y), int(w), int(h)
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
            raise ValueError("The region must lie within the image.")
        if not (0 <= start < end and math.isfinite(end)):
            raise ValueError("The region needs a valid time interval.")
        # The operator chooses an interval when this particular region is empty.
        clean = [
            frame[y : y + h, x : x + w]
            for time_s, frame in zip(times, frames)
            if start <= time_s < end
        ]
        if not clean:
            raise ValueError("There are no samples in the selected time interval.")
        result[y : y + h, x : x + w] = np.median(clean, axis=0).astype(np.uint8)
    return result


def estimate_background(video, seconds=180, interval=2, regions=()):
    times, frames = sample_video(video, seconds, interval)
    return regional_background(times, frames, regions)


def main():
    parser = argparse.ArgumentParser(description="Estimate the background of a fixed camera.")
    parser.add_argument("video")
    parser.add_argument("--output", default="background.png")
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument(
        "--region",
        nargs=6,
        type=float,
        action="append",
        default=[],
        metavar=("X", "Y", "WIDTH", "HEIGHT", "START", "END"),
        help="Use frames in [START, END) seconds for this rectangle. Repeat as needed.",
    )
    args = parser.parse_args()
    try:
        image = estimate_background(args.video, args.seconds, args.interval, args.region)
        if not cv2.imwrite(args.output, image):
            raise ValueError(f"Cannot write {args.output}.")
    except (ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved background to {args.output}")


if __name__ == "__main__":
    main()
