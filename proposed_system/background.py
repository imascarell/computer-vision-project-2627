"""Build a background image from one minute of fixed-camera footage."""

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


def estimate_background(video, seconds=60, interval=2):
    _, frames = sample_video(video, seconds, interval)
    # Moving objects usually occupy a pixel for fewer than half the samples.
    return np.median(frames, axis=0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Estimate the background of a fixed camera.")
    parser.add_argument("video")
    parser.add_argument("--output", default="background.png")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    try:
        image = estimate_background(args.video, args.seconds, args.interval)
        if not cv2.imwrite(args.output, image):
            raise ValueError(f"Cannot write {args.output}.")
    except (ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved background to {args.output}")


if __name__ == "__main__":
    main()
