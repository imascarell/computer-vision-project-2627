"""Display foreground changes against a fixed reference image."""

import argparse
import math

import cv2
import numpy as np


def foreground_mask(frame, background, threshold=30):
    """White pixels mark visible changes after isolated noise is removed."""
    if frame.shape != background.shape:
        raise ValueError("Frame and background must have the same size.")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    difference = cv2.absdiff(gray, base)
    _, mask = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def show_changes(video, background_path, output=None):
    reference = cv2.imread(str(background_path))
    if reference is None:
        raise ValueError(f"Cannot read {background_path}.")
    capture = cv2.VideoCapture(str(video))
    writer = None
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot read frames from {video}.")
        if output:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("The video must report its frame rate.")
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(output), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height), isColor=False
            )
            if not writer.isOpened():
                raise ValueError(f"Cannot open {output} for writing.")
        while ok:
            mask = foreground_mask(frame, reference)
            if writer is not None:
                writer.write(mask)
            else:
                cv2.imshow("Foreground", mask)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not output:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="View moving foreground pixels.")
    parser.add_argument("video")
    parser.add_argument("--background", required=True)
    parser.add_argument("--output", help="Save an MJPEG .avi mask video without opening a window.")
    args = parser.parse_args()
    try:
        show_changes(args.video, args.background, args.output)
    except (ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
