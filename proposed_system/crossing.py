"""Track foreground silhouettes and count changes of side at a finite line."""

import argparse
import math

import cv2

from foreground import foreground_mask


def candidate_boxes(mask):
    """Return upright blobs as pedestrian candidates in a fixed-camera view."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return [(x, y, w, h) for x, y, w, h, area in stats[1:] if area >= 50 and h >= 10 and h > w]


class CrossingCounter:
    def __init__(self, line, max_distance=55, band=4):
        x1, y1, x2, y2 = line
        self.start = (x1, y1)
        self.length = math.hypot(x2 - x1, y2 - y1)
        if self.length == 0:
            raise ValueError("Use two distinct endpoints for the line.")
        self.dx = (x2 - x1) / self.length
        self.dy = (y2 - y1) / self.length
        self.max_distance = max_distance
        self.band = band
        self.previous = {}
        self.stable = {}
        self.pending = {}
        self.totals = {"negative_to_positive": 0, "positive_to_negative": 0}
        self.next_id = 1

    def coordinates(self, point):
        """Return perpendicular distance and distance along the counting line."""
        x = point[0] - self.start[0]
        y = point[1] - self.start[1]
        return self.dx * y - self.dy * x, self.dx * x + self.dy * y

    def observe_side(self, key, point):
        """Confirm the new side on two consecutive frames outside the tolerance band."""
        distance, along = self.coordinates(point)
        if abs(distance) <= self.band:
            self.pending.pop(key, None)
            return

        stable = self.stable.get(key)
        if stable is not None and distance * stable[0] > 0:
            self.stable[key] = (distance, along)
            self.pending.pop(key, None)
            return

        first = self.pending.get(key)
        if first is None or distance * first[0] <= 0:
            self.pending[key] = (distance, along)
            return

        if stable is not None:
            # Intersect the line at the first opposite-side observation. The second
            # confirms the transition even if the walker has already passed an endpoint.
            old_distance, old_along = stable
            first_distance, first_along = first
            fraction = old_distance / (old_distance - first_distance)
            hit = old_along + fraction * (first_along - old_along)
            if 0 <= hit <= self.length:
                direction = "negative_to_positive" if distance > 0 else "positive_to_negative"
                self.totals[direction] += 1
        self.stable[key] = (distance, along)
        self.pending.pop(key)

    def update(self, points):
        # Nearest pairs first. A silhouette can have only one match in this frame.
        pairs = sorted(
            (math.dist(last, point), key, i)
            for key, last in self.previous.items()
            for i, point in enumerate(points)
        )
        assigned = {}
        matched = set()
        for distance, key, i in pairs:
            if distance <= self.max_distance and key not in matched and i not in assigned:
                matched.add(key)
                assigned[i] = key

        current = {}
        for i, point in enumerate(points):
            if i not in assigned:
                assigned[i] = self.next_id
                self.next_id += 1
            key = assigned[i]
            current[key] = point
            self.observe_side(key, point)
        self.previous = current
        self.stable = {key: value for key, value in self.stable.items() if key in current}
        self.pending = {key: value for key, value in self.pending.items() if key in current}


def count_video(video, background_path, line, show=True):
    reference = cv2.imread(str(background_path))
    if reference is None:
        raise ValueError(f"Cannot read {background_path}.")
    counter = CrossingCounter(line)
    capture = cv2.VideoCapture(str(video))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot read frames from {video}.")
        while ok:
            boxes = candidate_boxes(foreground_mask(frame, reference))
            # The line lies on the road, so compare it with the feet of each candidate.
            counter.update([(x + w // 2, y + h - 1) for x, y, w, h in boxes])
            if show:
                cv2.line(frame, tuple(line[:2]), tuple(line[2:]), (0, 220, 255), 2)
                for x, y, w, h in boxes:
                    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (0, 220, 0), 1)
                cv2.imshow("Crossing candidates", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            ok, frame = capture.read()
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()
    return counter.totals


def main():
    parser = argparse.ArgumentParser(description="Count foreground candidates crossing a line.")
    parser.add_argument("video")
    parser.add_argument("--background", required=True)
    parser.add_argument(
        "--line", type=int, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2")
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Print totals without a preview window."
    )
    args = parser.parse_args()
    try:
        totals = count_video(args.video, args.background, args.line, show=not args.quiet)
    except (ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    for direction, count in totals.items():
        print(f"{direction}: {count}")


if __name__ == "__main__":
    main()
