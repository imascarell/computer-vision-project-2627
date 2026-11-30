"""Track pedestrian centroids and count observed crossings in image coordinates."""

from collections import deque
from dataclasses import dataclass, field
from math import dist, isfinite

import cv2
import numpy as np

from .detectors import box_anchor, detection_mask


@dataclass
class _Confirmation:
    """Confirm a new side or zone after consecutive observations."""

    stable: int = 0
    pending: int = 0
    count: int = 0
    since: float = 0.0

    def interrupt(self):
        self.pending = self.count = 0

    def observe(self, value, time_s, frames, seconds):
        if value == 0 or value == self.stable:
            self.interrupt()
            return None
        if value != self.pending:
            self.pending, self.count, self.since = value, 0, time_s
        self.count += 1
        if self.count < frames or time_s - self.since + 1e-9 < seconds:
            return None
        old = self.stable
        self.stable = value
        self.interrupt()
        return old, value


@dataclass
class _LineMemory:
    vote: _Confirmation = field(default_factory=_Confirmation)
    last_half_plane: int = 0
    touched_on_line: bool = False
    finite_transition: bool = False


class _CentroidKalman:
    """Lab 5, part D. Track (x, y, vx, vy) in pixels and seconds."""

    def __init__(self, centre):
        kf = self.filter = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.statePost = np.float32([[centre[0]], [centre[1]], [0], [0]])
        # The first position is measured but the initial velocity is unknown.
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 3**2
        kf.errorCovPost = np.diag(np.float32([3**2, 3**2, 160**2, 160**2]))

    def predict(self, dt):
        transition = np.eye(4, dtype=np.float32)
        transition[0, 2] = transition[1, 3] = dt
        self.filter.transitionMatrix = transition
        # Model independent acceleration on each axis with a deviation of 60 px/s².
        half_dt2 = 0.5 * dt * dt
        influence = np.float32([[half_dt2, 0], [0, half_dt2], [dt, 0], [0, dt]])
        self.filter.processNoiseCov = (influence @ influence.T) * 60**2
        point = self.filter.predict()
        return float(point[0, 0]), float(point[1, 0])

    def correct(self, centre):
        self.filter.correct(np.float32(centre).reshape(2, 1))


@dataclass
class Track:
    id: int
    box: tuple
    centre: tuple
    last_seen: float
    trail: deque = field(default_factory=lambda: deque(maxlen=100))
    state: str = "observed"
    _kalman: _CentroidKalman | None = field(default=None, repr=False)
    _motion: deque = field(default_factory=deque, repr=False)
    _lines: dict = field(default_factory=dict, repr=False)
    _zones: dict = field(default_factory=dict, repr=False)
    _pavement: str | None = None
    _crossed_after_pavement: bool = False


def _visible_spans(a, b, length, mask):
    """Return distances along the segment that fall inside the counting mask."""
    if mask is None:
        return [(0.0, length)]
    delta = np.subtract(b, a)
    # Pixel boundaries lie halfway between neighbouring pixel centres.
    # Between two boundaries, the segment visits a single pixel of the mask.
    fractions = [[0.0, 1.0]]
    for distance in np.abs(delta):
        if distance:
            fractions.append((np.arange(distance) + 0.5) / distance)
    edges = np.unique(np.concatenate(fractions))
    middle = (edges[1:] + edges[:-1]) / 2
    x, y = np.floor(a + middle[:, None] * delta + 0.5).astype(int).T
    height, width = mask.shape[:2]
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    visible = np.zeros(len(x), dtype=int)
    visible[inside] = mask[y[inside], x[inside]] != 0
    changes = np.diff(visible, prepend=0, append=0)
    return list(zip(edges[changes == 1] * length, edges[changes == -1] * length))


class _Line:
    def __init__(self, cfg, default_band, mask):
        self.name = cfg["name"]
        a, b = cfg["points"]
        length = dist(a, b)
        if length <= 0:
            raise ValueError(f"Counting line {self.name} has zero length")
        self.a = a
        self.length = length
        self.visible_spans = _visible_spans(a, b, length, mask)
        if not self.visible_spans:
            self.visibility = "none"
        elif self.visible_spans == [(0.0, length)]:
            self.visibility = "full"
        else:
            self.visibility = "partial"
        self.unit = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        self.band = float(cfg.get("hysteresis_px", default_band))
        self.directions = cfg.get("directions", ["neg_to_pos", "pos_to_neg"])
        if self.band < 0 or len(self.directions) != 2:
            raise ValueError(f"Check the hysteresis and direction names for {self.name}")

    def coordinates(self, point):
        x, y = point[0] - self.a[0], point[1] - self.a[1]
        dx, dy = self.unit
        return dx * y - dy * x, dx * x + dy * y

    def _touches_visible_span(self, low, high):
        return any(low <= end + 1e-7 and high >= start - 1e-7 for start, end in self.visible_spans)

    def observe(self, memory, previous, current, time_s, frames, seconds):
        """Count a confirmed change of side only when the path meets a visible segment."""
        height, along = self.coordinates(current)
        eps = 1e-7
        side = (height > eps) - (height < -eps)
        if previous is not None:
            old_height, old_along = self.coordinates(previous)
            if side == 0:
                # A path along the line may touch its visible part between observations.
                low, high = sorted((along, old_along if abs(old_height) <= eps else along))
                memory.touched_on_line |= self._touches_visible_span(low, high)
            elif memory.last_half_plane and side != memory.last_half_plane:
                if abs(old_height) <= eps:
                    memory.finite_transition = memory.touched_on_line
                else:
                    alpha = old_height / (old_height - height)
                    hit = old_along + alpha * (along - old_along)
                    memory.finite_transition = self._touches_visible_span(hit, hit)
        if side:
            memory.last_half_plane = side
            memory.touched_on_line = False
        transition = memory.vote.observe(
            side if abs(height) > self.band else 0, time_s, frames, seconds
        )
        if transition is not None:
            old, new = transition
            valid = old != 0 and memory.finite_transition
            memory.finite_transition = False
            if valid:
                return self.directions[0 if new > 0 else 1]
        return None


class Tracker:
    """Associate each observed box with one track and count confirmed crossings."""

    def __init__(self, config, *, method="mog2"):
        cfg = config.get("tracking", {})
        self.line_anchor = cfg.get("line_anchor", "centre")
        if self.line_anchor == "center":  # Accept the spelling in older profiles.
            self.line_anchor = "centre"
        if self.line_anchor not in ("centre", "feet"):
            raise ValueError("tracking.line_anchor must be centre or feet.")
        self.use_kalman = cfg.get("kalman", False)
        if not isinstance(self.use_kalman, bool):
            raise ValueError("tracking.kalman must be a JSON boolean.")
        self.max_distance = float(cfg.get("max_distance_px", 55))
        self.max_gap_distance = float(cfg.get("max_gap_distance_px", self.max_distance))
        if not isfinite(self.max_gap_distance) or self.max_gap_distance < self.max_distance:
            raise ValueError("max_gap_distance_px must be finite and at least max_distance_px.")
        self.max_gap = float(cfg.get("max_gap_s", 0.65))
        self.frames = int(cfg.get("confirm_frames", 2))
        self.seconds = float(cfg.get("confirm_s", 0.08))
        self.motion_window = float(cfg.get("motion_window_s", 0.65))
        self.motion_px = float(cfg.get("motion_px", 5))
        self.wait_s = float(cfg.get("wait_s", 1.2))
        if (
            min(
                self.max_distance,
                self.max_gap,
                self.frames,
                self.motion_window,
                self.motion_px,
                self.wait_s,
            )
            <= 0
            or self.seconds < 0
        ):
            raise ValueError("Invalid tracking thresholds")
        mask = None
        if "size" in config:
            width, height = config["size"]
            mask = detection_mask(config, (height, width), method)
        self.lines = [
            _Line(line, cfg.get("hysteresis_px", 4), mask) for line in config.get("lines", [])
        ]
        self.line_visibility = {line.name: line.visibility for line in self.lines}
        self.zones = []
        for zone in config.get("zones", []):
            polygon = np.asarray(zone["points"], dtype=np.float32)
            if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
                raise ValueError(f"Invalid polygon for zone {zone['name']}")
            self.zones.append((zone["name"], zone.get("role", "area"), polygon))
        self.next_id = 1
        self.reset()

    def reset(self):
        """Discard tracks after an interruption, keeping identifiers unique."""
        self._tracks = {}
        self._last_time = None

    def update_detections(self, detections, time_s, frame):
        """Follow visible people across the frame and count inside the analysis area."""
        boxes, countable = [], []
        for item in detections:
            eligible = item.get("trackable", True)
            if item["label"] == "person" or (item["label"] == "candidate" and eligible):
                boxes.append(item["box"])
                countable.append(eligible)
        return self.update(boxes, time_s, frame, countable=countable)

    def update(self, boxes, time_s, frame, *, countable=None):
        """Associate (x, y, width, height) boxes. Optional flags limit which may count."""
        if not isfinite(time_s) or time_s < 0:
            raise ValueError("time_s must be finite and nonnegative")
        boxes = [tuple(map(int, box)) for box in boxes]
        if countable is not None and len(countable) != len(boxes):
            raise ValueError("Provide one counting flag per observed box.")
        if self._last_time is not None and time_s < self._last_time:
            self.reset()
        dt = time_s - self._last_time if self._last_time is not None else 0.0
        self._last_time = time_s
        self._tracks = {
            key: track
            for key, track in self._tracks.items()
            if time_s - track.last_seen <= self.max_gap + 1e-9
        }
        centres = [(x + w // 2, y + h // 2) for x, y, w, h in boxes]
        pairs = []
        for key, track in self._tracks.items():
            predicted = track._kalman.predict(dt) if track._kalman is not None else None
            for index, centre in enumerate(centres):
                distance = dist(track.centre, centre)
                if distance > self.max_gap_distance:
                    continue
                score = dist(predicted, centre) if predicted is not None else distance
                recovery = distance > self.max_distance
                if recovery:
                    # Only bridge a longer gap when the track has a measured velocity
                    # and the new centre falls within half a box width of the prediction.
                    radius = min(track.box[2], boxes[index][2]) / 2
                    if predicted is None or len(track.trail) < 3 or score > radius:
                        continue
                pairs.append((recovery, score, key, index))

        matched, assigned = set(), {}
        # Assign ordinary matches before trying to recover a lost track.
        for _, _, key, index in sorted(pairs):
            if key not in matched and index not in assigned:
                matched.add(key)
                assigned[index] = key
        for key, track in self._tracks.items():
            if key not in matched:
                for memory in track._lines.values():
                    memory.vote.interrupt()
                for vote in track._zones.values():
                    vote.interrupt()
        events, visible = [], []
        for index, (box, centre) in enumerate(zip(boxes, centres)):
            key = assigned.get(index)
            if key is None:
                key = self.next_id
                self.next_id += 1
                track = Track(key, box, centre, time_s)
                if self.use_kalman:
                    track._kalman = _CentroidKalman(centre)
                self._tracks[key] = track
            else:
                track = self._tracks[key]
                if track._kalman is not None:
                    track._kalman.correct(centre)
            previous = track.trail[-1] if track.trail else None
            track.box, track.centre, track.last_seen = box, centre, time_s
            track.trail.append(box_anchor(box, self.line_anchor))
            context = {"time_s": time_s, "frame": frame, "track_id": key}
            if countable is None or countable[index]:
                events.extend(self._observe(track, previous, time_s, context))
            else:
                # Seeing a person outside the counting area preserves their ID. Start a
                # fresh crossing and zone history when their feet return to the area.
                track._lines.clear()
                track._zones.clear()
                track._pavement = None
                track._crossed_after_pavement = False
                track._motion.clear()
                track.state = "observed"
            visible.append(track)
        return visible, events

    def _observe(self, track, previous, time_s, context):
        events = []
        crossed = False
        current = track.trail[-1]
        for line in self.lines:
            memory = track._lines.setdefault(line.name, _LineMemory())
            direction = line.observe(memory, previous, current, time_s, self.frames, self.seconds)
            if direction is not None:
                crossed = True
                track._crossed_after_pavement = track._pavement is not None
                events.append(
                    dict(
                        context, event_type="crossing", line_or_zone=line.name, direction=direction
                    )
                )
        roles = set()
        for name, role, polygon in self.zones:
            vote = track._zones.setdefault(name, _Confirmation())
            inside = cv2.pointPolygonTest(polygon, current, False) >= 0
            change = vote.observe(1 if inside else -1, time_s, self.frames, self.seconds)
            if vote.stable == 1:
                roles.add(role)
            if change is None:
                continue
            old, new = change
            if old:
                events.append(
                    dict(
                        context,
                        event_type="zone_enter" if new == 1 else "zone_exit",
                        line_or_zone=name,
                        direction="in" if new == 1 else "out",
                    )
                )
            if role == "sidewalk" and new == 1:
                if (
                    track._pavement is not None
                    and track._pavement != name
                    and track._crossed_after_pavement
                ):
                    trip = f"{track._pavement}->{name}"
                    events.append(
                        dict(context, event_type="sidewalk_trip", line_or_zone=trip, direction=trip)
                    )
                track._pavement, track._crossed_after_pavement = name, False
        track.state = self._motion_state(track, time_s, roles, crossed)
        return events

    def _motion_state(self, track, time_s, roles, crossed):
        history = track._motion
        history.append((time_s, track.centre))
        cutoff = time_s - max(self.motion_window, self.wait_s)
        while len(history) > 1 and history[1][0] <= cutoff:
            history.popleft()
        # Compare recent measured positions over a time window.
        moving = [point for t, point in history if t >= time_s - self.motion_window - 1e-9]
        if len(moving) >= 3 and dist(moving[0], moving[-1]) >= self.motion_px:
            return "crossing" if crossed or "crossing" in roles else "moving"
        if "sidewalk" in roles or "waiting" in roles:
            waiting = [point for t, point in history if t >= time_s - self.wait_s - 1e-9]
            if (
                time_s - history[0][0] + 1e-9 >= self.wait_s
                and len(waiting) >= 3
                and all(dist(point, track.centre) < self.motion_px for point in waiting)
            ):
                return "waiting"
        return "observed"
