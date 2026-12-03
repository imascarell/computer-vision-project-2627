"""YOLO inference and associations between people and two-wheeled vehicles."""

import warnings

import cv2
import numpy as np

_IMPORT_ERROR = None
try:
    import torch
    from ultralytics import YOLO
except ImportError as error:
    # Controlled predictions can still exercise the geometry without neural dependencies.
    torch = None
    YOLO = None
    _IMPORT_ERROR = error

ROAD_CLASSES = {"person", "car", "bus", "truck", "motorcycle", "bicycle"}


def load_model(weights):
    """Load the pretrained weights once and check the class names they advertise."""
    if YOLO is None:
        raise RuntimeError(
            "Install the YOLO dependencies to use the neural detector."
        ) from _IMPORT_ERROR
    model = YOLO(str(weights))
    if not ROAD_CLASSES.issubset(model.names.values()):
        raise ValueError("The weights must include all six supported COCO road-user classes.")
    return model


def _rider_score(person, vehicle):
    """Score whether this person is riding this bicycle or motorcycle. Lower is better."""
    x, y, w, h = person
    vx, vy, vw, vh = vehicle
    dx = abs((x + w / 2) - (vx + vw / 2)) / (vw / 2)
    # The rider's hips must overlap the vehicle and their torso must sit above it.
    # This avoids pairing a pedestrian who is walking alongside a bicycle.
    if (
        dx > 0.85
        or not vy - vh * 0.15 <= y + 0.78 * h <= vy + vh
        or y + h > vy + 1.20 * vh
        or y + 0.3 * h > vy + 0.4 * vh
    ):
        return None
    return dx + abs((y + 0.78 * h) - (vy + 0.45 * vh)) / vh


def _group_riders(detections, confidence):
    """Pair each two-wheeler with at most one person and remove that person from pedestrian counts."""
    people = [i for i, item in enumerate(detections) if item["label"] == "person"]
    vehicles = [
        i for i, item in enumerate(detections) if item["label"] in ("bicycle", "motorcycle")
    ]
    pairs = []
    for vehicle_index in vehicles:
        vehicle = detections[vehicle_index]
        vehicle["rider"] = False
        choices = []
        for person_index in people:
            score = _rider_score(detections[person_index]["box"], vehicle["box"])
            if score is not None:
                choices.append((score, vehicle_index, person_index))
        if vehicle["confidence"] < confidence:
            # A low-confidence vehicle needs one well-aligned, confident rider.
            # Require a clear margin over the next candidate in a crowded scene.
            choices.sort()
            if not choices or choices[0][0] > 0.65:
                continue
            if len(choices) > 1 and choices[1][0] - choices[0][0] < 0.20:
                continue
            if detections[choices[0][2]]["confidence"] < max(0.45, confidence):
                continue
            choices = choices[:1]
        pairs.extend(choices)
    riders = set()
    for _, vehicle_index, person_index in sorted(pairs):
        vehicle = detections[vehicle_index]
        if vehicle["rider"] or person_index in riders:
            continue
        x, y, w, h = vehicle["box"]
        rider_box = detections[person_index]["box"]
        px, py, pw, ph = rider_box
        left, top = min(x, px), min(y, py)
        vehicle["box"] = (left, top, max(x + w, px + pw) - left, max(y + h, py + ph) - top)
        vehicle["rider"] = True
        vehicle["rider_box"] = rider_box
        riders.add(person_index)
    return [
        item
        for i, item in enumerate(detections)
        if i not in riders and (item["confidence"] >= confidence or item.get("rider"))
    ]


def _box_iou(first, second):
    x, y, w, h = first
    sx, sy, sw, sh = second
    width = max(0, min(x + w, sx + sw) - max(x, sx))
    height = max(0, min(y + h, sy + sh) - max(y, sy))
    intersection = width * height
    return intersection / (w * h + sw * sh - intersection)


def _roadworks_sign_visible(frame, face):
    """Look for the bright triangular face at its surveyed position in this camera."""
    x, y, width, height = face
    # Leave a dark margin around the triangle so the comparison uses its outline.
    template = np.zeros((height, width), np.uint8)
    vertices = np.array([[width // 2, 4], [4, height - 5], [width - 5, height - 5]], np.int32)
    cv2.fillConvexPoly(template, vertices, 255, lineType=cv2.LINE_AA)
    patch = frame[max(0, y - 5) : y + height + 5, max(0, x - 5) : x + width + 5]
    if patch.shape[0] < height or patch.shape[1] < width:
        return False
    grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    scores = cv2.matchTemplate(grey, template, cv2.TM_CCOEFF_NORMED)
    return scores.max() >= 0.60


def _matching_boxes(scores):
    """Return plausible matches, including near ties so the overlay can flag them."""
    if not scores:
        return []
    best_score = max(scores)
    if best_score < 0.35:
        return []
    return [index for index, score in enumerate(scores) if best_score - score < 0.12]


class RoadUserDetector:
    """Classify road users throughout the frame, including stationary people."""

    def __init__(self, model, settings, device, *, hybrid):
        self.model = model
        self.class_ids = [i for i, name in model.names.items() if name in ROAD_CLASSES]
        self.confidence = settings.get("yolo_conf", 0.25)
        self.vehicle_confidence = (
            settings.get("rider_vehicle_conf", self.confidence) if hybrid else self.confidence
        )
        self.image_size = settings.get("yolo_imgsz", 640)
        self.roadworks_sign = settings.get("roadworks_sign")
        self.rider_memory_s = settings.get("rider_memory_s", 0.0) if hybrid else 0.0
        if device not in ("auto", "cuda", "mps", "cpu"):
            raise ValueError("Choose auto, cuda, mps or cpu for the neural detector.")
        self.device = "cpu"
        self.fallback_reason = None
        if device in ("auto", "cuda") and torch is not None and torch.cuda.is_available():
            self.device = "cuda:0"
        elif device in ("auto", "mps") and torch is not None and torch.backends.mps.is_available():
            self.device = "mps"
        elif device in ("cuda", "mps"):
            self.fallback_reason = f"{device.upper()} unavailable"
        self.reset_temporal()

    def reset_temporal(self):
        """Discard rider associations after a break in the stream."""
        self.last_bodies = []
        self.last_body_time = None

    def _continue_riders(self, detections, time_s):
        # Link bodies observed in consecutive frames. A parked bike cannot keep a
        # rider label alive once the person leaves the frame.
        bodies = [d for d in detections if d["label"] == "person" or d.get("rider")]
        boxes = [d.get("rider_box", d["box"]) for d in bodies]
        consecutive = (
            self.last_body_time is not None
            and 0 < time_s - self.last_body_time <= self.rider_memory_s
        )
        old = self.last_bodies if consecutive else []
        overlaps = [[_box_iou(box, item) for item in boxes] for box, _ in old]
        next_matches = [_matching_boxes(row) for row in overlaps]
        updated = []
        for i, (body, box) in enumerate(zip(bodies, boxes)):
            confirmed_at = time_s if body.get("rider") else None
            if confirmed_at is None and old:
                # Check the nearest match in both directions to avoid transferring
                # the rider label to another person when their paths cross.
                prior_matches = _matching_boxes([row[i] for row in overlaps])
                for j in prior_matches:
                    last_seen = old[j][1]
                    if last_seen is None or time_s - last_seen > self.rider_memory_s:
                        continue
                    if i not in next_matches[j]:
                        continue
                    if len(prior_matches) == 1 and len(next_matches[j]) == 1:
                        confirmed_at = last_seen  # Only a vehicle detection renews the label.
                        body.update(label="rider", rider=True, trackable=False, source="yolo+memoria")
                    else:
                        body["rider_ambiguous"] = True
                    break
            updated.append((box, confirmed_at))
        # Keep neighbouring people as possible competing matches only while a rider is in view.
        self.last_bodies = updated if any(stamp is not None for _, stamp in updated) else []
        self.last_body_time = time_s

    def detect(self, frame, time_s, *, diagnostic_images=True):
        """Predict six COCO classes and optionally draw a diagnostic frame."""
        confidence = self.confidence
        rider_conf = self.vehicle_confidence
        options = {
            "verbose": False,
            "classes": self.class_ids,
            "conf": min(confidence, rider_conf),
            "imgsz": self.image_size,
        }
        try:
            result = self.model.predict(frame, device=self.device, **options)[0]
        except (RuntimeError, NotImplementedError) as exc:
            if self.device == "cpu":
                raise
            self.fallback_reason = str(exc)
            backend = self.device.split(":")[0].upper()
            warnings.warn(f"{backend} inference failed. Retrying on CPU.", RuntimeWarning)
            self.device = "cpu"
            self.model.to("cpu")
            result = self.model.predict(frame, device="cpu", **options)[0]
        detections = []
        for xyxy, cls, conf in zip(
            result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()
        ):
            x1, y1, x2, y2 = map(round, xyxy)
            x1, x2 = np.clip([x1, x2], 0, frame.shape[1]).tolist()
            y1, y2 = np.clip([y1, y2], 0, frame.shape[0]).tolist()
            if x2 <= x1 or y2 <= y1:
                continue
            label = result.names[int(cls)]
            if conf < confidence and (label not in ("bicycle", "motorcycle") or conf < rider_conf):
                continue
            detections.append(
                {
                    "box": (x1, y1, x2 - x1, y2 - y1),
                    "label": label,
                    "confidence": float(conf),
                    "source": "yolo",
                    "trackable": label == "person",
                }
            )
        if self.roadworks_sign:
            face, stand = self.roadworks_sign["face"], self.roadworks_sign["with_stand"]
            # YOLO sometimes boxes just the triangle and sometimes the entire stand.
            matches = [
                i for i, item in enumerate(detections)
                if item["label"] == "person"
                and max(_box_iou(item["box"], face), _box_iou(item["box"], stand)) >= 0.50
            ]
            if matches and _roadworks_sign_visible(frame, face):
                detections = [item for i, item in enumerate(detections) if i not in matches]
        detections = _group_riders(detections, confidence)
        if self.rider_memory_s > 0:
            self._continue_riders(detections, time_s)
        if not diagnostic_images:
            return detections, None
        canvas = frame.copy()
        for item in detections:
            x1, y1, w, h = item["box"]
            label = item["label"]
            colour = (30, 200, 30) if label == "person" else (20, 150, 255)
            cv2.rectangle(canvas, (x1, y1), (x1 + w - 1, y1 + h - 1), colour, 1)
            cv2.putText(
                canvas, label, (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1
            )
        return detections, canvas
