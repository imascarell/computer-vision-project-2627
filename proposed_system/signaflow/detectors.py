"""Background subtraction, optional YOLO classification, and checks for a fixed camera."""

import cv2
import numpy as np

from .background import polygon_points


def normalise_mode(mode):
    """Translate method names from older configuration files."""
    return {"fondo": "background", "hibrido": "hybrid"}.get(mode, mode)


def _fill(mask, polygons, value):
    size = (mask.shape[1], mask.shape[0])
    for polygon in polygons:
        cv2.fillPoly(mask, [polygon_points(polygon, size)], value)


def detection_mask(config, shape, method):
    """Return the mask shared by foreground detection and pedestrian counting."""
    mask = np.full(shape[:2], 255, np.uint8)
    if config.get("roi"):
        mask.fill(0)
        _fill(mask, [config["roi"]], 255)
    _fill(mask, config.get("exclude", []), 0)
    if normalise_mode(method) in ("background", "hybrid"):
        _fill(mask, config.get("unobservable", []), 0)
    return mask


def pedestrian_boxes(detections):
    """Return pedestrian or unclassified foreground boxes eligible for tracking."""
    return [
        item["box"]
        for item in detections
        if item["label"] in ("person", "candidate") and item.get("trackable", True)
    ]


def box_anchor(box, anchor):
    """Use the bottom pixel for a ground-plane line, or the box centre for legacy scenes."""
    x, y, w, h = box
    return x + w // 2, y + (h - 1 if anchor == "feet" else h // 2)


def load_yolo_model(weights):
    """Load the optional model before live sampling begins."""
    from .yolo import load_model

    return load_model(weights)


def _morphology_kernel(settings, name):
    size = settings.get(name, 3)
    if type(size) is not int or size < 1 or size % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer.")
    return np.ones((size, size), np.uint8)


def _shares_silhouette(candidate, semantic):
    """Match a foreground fragment to an object, or an object to a merged silhouette."""
    x, y, w, h = candidate
    sx, sy, sw, sh = semantic
    width = max(0, min(x + w, sx + sw) - max(x, sx))
    height = max(0, min(y + h, sy + sh) - max(y, sy))
    intersection = width * height
    return intersection >= 0.45 * w * h or (
        intersection >= 0.65 * sw * sh and sw * sh >= 0.15 * w * h
    )


class SceneGuard:
    """Pause counting if normally static regions change exposure or move together."""

    def __init__(self, config, background=None):
        self.config = config
        self.settings = config.get("guard", {})
        self.reference = None
        self.reason = ""
        self.last_bad = None
        if background is not None:
            self._set_reference(background)

    def _small_grey(self, frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(grey, self.size, interpolation=cv2.INTER_AREA)

    def _set_reference(self, frame):
        h, w = frame.shape[:2]
        if self.config.get("size") and tuple(self.config["size"]) != (w, h):
            raise ValueError("The reference size does not match the configured scene.")
        self.full_size = (w, h)
        self.scale = min(1.0, 240 / w)
        self.size = (max(1, round(w * self.scale)), max(1, round(h * self.scale)))
        self.reference = self._small_grey(frame)
        static = np.full((h, w), 255, np.uint8)
        regions = self.config.get("static_regions", [])
        if regions:
            static.fill(0)
            _fill(static, regions, 255)
        _fill(static, self.config.get("exclude", []), 0)
        _fill(static, self.config.get("unobservable", []), 0)
        small_mask = cv2.resize(static, self.size, interpolation=cv2.INTER_NEAREST)
        self.valid = small_mask != 0
        if not np.any(self.valid):
            raise ValueError("A visible static region is required to check the camera framing.")
        self.pixels = self.reference[self.valid].astype(np.int16)
        self.features = cv2.goodFeaturesToTrack(
            self.reference, maxCorners=80, qualityLevel=0.03, minDistance=4, mask=small_mask
        )

    def _shifted(self, grey):
        if self.features is None or len(self.features) < 6:
            return False
        points, status, error = cv2.calcOpticalFlowPyrLK(
            self.reference, grey, self.features, None, winSize=(15, 15), maxLevel=2
        )
        if points is None:
            return False
        good = (status.ravel() != 0) & (error.ravel() < 25)
        if np.count_nonzero(good) < max(6, len(good) * 0.5):
            return False
        shifts = (points[good, 0] - self.features[good, 0]) / self.scale
        displacement = np.median(shifts, axis=0)
        residual = np.linalg.norm(shifts - displacement, axis=1)
        return (
            np.linalg.norm(displacement) >= self.settings.get("shift_px", 6)
            and np.mean(residual <= max(2.0, 1 / self.scale)) >= 0.7
        )

    def check(self, frame, time_s):
        if self.reference is None:
            self._set_reference(frame)
        if self.full_size != (frame.shape[1], frame.shape[0]):
            raise ValueError("Camera resolution changed. Configure the geometry for the new view.")
        grey = self._small_grey(frame)
        differences = grey[self.valid].astype(np.int16) - self.pixels
        exposure = abs(float(np.median(differences)))
        changed = np.mean(np.abs(differences) >= self.settings.get("pixel_delta", 40))
        if exposure >= self.settings.get("exposure_delta", 32):
            reason = "exposicion"
        elif changed >= self.settings.get("changed_fraction", 0.50) or self._shifted(grey):
            reason = "encuadre"
        else:
            reason = ""
        if reason:
            self.last_bad = time_s
        elif self.last_bad is not None and time_s - self.last_bad < self.settings.get(
            "recovery_seconds", 0.5
        ):
            reason = "recuperacion"
        self.reason = reason
        return not reason

    @property
    def reason_text(self):
        """Translate stable report keys for on-screen status messages."""
        return {
            "exposicion": "exposure",
            "encuadre": "camera framing",
            "recuperacion": "recovery",
        }.get(self.reason, self.reason)


class Detector:
    """Return foreground candidates or COCO classes with boxes in (x, y, width, height)."""

    def __init__(
        self, mode, config, background=None, weights="yolo11n.pt", device="cpu", model=None
    ):
        mode = normalise_mode(mode)
        if mode not in ("mog2", "background", "yolo", "hybrid"):
            raise ValueError("Choose a supported detector (mog2, background, yolo or hybrid).")
        if mode in ("background", "hybrid") and background is None:
            raise ValueError(f"The {mode} detector requires a background image.")
        self.mode = mode
        self.config = config
        self.opts = config.get("detector", {})
        self.line_anchor = config.get("tracking", {}).get("line_anchor", "centre")
        self.background = background
        self.mask = None
        self.started = None
        self.ready = False
        self.yolo = None
        if mode == "mog2":
            self.reset_temporal()
        if mode != "yolo":
            self.opening_kernel = _morphology_kernel(self.opts, "open_size")
            self.closing_kernel = _morphology_kernel(self.opts, "close_size")
            if mode in ("background", "hybrid"):
                self.ref_grey = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
        if mode in ("yolo", "hybrid"):
            # Load the optional neural backend only for the modes that use it.
            from .yolo import RoadUserDetector

            if model is None:
                model = load_yolo_model(weights)
            self.yolo = RoadUserDetector(model, self.opts, device, hybrid=mode == "hybrid")

    @property
    def device(self):
        return self.yolo.device if self.yolo is not None else "cpu"

    @property
    def fallback_reason(self):
        return self.yolo.fallback_reason if self.yolo is not None else None

    def reset_temporal(self):
        """Discard learned motion or rider history after a stream interruption."""
        if self.mode == "mog2":
            # Lab 5, partB-D.ipynb, sections B.3 and B.4.
            self.mog = cv2.createBackgroundSubtractorMOG2(
                history=self.opts.get("mog_history", 500),
                varThreshold=self.opts.get("mog_var_threshold", 16),
                detectShadows=True,
            )
            self.mask = None
            self.started = None
            self.ready = False
        elif self.yolo is not None:
            self.yolo.reset_temporal()

    def _classic(self, frame, time_s, diagnostic_images):
        if self.mode == "mog2":
            mog_mask = self.mog.apply(frame, learningRate=self.opts.get("mog_learning_rate", -1))
            _, raw = cv2.threshold(
                mog_mask, 254, 255, cv2.THRESH_BINARY
            )  # MOG2 marks shadows as 127.
            self.ready = time_s - self.started >= self.opts.get("warmup_seconds", 2.0)
        else:
            diff = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.ref_grey)
            _, raw = cv2.threshold(
                diff, self.opts.get("diff_threshold", 30), 255, cv2.THRESH_BINARY
            )
            self.ready = True
        raw = cv2.bitwise_and(raw, self.mask)
        # Lab 3 opening removes speckle; closing reconnects small gaps.
        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self.opening_kernel)
        closed = cv2.bitwise_and(
            cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.closing_kernel), self.mask
        )
        n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        detections = []
        for x, y, w, h, area in stats[1:].tolist():
            aspect = w / h
            if (
                self.ready
                and self.opts.get("min_area", 45) <= area <= self.opts.get("max_area", 10000)
                and self.opts.get("min_aspect", 0.15) <= aspect <= self.opts.get("max_aspect", 1.05)
                and h >= self.opts.get("min_height", 10)
            ):
                detections.append({"box": (x, y, w, h), "label": "candidate", "confidence": None})
        stages = {"raw": raw, "open": opened, "close": closed}
        if diagnostic_images:
            # Give each connected component its own colour in the diagnostic image.
            ids = np.arange(n, dtype=np.int32)
            colours = np.column_stack(((ids * 53) % 255, (ids * 97) % 255, (ids * 157) % 255))
            colours = colours.astype(np.uint8)
            canvas = colours[labels]
            for item in detections:
                x, y, w, h = item["box"]
                cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (255, 255, 255), 1)
            stages["components"] = canvas
        if self.mode == "mog2":
            stages["mog"] = mog_mask
            estimate = self.mog.getBackgroundImage()
            if estimate is not None:
                stages["background"] = estimate
        else:
            stages["difference"] = diff
        return detections, stages

    def _hybrid(self, frame, time_s, diagnostic_images):
        candidates, stages = self._classic(frame, time_s, diagnostic_images)
        semantic, canvas = self.yolo.detect(frame, time_s, diagnostic_images=diagnostic_images)
        if canvas is not None:
            stages["semantic"] = canvas
        # Keep every YOLO box, even when several people share one foreground blob.
        # A stationary person can also appear in a region with no foreground at all.
        for item in semantic:
            x, y, w, h = item["box"]
            changed = cv2.countNonZero(stages["close"][y : y + h, x : x + w])
            if changed >= 0.15 * w * h and item["label"] != "rider":
                item["source"] = "fondo+yolo"
        unmatched = []
        for item in candidates:
            if not any(_shares_silhouette(item["box"], obj["box"]) for obj in semantic):
                unmatched.append(dict(item, source="fondo", trackable=True))
        if self.opts.get("join_fragments", False) and len(unmatched) >= 2:
            unmatched = self._join_fragments(unmatched, stages)
        return semantic + unmatched, stages

    def _join_fragments(self, candidates, stages):
        """Join body fragments only if lower-contrast clothing connects them."""
        threshold = max(1, self.opts.get("diff_threshold", 30) // 2)
        weak = cv2.bitwise_and(cv2.inRange(stages["difference"], threshold, 255), self.mask)
        weak = cv2.morphologyEx(cv2.medianBlur(weak, 3), cv2.MORPH_CLOSE, self.closing_kernel)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(weak & self.mask, connectivity=8)
        groups = {}
        result = []
        for item in candidates:
            x, y, w, h = item["box"]
            section = np.s_[y : y + h, x : x + w]
            ids = labels[section][stages["close"][section] != 0]
            ids = ids[ids > 0]
            if not ids.size:
                result.append(item)
                continue
            component = int(np.bincount(ids).argmax())
            groups.setdefault(component, []).append(item)
        for component, items in groups.items():
            # Weak contrast can link existing fragments, but cannot create a detection.
            if len(items) != 2 or stats[component, cv2.CC_STAT_AREA] > self.opts.get(
                "max_area", 10000
            ):
                result.extend(items)
                continue
            first, second = (item["box"] for item in items)
            x, y = min(first[0], second[0]), min(first[1], second[1])
            w = max(first[0] + first[2], second[0] + second[2]) - x
            h = max(first[1] + first[3], second[1] + second[3]) - y
            small, large = sorted((first[2] * first[3], second[2] * second[3]))
            # Keep similar-size silhouettes separate because they can be two pedestrians.
            aspect_ok = (
                self.opts.get("min_aspect", 0.15) <= w / h <= self.opts.get("max_aspect", 1.05)
            )
            if small <= 0.6 * large and aspect_ok:
                result.append(dict(items[0], box=(x, y, w, h)))
            else:
                result.extend(items)
        return result

    def detect(self, frame, time_s, *, diagnostic_images=True):
        """Detect road users and optionally draw the montage's full-resolution previews."""
        if self.mask is None:
            size = (frame.shape[1], frame.shape[0])
            if self.config.get("size") and tuple(self.config["size"]) != size:
                raise ValueError("Video resolution does not match the scene geometry.")
            if self.background is not None and self.background.shape != frame.shape:
                raise ValueError("The background and clip must share a resolution and camera view.")
            self.mask = detection_mask(self.config, frame.shape, self.mode)
            self.started = time_s
        if self.mask.shape != frame.shape[:2]:
            raise ValueError("Video resolution changed during analysis.")
        if self.mode == "yolo":
            detections, canvas = self.yolo.detect(frame, time_s, diagnostic_images=diagnostic_images)
            stages = {"components": canvas} if canvas is not None else {}
            self.ready = True
        elif self.mode == "hybrid":
            detections, stages = self._hybrid(frame, time_s, diagnostic_images)
        else:
            detections, stages = self._classic(frame, time_s, diagnostic_images)
        for item in detections:
            if item["label"] == "person" or (
                self.line_anchor == "feet" and item["label"] == "candidate"
            ):
                x, y = box_anchor(item["box"], self.line_anchor)
                item["trackable"] = bool(self.mask[y, x])
        if self.background is not None:
            stages.setdefault("background", self.background)
        return detections, stages
