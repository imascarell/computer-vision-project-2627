"""Draw detections, counts and diagnostic views from the same video frame."""

import cv2
import numpy as np

from .detectors import normalise_mode

_CLASS_NAMES = {
    "candidate": "silhouette",
    "motorcycle": "two-wheeler",
    "bicycle": "two-wheeler",
}

_MODE_TITLES = {"background": "BACKGROUND | silhouettes", "hybrid": "BACKGROUND + YOLO"}
_AMBER = (38, 191, 255)
_SILHOUETTE = (209, 209, 209)
_DISPLAY_CONFIDENCE = 0.50  # Changes the annotation only. Detection uses its own thresholds.

# Scene files and exported reports may contain names from the original profiles.
_DISPLAY_NAMES = {
    "left_sidewalk": "left pavement",
    "right_sidewalk": "right pavement",
    "acera_izquierda": "left pavement",
    "acera_derecha": "right pavement",
    "derecha_a_izquierda": "right to left",
    "izquierda_a_derecha": "left to right",
    "calzada": "road",
    "paso": "crossing",
    "acera_A": "pavement A",
    "acera_B": "pavement B",
    "ida": "outbound",
    "vuelta": "inbound",
    "lado_oeste": "west side",
    "lado_este": "east side",
    "vestibulo": "lobby",
    "derecha": "right",
    "izquierda": "left",
}


def _display_name(name):
    return _DISPLAY_NAMES.get(name, name.replace("_", " "))


def label(canvas, value, point, scale, colour=(244, 248, 245)):
    for thickness, ink in [(3, (17, 24, 24)), (1, colour)]:
        cv2.putText(
            canvas, value, point, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thickness, cv2.LINE_AA
        )


def summary_label(view, text, row, count_rows, colour=(244, 248, 245)):
    """Draw a top-left row, reserving room for the title, FPS, counts and two notices."""
    height, width = view.shape[:2]
    scale = max(0.36, min(width / 1050, 0.8))
    (text_width, ascent), descent = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    text_height = ascent + descent
    step = max(1, min(text_height + 4, (height - 4) // (count_rows + 4)))
    fit = min(1.0, max(1, width - 12) / text_width, max(1, step - 2) / text_height)
    baseline = 2 + (row - 1) * step + round(ascent * fit)
    label(view, text, (6, baseline), scale * fit, colour)


def _object_labels(view, captions, scale):
    """Place labels near their boxes while keeping them inside the image and apart."""
    height, width = view.shape[:2]
    occupied = []

    def overlap(rect):
        left, top, right, bottom = rect
        return sum(
            max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
            for x1, y1, x2, y2 in occupied
        )

    for name, (x, y, w, h), colour in captions:
        (tw, th), baseline = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        bounds = []
        for bottom in (y - 4, y + h + th + 3, y + th + 3, y + h - 4):
            bottom = max(th + 2, min(bottom, height - baseline - 2))
            for left in (x, x + w - tw):
                left = max(2, min(left, width - tw - 2))
                bounds.append((left, bottom - th, left + tw, bottom + baseline))

        placed = bounds[0] if not overlap(bounds[0]) else min(bounds, key=overlap)
        occupied.append(placed)
        label(view, name, (placed[0], placed[1] + th), scale, colour)


def _detection_caption(detection, details):
    kind = detection["label"]
    name = _CLASS_NAMES.get(kind, kind)
    if kind in ("motorcycle", "bicycle", "rider"):
        colour = (228, 153, 231)
        if detection.get("rider"):
            name = "rider"
    elif kind == "person":
        colour = (100, 242, 151)
    elif kind == "candidate":
        return name, _SILHOUETTE
    else:
        colour = (246, 184, 84)
        if not details and kind in ("car", "bus", "truck"):
            return "vehicle", colour

    # A remembered rider has a current body box but no current wheel detection.
    if kind == "rider" and detection.get("source") == "yolo+memoria":
        return ("rider (inferred)" if details else name), colour
    score = detection.get("confidence")
    if score is not None:
        weak = score < _DISPLAY_CONFIDENCE
        if weak:
            name += "?"
            colour = _AMBER
        if details:
            prediction = f"{kind}{'?' if weak else ''} {score:.2f}"
            name = f"rider ({prediction})" if detection.get("rider") else prediction
    if detection.get("rider_ambiguous"):
        name += " (rider?)"
        colour = _AMBER
    return name, colour


def annotate(
    frame,
    cfg,
    tracks,
    detections,
    counts,
    method,
    t,
    processing_fps,
    status,
    *,
    line_visibility=None,
    details=False,
    camera_fps=None,
    system_fps=None,
):
    method = normalise_mode(method)
    view = frame.copy()
    h, w = view.shape[:2]
    scale = max(0.36, min(w / 1050, 0.8))
    if details:
        for zone in cfg.get("zones", []):
            points = np.array(zone["points"], np.int32)
            cv2.polylines(view, [points], True, (203, 159, 58), 1, cv2.LINE_AA)
            p = points[np.argmin(points[:, 1])]
            label(view, _display_name(zone["name"]), (int(p[0]) + 2, max(12, int(p[1]) - 3)), scale)
    excluded = list(cfg.get("exclude", []))
    if method in ("background", "hybrid"):
        excluded.extend(cfg.get("unobservable", []))
    for polygon in excluded:
        points = np.asarray(polygon, np.int32)
        colour = (76, 121, 245)
        cv2.polylines(view, [points], True, colour, 2, cv2.LINE_AA)
        x, y, _, height = cv2.boundingRect(points)
        label(view, "Excluded region", (x, min(h - 4, y + height)), scale, colour)
    for line in cfg["lines"]:
        a, b = [tuple(p) for p in line["points"]]
        cv2.line(view, a, b, (58, 218, 255), 2, cv2.LINE_AA)
        label(view, _display_name(line["name"]), b, scale, (58, 218, 255))
    captions = []
    show_silhouettes = details or method != "hybrid"
    track_boxes = {tuple(track.box) for track in tracks}
    tracked_labels = {}
    for d in detections:
        if d["label"] == "candidate" and not show_silhouettes:
            continue
        name, colour = _detection_caption(d, details)
        if d["label"] in ("person", "candidate") and tuple(d["box"]) in track_boxes:
            tracked_labels[tuple(d["box"])] = name, colour
            continue
        x, y, bw, bh = d["box"]
        cv2.rectangle(view, (x, y), (x + bw - 1, y + bh - 1), colour, 2)
        captions.append((name, d["box"], colour))
    for track in tracks:
        x, y, bw, bh = track.box
        caption = tracked_labels.get(tuple(track.box))
        if caption is None and not show_silhouettes:
            continue
        name, colour = caption or ("silhouette", _SILHOUETTE)
        cv2.rectangle(view, (x, y), (x + bw - 1, y + bh - 1), colour, 2)
        if details:
            name += f" #{track.id} {track.state}"
            if track.trail:
                cv2.polylines(view, [np.int32(list(track.trail))], False, colour, 1, cv2.LINE_AA)
                cv2.circle(view, track.trail[-1], 2, colour, -1)
        captions.append((name, track.box, colour))
    # YOLO's confidence order can change even for stationary objects.
    captions.sort(key=lambda caption: (caption[1][0], caption[1][1]))
    _object_labels(view, captions, min(scale, 0.62))
    mode_text = _MODE_TITLES.get(method, method.upper())
    count_rows = len(counts)
    summary_label(view, f"{mode_text}   {t:.2f} s", 1, count_rows)
    rates = f"Analysis {processing_fps:.1f} FPS"
    if camera_fps is not None:
        camera_rate = f"{camera_fps:.1f}" if camera_fps > 0 else "--"
        rates = f"Camera {camera_rate} FPS   |   {rates}"
    if system_fps is not None:
        system_rate = f"{system_fps:.1f}" if system_fps > 0 else "--"
        rates += f"   |   System {system_rate} FPS"
    summary_label(view, rates, 2, count_rows)
    for row, ((line, direction), n) in enumerate(counts.items(), start=3):
        visibility = (line_visibility or {}).get(line, "full")
        value = "out of view" if visibility == "none" else str(n)
        if visibility == "partial":
            value += " (visible segment)"
        caption = f"{_display_name(line)} / {_display_name(direction)}  {value}"
        summary_label(view, caption, row, count_rows)
    if status:
        summary_label(view, status, count_rows + 3, count_rows, (74, 198, 255))
    return view


def foreground_panel(background, mask, size, status="", *, roi=None):
    """Show the estimated background and its binary foreground mask side by side."""
    tile_w, tile_h = 480, 270
    w, h = size
    scale = min(tile_w / w, tile_h / h)
    display_size = max(1, round(w * scale)), max(1, round(h * scale))
    panel = np.full((tile_h + 64, 2 * tile_w, 3), (29, 34, 34), np.uint8)
    for i, (title, image) in enumerate(
        (("Estimated background", background), ("Foreground mask", mask))
    ):
        left = i * tile_w
        label(panel, title, (left + 10, 22), 0.6)
        if image is None:
            label(panel, "No image for this frame", (left + 14, 32 + tile_h // 2), 0.55)
            continue
        interpolation = cv2.INTER_AREA if i == 0 else cv2.INTER_NEAREST
        preview = cv2.resize(image, display_size, interpolation=interpolation)
        if preview.ndim == 2:
            preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        sw, sh = display_size
        if i == 0 and roi is not None and len(roi):
            contour = np.rint(np.asarray(roi) * (sw / w, sh / h)).astype(np.int32)
            colour = (130, 234, 249)
            cv2.polylines(preview, [contour], True, colour, 1, cv2.LINE_AA)
            cv2.line(panel, (tile_w - 159, 16), (tile_w - 137, 16), colour, 2)
            label(panel, "Analysis region", (tile_w - 132, 22), 0.53, colour)
        x, y = left + (tile_w - sw) // 2, 32 + (tile_h - sh) // 2
        panel[y : y + sh, x : x + sw] = preview
    footer = status or "White pixels mark foreground inside the analysis region"
    label(panel, footer, (10, tile_h + 54), 0.53)
    label(panel, "M hide   Q quit", (2 * tile_w - 176, tile_h + 54), 0.48)
    return panel


def montage(frame, stages, view, method, t, number):
    method = normalise_mode(method)
    items = [("Original", frame)]
    if method == "yolo":
        items.extend([("COCO classes", stages["components"]), ("Tracking", view)])
    else:
        items.extend(
            [
                ("Estimated background", stages.get("background")),
                ("Foreground", stages["raw"]),
                ("Opening", stages["open"]),
                ("Closing", stages["close"]),
                ("Components and boxes", stages["components"]),
                ("Tracking", view),
            ]
        )
        if method == "mog2" and "mog" in stages:
            items.insert(2, ("MOG2 with shadows", stages["mog"]))
        elif method in ("background", "hybrid"):
            items.insert(2, ("Absolute difference", stages["difference"]))
        if method == "hybrid":
            items.insert(-1, ("YOLO classes", stages["semantic"]))
    tile_w, tile_h = 350, 205
    columns = 3 if method in ("yolo", "hybrid") else 4
    rows = (len(items) + columns - 1) // columns
    result = np.full((56 + rows * (tile_h + 30), columns * tile_w, 3), (29, 34, 34), np.uint8)
    label(
        result,
        f"SignaFlow   /   {_MODE_TITLES.get(method, method.upper())}   /   frame {number}   /   {t:.2f} s",
        (12, 35),
        0.72,
    )
    for i, (title, img) in enumerate(items):
        x, y = (i % columns) * tile_w, 56 + (i // columns) * (tile_h + 30)
        label(result, title, (x + 8, y + 18), 0.52)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        s = min((tile_w - 12) / img.shape[1], (tile_h - 4) / img.shape[0])
        sw, sh = max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))
        left, top = x + (tile_w - sw) // 2, y + 24 + (tile_h - sh) // 2
        result[top : top + sh, left : left + sw] = cv2.resize(
            img, (sw, sh), interpolation=cv2.INTER_AREA
        )
    return result
