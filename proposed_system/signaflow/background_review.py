"""Review the estimated background and its original samples before counting."""

import math
import unicodedata

import cv2
import numpy as np


_WINDOW = "SignaFlow - Review background"
_WIDTH = 960
_HEIGHT = 480
_ENTER = (10, 13)


def _ascii(text):
    # Configured region names may contain accents unsupported by OpenCV's font.
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _panel(image, regions, title, hints, *, excluded=()):
    """Fit the image without distortion and place instructions in a separate footer."""
    canvas = np.full((_HEIGHT + 108, _WIDTH, 3), (26, 30, 32), np.uint8)
    height, width = image.shape[:2]
    scale = min(_WIDTH / width, _HEIGHT / height)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (_WIDTH - size[0]) // 2, (_HEIGHT - size[1]) // 2
    preview = cv2.resize(
        image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    for name, polygon in regions:
        points = np.int32(np.rint(polygon * scale))
        colour = (50, 100, 252) if name in excluded else (117, 230, 183)
        cv2.polylines(preview, [points], True, colour, 2, cv2.LINE_AA)
        if name in excluded:
            x, y = np.min(points, axis=0)
            cv2.putText(
                preview,
                "EXCLUDED",
                (int(x + 3), int(y + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                colour,
                1,
                cv2.LINE_AA,
            )
    canvas[top : top + size[1], left : left + size[0]] = preview
    for i, text in enumerate([title, *hints]):
        cv2.putText(
            canvas,
            _ascii(text),
            (14, _HEIGHT + 27 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.63 if i == 0 else 0.51,
            (235, 241, 240),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _key(view):
    cv2.imshow(_WINDOW, view)
    while True:
        raw = cv2.waitKeyEx(80)
        try:
            visible = cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            visible = False
        if not visible or raw in (27, ord("q"), ord("Q")):
            raise InterruptedError("Background review cancelled before counting started.")
        if raw >= 0:
            return raw if raw in _ENTER else ord(chr(raw & 255).lower())


def _review_region(samples, times, name, polygon, initial):
    """Zoom in on this polygon so the reviewer can find clear samples."""
    marked = set(initial) if isinstance(initial, list) else set()
    index = min(marked, default=0)
    height, width = samples[0].shape[:2]
    x, y, w, h = cv2.boundingRect(polygon)
    margin = max(12, round(max(w, h) * 0.12))
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(width, x + w + margin), min(height, y + h + margin)
    crop_polygon = polygon - np.int32([x0, y0])
    notice = "Mark samples in which the entire outlined region is clear."
    while True:
        state = "MARKED" if index in marked else "unmarked"
        title = (
            f"{name}  |  {index + 1}/{len(samples)}  |  {times[index]:.1f} s  |  "
            f"{state}  |  {len(marked)} marked"
        )
        view = _panel(
            samples[index][y0:y1, x0:x1],
            [(name, crop_polygon)],
            title,
            [
                notice,
                "A/D previous/next   Space mark/unmark   Enter use marked samples",
                "F use MOG2   G global median   X exclude unseen surface   Q quit",
            ],
        )
        key = _key(view)
        if key == ord("a"):
            index = max(0, index - 1)
        elif key == ord("d"):
            index = min(len(samples) - 1, index + 1)
        elif key == ord(" "):
            marked.symmetric_difference_update([index])
        elif key == ord("f"):
            return "mog2"
        elif key == ord("g"):
            return []
        elif key == ord("x"):
            return None
        elif key in _ENTER:
            if marked:
                return sorted(marked)
            notice = "Mark a clear sample, press F or G for an estimate, or X if the surface stayed hidden."


def _select_hidden_patch(image):
    """Map a rectangle selected on the preview back to native pixel coordinates."""
    height, width = image.shape[:2]
    scale = min(1.0, _WIDTH / width, _HEIGHT / height)
    preview = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    window = "Drag over the hidden surface - Enter to accept, C to cancel"
    try:
        x, y, w, h = cv2.selectROI(window, preview, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyWindow(window)
    if w < 2 or h < 2:
        return None
    scale_x, scale_y = width / preview.shape[1], height / preview.shape[0]
    x0, y0 = math.floor(x * scale_x), math.floor(y * scale_y)
    # OpenCV's rectangle excludes its far edge, while polygon vertices are inclusive.
    x1 = min(width - 1, math.ceil((x + w) * scale_x) - 1)
    y1 = min(height - 1, math.ceil((y + h) * scale_y) - 1)
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _variation_overlay(samples, reference, threshold):
    """Tint pixels according to how often their brightness differs from the reference."""
    grey = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    changes = np.zeros(grey.shape, np.float32)
    for frame in samples:
        difference = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), grey)
        changes += difference > threshold
    opacity = changes[..., None] * (0.85 / len(samples))
    base = reference.astype(np.float32)
    orange = np.array([35, 135, 255], dtype=np.float32)
    return np.rint(base + opacity * (orange - base)).astype(np.uint8)


def review_reference(samples, times, regions, simple, on_compose, *, change_threshold=30):
    """Preview an estimate, optionally change the method per region, then accept it."""
    outlines = [(r["name"], np.asarray(r["polygon"], np.int32)) for r in regions]
    selections = {}
    patches = []
    result = None
    show_variation = False
    variation_reference = variation_view = None
    cv2.namedWindow(_WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            excluded = [name for name, choice in selections.items() if choice is None]
            adaptive = sum(choice == "mog2" for choice in selections.values())
            patch_outlines = [
                (f"Hidden {i + 1}", np.int32(points)) for i, points in enumerate(patches)
            ]
            excluded.extend(name for name, _ in patch_outlines)
            preview_name = "Variation preview" if show_variation else "Background preview"
            title = (
                f"{preview_name}  |  {len(samples)} samples  |  "
                f"MOG2 regions: {adaptive}  |  Excluded: {len(excluded)}"
            )
            hints = [
                "V toggle variation   H mark hidden area",
            ]
            if regions:
                hints = [
                    "V toggle variation   F try MOG2   R review regions   H mark hidden area",
                ]
            hints.append("U reset   Enter accept and start counting   Q quit")
            current = simple if result is None else result[0]
            preview = current
            if show_variation:
                hints.insert(0, "Stronger orange means more samples differ in brightness from this estimate.")
                if variation_reference is not current:
                    variation_view = _variation_overlay(samples, current, change_threshold)
                    variation_reference = current
                preview = variation_view
            view = _panel(preview, outlines + patch_outlines, title, hints, excluded=excluded)
            key = _key(view)
            if key in _ENTER:
                if result is None:
                    result = on_compose({})
                if patches:
                    reference, hidden, record = result
                    return reference, hidden + patches, {**record, "excluded_patches": patches}
                return result
            if key == ord("h"):
                patch = _select_hidden_patch(current)
                if patch is not None:
                    patches.append(patch)
            elif key == ord("v"):
                show_variation = not show_variation
            elif key == ord("u"):
                selections.clear()
                patches.clear()
                result = None
            elif key == ord("f") and len(selections) < len(regions):
                for name, _ in outlines:
                    selections.setdefault(name, "mog2")
                result = on_compose(dict(selections))
            elif key == ord("r") and regions:
                for name, polygon in outlines:
                    choice = _review_region(samples, times, name, polygon, selections.get(name))
                    if choice == []:
                        selections.pop(name, None)
                    else:
                        selections[name] = choice
                result = on_compose(dict(selections))
    finally:
        try:
            cv2.destroyWindow(_WINDOW)
        except cv2.error:
            pass  # Closing the window may already have destroyed it.
