"""Analyse a video file or a live stream in native camera pixels."""

import csv
import json
import math
import os
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

if os.name == "posix":
    import fcntl

from . import background_review, live as live_capture
from .background import polygon_points
from .detectors import Detector, SceneGuard, load_yolo_model, normalise_mode
from .live_background import collect_samples, compose_reference
from .render import annotate, foreground_panel, label, montage
from .tracking import Tracker

EVENT_FIELDS = ["time_s", "frame", "track_id", "event_type", "line_or_zone", "direction"]
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "yolo11n.pt"
DIAGNOSTIC_WINDOW = "SignaFlow - Background and foreground mask"


def _window_visible(name):
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def _offset_diagnostic_window():
    # Offset the mask window so the camera stays visible at its original size.
    x, y = 32, 340
    try:
        left, top, width, height = cv2.getWindowImageRect("SignaFlow")
        if min(width, height) > 0:
            x = max(0, left) + min(100, width // 4)
            y = max(0, top) + min(360, height // 2)
    except cv2.error:
        pass
    try:
        cv2.moveWindow(DIAGNOSTIC_WINDOW, x, y)
    except cv2.error:
        pass  # Some window managers control placement.


def _read_controls(method, diagnostics_visible, details, *, waiting=False):
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q"), ord("Q")) or not _window_visible("SignaFlow"):
        return True, diagnostics_visible, details
    mask_open = diagnostics_visible and _window_visible(DIAGNOSTIC_WINDOW)
    if diagnostics_visible and not waiting and not mask_open:
        diagnostics_visible = False
    if method != "yolo" and key in (ord("m"), ord("M")):
        if mask_open:
            cv2.destroyWindow(DIAGNOSTIC_WINDOW)
        diagnostics_visible = not diagnostics_visible
    if key in (ord("d"), ord("D")):
        details = not details
    return False, diagnostics_visible, details


def read_config(config):
    if not isinstance(config, dict):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    return config


def _check_geometry(cfg):
    size = cfg["size"]
    if len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
        raise ValueError("Specify the native camera width and height.")
    if not cfg.get("lines"):
        raise ValueError("Define a counting segment in the inspected frame.")
    for line in cfg["lines"]:
        points = np.asarray(line["points"])
        directions = line.get("directions", ["neg_to_pos", "pos_to_neg"])
        if (
            points.shape != (2, 2)
            or not np.issubdtype(points.dtype, np.integer)
            or np.any(points < 0)
            or np.any(points >= size)
            or np.array_equal(points[0], points[1])
            or len(directions) != 2
            or len(set(directions)) != 2
        ):
            raise ValueError(f"Check endpoints and directions for line {line['name']}.")
    for zone in cfg.get("zones", []):
        polygon_points(zone["points"], size)
    for items in [cfg["lines"], cfg.get("zones", [])]:
        if len({v["name"] for v in items}) != len(items):
            raise ValueError("Use unique names within each list of lines or zones.")


def _file_frames(capture, rate, expected):
    i, last = 0, -1.0
    while True:
        ok, frame = capture.read()
        if not ok:
            if expected > 0 and i < expected:
                raise OSError(f"Decoding stopped at frame {i} of {expected}.")
            break
        t = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(t) or t <= last:
            t = max(i / rate, last + 1 / rate)
        yield frame, t, False
        last, i = t, i + 1


def _open_video(video, size, work, stack):
    """Decode every source frame and create an annotated video at the same playback rate."""
    if not Path(video).is_file():
        raise ValueError(f"File does not exist: {video}.")
    cap = cv2.VideoCapture(str(video))
    stack.callback(cap.release)
    rate = cap.get(cv2.CAP_PROP_FPS)
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Cannot read the frame rate of {video}.")
    frames = _file_frames(cap, rate, expected)
    writer = cv2.VideoWriter(
        str(work / "anotado.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        rate,
        tuple(size),
    )
    if not writer.isOpened():
        raise OSError("OpenCV could not create the output video.")
    stack.callback(writer.release)
    return frames, writer, rate


def interval_index(time_s, width):
    # A timestamp exactly on a boundary belongs to the following interval.
    quotient = time_s / width
    nearest = round(quotient)
    return nearest if abs(quotient - nearest) < 1e-9 else math.floor(quotient)


def _intervals(path, bins, seen, enabled, keys, duration, width, line_visibility):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "start_s",
                "end_s",
                "line_or_zone",
                "direction",
                "crossings",
                "observed_frames",
                "enabled_frames",
            ]
        )
        for i in range(max(seen) + 1):
            for line, direction in keys:
                writer.writerow(
                    [
                        round(i * width, 6),
                        round(min((i + 1) * width, duration), 6),
                        line,
                        direction,
                        bins[i, line, direction],
                        seen[i],
                        enabled[i] if line_visibility[line] != "none" else 0,
                    ]
                )


@contextmanager
def _scratch(output):
    """Keep the last completed run intact if reading the input fails."""
    with ExitStack() as stack:
        if os.name == "posix":
            handle = os.open(output, os.O_RDONLY)
            stack.callback(os.close, handle)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OSError(f"Another analysis is writing to {output}.") from exc
        else:
            marker = output / ".analisis-en-curso"
            marker.mkdir()
            stack.callback(marker.rmdir)
        yield Path(
            stack.enter_context(tempfile.TemporaryDirectory(dir=output, prefix=".ejecucion-"))
        )


def _prepare_live_background(frames, cfg, show, sample_seconds=None):
    settings = cfg.get("background", {}).get("live", {})
    seconds = settings.get("seconds", 180)
    step = settings.get("sample_seconds", 2) if sample_seconds is None else sample_seconds
    regions = settings.get("regions", [])
    window = "SignaFlow - Background preparation"
    window_created = False
    print(
        f"Sampling the background for {seconds} s before counting.",
        file=sys.stderr,
        flush=True,
    )

    def progress(sample, elapsed, index):
        nonlocal window_created
        message = f"Background: {elapsed:.0f}/{seconds} s  |  {index + 1} samples"
        if index == 0 or int(elapsed // 30) != int(max(0, elapsed - step) // 30):
            print(message, file=sys.stderr, flush=True)
        if show:
            scale = min(1, 960 / sample.shape[1])
            preview = cv2.resize(sample, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 38), (24, 25, 26), -1)
            cv2.putText(
                preview,
                message + "  |  Q quit",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window, preview)
            window_created = True
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")) or not _window_visible(window):
                raise InterruptedError("Background preparation cancelled.")

    start = perf_counter()
    try:
        times, samples, capture = collect_samples(
            frames, tuple(cfg["size"]), seconds, step, progress, scene_config=cfg
        )
    finally:
        if window_created:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass
    print("Building the reference from calibration samples.", file=sys.stderr, flush=True)
    reference, hidden, composition = compose_reference(samples, times, regions, {})
    if show:

        def apply_selection(selections):
            return compose_reference(samples, times, regions, selections, simple=reference)

        reference, hidden, composition = background_review.review_reference(
            samples, times, regions, reference, apply_selection,
            change_threshold=cfg.get("detector", {}).get("diff_threshold", 30),
        )
    return (
        reference,
        hidden,
        {
            "capture": capture,
            "composition": composition,
            "reviewed": show,
            "wall_s": perf_counter() - start,
        },
    )


def run_flow_analysis(
    video,
    config,
    output_dir,
    method=None,
    *,
    background=None,
    weights=DEFAULT_WEIGHTS,
    device="cpu",
    interval_s=10.0,
    montage_s=3.0,
    live=False,
    max_frames=None,
    show=False,
    show_mask=True,
    background_sample_seconds=None,
):
    """Write events and interval counts. Live capture stores only numeric results and metadata."""
    cfg = read_config(config)
    _check_geometry(cfg)
    if method is None:
        method = cfg.get("live_method", "background") if live else "mog2"
    method = normalise_mode(method)
    if (
        not math.isfinite(interval_s)
        or interval_s <= 0
        or not math.isfinite(montage_s)
        or montage_s < 0
    ):
        raise ValueError("Check the interval duration and montage time.")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive.")
    reference = None
    if background is not None:
        reference = cv2.imread(str(background))
        if reference is None:
            raise ValueError(f"Cannot read the reference image {background}.")
    uses_reference = method in ("background", "hybrid")
    prepare = live and uses_reference and reference is None
    if background_sample_seconds is not None:
        if not math.isfinite(background_sample_seconds) or background_sample_seconds <= 0:
            raise ValueError("The background sampling interval must be positive and finite.")
        if not prepare:
            raise ValueError("A background sampling interval requires live background preparation.")
    # Load optional weights before the user waits for the calibration period.
    model = load_yolo_model(weights) if prepare and method == "hybrid" else None
    preparation = None
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reserved = ["anotado.mp4", "montaje.jpg", "eventos.csv", "intervalos.csv", "resumen.json"]
    if not live and Path(video).resolve() in [(output / f).resolve() for f in reserved]:
        raise ValueError("The output directory would overwrite the input video.")
    totals = {
        (line["name"], d): 0
        for line in cfg["lines"]
        for d in line.get("directions", ["neg_to_pos", "pos_to_neg"])
    }
    bins, seen, enabled = Counter(), Counter(), Counter()
    reasons, labels, sources, live_stats = Counter(), Counter(), Counter(), {}
    measured, captured_s, processed, pauses = 0.0, 0.0, 0, 0
    last_t, snap, rate, interrupted = 0.0, None, None, False
    clock = perf_counter()
    showing_wait = False

    def wait_for_live_frame(seconds):
        nonlocal interrupted, showing_wait, diagnostics_visible, details
        if not processed:
            return False  # The main window has not opened yet.
        interrupted, diagnostics_visible, details = _read_controls(
            method, diagnostics_visible, details, waiting=True
        )
        if not interrupted and seconds >= 0.9 and not showing_wait:
            waiting_view = view.copy()
            baseline = min(waiting_view.shape[0] - 5, 96)
            label(waiting_view, "Waiting for live video", (6, baseline), 0.65, (74, 198, 255))
            cv2.imshow("SignaFlow", waiting_view)
            showing_wait = True
        return interrupted

    with _scratch(output) as work:
        if live and any((output / f).exists() for f in ("anotado.mp4", "montaje.jpg")):
            raise ValueError("Choose a live output folder without an existing video or montage.")
        with ExitStack() as stack:
            writer = None
            if live:
                stream = live_capture.live_frames(
                    str(video),
                    tuple(cfg["size"]),
                    stats=live_stats,
                    max_frames=None if prepare else max_frames,
                    on_idle=wait_for_live_frame if show else None,
                )
                frames = stack.enter_context(closing(stream))
                if prepare:
                    reference, hidden, preparation = _prepare_live_background(
                        frames, cfg, show, background_sample_seconds
                    )
                    cfg = {**cfg, "unobservable": [*cfg.get("unobservable", []), *hidden]}
                    clock = perf_counter()
                    print(
                        "Reference ready. Starting live analysis.",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                frames, writer, rate = _open_video(video, cfg["size"], work, stack)
            detector = Detector(method, cfg, reference, weights, device, model=model)
            guard = SceneGuard(cfg, reference)
            tracker = Tracker(cfg, method=method)
            event_file = stack.enter_context(
                (work / "eventos.csv").open("w", newline="", encoding="utf-8")
            )
            event_writer = csv.DictWriter(event_file, fieldnames=EVENT_FIELDS)
            event_writer.writeheader()
            mask_available = show and method != "yolo"
            diagnostics_visible = mask_available and show_mask
            diagnostics_positioned = False
            details = False
            if show:
                stack.callback(cv2.destroyAllWindows)
                mask_hint = " M toggles the background and mask." if mask_available else ""
                print(f"D toggles tracking details.{mask_hint} Press Q or Esc to stop.", file=sys.stderr)
            was_valid = True
            loop_started = perf_counter()
            try:
                while max_frames is None or processed < max_frames:
                    before = perf_counter()
                    try:
                        item = next(frames, None)
                        if item is None:
                            break
                        frame, t, gap = item
                        showing_wait = False
                        if (frame.shape[1], frame.shape[0]) != tuple(cfg["size"]):
                            raise ValueError(
                                f"Expected frame size {cfg['size']}, received {list(frame.shape[1::-1])}."
                            )
                    except (ValueError, RuntimeError) as exc:
                        if not live or not processed:
                            raise
                        # Keep confirmed counts if the stream ends or its geometry changes.
                        live_stats["terminal_error"] = str(exc)
                        interrupted = True
                        break
                    finally:
                        captured_s += perf_counter() - before
                    if preparation is not None:
                        if processed == 0:
                            preparation["analysis_origin_capture_s"] = t
                            gap = False
                        t -= preparation["analysis_origin_capture_s"]
                    start = perf_counter()
                    valid = guard.check(frame, t)
                    if gap or (was_valid and not valid):
                        tracker.reset()
                        detector.reset_temporal()
                        pauses += 1
                    tracks, detections, stages, events = [], [], {}, []
                    status = ""
                    bucket = interval_index(t, interval_s)
                    seen[bucket] += 1
                    if valid:
                        detections, stages = detector.detect(frame, t, diagnostic_images=not live)
                        labels.update(d["label"] for d in detections)
                        if method == "hybrid":
                            sources.update(d["source"] for d in detections)
                        tracks, events = tracker.update_detections(detections, t, processed)
                        if detector.ready:
                            enabled[bucket] += 1
                        else:
                            status = "MOG2 warm-up"
                            reasons["calentamiento"] += 1
                    else:
                        status = f"Counting paused | {guard.reason_text}"
                        reasons[guard.reason] += 1
                    for event in events:
                        event_writer.writerow(event)
                        if event["event_type"] == "crossing":
                            key = event["line_or_zone"], event["direction"]
                            totals[key] += 1
                            bins[(bucket, *key)] += 1
                    measured += perf_counter() - start
                    if writer is not None or show:
                        view = annotate(
                            frame,
                            cfg,
                            tracks,
                            detections,
                            totals,
                            method,
                            t,
                            (processed + 1) / max(measured, 1e-9),
                            status,
                            line_visibility=tracker.line_visibility,
                            details=details,
                            camera_fps=live_stats.get("arrival_fps", 0.0) if live else None,
                            # The current frame still needs to be drawn and displayed.
                            system_fps=processed / max(before - loop_started, 1e-9) if show else None,
                        )
                        if writer is not None:
                            writer.write(view)
                            # Keep the valid frame closest to the requested time, including when
                            # analysis was paused at that time.
                            if (
                                valid
                                and detector.ready
                                and (snap is None or abs(t - montage_s) < abs(snap - montage_s))
                            ):
                                # Encode the selected frame only once at the end.
                                snap, snapshot = t, (frame.copy(), stages, view, processed)
                        if show:
                            cv2.imshow("SignaFlow", view)
                            if diagnostics_visible:
                                estimate = reference if uses_reference else stages.get("background")
                                panel = foreground_panel(
                                    estimate,
                                    stages.get("close"),
                                    cfg["size"],
                                    status,
                                    roi=cfg.get("roi"),
                                )
                                cv2.imshow(DIAGNOSTIC_WINDOW, panel)
                                if not diagnostics_positioned:
                                    _offset_diagnostic_window()
                                    diagnostics_positioned = True
                    last_t, was_valid = t, valid
                    processed += 1
                    if show:
                        interrupted, diagnostics_visible, details = _read_controls(
                            method, diagnostics_visible, details
                        )
                    if interrupted:
                        break
            except KeyboardInterrupt:
                interrupted = True
            if processed == 0:
                raise ValueError("The source supplied no frames.")
            # A final wait may end in a quit or a disconnect without yielding another frame.
            system_fps = processed / max(perf_counter() - loop_started, 1e-9)
            if writer is not None and snap is not None:
                orig, stages, view, number = snapshot
                if not cv2.imwrite(
                    str(work / "montaje.jpg"), montage(orig, stages, view, method, snap, number)
                ):
                    raise OSError("Could not write the montage.")
        elapsed = perf_counter() - clock
        duration = last_t + (1 / rate if rate else 0.0)
        _intervals(
            work / "intervalos.csv",
            bins,
            seen,
            enabled,
            totals,
            duration,
            interval_s,
            tracker.line_visibility,
        )
        report = {
            "scene": cfg.get("scene"),
            # Keep the method codes used by archived comparisons.
            "method": {"background": "fondo", "hybrid": "hibrido"}.get(method, method),
            "source": str(video) if not live else "directo",
            "config": str(config) if not isinstance(config, dict) else cfg.get("scene"),
            "frames": processed,
            "size": cfg["size"],
            "duration_s": duration,
            "playback_fps": rate,
            "analysis_fps": processed / max(measured, 1e-9),
            "analysis_s": measured,
            "system_fps": system_fps,
            "elapsed_fps": processed / max(elapsed, 1e-9),
            "wall_s": elapsed,
            "capture_wait_s": captured_s,
            "device": detector.device,
            "fallback": detector.fallback_reason,
            "box_observations": dict(labels),
            "crossings": [{"line": k[0], "direction": k[1], "count": v} for k, v in totals.items()],
            "line_visibility": tracker.line_visibility,
            "inactive_frames": dict(reasons),
            "resets": pauses,
            "montage_time_s": snap,
            "stopped_early": interrupted,
            "live": live_stats,
            "interval_s": interval_s,
        }
        if preparation is not None:
            report["background_preparation"] = preparation
        if method == "hybrid":
            report["box_observations_by_source"] = dict(sources)
        (work / "resumen.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        # Publish the summary last, after the files it describes.
        for name in reserved:
            if (work / name).exists():
                os.replace(work / name, output / name)
            elif name == "montaje.jpg" and not live and (output / name).exists():
                (output / name).unlink()
    return report
