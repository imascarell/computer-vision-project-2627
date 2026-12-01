"""Read live video in memory. Streamlink resolves the EarthCam page."""

from contextlib import ExitStack
from queue import Empty, Full, Queue
from threading import Event, Thread
import subprocess
import time
from urllib.parse import urlsplit

import cv2
import numpy as np


EARTHCAM = "https://www.earthcam.com/world/england/london/abbeyroad/?cam=abbeyroad_uk"


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _frames(stream):
    # PPM carries the dimensions of each frame, including after a camera change.
    while True:
        magic = stream.readline(16)
        if not magic:
            return
        if magic.strip() != b"P6":
            raise ValueError("FFmpeg returned an invalid PPM header.")
        width, height = map(int, stream.readline(64).split())
        if min(width, height) < 1 or width * height > 16_000_000:
            raise ValueError("Frame size is outside the capture limit.")
        if stream.readline(16).strip() != b"255":
            raise ValueError("Expected 8-bit RGB pixels.")
        raw = stream.read(width * height * 3)
        if len(raw) != width * height * 3:
            raise EOFError("Incomplete video frame.")
        yield cv2.cvtColor(
            np.frombuffer(raw, np.uint8).reshape(height, width, 3), cv2.COLOR_RGB2BGR
        )


def _decoder(url, stack):
    address = urlsplit(url)
    if address.scheme not in ("http", "https", "rtsp", "rtsps"):
        raise ValueError(
            "Live input requires an EarthCam page or a direct HTTP(S)/RTSP media URL."
        )
    subprocess_args = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL}
    name = address.hostname or ""
    source = None
    input_url = url
    if (name == "earthcam.com" or name.endswith(".earthcam.com")) and "/world/" in address.path:
        source = subprocess.Popen(
            [
                "streamlink",
                "--no-config",
                "--loglevel",
                "none",
                "--http-timeout",
                "10",
                "--stream-timeout",
                "12",
                "--hls-live-edge",
                "2",
                "--stdout",
                url,
                "best",
            ],
            **subprocess_args,
        )
        stack.callback(source.stdout.close)
        stack.callback(_stop, source)
        input_url = "pipe:0"
    # HLS delivers segments in bursts. FFmpeg paces frames by their timestamps
    # while the reader keeps draining the pipe during analysis.
    opts = ["-rw_timeout", "10000000"] if source is None else []
    decoder = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-readrate",
            "1",
            *opts,
            "-i",
            input_url,
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ppm",
            "-pix_fmt",
            "rgb24",
            "-f",
            "image2pipe",
            "pipe:1",
        ],
        stdin=source.stdout if source else subprocess.DEVNULL,
        **subprocess_args,
    )
    if source:
        source.stdout.close()
    stack.callback(decoder.stdout.close)
    stack.callback(_stop, decoder)
    return decoder


def live_frames(
    url=EARTHCAM, size=None, *, reconnects=2, max_frames=None, stats=None, gap_s=0.9,
    timeout_s=20, on_idle=None,
):
    """Yield (native BGR frame, elapsed seconds, stream gap) and update stats in place.

    While the queue is empty, on_idle(wait_seconds) can return true to stop capture.
    Close the generator to stop the decoder when analysis ends early.
    """
    if reconnects < 0 or (max_frames is not None and max_frames <= 0) or min(gap_s, timeout_s) <= 0:
        raise ValueError("Check the frame limit, retry count and timeouts.")
    if stats is None:
        stats = {}
    stats.update(
        received=0,
        delivered=0,
        dropped=0,
        reconnects=0,
        arrival_fps=0.0,
        queue_capacity=2,
        discontinuities=0,
        source_gaps=0,
        max_source_interval_s=0.0,
    )
    started = time.monotonic()
    previous = None
    previous_source_time = None
    active_seconds = 0.0
    arrival_intervals = 0
    last_error = ""
    for attempt in range(reconnects + 1):
        stats["reconnects"] = attempt
        pending = Queue(maxsize=2)
        completed = Event()
        closing = Event()
        errors = []
        with ExitStack() as stack:
            decoder = _decoder(url, stack)

            def read():
                nonlocal active_seconds, arrival_intervals, previous_source_time
                last = None
                try:
                    for frame in _frames(decoder.stdout):
                        if closing.is_set():
                            break
                        now = time.monotonic() - started
                        if previous_source_time is not None:
                            interval = now - previous_source_time
                            stats["source_gaps"] += int(interval > gap_s)
                            stats["max_source_interval_s"] = max(stats["max_source_interval_s"], interval)
                        previous_source_time = now
                        if last is not None:
                            active_seconds += now - last
                            arrival_intervals += 1
                            stats["arrival_fps"] = arrival_intervals / max(1e-9, active_seconds)
                        last = now
                        stats["received"] += 1
                        while True:
                            try:
                                pending.put_nowait((frame, now))
                                break
                            except Full:
                                try:
                                    pending.get_nowait()
                                    stats["dropped"] += 1
                                except Empty:
                                    pass
                except (ValueError, EOFError, OSError) as error:
                    errors.append(str(error))
                finally:
                    completed.set()

            reader = Thread(target=read, name="signaflow-capture", daemon=True)
            reader.start()
            first = True
            try:
                idle_since = time.monotonic()
                while True:
                    try:
                        frame, ts = pending.get(timeout=0.2)
                    except Empty:
                        waiting_seconds = time.monotonic() - idle_since
                        if on_idle is not None and on_idle(waiting_seconds):
                            return
                        if completed.is_set():
                            last_error = (
                                errors[0]
                                if errors
                                else "The stream ended or Streamlink/FFmpeg failed."
                            )
                            break
                        if waiting_seconds >= timeout_s:
                            last_error = "Timed out waiting for video frames."
                            break
                        continue
                    if size is not None and tuple(size) != (frame.shape[1], frame.shape[0]):
                        raise ValueError(
                            f"Live resolution {frame.shape[1]}x{frame.shape[0]} differs from the configured "
                            f"geometry {size[0]}x{size[1]}. Check the camera view."
                        )
                    discontinuity = previous is not None and (first or ts - previous > gap_s)
                    first, previous = False, ts
                    stats["delivered"] += 1
                    stats["discontinuities"] += int(discontinuity)
                    yield frame, ts, discontinuity
                    if max_frames is not None and stats["delivered"] >= max_frames:
                        return
                    idle_since = time.monotonic()
            finally:
                closing.set()
                _stop(decoder)
                reader.join(timeout=2)
        stats["last_error"] = last_error
        if attempt < reconnects:
            time.sleep(0.35)
    raise RuntimeError(f"Capture stopped after {reconnects + 1} attempt(s): {last_error}")
