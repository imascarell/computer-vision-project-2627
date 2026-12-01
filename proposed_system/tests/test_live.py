import csv
import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from threading import Event, Semaphore
from unittest.mock import patch

import cv2
import numpy as np

from proposed_system.signaflow.__main__ import main
from proposed_system.signaflow.analysis import run_flow_analysis
from proposed_system.signaflow.detectors import SceneGuard
from proposed_system.signaflow.live import _frames, live_frames


def ppm(value):
    return b"P6\n2 1\n255\n" + bytes([value, 0, 0]) * 2


class MemoryDecoder:
    def __init__(self, data):
        self.stdout = io.BytesIO(data)

    def poll(self):
        return 0


class LiveTests(unittest.TestCase):
    def test_ppm_resolution_colour_and_truncation(self):
        frames = list(_frames(io.BytesIO(ppm(82))))
        self.assertEqual(frames[0].shape, (1, 2, 3))
        self.assertEqual(frames[0][0, 0].tolist(), [0, 0, 82])
        with self.assertRaises(EOFError):
            list(_frames(io.BytesIO(ppm(82)[:-2])))

    def test_reconnection_marks_gap_and_keeps_elapsed_clock(self):
        stats = {}
        sessions = [MemoryDecoder(ppm(i)) for i in [20, 40]]
        with patch("proposed_system.signaflow.live._decoder", side_effect=sessions):
            stream = live_frames(
                "https://example.org/stream", (2, 1), reconnects=1, max_frames=2, stats=stats, gap_s=5
            )
            with closing(stream):
                first, second = list(stream)
        self.assertFalse(first[2])
        self.assertTrue(second[2])
        self.assertGreater(second[1], first[1])
        self.assertEqual(stats["reconnects"], 1)
        self.assertEqual(stats["discontinuities"], 1)
        self.assertEqual(stats["source_gaps"], 0)
        self.assertGreater(stats["max_source_interval_s"], 0)

    def test_idle_poll_can_resume_or_stop_a_waiting_decoder(self):
        resume, stop = Event(), Event()
        frame = next(_frames(io.BytesIO(ppm(10))))
        frames_seen = 0

        def delayed_frames(_):
            yield frame
            if resume.wait(timeout=2):
                yield frame
            stop.wait(timeout=2)

        def on_idle(seconds):
            self.assertGreaterEqual(seconds, 0.1)
            if frames_seen == 1:
                resume.set()
            return frames_seen == 2

        stats = {}
        with (
            patch("proposed_system.signaflow.live._decoder", return_value=MemoryDecoder(b"")) as decoder,
            patch("proposed_system.signaflow.live._frames", side_effect=delayed_frames),
            patch("proposed_system.signaflow.live._stop", side_effect=lambda _: stop.set()),
            closing(live_frames(stats=stats, on_idle=on_idle, gap_s=0.1)) as frames,
        ):
            self.assertFalse(next(frames)[2])
            frames_seen = 1
            self.assertTrue(next(frames)[2])
            frames_seen = 2
            self.assertIsNone(next(frames, None))
        decoder.assert_called_once()
        self.assertTrue(stop.is_set())
        self.assertEqual(stats["source_gaps"], 1)
        self.assertGreater(stats["max_source_interval_s"], 0.1)
        self.assertEqual(stats["delivered"], 2)

    def test_initial_incompatible_resolution_reports_both_sizes(self):
        with patch("proposed_system.signaflow.live._decoder", return_value=MemoryDecoder(ppm(20))):
            with closing(live_frames(size=(8, 6))) as frames:
                with self.assertRaisesRegex(ValueError, "2x1.*8x6"):
                    next(frames)

    def test_bounded_queue_prefers_recent_images(self):
        # Release the burst after the consumer gets its first frame.
        resume = Event()
        first = next(_frames(io.BytesIO(ppm(1))))

        def burst(_):
            yield first
            resume.wait(2)
            for i in range(2, 12):
                yield first * i

        stats = {}
        with (
            patch("proposed_system.signaflow.live._decoder", return_value=MemoryDecoder(b"")),
            patch("proposed_system.signaflow.live._frames", side_effect=burst),
        ):
            with closing(live_frames(max_frames=3, reconnects=0, stats=stats)) as frames:
                next(frames)
                resume.set()
                until = time.monotonic() + 1
                while stats["received"] < 11 and time.monotonic() < until:
                    time.sleep(0.005)
                remaining = [int(frame[0, 0, 2]) for frame, _, _ in frames]
        self.assertEqual(remaining, [10, 11])
        self.assertEqual(stats["dropped"], 8)


class LiveCountingTests(unittest.TestCase):
    def test_quitting_during_live_wait_preserves_confirmed_crossing(self):
        base = np.zeros((60, 90, 3), np.uint8)
        positions = [12, 18, 28, 44, 56, 63]
        closed = Event()

        def stalled(*args, on_idle, **kwargs):
            try:
                self.assertFalse(on_idle(1.0))  # There is no window before the first frame.
                for i, x in enumerate(positions):
                    frame = base.copy()
                    cv2.rectangle(frame, (x - 5, 20), (x + 5, 42), (220, 220, 220), -1)
                    yield frame, i / 10, False
                self.assertFalse(on_idle(1.0))  # Show the wait notice.
                self.assertFalse(on_idle(1.2))  # Keep the notice without redrawing it.
                self.assertTrue(on_idle(1.4))  # Quit while the source is still waiting.
            finally:
                closed.set()

        scene = {"size": [90, 60], "lines": [{"name": "road", "points": [[40, 55], [40, 8]]}]}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=stalled),
            patch.object(cv2, "imshow") as display,
            patch.object(cv2, "waitKey", side_effect=[-1] * (len(positions) + 2) + [ord("q")]),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyAllWindows"),
        ):
            ref = Path(folder) / "base.png"
            cv2.imwrite(str(ref), base)
            output = Path(folder) / "output"
            report = run_flow_analysis(
                "source", scene, output, "background", background=ref, live=True, show=True
            )
            with (output / "eventos.csv").open() as file:
                self.assertEqual([e["event_type"] for e in csv.DictReader(file)], ["crossing"])
        main_views = [call.args[1] for call in display.call_args_list if call.args[0] == "SignaFlow"]
        self.assertEqual(len(main_views), len(positions) + 1)
        self.assertFalse(np.array_equal(main_views[-2], main_views[-1]))
        self.assertTrue(closed.is_set())
        self.assertTrue(report["stopped_early"])
        self.assertEqual(report["frames"], len(positions))
        self.assertNotIn("terminal_error", report["live"])

    def test_cli_preserves_events_on_live_resolution_change(self):
        base = np.zeros((60, 90, 3), np.uint8)

        def source(*args, **kwargs):
            for i, x in enumerate([12, 18, 28, 44, 56, 63]):
                frame = base.copy()
                cv2.rectangle(frame, (x - 5, 20), (x + 5, 42), (220, 220, 220), -1)
                yield frame, i / 10, False
            if decoder_rejects:
                # The decoder should reject the new resolution before analysis sees it.
                with closing(live_frames(size=(90, 60))) as changed:
                    yield from changed
            else:
                yield base[:, :45], 0.6, False

        scene = {"size": [90, 60], "lines": [{"name": "road", "points": [[40, 55], [40, 8]]}]}
        for decoder_rejects in (True, False):
            with (
                self.subTest(decoder_rejects=decoder_rejects),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                cfg, ref, out = root / "scene.json", root / "base.png", root / "out"
                cfg.write_text(json.dumps(scene))
                cv2.imwrite(str(ref), base)
                argv = [
                    "proposed_system.signaflow",
                    "analizar",
                    "--directo",
                    "--metodo",
                    "fondo",
                    "--video",
                    "source",
                    "--config",
                    str(cfg),
                    "--fondo",
                    str(ref),
                    "--salida",
                    str(out),
                ]
                with (
                    patch("proposed_system.signaflow.live._decoder", return_value=MemoryDecoder(ppm(20))),
                    patch("proposed_system.signaflow.live.live_frames", side_effect=source),
                    patch.object(sys, "argv", argv),
                    patch.object(sys, "stdout", io.StringIO()),
                    patch.object(sys, "stderr", io.StringIO()),
                    self.assertRaises(SystemExit) as exit_status,
                ):
                    main()
                self.assertEqual(exit_status.exception.code, 2)
                report = json.loads((out / "resumen.json").read_text())
                self.assertEqual(report["frames"], 6)
                self.assertTrue(report["stopped_early"])
                self.assertIn(
                    "2x1" if decoder_rejects else "[45, 60]", report["live"]["terminal_error"]
                )
                with (out / "eventos.csv").open() as file:
                    self.assertEqual([e["event_type"] for e in csv.DictReader(file)], ["crossing"])
                with (out / "intervalos.csv").open() as file:
                    self.assertEqual(sum(int(r["crossings"]) for r in csv.DictReader(file)), 1)

    def test_exhausted_live_source_keeps_confirmed_events(self):
        base = np.zeros((60, 90, 3), np.uint8)

        def exhausted(*args, **kwargs):
            for i, x in enumerate([12, 18, 28, 44, 56, 63]):
                image = base.copy()
                cv2.rectangle(image, (x - 5, 20), (x + 5, 42), (220, 220, 220), -1)
                yield image, i / 10, False
            raise RuntimeError("Test connection exhausted")

        scene = {"size": [90, 60], "lines": [{"name": "road", "points": [[40, 55], [40, 8]]}]}
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            ref = folder / "base.png"
            cv2.imwrite(str(ref), base)
            with patch("proposed_system.signaflow.live.live_frames", side_effect=exhausted):
                report = run_flow_analysis(
                    "source", scene, folder / "out", "fondo", background=ref, live=True
                )
            self.assertTrue(report["stopped_early"])
            self.assertEqual(report["frames"], 6)
            self.assertIn("exhausted", report["live"]["terminal_error"])
            with (folder / "out/eventos.csv").open() as file:
                self.assertEqual([e["event_type"] for e in csv.DictReader(file)], ["crossing"])

    def test_confirmed_crossing_survives_reconnection_without_a_false_return(self):
        """Exercise the decoder, motion detector, counter and CSV writer together."""
        # Wait for each frame to arrive before supplying the next one.
        tick = Semaphore(1)
        check_scene = SceneGuard.check

        def acknowledge(guard, frame, stamp):
            valid = check_scene(guard, frame, stamp)
            tick.release()
            return valid

        class PacedPPM(io.BytesIO):
            def readline(self, size=-1):
                line = super().readline(size)
                if line == b"P6\n" and not tick.acquire(timeout=3):
                    raise OSError("Timed out waiting for frame acknowledgement.")
                return line

        def session(xs):
            records = []
            for x in xs:
                frame = np.zeros((52, 64, 3), dtype=np.uint8)
                cv2.rectangle(frame, (x - 4, 15), (x + 4, 35), (200, 200, 200), -1)
                records.append(b"P6\n64 52\n255\n" + frame.tobytes())
            process = MemoryDecoder(b"")
            process.stdout = PacedPPM(b"".join(records))
            return process

        # The first connection sees a full crossing. The second starts with a different
        # object already on the left, inside the tracker's association time window.
        sessions = [session([14, 18, 26, 39, 47]), session([19, 17, 16])]
        scene = {
            "size": [64, 52],
            "lines": [
                {"name": "road", "points": [[32, 48], [32, 4]], "directions": ["outbound", "inbound"]}
            ],
            "tracking": {
                "max_distance_px": 55,
                "max_gap_s": 5,
                "hysteresis_px": 2,
                "confirm_frames": 2,
                "confirm_s": 0,
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ref = root / "base.png"
            cv2.imwrite(str(ref), np.zeros((52, 64, 3), np.uint8))
            with (
                patch("proposed_system.signaflow.live._decoder", side_effect=sessions),
                patch.object(SceneGuard, "check", acknowledge),
            ):
                result = run_flow_analysis(
                    "https://example.org/mock",
                    scene,
                    root / "output",
                    "fondo",
                    background=ref,
                    live=True,
                    max_frames=8,
                )
            with (root / "output" / "eventos.csv").open() as stream:
                events = list(csv.DictReader(stream))
            self.assertEqual(
                [(e["direction"], e["track_id"], e["frame"]) for e in events], [("outbound", "1", "4")]
            )
            self.assertEqual([item["count"] for item in result["crossings"]], [1, 0])
            self.assertEqual(result["live"]["discontinuities"], 1)
            self.assertEqual(result["live"]["dropped"], 0)
            self.assertGreater(result["live"]["arrival_fps"], 0)
            self.assertEqual(result["resets"], 1)
            self.assertEqual(
                set(p.name for p in (root / "output").iterdir()),
                {"eventos.csv", "intervalos.csv", "resumen.json"},
            )
