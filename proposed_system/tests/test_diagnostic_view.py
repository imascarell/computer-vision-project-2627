import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from proposed_system.signaflow.analysis import DIAGNOSTIC_WINDOW, run_flow_analysis
from proposed_system.signaflow.__main__ import main
from proposed_system.signaflow.render import annotate, foreground_panel


class DiagnosticViewTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.full((90, 160, 3), (20, 55, 80), np.uint8)
        self.scene = {
            "size": [160, 90],
            "lines": [{"name": "paso", "points": [[80, 15], [80, 75]]}],
            "roi": [[30, 5], [120, 5], [120, 70], [30, 70]],
        }

    def source(self, *args, **kwargs):
        for i in range(3):
            frame = self.reference.copy()
            frame[30:60, 35 + i : 52 + i] = 230
            frame[30:60, 4:14] = 230
            kwargs["stats"]["arrival_fps"] = 29.98 if i else 0.0
            yield frame, i / 10, False

    def test_reference_final_mask_and_toggle_in_live_run(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=self.source),
            patch.object(cv2, "imshow") as display,
            patch.object(cv2, "waitKey", side_effect=[ord("m"), ord("M"), ord("q")]),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyWindow") as close,
            patch.object(cv2, "destroyAllWindows"),
        ):
            root = Path(folder)
            background = root / "base.png"
            cv2.imwrite(str(background), self.reference)
            report = run_flow_analysis(
                "stream",
                self.scene,
                root / "output",
                "fondo",
                background=background,
                live=True,
                show=True,
            )
            self.assertEqual(report["frames"], 3)
            self.assertEqual(
                [call.args[0] for call in display.call_args_list],
                [
                    "SignaFlow",
                    DIAGNOSTIC_WINDOW,
                    "SignaFlow",
                    "SignaFlow",
                    DIAGNOSTIC_WINDOW,
                ],
            )
            close.assert_called_once_with(DIAGNOSTIC_WINDOW)
            panel = display.call_args_list[1].args[1]
            np.testing.assert_array_equal(panel[32 + 3 * 45, 3 * 45], self.reference[45, 45])
            self.assertFalse(np.array_equal(panel[32 + 3 * 45, 3 * 30], self.reference[45, 30]))
            mask = panel[32:302, 480:]
            self.assertEqual(np.unique(mask).tolist(), [0, 255])
            self.assertEqual(mask[3 * 45, 3 * 45].tolist(), [255, 255, 255])
            self.assertEqual(mask[3 * 45, 3 * 75].tolist(), [0, 0, 0])
            self.assertEqual(mask[3 * 45, 3 * 10].tolist(), [0, 0, 0])
            self.assertEqual(
                {p.name for p in (root / "output").iterdir()},
                {
                    "eventos.csv",
                    "intervalos.csv",
                    "resumen.json",
                },
            )

    def test_show_camera_starts_with_mask_hidden_and_m_toggles_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            background = root / "base.png"
            config = root / "scene.json"
            cv2.imwrite(str(background), self.reference)
            config.write_text(json.dumps(self.scene), encoding="utf-8")
            args = [
                "signaflow", "analyse", "--live", "--show-camera", "--method", "background",
                "--video", "stream", "--config", str(config), "--background", str(background),
                "--output", str(root / "output"),
            ]
            with (
                patch("sys.argv", args),
                patch("builtins.print"),
                patch("proposed_system.signaflow.live.live_frames", side_effect=self.source),
                patch("proposed_system.signaflow.analysis._offset_diagnostic_window") as position,
                patch.object(cv2, "imshow") as display,
                patch.object(cv2, "waitKey", side_effect=[ord("m"), ord("M"), ord("q")]),
                patch.object(cv2, "getWindowProperty", return_value=1),
                patch.object(cv2, "destroyWindow") as close,
                patch.object(cv2, "destroyAllWindows"),
            ):
                main()
            self.assertEqual(
                [call.args[0] for call in display.call_args_list],
                ["SignaFlow", "SignaFlow", DIAGNOSTIC_WINDOW, "SignaFlow"],
            )
            close.assert_called_once_with(DIAGNOSTIC_WINDOW)
            position.assert_called_once()

    def test_mog_supplies_its_own_estimate(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=self.source),
            patch("proposed_system.signaflow.analysis.foreground_panel", wraps=foreground_panel) as panel,
            patch.object(cv2, "imshow"),
            patch.object(cv2, "waitKey", return_value=ord("q")),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyAllWindows"),
        ):
            report = run_flow_analysis("stream", self.scene, folder, "mog2", live=True, show=True)
            background, mask, _, status = panel.call_args.args
            self.assertEqual(background.shape, self.reference.shape)
            self.assertEqual(mask.shape, self.reference.shape[:2])
            self.assertIn("MOG2", status)
            self.assertTrue(report["stopped_early"])
            self.assertGreater(report["system_fps"], 0)

    def test_yolo_toggles_tracking_details_without_opening_the_mask_window(self):
        clock = 0.0
        keys = iter([ord("D"), ord("d"), ord("M")])

        def advance(seconds):
            nonlocal clock
            clock += seconds

        def timed_source(*args, **kwargs):
            for frame in self.source(*args, **kwargs):
                advance(0.125)
                yield frame
            advance(1.0)  # The source takes another second to signal its end.

        def detect(*args, **kwargs):
            advance(0.125)
            return [], {}

        def read_key(*args):
            advance(0.5)
            return next(keys)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=timed_source),
            patch("proposed_system.signaflow.analysis.perf_counter", side_effect=lambda: clock),
            patch("proposed_system.signaflow.analysis.Detector") as detector,
            patch("proposed_system.signaflow.analysis.annotate", wraps=annotate) as annotation,
            patch("proposed_system.signaflow.render.label") as labels,
            patch.object(cv2, "imshow", side_effect=lambda *_: advance(0.25)) as display,
            patch.object(cv2, "waitKey", side_effect=read_key),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyAllWindows", side_effect=lambda: advance(1.0)),
        ):
            detector.return_value.detect.side_effect = detect
            detector.return_value.device = "cpu"
            detector.return_value.fallback_reason = None
            report = run_flow_analysis("stream", self.scene, folder, "yolo", live=True, show=True)
            rates = [call.args[1] for call in labels.call_args_list if "Analysis" in call.args[1]]
            self.assertEqual(
                rates,
                [
                    "Camera -- FPS   |   Analysis 8.0 FPS   |   System -- FPS",
                    "Camera 30.0 FPS   |   Analysis 8.0 FPS   |   System 1.0 FPS",
                    "Camera 30.0 FPS   |   Analysis 8.0 FPS   |   System 1.0 FPS",
                ],
            )
            self.assertEqual(report["analysis_fps"], 8.0)
            self.assertEqual(report["system_fps"], 0.75)
            self.assertEqual(report["elapsed_fps"], 0.6)
            self.assertEqual([c.args[0] for c in display.call_args_list], ["SignaFlow"] * 3)
            self.assertEqual([c.kwargs["details"] for c in annotation.call_args_list], [False, True, False])
