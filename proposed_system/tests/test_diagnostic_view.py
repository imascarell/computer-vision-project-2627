import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from proposed_system.signaflow.analysis import DIAGNOSTIC_WINDOW, run_flow_analysis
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
            run_flow_analysis("stream", self.scene, folder, "mog2", live=True, show=True)
            background, mask, _, status = panel.call_args.args
            self.assertEqual(background.shape, self.reference.shape)
            self.assertEqual(mask.shape, self.reference.shape[:2])
            self.assertIn("MOG2", status)

    def test_yolo_toggles_tracking_details_without_opening_the_mask_window(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=self.source),
            patch("proposed_system.signaflow.analysis.Detector") as detector,
            patch("proposed_system.signaflow.analysis.annotate", wraps=annotate) as annotation,
            patch("proposed_system.signaflow.render.label") as labels,
            patch.object(cv2, "imshow") as display,
            patch.object(cv2, "waitKey", side_effect=[ord("D"), ord("d"), ord("M")]),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyAllWindows"),
        ):
            detector.return_value.detect.return_value = [], {}
            detector.return_value.device = "cpu"
            detector.return_value.fallback_reason = None
            run_flow_analysis("stream", self.scene, folder, "yolo", live=True, show=True)
            rates = [call.args[1] for call in labels.call_args_list if "Analysis" in call.args[1]]
            self.assertEqual(len(rates), 3)
            self.assertTrue(rates[0].startswith("Camera -- FPS   |   Analysis "))
            self.assertTrue(all(line.startswith("Camera 30.0 FPS   |   Analysis ") for line in rates[1:]))
            self.assertEqual([c.args[0] for c in display.call_args_list], ["SignaFlow"] * 3)
            self.assertEqual([c.kwargs["details"] for c in annotation.call_args_list], [False, True, False])
