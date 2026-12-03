import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from proposed_system.signaflow.background import reconstruct_background
from proposed_system.signaflow.detectors import Detector, SceneGuard


class BackgroundTests(unittest.TestCase):
    def test_regional_medians_recover_known_clean_surface(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            size = (96, 72)
            polygon = [[13, 12], [32, 12], [32, 45], [13, 45]]
            video = root / "clip.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, size)
            self.assertTrue(writer.isOpened())
            for index in range(40):
                frame = np.full((72, 96, 3), 80, np.uint8)
                if index < 25:
                    cv2.fillPoly(frame, [np.int32(polygon)], (220, 220, 220))
                writer.write(frame)
            writer.release()
            config = {
                "size": list(size),
                "background": {
                    "sample_seconds": 1,
                    "regions": [
                        {"name": "sidewalk", "polygon": polygon, "intervals": [[5, 8]]},
                    ],
                },
            }
            meta = reconstruct_background(video, config, root)
            simple = cv2.imread(str(root / "background_simple.png"))
            fixed = cv2.imread(str(root / "background.png"))
            self.assertIsNotNone(fixed)
            self.assertGreater(simple[25, 25].mean(), 200)
            self.assertLess(abs(fixed[25, 25].mean() - 80), 8)
            np.testing.assert_array_equal(fixed[:, 50:], simple[:, 50:])
            self.assertEqual(meta["sample_frames"], list(range(0, 40, 5)))
            self.assertEqual(meta["regions"][0]["sample_frames"], [25, 30, 35])
            with self.assertRaisesRegex(ValueError, "resolution|geometry"):
                reconstruct_background(video, {"size": [120, 72]}, root)
            with self.assertRaisesRegex(ValueError, "outside the clip"):
                reconstruct_background(video, {"background": {"intervals": [[7, 10]]}}, root)


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.bg = np.full((112, 160, 3), 65, np.uint8)
        self.frame = self.bg.copy()
        cv2.rectangle(self.frame, (30, 50), (42, 82), (220, 220, 220), -1)
        cv2.rectangle(self.frame, (72, 50), (117, 72), (220, 220, 220), -1)

    def test_classic_shape_and_morphology(self):
        detector = Detector("fondo", {}, self.bg)
        self.frame[14, 88] = 242
        detections, stages = detector.detect(self.frame, 0)
        self.assertEqual([d["box"] for d in detections], [(30, 50, 13, 33)])
        self.assertEqual(stages["raw"][14, 88], 255)
        self.assertEqual(stages["open"][14, 88], 0)
        self.assertEqual(stages["components"].shape, self.frame.shape)

    def test_unobservable_removed_from_subtraction(self):
        hidden = [[22, 38], [50, 38], [50, 90], [22, 90]]
        detector = Detector("fondo", {"unobservable": [hidden]}, self.bg)
        self.assertEqual(detector.detect(self.frame, 0)[0], [])

    def test_mog_warmup_and_shadow_selection(self):
        detector = Detector("mog2", {"detector": {"warmup_seconds": 0.5}})
        for t in [0.0, 0.1, 0.2, 0.3, 0.4]:
            boxes, _ = detector.detect(self.bg, t)
            self.assertFalse(detector.ready)
            self.assertEqual(boxes, [])
        boxes, stages = detector.detect(self.frame, 0.6)
        self.assertTrue(detector.ready)
        self.assertEqual(len(boxes), 1)
        np.testing.assert_array_equal(stages["raw"], np.where(stages["mog"] == 255, 255, 0))

    def test_mog2_after_a_gap_matches_a_fresh_detector(self):
        config = {"detector": {"warmup_seconds": 0.5, "mog_history": 12}}
        detector = Detector("mog2", config)
        detector.detect(self.bg, 0.0)
        detector.detect(self.frame, 1.0)
        self.assertTrue(detector.ready)

        # A stream without a fixed scene size may restart with a different frame size.
        smaller = self.bg[::2, ::2].copy()
        with self.assertRaisesRegex(ValueError, "resolution"):
            detector.detect(smaller, 2.0)
        detector.reset_temporal()
        self.assertFalse(detector.ready)
        fresh = Detector("mog2", config)
        for stamp, frame in [(10.0, smaller), (10.25, smaller), (10.5, self.frame[::2, ::2])]:
            boxes, stages = detector.detect(frame, stamp)
            expected_boxes, expected_stages = fresh.detect(frame, stamp)
            self.assertEqual(boxes, expected_boxes)
            np.testing.assert_array_equal(stages["mog"], expected_stages["mog"])
            self.assertEqual(detector.ready, stamp >= 10.5)

    def test_shadow_has_127_before_filtering(self):
        detector = Detector("mog2", {"detector": {"warmup_seconds": 0.2}})
        lit = np.full_like(self.bg, 180)
        for index in range(20):
            detector.detect(lit, index / 10)
        shaded = lit.copy()
        shaded[30:60, 20:35] = 140
        boxes, stages = detector.detect(shaded, 2.0)
        self.assertEqual(stages["mog"][42, 28], 127)
        self.assertEqual(stages["raw"][42, 28], 0)
        self.assertEqual(boxes, [])

    def test_exposure_shift_and_recovery(self):
        rng = np.random.default_rng(17)
        for point in rng.integers([0, 0], [160, 112], (150, 2)):
            cv2.circle(self.bg, point, 2, (150, 150, 150), -1)
        guard = SceneGuard({}, self.bg)
        self.assertTrue(guard.check(self.bg, 0))
        self.assertFalse(guard.check(self.bg + 50, 1))
        self.assertEqual(guard.reason, "exposicion")
        self.assertFalse(guard.check(np.roll(self.bg, 9, axis=1), 2))
        self.assertEqual(guard.reason, "encuadre")
        self.assertFalse(guard.check(self.bg, 2.25))
        self.assertTrue(guard.check(self.bg, 2.60))
        local_obstacle = self.bg.copy()
        cv2.rectangle(local_obstacle, (75, 45), (84, 75), (250, 250, 250), -1)
        self.assertTrue(guard.check(local_obstacle, 3))

    def test_classical_pipeline_does_not_import_neural_dependencies(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from proposed_system.signaflow.detectors import Detector; "
                "Detector('mog2', {}); assert {'torch', 'ultralytics', 'proposed_system.signaflow.yolo'}.isdisjoint(sys.modules)",
            ],
            check=True,
        )

    def test_mock_model_can_select_a_device_without_neural_dependencies(self):
        program = """
import sys
from types import SimpleNamespace
from proposed_system.signaflow.detectors import Detector

sys.modules.update(torch=None, ultralytics=None)
model = SimpleNamespace(names={0: "person"})
for device in ("cpu", "auto", "mps", "cuda"):
    detector = Detector("yolo", {}, model=model, device=device)
    assert detector.device == "cpu"
    assert bool(detector.fallback_reason) == (device in ("mps", "cuda"))
"""
        subprocess.run([sys.executable, "-c", program], check=True)


if __name__ == "__main__":
    unittest.main()
