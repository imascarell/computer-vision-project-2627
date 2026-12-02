import unittest
from unittest.mock import patch

import cv2
import numpy as np

from proposed_system.signaflow import render
from proposed_system.signaflow.tracking import Track


class HybridViewTests(unittest.TestCase):
    def test_both_crossing_totals_remain_visible_when_the_window_bottom_is_clipped(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        counts = {("lane_divider", "right_to_left"): 5, ("lane_divider", "left_to_right"): 0}
        status = "Counting paused | exposure"
        with patch.object(render, "label", wraps=render.label) as labels:
            view = render.annotate(image, {"lines": []}, [], [], counts, "hybrid", 86, 4.7, status)
        visible = view[:850]
        rows = {call.args[1]: call.args[2][1] for call in labels.call_args_list}
        rate = rows["Analysis 4.7 FPS"]
        first = rows["lane divider / right to left  5"]
        second = rows["lane divider / left to right  0"]
        self.assertLess(rate, min(first, second))
        baselines = sorted([rate, first, second, rows[status]])
        for upper, lower in zip(baselines, baselines[1:]):
            self.assertGreaterEqual(lower - upper, 18)
        for y in (first, second):
            self.assertLess(y + 8, visible.shape[0])
            self.assertTrue(visible[y - 15:y, :600].any())

    def test_shows_vehicles_and_context_outside_the_counting_area(self):
        image = np.zeros((230, 400, 3), np.uint8)
        scene = {"lines": [], "roi": [[140, 30], [270, 30], [270, 180], [140, 180]]}
        detections = [
            {"box": (370, 138, 28, 32), "label": "car", "trackable": False},
            {"box": (22, 0, 37, 42), "label": "bicycle", "rider": True},
            {"box": (100, 90, 30, 35), "label": "motorcycle", "rider": True},
            {
                "box": (135, 140, 20, 45),
                "label": "rider",
                "rider": True,
                "trackable": False,
                "source": "yolo+memoria",
            },
            {"box": (190, 70, 55, 40), "label": "bicycle", "rider": False},
            {"box": (225, 190, 15, 30), "label": "person", "trackable": False},
        ]
        with patch.object(render, "label", wraps=render.label) as labels:
            shown = render.annotate(image, scene, [], detections, {}, "hibrido", 1.0, 25.0, "")
        names = [c.args[1] for c in labels.call_args_list]
        self.assertIn("vehicle", names)
        riders = [c for c in labels.call_args_list if c.args[1] == "rider"]
        self.assertEqual(len(riders), 3)
        self.assertEqual(len({c.args[4] for c in riders}), 1)
        self.assertIn("two-wheeler", names)
        self.assertIn("person", names)
        self.assertTrue(any("BACKGROUND + YOLO" in name for name in names))
        self.assertTrue(shown[169, 397].any())
        self.assertFalse(image.any())
        for call in labels.call_args_list:
            _, title, (x, y), scale = call.args[:4]
            (width, height), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y - height, 0)
            self.assertLessEqual(x + width, image.shape[1])

    def test_ids_and_trails_only_appear_in_the_detail_view(self):
        image = np.zeros((260, 480, 3), np.uint8)
        scene = {
            "lines": [{"name": "lane_divider", "points": [[275, 80], [275, 150]]}],
            "zones": [{"name": "sidewalk", "points": [[25, 45], [85, 45], [85, 85], [25, 85]]}],
            "exclude": [[[20, 160], [45, 160], [45, 180], [20, 180]]],
        }
        boxes = [(120, 100, 30, 75), (128, 100, 28, 76)]
        detections = [
            {"box": boxes[0], "label": "person", "trackable": False},
            {"box": boxes[1], "label": "candidate"},
            {"box": (420, 105, 20, 45), "label": "candidate"},
        ]
        tracks = [
            Track(i, b, (b[0] + b[2] // 2, b[1] + b[3] // 2), 0) for i, b in enumerate(boxes)
        ]
        for track in tracks:
            track.trail.extend([(380, 210), (382, 213)])
        for details, expected in [
            (False, ["person"]),
            (True, ["person #0 observed", "silhouette #1 observed", "silhouette"]),
        ]:
            with (
                self.subTest(details=details),
                patch.object(render, "label", wraps=render.label) as labels,
            ):
                view = render.annotate(
                    image, scene, tracks, detections, {}, "hibrido", 0, 20, "",
                    details=details,
                )
                captions = [
                    c.args for c in labels.call_args_list
                    if c.args[1].startswith(("person", "silhouette"))
                ]
                self.assertEqual([c[1] for c in captions], expected)
                if details:
                    self.assertNotEqual(captions[0][2][1], captions[1][2][1])
                self.assertEqual(bool(view[175, 155].any()), details)
                self.assertEqual(bool(view[149, 439].any()), details)
                self.assertEqual(bool(view[213, 382].any()), details)
                names = [c.args[1] for c in labels.call_args_list]
                self.assertEqual("sidewalk" in names, details)
                self.assertEqual(bool(view[70, 25].any()), details)
                self.assertIn("lane divider", names)
                self.assertIn("Excluded region", names)

    def test_amber_distinguishes_weak_predictions_and_rider_identity_ties(self):
        cases = [
            ({"label": "car", "confidence": 0.38}, "vehicle", "car? 0.38", (False, True)),
            ({"label": "bus", "confidence": 0.50}, "vehicle", "bus 0.50", (False, False)),
            ({"label": "truck", "confidence": 0.43}, "vehicle", "truck? 0.43", (False, True)),
            ({"label": "bicycle", "confidence": 0.61}, "two-wheeler", "bicycle 0.61", (False, False)),
            ({"label": "motorcycle", "rider": True, "confidence": 0.21},
             "rider?", "rider (motorcycle? 0.21)", (True, True)),
            ({"label": "person", "confidence": 0.92, "rider_ambiguous": True},
             "person (rider?)", "person 0.92 (rider?)", (True, True)),
            ({"label": "rider", "confidence": 0.87, "source": "yolo+memoria", "rider": True},
             "rider", "rider (inferred)", (False, False)),
            ({"label": "candidate", "confidence": None}, "silhouette", "silhouette", (False, False)),
        ]
        for detection, compact, full, uncertain in cases:
            for details, expected in [(False, compact), (True, full)]:
                with self.subTest(detection=detection, details=details):
                    name, colour = render._detection_caption(detection, details)
                    self.assertEqual(name, expected)
                    self.assertEqual(colour == render._AMBER, uncertain[details])

    def test_montage_includes_classical_and_neural_stages(self):
        photo = np.zeros((96, 160, 3), np.uint8)
        mask = np.zeros(photo.shape[:2], np.uint8)
        stages = dict(
            background=photo,
            difference=mask,
            raw=mask,
            open=mask,
            close=mask,
            components=photo,
            semantic=photo,
        )
        with patch.object(render, "label", wraps=render.label) as labels:
            result = render.montage(photo, stages, photo, "hibrido", 2.2, 22)
        names = [c.args[1] for c in labels.call_args_list]
        self.assertIn("Absolute difference", names)
        self.assertIn("Components and boxes", names)
        self.assertIn("YOLO classes", names)
        self.assertIn("Tracking", names)
        self.assertEqual(result.shape, (761, 1050, 3))
