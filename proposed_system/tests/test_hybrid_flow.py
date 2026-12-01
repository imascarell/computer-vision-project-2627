"""Abbey Road combines background preparation, classification and counting."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from proposed_system.signaflow.analysis import run_flow_analysis


class HybridLiveFlowTests(unittest.TestCase):
    def test_live_hybrid_keeps_one_track_across_a_visit_outside_the_counting_area(self):
        scene = {
            "live_method": "hybrid",
            "size": [110, 74],
            "roi": [[2, 10], [75, 10], [75, 70], [2, 70]],
            "lines": [{"name": "paso", "points": [[40, 62], [40, 8]]}],
            "static_regions": [[[0, 0], [109, 0], [109, 8], [0, 8]]],
            "background": {"live": {"seconds": 2, "sample_seconds": 2}},
        }
        base = np.full((74, 110, 3), 50, np.uint8)
        # Stay visible beyond the counting region longer than the missing-track timeout.
        positions = [15, 20, 26, 33, 41, 49, 57, 64] + [82] * 10 + [64, 57, 49, 41, 33, 26]
        model = Mock()
        model.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

        def camera(*args, **kwargs):
            self.assertTrue(load_model.called)
            for stamp in range(3):
                yield base, float(stamp), False
            for index, x in enumerate(positions):
                frame = base.copy()
                frame[20:48, x - 5 : x + 5] = 200
                yield frame, 2.1 + index / 10, False

        def predict(frame, **kwargs):
            x = int(np.flatnonzero(frame[21, :, 0] == 200)[0])
            boxes = SimpleNamespace(
                xyxy=np.array([[x, 20, x + 10, 48], [85, 25, 108, 53]]),
                cls=np.array([0, 2]),
                conf=np.array([0.9, 0.95]),
            )
            return [SimpleNamespace(names=model.names, boxes=boxes)]

        model.predict.side_effect = predict
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.analysis.load_yolo_model", return_value=model) as load_model,
            patch("proposed_system.signaflow.live.live_frames", side_effect=camera),
        ):
            report = run_flow_analysis("camera", scene, folder, live=True, background_sample_seconds=1)
            with (Path(folder) / "eventos.csv").open(newline="") as file:
                crossings = [row for row in csv.DictReader(file) if row["event_type"] == "crossing"]
        load_model.assert_called_once()
        self.assertEqual(report["method"], "hibrido")
        capture = report["background_preparation"]["capture"]
        self.assertEqual(capture["sample_seconds"], 1)
        self.assertEqual(capture["sample_times_s"], [0, 1])
        self.assertEqual(model.predict.call_count, len(positions))
        self.assertEqual(report["box_observations"], {"person": len(positions), "car": len(positions)})
        self.assertEqual(report["box_observations_by_source"], {"fondo+yolo": 14, "yolo": 34})
        self.assertEqual([event["direction"] for event in crossings], ["neg_to_pos", "pos_to_neg"])
        self.assertEqual(len({event["track_id"] for event in crossings}), 1)

    def test_rider_with_intermittent_wheels_does_not_add_a_pedestrian_crossing(self):
        scene = {
            "size": [140, 130],
            "lines": [
                {"name": "paso", "points": [[70, 128], [70, 1]], "directions": ["ida", "vuelta"]}
            ],
            "detector": {"rider_memory_s": 0.55, "rider_vehicle_conf": 0.18},
        }
        base = np.full((130, 140, 3), 80, np.uint8)
        frames = [(base, i / 10, False) for i in range(15)]
        model = Mock()
        model.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

        def prediction(index):
            rider_x, walker_x = 34 + 5 * index, 106 - 5 * index
            boxes = [[rider_x - 9, 8, rider_x + 9, 56], [walker_x - 6, 85, walker_x + 6, 123]]
            classes = [0, 0]
            scores = [0.90, 0.93]
            # The rider remains visible while crossing the line.
            if index not in (6, 7, 8, 9):
                boxes.append([rider_x - 20, 36, rider_x + 20, 65])
                classes.append(1)
                scores.append(0.22)
            return [
                SimpleNamespace(
                    names=model.names,
                    boxes=SimpleNamespace(
                        xyxy=np.array(boxes), cls=np.array(classes), conf=np.array(scores)
                    ),
                )
            ]

        model.predict.side_effect = [prediction(i) for i in range(len(frames))]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.detectors.load_yolo_model", return_value=model),
            patch("proposed_system.signaflow.live.live_frames", return_value=(item for item in frames)),
        ):
            reference = Path(folder) / "reference.png"
            cv2.imwrite(str(reference), base)
            report = run_flow_analysis(
                "camera", scene, Path(folder) / "output", "hibrido", background=reference, live=True
            )
        counts = {row["direction"]: row["count"] for row in report["crossings"]}
        self.assertEqual(counts, {"ida": 0, "vuelta": 1})
        self.assertEqual(report["box_observations"].get("rider"), 4)
