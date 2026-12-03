"""Hybrid regression tests with real background subtraction and controlled predictions."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from proposed_system.signaflow.__main__ import main
from proposed_system.signaflow.detectors import Detector


def predictions(*rows):
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    model = Mock()
    model.names = names
    boxes = SimpleNamespace(
        xyxy=np.asarray([row[1:] for row in rows], dtype=float),
        cls=np.asarray([row[0] for row in rows], dtype=float),
        conf=np.full(len(rows), 0.9),
    )
    model.predict.return_value = [SimpleNamespace(names=names, boxes=boxes)]
    return model


class HybridDetectorTests(unittest.TestCase):
    def setUp(self):
        self.bg = np.full((120, 180, 3), 50, np.uint8)
        self.scene = {"roi": [[0, 0], [119, 0], [119, 119], [0, 119]]}

    def test_analysis_command_accepts_cuda_and_defaults_to_cpu(self):
        args = ["signaflow", "analyse", "--video", "clip", "--config", "scene", "--output", "out"]
        for options, expected in [(["--device", "cuda"], "cuda"), ([], "cpu")]:
            with (
                self.subTest(options=options),
                patch("sys.argv", args + options),
                patch("proposed_system.signaflow.__main__.run_flow_analysis", return_value={}) as run,
                patch("builtins.print"),
            ):
                main()
                self.assertEqual(run.call_args.kwargs["device"], expected)

    @patch("proposed_system.signaflow.yolo.torch")
    def test_device_selection_reaches_yolo(self, torch):
        cases = [
            # Request, CUDA available, MPS available, device passed to YOLO.
            ("auto", True, True, "cuda:0"),
            ("auto", False, True, "mps"),
            ("auto", False, False, "cpu"),
            ("cuda", True, False, "cuda:0"),
            ("cuda", False, True, "cpu"),
            ("mps", True, False, "cpu"),
            ("mps", True, True, "mps"),
            ("cpu", True, True, "cpu"),
        ]
        for request, cuda, mps, expected in cases:
            with self.subTest(request=request, cuda=cuda, mps=mps):
                torch.cuda.is_available.return_value = cuda
                torch.backends.mps.is_available.return_value = mps
                model = predictions()
                detector = Detector("hybrid", self.scene, self.bg, model=model, device=request)
                detector.detect(self.bg, 0)
                self.assertEqual(model.predict.call_args.kwargs["device"], expected)
                fell_back = request in ("cuda", "mps") and expected == "cpu"
                self.assertEqual(bool(detector.fallback_reason), fell_back)

    @patch("proposed_system.signaflow.yolo.torch")
    def test_failed_gpu_retries_the_frame_and_stays_on_cpu(self, torch):
        torch.cuda.is_available.return_value = True
        torch.backends.mps.is_available.return_value = True
        for request, first_device in [("cuda", "cuda:0"), ("mps", "mps")]:
            with self.subTest(request=request):
                model = predictions((0, 20, 20, 35, 75))
                result = model.predict.return_value
                model.predict.side_effect = [RuntimeError("GPU error"), result, result]
                detector = Detector("yolo", self.scene, model=model, device=request)
                with self.assertWarns(RuntimeWarning):
                    boxes, _ = detector.detect(self.bg, 0)
                self.assertEqual([box["label"] for box in boxes], ["person"])
                self.assertTrue(detector.fallback_reason)
                detector.detect(self.bg, 1)
                devices = [call.kwargs["device"] for call in model.predict.call_args_list]
                self.assertEqual(devices, [first_device, "cpu", "cpu"])

    def test_full_frame_vehicles_and_stationary_people_with_and_without_tracking(self):
        model = predictions((2, 141, 43, 175, 74), (0, 45, 30, 70, 90), (0, 130, 12, 142, 44))
        for mode in ("yolo", "hibrido"):
            with self.subTest(mode=mode):
                detector = Detector(mode, self.scene, self.bg, model=model)
                boxes, _ = detector.detect(self.bg, 0)
                self.assertEqual([item["label"] for item in boxes], ["car", "person", "person"])
                self.assertEqual([item["trackable"] for item in boxes], [False, True, False])
                self.assertEqual([item["source"] for item in boxes], ["yolo"] * 3)
                self.assertIs(model.predict.call_args.args[0], self.bg)

    def test_foot_anchor_filters_entry_into_roi_in_both_neural_modes(self):
        scene = {
            "roi": [[0, 60], [119, 60], [119, 100], [0, 100]],
            "tracking": {"line_anchor": "feet"},
        }
        model = predictions((0, 20, 5, 38, 75), (0, 43, 40, 60, 115))
        for mode in ("yolo", "hybrid"):
            with self.subTest(mode=mode):
                detector = Detector(mode, scene, self.bg, model=model)
                boxes, _ = detector.detect(self.bg, 0)
                self.assertEqual([d["label"] for d in boxes], ["person", "person"])
                self.assertEqual([d["trackable"] for d in boxes], [True, False])
                self.assertEqual(set(model.predict.call_args.kwargs["classes"]), {0, 1, 2, 3, 5, 7})

    def test_roadworks_sign_requires_both_its_shape_and_a_sign_sized_person_box(self):
        sign = {"face": [42, 18, 39, 33], "with_stand": [40, 17, 46, 74]}
        scene = {**self.scene, "detector": {"roadworks_sign": sign}}
        frame = self.bg.copy()
        cv2.fillConvexPoly(frame, np.array([[62, 23], [46, 47], [77, 47]]), (180, 185, 210))
        cv2.circle(frame, (62, 39), 3, (20, 20, 20), -1)
        frame[48:88, 59:63] = 100
        nearby = (0, 82, 20, 105, 89)
        larger = (0, 29, 6, 94, 114)
        vehicle = (2, 40, 17, 86, 91)
        for mode in ("hybrid", "yolo"):
            for sign_box in ((0, 46, 20, 75, 44), (0, 40, 17, 86, 91)):
                with self.subTest(mode=mode, sign_box=sign_box):
                    detector = Detector(mode, scene, frame, model=predictions(sign_box, nearby, larger, vehicle))
                    items, _ = detector.detect(frame, 0)
                    self.assertEqual([d["box"] for d in items if d["label"] == "person"],
                                     [(82, 20, 23, 69), (29, 6, 65, 108)])
                    self.assertTrue(any(d["label"] == "car" for d in items))
                    # A pedestrian can cover the sign while occupying the exact same box.
                    occluded = frame.copy()
                    occluded[17:91, 40:86] = (85, 100, 140)
                    items, _ = detector.detect(occluded, 1)
                    self.assertEqual(sum(d["label"] == "person" for d in items), 3)

    def test_foreground_and_yolo_agree_once_and_preserve_classical_stages(self):
        frame = self.bg.copy()
        frame[27:86, 15:32] = 205
        detector = Detector("hibrido", self.scene, self.bg, model=predictions((0, 14, 25, 34, 88)))
        boxes, stages = detector.detect(frame, 0)
        self.assertEqual([item["source"] for item in boxes], ["fondo+yolo"])
        self.assertTrue(boxes[0]["trackable"])
        self.assertTrue(
            {"raw", "difference", "close", "components", "background", "semantic"} <= stages.keys()
        )
        self.assertEqual(stages["close"][55, 24], 255)
        self.assertIs(stages["background"], self.bg)

    def test_skipping_montage_previews_preserves_detections_and_masks(self):
        frame = self.bg.copy()
        frame[27:86, 15:32] = 205
        frame[22:87, 55:74] = 220
        for mode in ("hybrid", "yolo", "background"):
            with self.subTest(mode=mode):
                model = predictions((0, 14, 25, 34, 88))
                detector = Detector(mode, self.scene, self.bg, model=model)
                expected, full_stages = detector.detect(frame, 0)
                observed, live_stages = detector.detect(frame, 0.1, diagnostic_images=False)
                self.assertEqual(observed, expected)
                self.assertEqual(live_stages.keys(), full_stages.keys() - {"components", "semantic"})
                for name in live_stages:
                    np.testing.assert_array_equal(live_stages[name], full_stages[name])

    def test_motion_without_semantic_match_survives_as_unclassified(self):
        frame = self.bg.copy()
        frame[20:95, 36:63] = 180
        detector = Detector("hibrido", self.scene, self.bg, model=predictions())
        boxes, _ = detector.detect(frame, 0)
        self.assertEqual(
            [(d["box"], d["label"], d["source"], d["trackable"]) for d in boxes],
            [((36, 20, 27, 75), "candidate", "fondo", True)],
        )

    def test_car_explains_its_foreground_while_overlapping_known_pedestrian_survives(self):
        frame = self.bg.copy()
        frame[45:83, 25:42] = 210  # Vertical reflection on the car.
        frame[22:82, 74:93] = 210  # A pedestrian partly in front of the car.
        model = predictions((2, 19, 35, 88, 87), (0, 72, 18, 94, 84))
        detector = Detector("hibrido", self.scene, self.bg, model=model)
        boxes, _ = detector.detect(frame, 0)
        self.assertEqual([item["label"] for item in boxes], ["car", "person"])
        self.assertEqual([item["trackable"] for item in boxes], [False, True])

    def test_two_people_touching_are_two_detections_from_one_foreground_component(self):
        frame = self.bg.copy()
        frame[20:92, 32:72] = 205
        model = predictions((0, 32, 20, 50, 91), (0, 49, 21, 72, 92))
        boxes, _ = Detector("hibrido", self.scene, self.bg, model=model).detect(frame, 0)
        self.assertEqual(
            [(item["label"], item["source"]) for item in boxes],
            [("person", "fondo+yolo"), ("person", "fondo+yolo")],
        )

    def test_rider_and_vehicle_group_without_absorbing_a_pedestrian_alongside(self):
        for vehicle_class, label in [(1, "bicycle"), (3, "motorcycle")]:
            with self.subTest(label=label):
                frame = self.bg.copy()
                frame[15:90, 44:66] = 205
                model = predictions(
                    (vehicle_class, 30, 55, 85, 94), (0, 44, 15, 66, 84), (0, 78, 12, 99, 90)
                )
                boxes, _ = Detector("hibrido", self.scene, self.bg, model=model).detect(frame, 0)
                self.assertEqual([item["label"] for item in boxes], [label, "person"])
                self.assertEqual(boxes[0]["box"], (30, 15, 55, 79))
                self.assertTrue(boxes[0]["rider"])
                self.assertFalse(boxes[0]["trackable"])
                self.assertTrue(boxes[1]["trackable"])

    def test_obstructed_background_area_cannot_seed_a_count(self):
        scene = {**self.scene, "unobservable": [[[40, 20], [80, 20], [80, 95], [40, 95]]]}
        frame = self.bg.copy()
        frame[23:87, 45:67] = 220
        model = predictions((0, 45, 23, 67, 87))
        boxes, stages = Detector("hibrido", scene, self.bg, model=model).detect(frame, 0)
        self.assertFalse(boxes[0]["trackable"])
        self.assertEqual(cv2.countNonZero(stages["raw"]), 0)

    def test_low_contrast_clothing_links_fragments_but_a_clear_gap_keeps_them_separate(self):
        scene = {**self.scene, "detector": {"join_fragments": True}}
        frame = self.bg.copy()
        frame[20:35, 46:57] = 180  # Head against a grey background of value 50.
        frame[47:79, 42:62] = 170  # Trousers.
        model = predictions()
        detector = Detector("hibrido", scene, self.bg, model=model)
        separated, _ = detector.detect(frame, 0)
        self.assertEqual(len(separated), 2)
        frame[34:49, 45:59] = (
            71  # The shirt differs from the background by 21 at a threshold of 30.
        )
        joined, _ = detector.detect(frame, 0.1)
        self.assertEqual([item["box"] for item in joined], [(42, 20, 20, 59)])

    def test_weak_bridge_alone_does_not_merge_two_similarly_sized_walkers(self):
        scene = {**self.scene, "detector": {"join_fragments": True}}
        frame = self.bg.copy()
        frame[25:87, 39:55] = 210
        frame[25:87, 68:85] = 220
        frame[54:65, 53:70] = 71
        detector = Detector("hibrido", scene, self.bg, model=predictions())
        boxes, _ = detector.detect(frame, 0)
        self.assertEqual([item["box"] for item in boxes], [(39, 25, 16, 62), (68, 25, 17, 62)])

    def test_missing_wheels_follow_current_rider_and_leave_neighbour_on_foot(self):
        scene = {**self.scene, "detector": {"rider_memory_s": 0.55}}
        bike = (1, 30, 55, 85, 94)
        rider = (0, 44, 15, 66, 84)
        walker = (0, 78, 12, 99, 90)
        model = predictions(bike, rider, walker)
        detector = Detector("hibrido", scene, self.bg, model=model)
        boxes, _ = detector.detect(self.bg, 0)
        self.assertEqual([d["label"] for d in boxes], ["bicycle", "person"])
        model.predict.return_value = predictions(walker, (0, 48, 16, 70, 85)).predict.return_value
        boxes, _ = detector.detect(self.bg, 0.1)
        self.assertEqual([d["label"] for d in boxes], ["person", "rider"])
        self.assertTrue(boxes[0]["trackable"])
        self.assertFalse(boxes[1]["trackable"])
        self.assertEqual(boxes[1]["box"], (48, 16, 22, 69))
        self.assertEqual(boxes[1]["source"], "yolo+memoria")
        self.assertFalse(any(d.get("rider_ambiguous") for d in boxes))
        detector.detect(self.bg, 0.45)
        expired, _ = detector.detect(self.bg, 0.56)
        self.assertEqual([d["label"] for d in expired], ["person", "person"])
        model.predict.return_value = predictions(bike, rider, walker).predict.return_value
        reacquired, _ = detector.detect(self.bg, 0.66)
        self.assertTrue(reacquired[0]["rider"])

    def test_no_rider_prediction_without_person_and_no_memory_after_gap_or_reset(self):
        scene = {**self.scene, "detector": {"rider_memory_s": 0.55}}
        bike, person = (1, 30, 55, 85, 94), (0, 44, 15, 66, 84)
        for interruption in ("empty", "reset", "late"):
            with self.subTest(interruption=interruption):
                model = predictions(bike, person)
                detector = Detector("hibrido", scene, self.bg, model=model)
                detector.detect(self.bg, 5)
                if interruption == "empty":
                    model.predict.return_value = predictions().predict.return_value
                    self.assertEqual(detector.detect(self.bg, 5.1)[0], [])
                elif interruption == "reset":
                    detector.reset_temporal()
                model.predict.return_value = predictions(person).predict.return_value
                boxes, _ = detector.detect(self.bg, 6 if interruption == "late" else 5.2)
                self.assertEqual([item["label"] for item in boxes], ["person"])

    def test_ambiguous_person_match_flags_only_nearby_people_for_display(self):
        scene = {**self.scene, "detector": {"rider_memory_s": 0.55}}
        model = predictions((1, 30, 55, 85, 94), (0, 44, 15, 66, 84))
        detector = Detector("hibrido", scene, self.bg, model=model)
        detector.detect(self.bg, 0)
        model.predict.return_value = predictions(
            (0, 40, 15, 62, 84), (0, 48, 15, 70, 84), (0, 90, 15, 107, 84)
        ).predict.return_value
        boxes, _ = detector.detect(self.bg, 0.1)
        self.assertEqual([d["label"] for d in boxes], ["person"] * 3)
        self.assertEqual([bool(d.get("rider_ambiguous")) for d in boxes], [True, True, False])
        self.assertTrue(all(d["trackable"] for d in boxes))

    def test_weak_two_wheeler_requires_one_well_aligned_confident_person(self):
        scene = {**self.scene, "detector": {"rider_vehicle_conf": 0.18}}
        cycle, car, person = (3, 30, 55, 85, 94), (2, 124, 42, 172, 77), (0, 44, 15, 66, 84)
        for people, scores, expected in [
            ([], [], []),
            ([person], [0.3], ["person"]),
            ([person], [0.9], ["motorcycle"]),
            ([person, (0, 42, 16, 64, 85)], [0.9, 0.8], ["person", "person"]),
        ]:
            with self.subTest(expected=expected):
                model = predictions(cycle, car, *people)
                model.predict.return_value[0].boxes.conf = np.array([0.20, 0.22, *scores])
                detector = Detector("hibrido", scene, self.bg, model=model)
                boxes, _ = detector.detect(self.bg, 0)
                self.assertEqual(model.predict.call_args.kwargs["conf"], 0.18)
                self.assertEqual([item["label"] for item in boxes], expected)


if __name__ == "__main__":
    unittest.main()
