"""Crossings on the Abbey Road lane divider, using independent ground positions."""

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from proposed_system.signaflow.detectors import Detector, pedestrian_boxes
from proposed_system.signaflow.tracking import Tracker


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "abbey_road.json"


def pedestrian(x, foot_y):
    return x - 14, foot_y - 81, 28, 82


class LaneAxisTests(unittest.TestCase):
    def setUp(self):
        self.scene = json.loads(CONFIG.read_text(encoding="utf-8"))

    def follow(self, observations):
        tracker = Tracker(self.scene)
        events = []
        for index, boxes in enumerate(observations):
            _, observed = tracker.update(boxes, index / 10, index)
            for event in observed:
                if event["event_type"] == "crossing":
                    events.append((event["direction"], event["track_id"]))
        return events

    def test_mask_and_counter_work_before_at_and_after_the_stripes(self):
        reference = np.full((1080, 1920, 3), 40, np.uint8)
        # Ground points read from the centre markings in the supplied camera view.
        for centre_x, foot_y in ((1190, 333), (1010, 415), (640, 584)):
            for step, direction in ((1, "left_to_right"), (-1, "right_to_left")):
                with self.subTest(centre=centre_x, direction=direction):
                    detector = Detector("background", self.scene, reference)
                    sequence = []
                    for index, offset in enumerate(range(-100, 101, 20)):
                        frame = reference.copy()
                        x, y, w, h = pedestrian(centre_x + step * offset, foot_y)
                        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (230,) * 3, -1)
                        detections, _ = detector.detect(frame, index / 10)
                        sequence.append(pedestrian_boxes(detections))
                    self.assertEqual(self.follow(sequence), [(direction, 1)])

    def test_two_neighbours_keep_separate_counts_when_both_are_observed(self):
        frames = [[pedestrian(x, 510), pedestrian(x + 34, 513)] for x in range(655, 971, 12)]
        self.assertCountEqual(self.follow(frames), [("left_to_right", 1), ("left_to_right", 2)])

    def test_feet_can_cross_before_the_centre_of_a_tall_box(self):
        frames = [[pedestrian(x, 510)] for x in range(695, 900, 12)]
        self.assertEqual(self.follow(frames), [("left_to_right", 1)])

    def test_walking_along_the_road_or_turning_back_before_the_axis(self):
        along_road = [[pedestrian(x, round(873 - 0.456 * x) - 40)] for x in range(950, 550, -10)]
        approach = list(range(660, 808, 12))
        u_turn = [[pedestrian(x, 510)] for x in approach + approach[::-1]]
        self.assertEqual(self.follow(along_road), [])
        self.assertEqual(self.follow(u_turn), [])

    def test_small_reversals_after_crossing_do_not_add_a_second_event(self):
        xs = list(range(675, 940, 15)) + [922, 908, 895, 902, 914, 924]
        self.assertEqual(self.follow([[pedestrian(x, 510)] for x in xs]), [("left_to_right", 1)])

    def test_track_intersecting_only_the_pole_does_not_count(self):
        frames = [[pedestrian(x, 741)] for x in range(195, 435, 12)]
        self.assertEqual(Tracker(self.scene).line_visibility, {"lane_divider": "partial"})
        self.assertEqual(self.follow(frames), [])

    def test_crossing_the_continuation_past_the_distant_endpoint_does_not_count(self):
        frames = [[pedestrian(x, 240)] for x in range(1270, 1490, 10)]
        self.assertEqual(self.follow(frames), [])


if __name__ == "__main__":
    unittest.main()
