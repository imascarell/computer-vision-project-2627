"""Exercise silhouette counting with known positions and a locally generated clip."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from crossing import CrossingCounter, count_video


class CrossingTests(unittest.TestCase):
    def test_two_candidates_cross_and_a_third_passes_outside_the_line(self):
        counter = CrossingCounter((60, 85, 60, 10))
        for x in range(30, 96, 5):
            counter.update([(x, 22), (125 - x, 55), (x, 100)])
        self.assertEqual(counter.totals, {"negative_to_positive": 1, "positive_to_negative": 1})

    def test_one_frame_on_the_other_side_does_not_add_two_crossings(self):
        counter = CrossingCounter((60, 85, 60, 10))
        for x in (45, 47, 68, 48, 46):
            counter.update([(x, 50)])
        self.assertEqual(counter.totals, {"negative_to_positive": 0, "positive_to_negative": 0})

    def test_two_confirmed_sides_allow_an_outward_and_a_return_crossing(self):
        counter = CrossingCounter((60, 85, 60, 10))
        for x in (40, 48, 59, 68, 73, 75, 60, 51, 44):
            counter.update([(x, 50)])
        self.assertEqual(counter.totals, {"negative_to_positive": 1, "positive_to_negative": 1})

    def test_crossing_point_uses_first_observation_before_confirmation(self):
        counter = CrossingCounter((60, 85, 60, 10))
        for point in ((42, 84), (52, 84), (68, 84), (74, 100)):
            counter.update([point])
        self.assertEqual(counter.totals, {"negative_to_positive": 1, "positive_to_negative": 0})

    def test_foreground_pixels_produce_one_crossing_in_the_video(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "walk.avi"
            background = Path(directory) / "background.png"
            reference = np.full((90, 128, 3), 40, np.uint8)
            self.assertTrue(cv2.imwrite(str(background), reference))
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (128, 90))
            self.assertTrue(writer.isOpened())
            try:
                for x in range(24, 96, 4):
                    frame = reference.copy()
                    frame[25:55, x : x + 12] = 200
                    writer.write(frame)
            finally:
                writer.release()
            totals = count_video(video, background, (60, 85, 60, 10), show=False)
        self.assertEqual(totals, {"negative_to_positive": 1, "positive_to_negative": 0})


if __name__ == "__main__":
    unittest.main()
