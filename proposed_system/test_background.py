"""Check the median using a small video created on the test machine."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from background import estimate_background, regional_background


class BackgroundTests(unittest.TestCase):
    def test_moving_patch_disappears_and_fixed_feature_stays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 2, (96, 64))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(12):
                    frame = np.full((64, 96, 3), 40, np.uint8)
                    frame[8:24, 8:24] = 200
                    x = 8 + 32 * (index // 4)
                    frame[40:56, x : x + 16] = 200
                    writer.write(frame)
            finally:
                writer.release()
            result = estimate_background(path)
        self.assertAlmostEqual(result[16, 16].mean(), 200, delta=5)
        for x in (16, 48, 80):
            self.assertAlmostEqual(result[48, x].mean(), 40, delta=5)

    def test_each_side_of_the_road_can_use_a_different_clear_interval(self):
        frames = [np.full((30, 50, 3), 40, np.uint8) for _ in range(5)]
        for index, frame in enumerate(frames):
            if index < 4:
                frame[5:15, 4:14] = 200
            if index > 0:
                frame[5:15, 34:44] = 200
        times = [0, 2, 4, 6, 8]
        self.assertEqual(regional_background(times, frames, [])[10, 10, 0], 200)
        regions = [(4, 5, 10, 10, 8, 10), (34, 5, 10, 10, 0, 2)]
        np.testing.assert_array_equal(regional_background(times, frames, regions), 40)

    def test_empty_interval_needs_a_different_selection(self):
        frame = np.zeros((30, 50, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "no samples"):
            regional_background([0, 2], [frame, frame], [(4, 5, 10, 10, 0.5, 1)])


if __name__ == "__main__":
    unittest.main()
