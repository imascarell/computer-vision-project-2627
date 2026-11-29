"""Check the median using a small video created on the test machine."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from background import estimate_background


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


if __name__ == "__main__":
    unittest.main()
