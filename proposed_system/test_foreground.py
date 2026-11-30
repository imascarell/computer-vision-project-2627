"""Check which changes survive foreground mask cleanup."""

from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np

from foreground import foreground_mask, main


class ForegroundTests(unittest.TestCase):
    def test_mask_removes_noise_and_keeps_the_moving_patch(self):
        reference = np.full((36, 50, 3), 40, np.uint8)
        frame = reference.copy()
        frame[4, 4] = 230
        frame[10:26, 20:30] = 230
        mask = foreground_mask(frame, reference)
        self.assertEqual(np.count_nonzero(mask), 16 * 10)
        self.assertEqual(mask[17, 25], 255)
        self.assertEqual(mask[4, 4], 0)
        self.assertEqual(np.count_nonzero(foreground_mask(reference, reference)), 0)

    def test_fills_a_small_hole_and_preserves_the_gap_between_people(self):
        reference = np.zeros((40, 50, 3), np.uint8)
        frame = reference.copy()
        frame[8:32, 10:20] = 200
        frame[8:32, 26:36] = 200
        frame[18:20, 14:16] = 0
        mask = foreground_mask(frame, reference)
        self.assertTrue(np.all(mask[18:20, 14:16] == 255))
        self.assertTrue(np.all(mask[8:32, 20:26] == 0))
        self.assertEqual(np.count_nonzero(mask), 2 * 24 * 10)


    def test_cli_passes_threshold_to_motion_mask(self):
        argv = ["foreground.py", "scene.mp4", "--background", "reference.png"]
        for options, expected in [([], 30), (["--threshold", "45"], 45)]:
            with self.subTest(options=options), patch("sys.argv", argv + options), patch(
                "foreground.show_changes"
            ) as show:
                main()
                show.assert_called_once_with("scene.mp4", "reference.png", None, threshold=expected)

    def test_cli_rejects_out_of_range_threshold(self):
        args = ["foreground.py", "scene.mp4", "--background", "reference.png"]
        with patch("sys.argv", args + ["--threshold", "256"]), redirect_stderr(StringIO()) as errors:
            with self.assertRaises(SystemExit) as caught:
                main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--threshold must be between 0 and 255", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
