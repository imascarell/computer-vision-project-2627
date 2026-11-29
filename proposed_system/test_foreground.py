"""Foreground masks distinguish broad changes from isolated pixel noise."""

import unittest

import numpy as np

from foreground import foreground_mask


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


if __name__ == "__main__":
    unittest.main()
