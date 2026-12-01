import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np

from proposed_system.signaflow.background_review import (
    _select_hidden_patch,
    _variation_overlay,
    review_reference,
)


class BackgroundReviewTests(unittest.TestCase):
    def setUp(self):
        self.images = [np.full((24, 40, 3), i, np.uint8) for i in (10, 20, 30)]
        self.times = [0, 2, 4]
        self.regions = [
            {"name": "road", "polygon": [[2, 4], [16, 4], [16, 17]]},
            {"name": "sidewalk", "polygon": [[24, 4], [37, 4], [37, 22]]},
        ]
        self.result = (self.images[1], [], {"confirmed": True})
        self.compose = Mock(return_value=self.result)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.window = self.stack.enter_context(patch("proposed_system.signaflow.background_review.cv2.namedWindow"))
        self.show = self.stack.enter_context(patch("proposed_system.signaflow.background_review.cv2.imshow"))
        self.poll = self.stack.enter_context(patch("proposed_system.signaflow.background_review.cv2.waitKeyEx"))
        self.visible = self.stack.enter_context(
            patch("proposed_system.signaflow.background_review.cv2.getWindowProperty", return_value=1)
        )
        self.destroy = self.stack.enter_context(
            patch("proposed_system.signaflow.background_review.cv2.destroyWindow")
        )

    def review(self, keys):
        self.poll.side_effect = list(map(ord, keys))
        return review_reference(self.images, self.times, self.regions, self.images[0], self.compose)

    def test_accept_global(self):
        self.assertIs(self.review("\r"), self.result)
        self.compose.assert_called_once_with({})
        self.destroy.assert_called_once()

    def test_variation_shows_frequent_changes_and_leaves_static_pixels_untinted(self):
        reference = np.full((24, 40, 3), 50, np.uint8)
        reference[4:8, 4:8] = 160  # A parked object visible in every sample.
        samples = [reference.copy() for _ in range(4)]
        for sample in samples[:3]:
            sample[12:16, 20:24] = 190  # Repeated bright reflections.
        samples[0][12:16, 25:29] = 190
        for sample in samples:
            sample[12:16, 30:34] = 74  # Below the brightness threshold.

        overlay = _variation_overlay(samples, reference, 30)

        np.testing.assert_array_equal(overlay[6, 6], reference[6, 6])
        self.assertGreater(int(overlay[14, 22, 2]), int(overlay[14, 27, 2]))
        self.assertGreater(int(overlay[14, 27, 2]), int(reference[14, 27, 2]))
        np.testing.assert_array_equal(overlay[14, 32], reference[14, 32])

    def test_variation_switch_preserves_the_reference_accepted_for_counting(self):
        self.images[2][:] = 100
        self.assertIs(self.review("vvv\r"), self.result)
        previews = [call.args[1][:480] for call in self.show.call_args_list]
        np.testing.assert_array_equal(previews[0], previews[2])
        np.testing.assert_array_equal(previews[1], previews[3])
        self.assertFalse(np.array_equal(previews[0], previews[1]))
        self.compose.assert_called_once_with({})

    def test_select_nonconsecutive_frames_exclude_and_preview_before_accept(self):
        self.assertIs(self.review("r dd \rx\r"), self.result)
        self.compose.assert_called_once_with({"road": [0, 2], "sidewalk": None})
        # The composed background must be the final preview before acceptance.
        panel = self.show.call_args.args[1]
        self.assertEqual(panel[0, panel.shape[1] // 2, 0], 20)
        for image, value in zip(self.images, [10, 20, 30]):
            self.assertTrue(np.all(image == value))
        self.destroy.assert_called_once()

    def test_revise_and_restore_global(self):
        self.assertIs(self.review("r\r \rxrgg\r"), self.result)
        self.assertEqual(
            [call.args[0] for call in self.compose.call_args_list],
            [{"road": [0], "sidewalk": None}, {}],
        )

    def test_escape_or_window_close_cancel(self):
        with self.assertRaises(InterruptedError):
            self.review("r\x1b")
        self.visible.return_value = 0
        with self.assertRaises(InterruptedError):
            self.review("\r")
        self.compose.assert_not_called()
        self.assertEqual(self.destroy.call_count, 2)

    def test_mog2_preview_is_idempotent_and_can_be_undone(self):
        self.assertIs(self.review("ffu\r"), self.result)
        self.assertEqual(
            [call.args[0] for call in self.compose.call_args_list],
            [{"road": "mog2", "sidewalk": "mog2"}, {}],
        )

    def test_hidden_region_stays_excluded_after_automatic_preview(self):
        self.assertIs(self.review("rxgf\r"), self.result)
        self.assertEqual(
            [call.args[0] for call in self.compose.call_args_list],
            [{"road": None}, {"road": None, "sidewalk": "mog2"}],
        )

    def test_automatic_candidate_can_be_replaced_with_a_clear_sample(self):
        self.assertIs(self.review("frd \rf\r"), self.result)
        self.compose.assert_called_with({"road": [1], "sidewalk": "mog2"})

    def test_hidden_patch_uses_native_pixels_and_does_not_exclude_the_whole_road(self):
        with patch("proposed_system.signaflow.background_review.cv2.selectROI", return_value=(2, 4, 8, 6)):
            _, hidden, record = self.review("fh\r")
            self.assertEqual(hidden, [[[2, 4], [9, 4], [9, 9], [2, 9]]])
            self.assertEqual(record["excluded_patches"], hidden)
            large = np.zeros((960, 1920, 3), np.uint8)
            self.assertEqual(_select_hidden_patch(large), [[4, 8], [19, 8], [19, 19], [4, 19]])
            self.assertIs(self.review("hu\r"), self.result)

    def test_cancel_hidden_patch_keeps_the_preview(self):
        with patch("proposed_system.signaflow.background_review.cv2.selectROI", return_value=(0, 0, 0, 0)):
            self.assertIs(self.review("h\r"), self.result)


if __name__ == "__main__":
    unittest.main()
