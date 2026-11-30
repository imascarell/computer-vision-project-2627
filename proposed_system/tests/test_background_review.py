import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np

from proposed_system.signaflow.background_review import _select_hidden_patch, review_reference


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
