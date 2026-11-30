import json
import unittest

import numpy as np

from proposed_system.signaflow.background import temporal_median
from proposed_system.signaflow.live_background import collect_samples, compose_reference


SIZE = (48, 36)
STATIC = {"static_regions": [[[0, 0], [47, 0], [47, 10], [0, 10]]]}


def frame(value=80):
    return np.full((SIZE[1], SIZE[0], 3), value, np.uint8)


class CollectTests(unittest.TestCase):
    def test_sampling_is_relative_native_and_owns_images(self):
        shared = frame()
        observed = []

        def stream():
            for i, timestamp in enumerate([17, 17.2, 19, 19.2, 21.3, 23]):
                shared[:] = i
                yield shared, timestamp, False

        def progress(image, t, index):
            observed.append((int(image[0, 0, 0]), t, index))

        times, images, metadata = collect_samples(stream(), SIZE, 6, 2, progress)
        np.testing.assert_allclose(times, [0, 2, 4.3])
        self.assertEqual([int(image[0, 0, 0]) for image in images], [0, 2, 4])
        self.assertEqual(observed, list(zip([0, 2, 4], times, range(3))))
        self.assertEqual(metadata["first_source_time_s"], 17)
        self.assertEqual(metadata["sample_count"], 3)
        json.dumps(metadata)

    def test_callback_can_cancel_on_first_frame(self):
        def cancel(*args):
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            collect_samples([(frame(), 9, False)], SIZE, 180, 2, cancel)

    def test_gap_requires_compatible_static_region(self):
        original = frame()
        different_traffic = frame(220)
        different_traffic[:12] = original[:12]
        data = [(original, 0, False)] + [(different_traffic, i, i == 1) for i in range(1, 5)]
        times, _, record = collect_samples(data, SIZE, 4, 1, scene_config=STATIC)
        self.assertEqual(times, [0, 1, 2, 3])
        self.assertEqual(record["discontinuities_s"], [1])
        with self.assertRaisesRegex(ValueError, "Stream gap"):
            collect_samples(data, SIZE, 4, 1)
        data[1] = (frame(10), 1, True)
        with self.assertRaisesRegex(ValueError, "exposure"):
            collect_samples(data, SIZE, 4, 1, scene_config=STATIC)

    def test_exposure_change_without_gap_is_discarded_or_stops(self):
        transient = [(frame(180 if i == 1 else 80), i, False) for i in range(6)]
        times, _, record = collect_samples(transient, SIZE, 5, 1, scene_config=STATIC)
        self.assertEqual(times, [0, 2, 3, 4])
        self.assertEqual(record["rejected_samples"], [{"time_s": 1, "reason": "exposicion"}])
        sustained = [(frame(180 if i >= 1 else 80), i, False) for i in range(6)]
        with self.assertRaisesRegex(ValueError, "exposure"):
            collect_samples(sustained, SIZE, 5, 1, scene_config=STATIC)

    def test_capacity_early_termination_and_resolution(self):
        with self.assertRaisesRegex(ValueError, "172 samples"):
            collect_samples([], (1920, 1080), 173, 1)
        with self.assertRaisesRegex(ValueError, "ended"):
            collect_samples([(frame(), 0, False)], SIZE, 3, 1)
        with self.assertRaisesRegex(ValueError, "resolution"):
            collect_samples([(frame(), 0, False)], (99, 36), 3, 1)


class ComposeTests(unittest.TestCase):
    def test_mog2_recovers_late_revealed_pavement_but_preserves_unseen_surface(self):
        samples = [frame(30) for _ in range(19)]
        for index, sample in enumerate(samples):
            if index < 12 or index == 18:
                sample[16:28, 4:14] = 220
            sample[16:28, 22:32] = 140  # A stationary object throughout calibration.
        polygon = [[1, 12], [40, 12], [40, 30], [1, 30]]
        regions = [{"name": "road", "polygon": polygon}]
        simple = temporal_median(samples)
        candidate, hidden, record = compose_reference(
            samples, range(19), regions, {"road": "mog2"}, simple=simple
        )
        self.assertEqual(simple[18, 8, 0], 220)
        self.assertEqual(candidate[18, 8, 0], 30)
        self.assertEqual(candidate[18, 25, 0], 140)
        self.assertEqual(record["regions"][0]["method"], "mog2_candidate")
        self.assertEqual(hidden, [])
        _, hidden, record = compose_reference(samples, range(19), regions, {"road": None})
        self.assertEqual(hidden, [polygon])
        self.assertEqual(record["regions"][0]["method"], "unobservable")

    def test_recovers_two_zones_clear_at_different_times(self):
        samples = [frame(30) for _ in range(5)]
        for i, sample in enumerate(samples):
            if i != 1:
                sample[16:30, 3:16] = 230
            if i not in (2, 4):
                sample[16:30, 30:43] = 130
        regions = [
            {"name": "left", "polygon": [[3, 16], [15, 16], [3, 29]]},
            {"name": "right", "polygon": [[30, 16], [42, 16], [42, 29], [30, 29]]},
        ]
        simple = temporal_median(samples)
        repaired, unavailable, record = compose_reference(
            samples, [0, 2, 4, 6, 8], regions, {"left": [1], "right": [4, 2]}, simple=simple
        )
        self.assertEqual((int(simple[18, 5, 0]), int(simple[18, 36, 0])), (230, 130))
        self.assertEqual((int(repaired[18, 5, 0]), int(repaired[18, 36, 0])), (30, 30))
        self.assertEqual(repaired[29, 15, 0], 230)  # Outside the selected triangle.
        self.assertEqual(unavailable, [])
        self.assertEqual(record["regions"][1]["sample_times_s"], [4, 8])
        json.dumps(record)

    def test_unseen_surface_and_unreviewed_global_are_distinct(self):
        polygon = [[5, 5], [15, 5], [15, 9]]
        regions = [{"name": name, "polygon": polygon} for name in ("background", "hidden")]
        samples = [frame(15), frame(25), frame(35)]
        ref, unavailable, record = compose_reference(samples, [0, 1, 2], regions, {"hidden": None})
        np.testing.assert_array_equal(ref, samples[1])
        self.assertEqual(unavailable, [polygon])
        self.assertEqual([r["method"] for r in record["regions"]], ["global_median", "unobservable"])

    def test_invalid_selection_never_supplies_an_empty_zone(self):
        regions = [{"name": "road", "polygon": [[0, 0], [10, 10], [0, 10]]}]
        for selection in ({"road": []}, {"road": [1]}, {"road": [False]}, {"other": [0]}):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                compose_reference([frame()], [0], regions, selection)


if __name__ == "__main__":
    unittest.main()
