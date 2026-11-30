"""Regression coverage for the original short Abbey Road crossing line (1920 × 1080)."""

import unittest

import cv2
import numpy as np

from proposed_system.signaflow.detectors import Detector
from proposed_system.signaflow.tracking import Tracker


def box(x, y):
    return (x - 15, y - 35, 30, 70)


def crossings(events):
    return [(e["direction"], e["track_id"]) for e in events if e["event_type"] == "crossing"]


class AbbeyCountingTests(unittest.TestCase):
    def setUp(self):
        # Keep testing old saved scenes after the live profile moves to a road divider.
        self.config = {
            "size": [1920, 1080],
            "roi": [
                [482, 251],
                [825, 193],
                [1320, 200],
                [1512, 257],
                [1515, 552],
                [1284, 576],
                [1228, 539],
                [695, 496],
                [480, 489],
            ],
            "lines": [
                {
                    "name": "paso",
                    "points": [[998, 226], [968, 466]],
                    "hysteresis_px": 12,
                    "directions": ["derecha_a_izquierda", "izquierda_a_derecha"],
                }
            ],
            "tracking": {
                "kalman": True,
                "max_distance_px": 76,
                "max_gap_distance_px": 105,
                "max_gap_s": 0.7,
                "confirm_frames": 2,
                "confirm_s": 0.10,
            },
            "detector": {
                "min_area": 250,
                "max_area": 17200,
                "min_aspect": 0.15,
                "max_aspect": 0.94,
                "min_height": 32,
                "open_size": 3,
                "close_size": 5,
            },
        }
        self.tracker = Tracker(self.config)

    def follow(self, samples, *, tracker=None):
        tracker = tracker or self.tracker
        events = []
        for frame, (stamp, centres) in enumerate(samples):
            _, observed = tracker.update([box(x, y) for x, y in centres], stamp, frame)
            events.extend(observed)
        return crossings(events)

    def test_background_detects_and_counts_both_margins(self):
        # Both margins are measured on the original short segment.
        # Exercise the actual subtraction, silhouette detection and counting chain.
        background = np.full((1080, 1920, 3), 45, np.uint8)
        for y, reverse in [(245, False), (445, True)]:
            with self.subTest(y=y):
                detector = Detector("fondo", self.config, background)
                tracker = Tracker(self.config, method="fondo")
                self.assertEqual(tracker.line_visibility, {"paso": "full"})
                events = []
                xs = list(range(880, 1100, 18))
                for i, x in enumerate(reversed(xs) if reverse else xs):
                    frame = background.copy()
                    left, top, width, height = box(x, y)
                    cv2.rectangle(
                        frame, (left, top), (left + width - 1, top + height - 1), (230,) * 3, -1
                    )
                    detections, _ = detector.detect(frame, i / 10)
                    _, observed = tracker.update([d["box"] for d in detections], i / 10, i)
                    events.extend(observed)
                direction = "derecha_a_izquierda" if reverse else "izquierda_a_derecha"
                self.assertEqual(crossings(events), [(direction, 1)])

    def test_distant_crossing_and_parallel_walk_do_not_count(self):
        # These paths cross the extension of the line beyond its endpoints.
        for y in (210, 492):
            with self.subTest(y=y):
                samples = [(i / 10, [(x, y)]) for i, x in enumerate(range(870, 1100, 18))]
                self.assertEqual(self.follow(samples, tracker=Tracker(self.config)), [])
        parallel = [(i / 10, [(925, y)]) for i, y in enumerate(range(260, 480, 10))]
        self.assertEqual(self.follow(parallel), [])

    def test_pause_and_jitter_inside_band_add_no_duplicate(self):
        xs = [930, 944, 959, 972, 982, 985, 981, 987, 982, 999, 1014, 1030, 1030]
        samples = [(i / 10, [(x, 350)]) for i, x in enumerate(xs)]
        self.assertEqual(self.follow(samples), [("izquierda_a_derecha", 1)])

    def test_two_people_walking_opposite_ways_keep_ids_after_brief_occlusion(self):
        positions = [
            (928, 1038),
            (940, 1026),
            (952, 1014),
            (964, 1002),
            (),
            (),
            (1000, 966),
            (1012, 954),
            (1024, 942),
            (1036, 930),
        ]
        samples = [(i / 10, [(x, 350) for x in xs]) for i, xs in enumerate(positions)]
        self.assertCountEqual(
            self.follow(samples), [("izquierda_a_derecha", 1), ("derecha_a_izquierda", 2)]
        )

    def test_fast_walk_after_gap_requires_consistent_new_observations(self):
        approach = [(i / 10, [(840 + 16 * i, 350)]) for i in range(8)]
        gap = [(i / 10, []) for i in range(8, 13)]
        # A predicted displacement of 96 pixels over 0.6 s can recover the original ID.
        # A new pedestrian 32 pixels below that prediction must start a separate track.
        for y, expected in [(350, [("izquierda_a_derecha", 1)]), (382, [])]:
            with self.subTest(y=y):
                exit_samples = [(1.3, [(1048, y)]), (1.4, [(1064, y)]), (1.5, [(1080, y)])]
                self.assertEqual(
                    self.follow(approach + gap + exit_samples, tracker=Tracker(self.config)),
                    expected,
                )
        self.assertEqual(self.follow(approach + gap), [])
