"""Counting geometry and tracking with known observations."""

import unittest

from proposed_system.signaflow.tracking import Tracker


def scene(**tracking):
    return {
        "lines": [
            {"name": "gate", "points": [[50, 75], [50, 25]], "directions": ["outbound", "inbound"]}
        ],
        "zones": [],
        "tracking": {
            "max_distance_px": 60,
            "max_gap_s": 0.55,
            "hysteresis_px": 3,
            "confirm_frames": 2,
            "confirm_s": 0.05,
            **tracking,
        },
    }


def box(x, y=50):
    return x - 3, y - 5, 6, 10


def follow(tracker, points):
    events = []
    for frame, point in enumerate(points):
        boxes = [] if point is None else [box(*point)]
        _, output = tracker.update(boxes, frame / 10, frame)
        events.extend(output)
    return events


class VisibilityTests(unittest.TestCase):
    def test_line_beyond_frame_is_clipped_for_counting(self):
        cfg = scene()
        cfg["size"] = [100, 100]
        cfg["lines"][0]["points"] = [[50, 120], [50, -20]]
        tracker = Tracker(cfg, method="background")
        self.assertEqual(tracker.line_visibility, {"gate": "partial"})
        path = [30, 40, 48, 55, 65]
        self.assertEqual(moves(follow(tracker, [(x, 10) for x in path])), ["outbound"])
        self.assertEqual(moves(follow(Tracker(cfg), [(x, -10) for x in path])), [])

    def test_partial_segment_only_counts_crossings_on_observable_pixels(self):
        cfg = scene()
        cfg["size"] = [110, 100]
        cfg["unobservable"] = [[[44, 41], [56, 41], [56, 59], [44, 59]]]
        for y, expected in [(35, ["outbound"]), (50, [])]:
            with self.subTest(y=y):
                t = Tracker(cfg, method="fondo")
                self.assertEqual(t.line_visibility, {"gate": "partial"})
                points = [(22, y), (28, y), None, None, (66, y), (72, y)]
                self.assertEqual(moves(follow(t, points)), expected)
        for mode in ["mog2", "yolo"]:
            self.assertEqual(Tracker(cfg, method=mode).line_visibility, {"gate": "full"})

    def test_crossing_collinear_with_occluded_or_visible_part(self):
        cfg = scene()
        cfg["size"] = [110, 100]
        cfg["exclude"] = [[[40, 41], [58, 41], [58, 59], [40, 59]]]
        for y, expected in [(58, []), (64, ["outbound"])]:
            with self.subTest(y=y):
                t = Tracker(cfg, method="yolo")
                points = [(32, 43), (38, 43), (50, 43), (50, y), (65, y), (70, y)]
                self.assertEqual(moves(follow(t, points)), expected)

    def test_segments_outside_roi_or_inside_exclusion_are_unobservable(self):
        cfg = scene()
        cfg["size"] = [110, 100]
        for field, right in [("exclude", 74), ("roi", 35)]:
            with self.subTest(field=field):
                polygon = [[0, 0], [right, 0], [right, 99], [0, 99]]
                t = Tracker({**cfg, field: polygon if field == "roi" else [polygon]}, method="yolo")
                self.assertEqual(t.line_visibility, {"gate": "none"})


def moves(events):
    return [e["direction"] for e in events if e["event_type"] == "crossing"]


class GeometryTests(unittest.TestCase):
    def test_ground_line_uses_feet_and_keeps_centroids_for_association(self):
        path = [(x, 23) for x in (30, 40, 48, 55, 65)]
        self.assertEqual(moves(follow(Tracker(scene()), path)), [])
        tracker = Tracker(scene(line_anchor="feet"))
        self.assertEqual(moves(follow(tracker, path)), ["outbound"])
        tracks, _ = tracker.update([box(69, 23)], 0.5, 5)
        self.assertEqual(
            (tracks[0].id, tracks[0].centre, tracks[0].trail[-1]), (1, (69, 23), (69, 27))
        )

    def test_forward_and_real_return(self):
        xs = [30, 35, 48, 51, 55, 60, 60, 49, 45, 42, 35]
        events = follow(Tracker(scene()), [(x, 50) for x in xs])
        self.assertEqual(moves(events), ["outbound", "inbound"])
        self.assertEqual([e["frame"] for e in events], [5, 9])
        self.assertEqual({e["track_id"] for e in events}, {1})
        self.assertEqual(
            set(events[0]),
            {"time_s", "frame", "track_id", "event_type", "line_or_zone", "direction"},
        )

    def test_reverse(self):
        self.assertEqual(
            moves(follow(Tracker(scene()), [(x, 50) for x in (70, 65, 50, 45, 40)])), ["inbound"]
        )

    def test_initial_appearance_and_hysteresis(self):
        # The first two observations lie inside the band. A brief excursion
        # on the other side is insufficient to confirm a crossing.
        xs = [50, 51, 54, 56, 51, 49, 52, 48, 44, 49, 51, 56, 56]
        self.assertEqual(moves(follow(Tracker(scene()), [(x, 50) for x in xs])), [])

    def test_outside_finite_segment(self):
        xs = [30, 40, 48, 55, 65]
        self.assertEqual(moves(follow(Tracker(scene()), [(x, 10) for x in xs])), [])

    def test_uses_observed_polyline_not_chord(self):
        # The path goes around the endpoint between confirmed sides.
        points = [(35, 50), (38, 50), (48, 50), (49, 15), (51, 15), (52, 50), (58, 50), (60, 50)]
        self.assertEqual(moves(follow(Tracker(scene()), points)), [])

    def test_line_touch_then_cross_outside_does_not_count(self):
        points = [(30, 50), (35, 50), (50, 50), (49, 50), (49, 15), (51, 15), (55, 50), (60, 50)]
        self.assertEqual(moves(follow(Tracker(scene()), points)), [])

    def test_intersection_at_endpoint_and_pause_on_line(self):
        points = [(30, 25), (35, 25), (50, 25), (50, 25), (60, 25), (70, 25)]
        self.assertEqual(moves(follow(Tracker(scene()), points)), ["outbound"])

    def test_short_occlusion_requires_actual_observations(self):
        points = [(30, 50), (35, 50), None, None, (58, 50), None, (62, 50), (65, 50)]
        events = follow(Tracker(scene()), points)
        self.assertEqual(moves(events), ["outbound"])
        self.assertEqual((events[0]["frame"], events[0]["track_id"]), (7, 1))

    def test_mutual_occlusion_kalman_compared_with_centroid(self):
        # Two people cross in opposite directions. No box is visible when they meet.
        # Each tuple lists the two centres in ground-truth identity order.
        pairs = [
            (20, 80),
            (27, 73),
            (34, 66),
            (41, 59),
            (),
            (55, 45),
            (62, 38),
            (69, 31),
            (76, 24),
        ]
        for kalman in (False, True):
            with self.subTest(kalman=kalman):
                tracker = Tracker(scene(kalman=kalman))
                events = []
                for i, positions in enumerate(pairs):
                    tracks, evidence = tracker.update([box(x) for x in positions], i / 10, i)
                    if not positions:
                        self.assertEqual((tracks, evidence), ([], []))
                    events.extend(evidence)
                self.assertEqual([t.id for t in tracks], [1, 2] if kalman else [2, 1])
                if kalman:
                    self.assertEqual(
                        [(e["direction"], e["track_id"], e["frame"]) for e in events],
                        [("outbound", 1, 6), ("inbound", 2, 6)],
                    )
                else:
                    self.assertEqual(events, [])

    def test_kalman_uses_elapsed_seconds_when_delivery_slows(self):
        tracker = Tracker(scene(kalman=True))
        samples = [(0.0, 20), (0.1, 24), (0.2, 28), (0.3, 32), (0.4, 36), (0.9, 56), (1.0, 60)]
        # The gap before 0.9 s lasts half a second. A fixed step of 0.1 s
        # would swap the identities at the crossing.
        events = []
        for index, (stamp, x) in enumerate(samples):
            tracks, observed = tracker.update([box(x), box(100 - x)], stamp, index)
            events.extend(observed)
        self.assertEqual([track.id for track in tracks], [1, 2])
        self.assertEqual(moves(events), ["outbound", "inbound"])

    def test_kalman_alone_never_appears_in_trail_or_counts(self):
        tracker = Tracker(scene(kalman=True))
        for i, x in enumerate((20, 27, 34, 41)):
            visible, events = tracker.update([box(x)], i / 10, i)
        last = visible[0]
        trail = list(last.trail)
        # At 70 px/s the unobserved prediction passes the line during this gap.
        for i, stamp in enumerate((0.34, 0.42, 0.57, 0.75, 0.9), start=4):
            self.assertEqual(tracker.update([], stamp, i), ([], []))
        self.assertEqual(last.centre, (41, 50))
        self.assertEqual(list(last.trail), trail)
        self.assertEqual(last.last_seen, 0.3)

    def test_kalman_keeps_observed_distance_gate(self):
        tracker = Tracker(scene(kalman=True, max_distance_px=13, max_gap_s=1))
        for i, x in enumerate((12, 19, 26, 33)):
            track, _ = tracker.update([box(x)], i / 10, i)
        self.assertEqual(track[0].id, 1)
        # The prediction reaches x=54, but the new detection is 21 pixels
        # from the last measurement with a 13-pixel gate.
        visible, events = tracker.update([box(54)], 0.6, 4)
        self.assertEqual((visible[0].id, events), (2, []))

    def test_lost_id_cannot_complete_crossing(self):
        points = [(30, 50), (38, 50)] + [None] * 7 + [(62, 50), (70, 50)]
        self.assertEqual(moves(follow(Tracker(scene()), points)), [])

    def test_visible_person_keeps_id_outside_area_and_counts_after_returning(self):
        config = scene()
        config["zones"] = [
            {"name": "west", "role": "sidewalk", "points": [[0, 0], [40, 0], [40, 99], [0, 99]]},
            {"name": "east", "role": "sidewalk", "points": [[60, 0], [99, 0], [99, 99], [60, 99]]},
        ]
        tracker = Tracker(config)
        # The person stays in view while going around the counting area. Only the
        # subsequent return across the line should produce a crossing.
        xs = [30, 34, 38, 45, 51, 56, 60, 64, 67, 70, 72, 70, 62, 55, 45, 39]
        events = []
        for i, x in enumerate(xs):
            eligible = i < 2 or i >= 10
            person = {"label": "person", "box": box(x), "trackable": eligible}
            visible, observed = tracker.update_detections([person], i / 10, i)
            self.assertEqual([track.id for track in visible], [1])
            if i <= 11:
                self.assertEqual(observed, [])
            events.extend(observed)
        self.assertEqual(moves(events), ["inbound"])
        self.assertFalse(any(e["event_type"] == "sidewalk_trip" for e in events))

    def test_only_people_can_keep_an_id_outside_the_counting_area(self):
        detections = [
            {"label": "person", "box": box(10), "trackable": False},
            {"label": "rider", "box": box(20)},
            {"label": "candidate", "box": box(30), "trackable": False},
            {"label": "candidate", "box": box(40), "trackable": True},
            {"label": "car", "box": box(50)},
        ]
        tracks, events = Tracker(scene()).update_detections(detections, 0.0, 0)
        self.assertEqual([track.box for track in tracks], [box(10), box(40)])
        self.assertEqual(events, [])

    def test_reset_keeps_ids_unique_and_prevents_crossing(self):
        tracker = Tracker(scene())
        follow(tracker, [(30, 50), (35, 50)])
        tracker.reset()
        visible, events = tracker.update([box(60)], 0.2, 2)
        self.assertEqual([t.id for t in visible], [2])
        self.assertFalse(events)
        self.assertFalse(tracker.update([box(65)], 0.3, 3)[1])

    def test_two_objects_and_gate(self):
        tracker = Tracker(scene(max_distance_px=15))
        a, _ = tracker.update([box(10), box(80)], 0.0, 0)
        b, _ = tracker.update([box(79), box(9), box(50)], 0.1, 1)
        self.assertEqual([t.id for t in a], [1, 2])
        self.assertEqual([t.id for t in b], [2, 1, 3])
        c, _ = tracker.update([box(10), box(12)], 0.2, 2)
        self.assertEqual(len({t.id for t in c}), 2)

    def test_sidewalk_trip_and_waiting_state(self):
        config = scene(wait_s=0.4, motion_window_s=0.4, motion_px=4)
        config["zones"] = [
            {"name": name, "role": role, "points": [[a, 0], [b, 0], [b, 90], [a, 90]]}
            for name, role, a, b in [
                ("west", "sidewalk", 0, 30),
                ("road", "crossing", 31, 69),
                ("east", "sidewalk", 70, 100),
            ]
        ]
        tracker = Tracker(config)
        events, states = [], []
        for i, x in enumerate([20] * 6 + [25, 32, 38, 48, 56, 63, 72, 78] + [78] * 7):
            tracks, observed = tracker.update([box(x)], i / 10, i)
            states.append(tracks[0].state)
            events.extend(observed)
        self.assertEqual(states[5], "waiting")
        self.assertIn("moving", states)
        self.assertIn("crossing", states)
        self.assertEqual(states[-1], "waiting")
        self.assertEqual(
            [(e["event_type"], e["line_or_zone"]) for e in events],
            [
                ("zone_exit", "west"),
                ("zone_enter", "road"),
                ("crossing", "gate"),
                ("zone_exit", "road"),
                ("zone_enter", "east"),
                ("sidewalk_trip", "west->east"),
            ],
        )

    def test_stationary_object_and_no_observation(self):
        self.assertEqual(follow(Tracker(scene()), [None] * 4 + [(49, 50)] * 30), [])


if __name__ == "__main__":
    unittest.main()
