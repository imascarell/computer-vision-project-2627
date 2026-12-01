import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from proposed_system.signaflow.analysis import run_flow_analysis


class PrimaryLiveBackgroundTests(unittest.TestCase):
    def setUp(self):
        self.base = np.zeros((60, 90, 3), np.uint8)
        self.acera = [[1, 18], [20, 18], [20, 46], [1, 46]]
        self.tapado = [[68, 12], [89, 12], [89, 48], [68, 48]]
        self.scene = {
            "size": [90, 60],
            "lines": [{"name": "paso", "points": [[40, 55], [40, 8]]}],
            "background": {
                "live": {
                    "seconds": 3,
                    "sample_seconds": 1,
                    "regions": [
                        {"name": "acera", "polygon": self.acera},
                        {"name": "tapado", "polygon": self.tapado},
                    ],
                }
            },
            "static_regions": [[[0, 0], [89, 0], [89, 10], [0, 10]]],
        }

    def source(self, *args, **kwargs):
        self.assertIsNone(kwargs["max_frames"])
        for i in range(4):
            frame = self.base.copy()
            if i < 2:
                frame[20:44, 5:15] = 220
            yield frame, 5.0 + i, False
        for i, x in enumerate([12, 18, 28, 44, 56, 63, 75]):
            frame = self.base.copy()
            cv2.rectangle(frame, (x - 5, 20), (x + 5, 42), (220, 220, 220), -1)
            frame[16:40, 75:85] = 220
            yield frame, 8.1 + i / 10, False

    def test_reviewed_reference_counts_only_subsequent_frames(self):
        self.scene.setdefault("detector", {})["diff_threshold"] = 35

        def inspect(samples, times, regions, simple, compose, *, change_threshold):
            self.assertEqual(change_threshold, 35)
            self.assertEqual(times, [0, 1, 2])
            self.assertEqual(simple[30, 10, 0], 220)
            reference, hidden, record = compose({"acera": [2], "tapado": None})
            self.assertEqual(reference[30, 10, 0], 0)
            self.assertEqual(hidden, [self.tapado])
            return reference, hidden, record

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=self.source) as stream,
            patch("proposed_system.signaflow.background_review.review_reference", side_effect=inspect),
            patch.object(cv2, "imshow"),
            patch.object(cv2, "waitKey", return_value=-1),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyWindow"),
            patch.object(cv2, "destroyAllWindows"),
        ):
            result = run_flow_analysis(
                "stream", self.scene, folder, live=True, max_frames=6, show=True
            )
            stream.assert_called_once()
            self.assertEqual(result["method"], "fondo")
            self.assertEqual(result["frames"], 6)
            self.assertAlmostEqual(result["duration_s"], 0.5)
            self.assertEqual(result["box_observations"], {"candidate": 6})
            self.assertEqual(sum(e["count"] for e in result["crossings"]), 1)
            self.assertNotIn("unobservable", self.scene)
            self.assertEqual(
                sorted(p.name for p in Path(folder).iterdir()),
                ["eventos.csv", "intervalos.csv", "resumen.json"],
            )
            with (Path(folder) / "eventos.csv").open() as file:
                events = list(csv.DictReader(file))
            self.assertEqual(len(events), 1)
            self.assertLess(float(events[0]["time_s"]), 0.6)
            self.assertTrue(result["background_preparation"]["reviewed"])

    def test_headless_uses_global_median_without_marking_as_reviewed(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=self.source),
            patch("proposed_system.signaflow.background_review.review_reference") as review,
        ):
            result = run_flow_analysis("stream", self.scene, folder, live=True, max_frames=1)
        review.assert_not_called()
        record = result["background_preparation"]
        self.assertFalse(record["reviewed"])
        self.assertEqual(record["capture"]["sample_count"], 3)
        self.assertEqual(
            {r["method"] for r in record["composition"]["regions"]}, {"global_median"}
        )

    def test_review_exclusion_disables_only_the_covered_line(self):
        self.scene["background"]["live"]["regions"].append(
            {"name": "roadworks", "polygon": [[38, 6], [42, 6], [42, 58], [38, 58]]}
        )
        self.scene["lines"].append({"name": "other", "points": [[60, 55], [60, 8]]})
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=self.source),
            patch(
                "proposed_system.signaflow.background_review.review_reference",
                side_effect=lambda samples, times, regions, simple, compose, **kwargs: compose(
                    {"roadworks": None}
                ),
            ),
            patch.object(cv2, "imshow"),
            patch.object(cv2, "waitKey", return_value=-1),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyWindow"),
            patch.object(cv2, "destroyAllWindows"),
        ):
            result = run_flow_analysis(
                "stream", self.scene, folder, live=True, max_frames=6, show=True
            )
            self.assertEqual(result["line_visibility"], {"paso": "none", "other": "full"})
            self.assertTrue(
                all(r["count"] == 0 for r in result["crossings"] if r["line"] == "paso")
            )
            with (Path(folder) / "intervalos.csv").open() as file:
                for row in csv.DictReader(file):
                    self.assertEqual(row["observed_frames"], "6")
                    self.assertEqual(
                        row["enabled_frames"], "0" if row["line_or_zone"] == "paso" else "6"
                    )

    def test_quitting_preparation_preserves_previous_results(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("proposed_system.signaflow.live.live_frames", side_effect=self.source),
            patch.object(cv2, "imshow"),
            patch.object(cv2, "waitKey", return_value=ord("q")),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyWindow"),
        ):
            previous = Path(folder) / "resumen.json"
            previous.write_text("{}")
            with self.assertRaises(InterruptedError):
                run_flow_analysis("stream", self.scene, folder, live=True, max_frames=1, show=True)
            self.assertEqual(previous.read_text(), "{}")
            self.assertEqual(list(Path(folder).iterdir()), [previous])
