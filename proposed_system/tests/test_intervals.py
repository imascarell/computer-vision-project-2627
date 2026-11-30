import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from proposed_system.signaflow import run_flow_analysis


class IntervalBoundaries(unittest.TestCase):
    def test_tenths_belong_to_the_interval_starting_at_that_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "test.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
            try:
                for _ in range(11):
                    writer.write(np.full((48, 64, 3), 91, np.uint8))
            finally:
                writer.release()
            scene = {"size": [64, 48], "lines": [{"name": "line", "points": [[30, 12], [30, 40]]}]}
            report = run_flow_analysis(video, scene, root / "out", interval_s=0.1)
            self.assertEqual(report["frames"], 11)
            with (root / "out/intervalos.csv").open(newline="", encoding="utf-8") as file:
                data = list(csv.DictReader(file))
            self.assertEqual(len(data), 22)
            self.assertTrue(all(r["observed_frames"] == "1" for r in data))
            self.assertEqual(data[-1]["start_s"], "1.0")
