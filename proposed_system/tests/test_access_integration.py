"""Integration between the team’s sign decoder and the traffic analysis."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from proposed_system.after_access import update_and_analyse
from security.decoder import NEUTRAL_FRAMES, TIMEOUT, WINDOW, SequenceDecoder
from proposed_system.signaflow import run_flow_analysis


def gestures(letters):
    for letter in letters:
        yield from [letter] * WINDOW
        yield from [None] * NEUTRAL_FRAMES


class AccessIntegrationTests(unittest.TestCase):
    def test_only_granted_starts_analysis_and_writes_a_crossing(self):
        dec = SequenceDecoder()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, bg, out = folder / "input.mp4", folder / "reference.png", folder / "output"
            base = np.full((72, 128, 3), 50, np.uint8)
            self.assertTrue(cv2.imwrite(str(bg), base))
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (128, 72))
            self.assertTrue(writer.isOpened())
            try:
                for x in range(20, 93, 4):
                    frame = base.copy()
                    cv2.rectangle(frame, (x - 4, 23), (x + 4, 45), (230, 230, 230), -1)
                    writer.write(frame)
            finally:
                writer.release()

            config = {
                "size": [128, 72],
                "lines": [
                    {
                        "name": "paso",
                        "points": [[60, 60], [60, 10]],
                        "directions": ["ida", "vuelta"],
                    }
                ],
            }
            options = dict(
                video=source,
                config=config,
                output_dir=out,
                method="fondo",
                background=bg,
                montage_s=1.0,
            )
            labels = list(gestures("CUBIL")) + ["L"] * WINDOW + list(gestures("CUBIL"))
            events, reports = [], []
            with patch(
                "proposed_system.after_access.run_flow_analysis", wraps=run_flow_analysis
            ) as analyse:
                for i, label in enumerate(labels):
                    event, report = update_and_analyse(dec, label, i / 30, **options)
                    if event:
                        events.append(event)
                    if report is not None:
                        self.assertEqual(event, "GRANTED")
                        reports.append(report)
                analyse.assert_called_once_with(**options)
            self.assertEqual(events, ["C", "U", "B", "I", "GRANTED"])
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["frames"], 19)
            with (out / "eventos.csv").open(newline="") as file:
                self.assertEqual(
                    [(e["event_type"], e["direction"]) for e in csv.DictReader(file)],
                    [("crossing", "ida")],
                )
            with (out / "intervalos.csv").open(newline="") as file:
                self.assertEqual(sum(int(e["crossings"]) for e in csv.DictReader(file)), 1)
            cap = cv2.VideoCapture(str(out / "anotado.mp4"))
            try:
                self.assertTrue(cap.read()[0])
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 19)
            finally:
                cap.release()

    def test_denied_partial_and_unknown_never_start_analysis(self):
        with patch("proposed_system.after_access.run_flow_analysis") as analyse:
            for letters, state in [("CUBLI", "DENIED"), ("CUBI", "INPUT"), ("?????", "INPUT")]:
                with self.subTest(sequence=letters):
                    dec = SequenceDecoder()
                    for i, label in enumerate(gestures(letters)):
                        _, report = update_and_analyse(dec, label, i / 30)
                        self.assertIsNone(report)
                    self.assertEqual(dec.key_state, state)
            analyse.assert_not_called()

    def test_expired_sequence_never_joins_old_and_new_labels(self):
        dec = SequenceDecoder()
        with patch("proposed_system.after_access.run_flow_analysis") as analyse:
            for i, label in enumerate(gestures("CU")):
                update_and_analyse(dec, label, i / 30)
            after_timeout = i / 30 + TIMEOUT + 1
            self.assertEqual(update_and_analyse(dec, None, after_timeout), ("TIMEOUT", None))
            for j, label in enumerate(gestures("BIL"), start=1):
                update_and_analyse(dec, label, after_timeout + j / 30)
            self.assertEqual(dec.key_state, "INPUT")
            analyse.assert_not_called()


if __name__ == "__main__":
    unittest.main()
