import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import grid_study


class SelectorTests(unittest.TestCase):
    def test_adjacent_openings_trigger_one_cell_length_check(self):
        known = {(0, 0): {"left_share": .65}, (4, 16): {"left_share": .538}}
        simulated = []

        def check(height, length, baseline):
            key = height, length
            if key in known:
                return known[key], "reused"
            simulated.append(key)
            share = {(3, 16): .58, (4, 15): .542}[key]
            known[key] = {"left_share": share, "delta_p": .115}
            return known[key], "simulated"

        for _ in range(2):
            with redirect_stdout(StringIO()) as output:
                self.assertTrue(grid_study.refine_opening(16, 16, 55, 1, known, check, .1))
            self.assertIn("straddle the whole band", output.getvalue())
        self.assertEqual(simulated, [(3, 16), (4, 15)])

    def test_reject_then_simulate_then_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "study.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["width", "blocked_rows", "blocked_length_cells",
                                 "left_share", "delta_p"])
                # Deliberately out of pressure order; the most expensive shape
                # has no fine result and should never need one.
                writer.writerows([(8, 3, 4, .50, 3), (8, 1, 4, .49, 1),
                                  (8, 2, 4, .51, 2), (16, 0, 0, .65, .1),
                                  (16, 2, 8, .48, .12)])
            fine = dict(width=16, blocked_rows=4, blocked_length_cells=8,
                        left_share=.51, delta_p=.13)
            with patch.object(grid_study, "RESULTS", path), patch.object(
                    grid_study, "measure", return_value=fine) as measure:
                for source in ("simulated", "reused"):
                    output = StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(grid_study.query_saved(50, 1), 0)
                    lines = output.getvalue().splitlines()
                    self.assertEqual(len(lines), 2)
                    self.assertIn("Rejected: opening 87.5%", lines[0])
                    self.assertIn("Selected: opening 75.0%", lines[1])
                    self.assertIn(f"({source}), fine pressure penalty 30.00%", lines[1])
                measure.assert_called_once_with(16, 4, 8, .1)
