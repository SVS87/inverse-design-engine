import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from src.engine.applications import grid_study


class SelectorTests(unittest.TestCase):
    def test_solver_mirrors_step_with_swapped_arms(self):
        common = dict(width=4, blocked_rows=1, blocked_length=5)
        left, _ = grid_study.simulate(3, left_length=2, restriction_side="left", **common)
        right, _ = grid_study.simulate(2, left_length=3, restriction_side="right", **common)
        self.assertAlmostEqual(right["left_share"], 1 - left["left_share"], places=9)
        self.assertAlmostEqual(right["inlet_mean_density"], left["inlet_mean_density"], places=10)

    def test_same_geometry_on_opposite_side_is_not_a_cache_hit(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory) / "study.csv"
            study.with_name("selector_32.csv").write_text(
                "width,blocked_rows,blocked_length_cells,left_share,delta_p\n"
                "32,0,0,.35,1\n32,4,48,.40,1.2\n")
            calls = []

            def simulate(width, height, length, baseline, *, restriction_side):
                calls.append((width, height, length, restriction_side, baseline))
                # A right step needs to get longer if too little is going left.
                return dict(width=width, blocked_rows=height, blocked_length_cells=length,
                            restriction_side=restriction_side, left_share=.38 if length == 48 else .40,
                            delta_p=1.1)

            with patch.object(grid_study, "RESULTS", study), redirect_stdout(StringIO()):
                for _ in range(2):
                    self.assertEqual(grid_study.verify_at_32((2, 24, "right"), 40, 1, simulate), 0)
            self.assertEqual(calls, [(32, 4, 48, "right", 1), (32, 4, 49, "right", 1)])

    def test_mirrored_coarse_seed_requires_measured_right_side_at_16(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory) / "study.csv"
            study.write_text("width,left_arm_widths,right_arm_widths,blocked_rows,"
                             "blocked_length_cells,left_share,delta_p\n"
                             "8,3,6,1,12,.60,1.1\n"
                             "16,6,3,0,0,.35,1\n"
                             "16,6,3,2,24,.40,1.2\n")  # no side field: left
            right = dict(width=16, left_arm_widths=6, right_arm_widths=3,
                         restriction_side="right", blocked_rows=2, blocked_length_cells=24,
                         left_share=.405, delta_p=1.1)
            with patch.object(grid_study, "RESULTS", study), patch.object(
                    grid_study, "measure", return_value=right) as solver, redirect_stdout(StringIO()):
                for _ in range(2):
                    seed = grid_study.select_at_16(40, 1, solver, arms=(6, 3))
                    self.assertEqual(seed, (2, 24, "right"))
                solver.assert_called_once_with(16, 2, 24, 1, restriction_side="right")

    def test_solver_changes_both_outlet_arms_but_not_the_inlet_stem(self):
        metrics, speed = grid_study.simulate(2, left_length=2, width=4)
        self.assertEqual(speed.shape, (16, 20))  # (3+1) by (2+1+2) widths
        self.assertAlmostEqual(metrics["left_share"], .5, places=8)

    def test_32_retry_budget_and_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory) / "study.csv"
            # This target needs *more* resistance, the opposite of the 55% demo.
            def simulate(width, height, length, baseline, *, arms, restriction_side):
                share = {0: .65, 20: .52, 21: .51}[length]
                return dict(width=width, blocked_rows=height, blocked_length_cells=length,
                            delta_p=1 if height == 0 else 1.2, left_share=share)

            with patch.object(grid_study, "RESULTS", study), patch.object(
                    grid_study, "select_at_16", return_value=(4, 10, "left")), patch.object(
                    grid_study, "measure", side_effect=simulate) as solver, redirect_stdout(StringIO()):
                self.assertEqual(grid_study.select_verified(50, 1, 2), 1)
                self.assertEqual(solver.call_count, 2)  # control and first design
                self.assertEqual(grid_study.select_verified(50, 1, 1), 0)
                solver.assert_called_with(32, 8, 21, 1.0, arms=(3, 6), restriction_side="left")
                self.assertEqual(grid_study.select_verified(50, 1, 0), 0)
                self.assertEqual(solver.call_count, 3)

    def test_legacy_junction_cannot_supply_equal_arm_controls_or_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory) / "study.csv"
            study.write_text("width,blocked_rows,blocked_length_cells,left_share,delta_p\n"
                             "8,0,0,.50,1\n16,0,0,.50,1\n")
            study.with_name("fixed_old.csv").write_text(
                "width,opening_cells,restriction_length_cells,left_share,delta_p,"
                "control_delta_p,control_left_share\n32,32,0,.50,2,2,.50\n")

            def simulate(width, height, length, baseline, *, arms, restriction_side):
                self.assertEqual((height, length, baseline, arms), (0, 0, None, (3, 3)))
                return dict(width=width, blocked_rows=height, blocked_length_cells=length,
                            left_arm_widths=3, right_arm_widths=3, left_share=.50, delta_p=.25)

            with patch.object(grid_study, "RESULTS", study), patch.object(
                    grid_study, "measure", side_effect=simulate) as solver, redirect_stdout(StringIO()):
                self.assertEqual(grid_study.select_verified(50, 1, 0), 0)  # legacy 3/6
                self.assertEqual(grid_study.select_verified(50, 1, 0, (3, 3)), 1)
                solver.assert_not_called()
                self.assertEqual(grid_study.select_verified(50, 1, 2, (3, 3)), 0)
                self.assertEqual([c.args[0] for c in solver.call_args_list], [16, 32])
                self.assertEqual(grid_study.select_verified(50, 1, 0, (3, 3)), 0)
                self.assertEqual(solver.call_count, 2)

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
                    self.assertIn("Rejected: opening 87.5%", lines[-2])
                    self.assertIn("Selected: opening 75.0%", lines[-1])
                    self.assertIn(f"({source}), fine pressure penalty 30.00%", lines[-1])
                measure.assert_called_once_with(16, 4, 8, .1, restriction_side="left")
