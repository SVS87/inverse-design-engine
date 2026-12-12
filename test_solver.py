import unittest
import numpy as np
from benchmark import benchmark
from bend import measure_bend
from solver import solve


class FlowTests(unittest.TestCase):
    def test_open_bend(self):
        row = measure_bend()
        self.assertAlmostEqual(row["Q_in"], 0.008, places=10)
        self.assertGreater(row["Q_out"], 0)
        self.assertAlmostEqual(row["delta_p"], 0.00161255352, places=9)
        self.assertLess(row["flow_imbalance"], 0.005)

    def test_parallel_plate_refinement(self):
        coarse, _ = benchmark(8)
        fine, _ = benchmark(16)
        for metric in ("pressure_error", "profile_error"):
            self.assertLess(fine[metric], coarse[metric] / 3.5)
        self.assertAlmostEqual(fine["flux"], 0.08, places=7)

    def test_internal_obstacle(self):
        solid = np.zeros((8, 24), dtype=bool)
        open_field, _ = solve(solid, 1e-5)
        solid[:3, 10:14] = True
        field, _ = solve(solid, 1e-5)
        self.assertTrue(np.all(field[:, solid] == 0))
        self.assertGreater(np.max(abs(field[1])), 1e-6)
        self.assertLess(field[0].sum(), open_field[0].sum())
        # Compare cross sections away from links that intersect an obstacle.
        flux = field[0].sum(axis=0)
        np.testing.assert_allclose(flux[0], flux[5], rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
