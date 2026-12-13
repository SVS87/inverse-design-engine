import csv
import unittest

import numpy as np

from .pilot import HERE, geometry
from .reference import Evolution
from .reference_report import read
from .stationary_start import rest_jacobian, stationary_problem


class ReferenceTests(unittest.TestCase):
    def test_geometry_and_colored_linearization(self):
        for name, lengths in (("split29",(15,29,58)),("split30",(15,30,60))):
            for n, length in zip((16,32,64),lengths):
                case, _, _, actual = geometry(name,n)
                self.assertEqual(actual,length)
                self.assertEqual(np.sum(case.solid[3*n:, :3*n]), n//4*length)
            coarse = geometry(name,32)[0].solid
            np.testing.assert_array_equal(coarse.repeat(2,axis=0).repeat(2,axis=1),
                                          geometry(name,64)[0].solid)
        # Independent directional derivative exercises simultaneous perturbations,
        # corners, reflection and all three ports; no time integration here.
        case = geometry("split29",8)[0]
        y,x,ids,defect = stationary_problem(Evolution(case))
        jac = rest_jacobian(y,x,ids,defect)
        perturbation = np.random.default_rng(17).normal(size=(len(y),3))
        workspace = np.empty((9,*case.solid.shape), dtype=complex)
        exact = defect(perturbation*1e-24j, workspace).imag/1e-24
        np.testing.assert_allclose(jac@perturbation.ravel(),exact.ravel(),atol=1e-12)

    def test_saved_histories(self):
        with (HERE/"measurements.csv").open(newline="") as stream:
            pilot = {r["design"]:r for r in csv.DictReader(stream) if r["n"]=="32"}
        for d in ("split29","split30"):
            rows = read(f"{d}_32")
            baseline = next(r for r in rows if r["residual"]<1e-8)
            self.assertEqual(baseline["updates"],int(pilot[d]["steps"]))
            self.assertAlmostEqual(baseline["left_pct"],100*float(pilot[d]["outlet1_share"]),places=8)
            self.assertAlmostEqual(baseline["dp"],float(pilot[d]["dp"]),places=12)
            warm = read(f"{d}_32_warm")[-1]
            self.assertAlmostEqual(warm["left_pct"],rows[-1]["left_pct"],places=6)
            self.assertAlmostEqual(warm["D"],rows[-1]["D"],places=5)
            for label,n in ((f"{d}_32",32),(f"{d}_32_warm",32),(f"{d}_64",64)):
                history = read(label)
                self.assertGreaterEqual(len(history),5)
                self.assertTrue(all(r["residual"]<1e-10 for r in history[-5:]))
                np.testing.assert_equal(np.diff([r["updates"] for r in history]),200*(n//32)**2)
