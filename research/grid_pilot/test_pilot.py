import csv
import math
import unittest

import numpy as np

from .pilot import BENDS, DESIGNS, FLUX, HERE, SPLITTERS, geometry


class GeometryTests(unittest.TestCase):
    def test_ports_and_area(self):
        for d in DESIGNS:
            for n in (8, 16, 32):
                case, exact_area, bore, feature = geometry(d,n)
                with self.subTest(design=d, n=n):
                    self.assertAlmostEqual(case.ports[0].speed.sum(), FLUX)
                    for p in case.ports:
                        face = case.solid[p.rows, p.cols]
                        self.assertEqual(face.size, n)
                        self.assertFalse(face.any())
                    if d in SPLITTERS:
                        height, length = SPLITTERS[d]
                        self.assertEqual(bore, 1-height)
                        self.assertLessEqual(abs(feature/n-length), .5/n)
                        self.assertAlmostEqual(np.sum(~case.solid)/n**2, 13-height*feature/n)
                    else:
                        self.assertAlmostEqual(exact_area, .5 + math.pi*BENDS[d]/2)
                        self.assertAlmostEqual(feature/n, BENDS[d]-.5)
                        self.assertLess(abs(np.sum(~case.solid)/n**2 - exact_area), 2/n)
                        np.testing.assert_array_equal(case.solid, case.solid.T[::-1, ::-1])

    def test_distinct_ledges_can_alias(self):
        for n, identical in ((8,False),(16,True),(32,False)):
            self.assertEqual(np.array_equal(geometry("split29",n)[0].solid,
                                            geometry("split30",n)[0].solid), identical)


class PublishedMeasurements(unittest.TestCase):
    def test_completed_matrix_and_independent_splitter_replays(self):
        with (HERE/"measurements.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        by_key = {(r["design"], int(r["n"])): r for r in rows}
        self.assertEqual(len(rows), 15)
        self.assertEqual(set(by_key), {(d,n) for d in DESIGNS for n in (8,16,32)})
        for row in rows:
            self.assertLess(float(row["residual"]), 1e-8)
            self.assertGreater(float(row["dp"]), 0.)
            self.assertAlmostEqual(float(row["qin"]), FLUX)
        for design, filename in (("split29","fixed_55_length29.csv"),
                                 ("split30","fixed_55_refinement.csv")):
            with (HERE.parents[1]/"results"/filename).open(newline="") as stream:
                reference = next(r for r in csv.DictReader(stream) if r["width"] == "32")
            actual = by_key[design,32]
            self.assertAlmostEqual(float(reference["left_share"]), float(actual["outlet1_share"]), places=9)
            self.assertAlmostEqual(float(reference["delta_p"]), float(actual["dp"]), places=12)
