"""Summarize complete pilot triplets; no extrapolation is a reference solution."""
import argparse
import csv
import itertools
import math
from pathlib import Path

from .pilot import BENDS, DESIGNS, HERE, SPLITTERS


def direction(a, b):
    return 0 if math.isclose(a, b, rel_tol=1e-10) else (1 if a > b else -1)


def summarize(path):
    with path.open(newline="") as stream:
        data = {(r["design"], int(r["n"])): r for r in csv.DictReader(stream)}

    def values(design, key):
        return [float(data[design, n][key]) for n in (8, 16, 32)]

    print("design     resistance 8/16/32        outlet1 share % 8/16/32     "
          "R changes % (16/8,32/16)   seconds 8/16/32    peak MiB 8/16/32")
    for d in DESIGNS:
        res = values(d, "resistance")
        print(d, *(f"{r:.5f}" for r in res),
              *(f"{100*r:.4f}" for r in values(d, "outlet1_share")),
              *(f"{100*(b/a-1):+.3f}" for a,b in zip(res,res[1:])),
              *(f"{v:.2f}" for v in values(d, "seconds")),
              *(f"{v:.1f}" for v in values(d, "peak_mib")))

    for family in (SPLITTERS, BENDS):
        for n in (8, 16):
            flips = ties = pairs = 0
            for a,b in itertools.combinations(family, 2):
                def order(grid):
                    return direction(float(data[a, grid]["resistance"]),
                                     float(data[b, grid]["resistance"]))
                coarse, fine = order(n), order(32)
                pairs += 1
                flips += coarse*fine < 0
                ties += coarse*fine == 0
            print(f"{'/'.join(family)} {n} vs 32: {flips}/{pairs} strict reversals, "
                  f"{ties} pairs tied on either grid.")
    for n in (8,16,32):
        print(f"54–56% splitter feasibility at {n}:", [
            d for d in SPLITTERS if .54 <= float(data[d,n]["outlet1_share"]) <= .56])

    print("Two-successive-refinement screen (not a continuum error bound):")
    for d in DESIGNS:
        resistances = values(d, "resistance")
        shares = values(d, "outlet1_share")
        stable = all(abs(b/a-1) <= .01 for a,b in zip(resistances,resistances[1:]))
        stable &= all(abs(b-a) <= .001 for a,b in zip(shares,shares[1:]))
        print(d, "within screen" if stable else "not grid-independent at these tolerances")

    print("Projections (five serial solves): empirical last-doubling and N^4 time; "
          "largest single-worker peak by affine fit in N².")
    for n in (64,128,256,512):
        empirical = quartic = largest = 0.
        for d in DESIGNS:
            _, t16, t32 = values(d, "seconds")
            _, m16, m32 = values(d, "peak_mib")
            empirical += t32*(n/32)**math.log2(t32/t16)
            quartic += t32*(n/32)**4
            largest = max(largest, m32 + max(0.,m32-m16)*(n*n-32**2)/(32**2-16**2))
        print(f"N={n}: {empirical/3600:.3g} / {quartic/3600:.3g} hours; {largest:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"measurements.csv")
    summarize(parser.parse_args().input)
