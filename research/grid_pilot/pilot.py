"""Small fixed-design grid study. Run from the root with -m research.grid_pilot.pilot."""
import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.engine.applications.splitter import junction_case
from src.engine.physics.flow_case import FlowCase, Port, parabolic_inlet, solve_case


# Dimensions are in channel widths, not pixels. The first two designs came from
# the published 55% experiment; the third tests a short, narrow throat.
SPLITTERS = {"split29": (1/4, 29/32), "split30": (1/4, 30/32), "throat": (5/8, 1/4)}
BENDS = {"tight": 5/8, "wide": 7/8}  # centerline radii, constant bore
DESIGNS = (*SPLITTERS, *BENDS)
HERE = Path(__file__).resolve().parent
FLUX = .008
NU = 1/6


def geometry(design, n):
    """Return the case, exact physical area and bore, and an as-built feature length."""
    if design in SPLITTERS:
        height, length = SPLITTERS[design]
        h, k = (math.floor(v*n + .5) for v in (height, length))
        case = junction_case(6, n, FLUX/n, blocked_rows=h, blocked_length=k)
        return case, 13 - height*length, 1-height, k

    radius = BENDS[design]
    lead = 1/4
    # Quarter annulus about (outer,lead); straight tangents to bottom and right.
    outer, inner = radius + .5, radius - .5
    extent = (outer + lead)*n
    if not extent.is_integer() or not (lead*n).is_integer():
        raise ValueError("Bend ports must align with cell faces; use multiples of 8.")
    y, x = (np.indices((int(extent), int(extent))) + .5)/n
    r2 = (x-outer)**2 + (y-lead)**2
    curve = (x < outer) & (y >= lead) & (r2 >= inner**2) & (r2 < outer**2)
    fluid = curve | ((y < lead) & (x < 1)) | ((x >= outer) & (y >= lead+inner))
    inlet = Port(0, slice(0, n), (0, 1), speed=parabolic_inlet(n, FLUX/n))
    outlet = Port(slice(-n, None), -1, (-1, 0))
    return FlowCase(~fluid, (inlet, outlet)), 2*lead + math.pi*radius/2, 1., inner*n


def peak_rss_mib():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak", "working", "pp", "p", "np", "n", "pf", "peakpf")]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return counters.peak/2**20
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss/(2**20 if sys.platform == "darwin" else 1024)


def measure(design, n):
    start = time.perf_counter()
    case, exact, bore, feature = geometry(design, n)
    rho, ux, uy, steps, residual = solve_case(case, max_steps=40000*(n//8)**2)
    inlet, *outlets = case.ports
    qin = inlet.inward_flux(ux, uy)
    out = [-p.inward_flux(ux, uy) for p in outlets]
    drop = (rho[inlet.rows, inlet.cols].mean()-1)/3
    area = np.count_nonzero(~case.solid)/n**2
    return dict(design=design, n=n, domain_cells=case.solid.size, bore_cells=bore*n,
                feature_cells=feature, area=area, exact_area=exact, area_rel=area/exact-1,
                dp=drop, resistance=drop*n**2/(NU*FLUX), qin=qin, outlet1=out[0],
                outlet2=out[1] if len(out)==2 else None, outlet1_share=out[0]/sum(out),
                flux_imbalance=abs(sum(out)-qin)/qin,
                mass_imbalance=abs(sum(out)-np.sum(rho[inlet.rows,inlet.cols]*
                    inlet.speed))/np.sum(rho[inlet.rows,inlet.cols]*inlet.speed),
                steps=steps, residual=residual, seconds=time.perf_counter()-start,
                peak_mib=peak_rss_mib(), python=platform.python_version(), numpy=np.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=DESIGNS)
    parser.add_argument("--widths", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--output", type=Path, default=HERE/"measurements.csv")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if any(n < 8 or n % 8 for n in args.widths):
        parser.error("Widths must be positive multiples of 8.")
    if args.worker:
        print(json.dumps(measure(args.designs[0], args.widths[0])))
        return
    # Run serially, with a fresh interpreter per solve for process high-water RSS.
    # Resume after interruption; use a fresh output path for independent timings.
    rows = []
    if args.output.exists():
        with args.output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    done = {(r["design"], int(r["n"])) for r in rows}
    for n in args.widths:
        for design in args.designs:
            if (design, n) in done:
                continue
            cmd = [sys.executable, "-m", "research.grid_pilot.pilot", "--worker",
                   "--designs", design, "--widths", str(n)]
            data = subprocess.check_output(cmd, text=True, env={**os.environ,
                "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"})
            row = json.loads(data)
            rows.append(row)
            tmp = args.output.with_suffix(".tmp")
            with tmp.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(args.output)
            done.add((design, n))
            print(f"{design} N={n}: {row['seconds']:.2f} s, {row['peak_mib']:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
