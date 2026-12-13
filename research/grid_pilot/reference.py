"""Targeted splitter refinement. Run each design/grid in a fresh CPU process."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.engine.physics.flow_case import C, CX, CY, OPPOSITE, W, open_boundary
from .pilot import FLUX, HERE, NU, geometry, peak_rss_mib


class Evolution:
    """Instrumented production collision/streaming equations (BGK at tau=1)."""

    def __init__(self, case):
        self.case = case
        self.blocked = []
        for dx, dy in C:
            mask = np.roll(case.solid, (dy, dx), axis=(0, 1))
            if dx:
                mask[:, 0 if dx > 0 else -1] = True
            if dy:
                mask[0 if dy > 0 else -1] = True
            self.blocked.append(mask)

    def update(self, rho, ux, uy, f):
        cu = CX*ux + CY*uy
        post = W[:, None, None]*rho*(1 + 3*cu + 4.5*cu**2 - 1.5*(ux**2 + uy**2))
        for i, (dx, dy) in enumerate(C):
            pulled = np.roll(post[i], (dy, dx), axis=(0, 1))
            f[i] = np.where(self.blocked[i], post[OPPOSITE[i]], pulled)
        for p in self.case.ports:
            open_boundary(f[:, p.rows, p.cols], p.normal, p.speed, p.density)
        f[:, self.case.solid] = W[:, None]


def macros(f):
    rho = f.sum(axis=0)
    return rho, (CX*f).sum(axis=0)/rho, (CY*f).sum(axis=0)/rho


def run(design, n, outdir, warm_check=False):
    start = time.perf_counter()
    case, _, _, length = geometry(design, n)
    assert length == (29 if design == "split29" else 30)*n//32
    evo = Evolution(case)
    f = np.broadcast_to(W[:, None, None], (9, *case.solid.shape)).copy()
    outdir.mkdir(parents=True, exist_ok=True)
    label = f"{design}_{n}" + ("_warm" if warm_check else "")
    if n == 64 or warm_check:
        from .stationary_start import initialize
        initialize(evo, f, outdir/f"{label}_startup.csv")
    setup_seconds = time.perf_counter()-start
    inlet, left, right = case.ports
    # Compare increments over equal physical time (diffusive scaling).
    window = 200*(n//32)**2
    previous = None
    stable = 0
    dest = outdir/f"{label}.csv"
    # Never truncate an active or interrupted trajectory in this output folder.
    with dest.with_suffix(".partial").open("x", newline="") as stream:
        writer = None
        for step in range(1, 40000*(n//8)**2+1):
            rho, ux, uy = macros(f)
            if step % window == 0:
                field = np.stack((ux, uy))
                if previous is not None:
                    residual = np.linalg.norm(field-previous)/np.linalg.norm(field)
                    ql, qr = (-p.inward_flux(ux,uy) for p in (left,right))
                    dp = (rho[inlet.rows,inlet.cols].mean()-1)/3
                    row = dict(design=design,n=n,length_cells=length,updates=step-1,
                               window=window,residual=residual,left_pct=100*ql/(ql+qr),
                               dp=dp,D=dp*n*n/(NU*FLUX),flux_error=(ql+qr)/FLUX-1,
                               seconds=time.perf_counter()-start,setup_seconds=setup_seconds,
                               peak_mib=peak_rss_mib())
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    stable = stable + 1 if residual < 1e-10 else 0
                    if stable == 5:
                        break
                previous = field
            evo.update(rho, ux, uy, f)
        else:
            raise RuntimeError("Final stopping criterion not reached")
    dest.with_suffix(".partial").replace(dest)
    print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", choices=("split29","split30"))
    parser.add_argument("n", type=int, choices=(32,64))
    parser.add_argument("--outdir", type=Path, default=HERE/"reference_history")
    parser.add_argument("--warm-check", action="store_true",
                        help="Repeat N=32 with the N=64 initialization for cross-validation.")
    args = parser.parse_args()
    if args.warm_check and args.n != 32:
        parser.error("The additional warm check is for N=32 only.")
    run(args.design, args.n, args.outdir, args.warm_check)
