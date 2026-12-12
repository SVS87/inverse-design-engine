"""Run the parallel-plate benchmark at fixed flux per unit depth."""
import csv
from pathlib import Path

import numpy as np

from ..physics.solver import solve


def benchmark(height, flux=0.08, viscosity=1/6, *, solver=solve):
    length = 8
    walls = np.zeros((height, length), dtype=bool)
    # Calibrate the forcing numerically, without the analytic pressure law.
    acceleration = 1e-5
    for _ in range(5):
        field, steps = solver(walls, acceleration, viscosity)
        ux = field[0].mean(axis=1)
        measured_flux = ux.sum()
        if abs(measured_flux / flux - 1) < 1e-7:
            break
        acceleration *= flux / measured_flux
    else:
        raise RuntimeError("Target flow rate was not reached")

    y = np.arange(height) + 0.5
    expected = 6 * flux * y * (height-y) / height**3
    delta_p = length * acceleration  # reference density is one
    exact_delta_p = 12 * viscosity * length * flux / height**3
    metrics = dict(height=height, flux=float(measured_flux), delta_p=delta_p,
                   exact_delta_p=exact_delta_p,
                   pressure_error=abs(delta_p/exact_delta_p - 1),
                   profile_error=np.linalg.norm(ux-expected)/np.linalg.norm(expected),
                   steps=steps)
    return metrics, np.column_stack((y, ux, expected))


def cli():
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = []
    for height in (8, 16, 32):
        row, profile = benchmark(height)
        rows.append(row)
        np.savetxt(out / f"profile_{height}.csv", profile, delimiter=",",
                   header="y,computed_ux,analytical_ux", comments="")
        print(f"H={height}: pressure error {row['pressure_error']:.3%}, "
              f"profile error {row['profile_error']:.3%}", flush=True)
    with (out / "benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
