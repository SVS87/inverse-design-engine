"""Standalone CPU/float64 comparison for the fixed 3/6-arm T-junction."""
import jax
import numpy as np

from ..applications.jax_junction import MAX_STEPS, MEAN_SPEED, WIDTH, solve_jax
from ..applications.splitter import simulate

# Absolute comparison tolerances: fractions, except delta_p in lattice units.
ATOL = {"left_share": 1e-8, "delta_p": 1e-11, "flow_imbalance": 1e-8}


def main():
    jax.config.update("jax_enable_x64", True)
    print("CPU float64; shares and imbalances are fractions; pressure in lattice units.")
    print(f"{'Case':<14} {'Metric':<15} {'NumPy':>18} {'JAX':>18} {'Abs difference':>16}", flush=True)
    with jax.default_device(jax.devices("cpu")[0]):
        for case, height, length in (("Unrestricted", 0, 0), ("Left ledge 2x24", 2, 24)):
            ref, _ = simulate(6, width=WIDTH, mean_speed=MEAN_SPEED, max_steps=MAX_STEPS,
                              blocked_rows=height, blocked_length=length)
            ref["delta_p"] = (ref["inlet_mean_density"] - 1) / 3
            result = solve_jax(height, length)
            for metric, atol in ATOL.items():
                a, b = ref[metric], result[metric]
                print(f"{case:<14} {metric:<15} {a:18.12g} {b:18.12g} {abs(a-b):16.3g}", flush=True)
                np.testing.assert_allclose(b, a, rtol=0, atol=atol, equal_nan=False,
                                           err_msg=f"{case}: {metric}")
