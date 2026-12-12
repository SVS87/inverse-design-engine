"""CPU/float64 sensitivity to the height of a 24-cell left ledge."""
import jax
import numpy as np

from ..applications.jax_junction import smooth_run, solve_jax


def main():
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]):
        sharp = solve_jax(2, 24)
        primal = jax.jit(smooth_run)
        values, tangent = jax.jvp(primal, (2.0,), (1.0,))
        share, drop, residual, _ = map(float, values)
        slope = 100 * float(tangent[0])
        drift = abs(slope - 100 * float(tangent[3]))
        print(f"Sharp:  {sharp['left_share']:.9%} left, delta_p={sharp['delta_p']:.12g}")
        print(f"Smooth: {share:.9%} left, delta_p={drop:.12g}; "
              f"changes {100*(share-sharp['left_share']):+.7f} points, "
              f"{drop-sharp['delta_p']:+.9g} lattice units ({drop/sharp['delta_p']-1:+.5%})")
        print(f"JAX slope {slope:.9f} points/cell; last-200-step slope drift {drift:.3g}", flush=True)
        if not (residual < 1e-9 and drift < 1e-7):
            raise RuntimeError("Central solve or its sensitivity has not settled")
        print("offset (cells)    left at h-e     left at h+e     slope (points/cell)   FD minus JAX")
        for eps in (0.1, 0.05, 0.025, 0.0125):
            minus, plus = (primal(2.0 + sign*eps) for sign in (-1, 1))
            if not all(float(row[2]) < 1e-9 for row in (minus, plus)):
                raise RuntimeError("Perturbed flow field has not settled")
            low, high = float(minus[0]), float(plus[0])
            fd = 100 * (high-low) / (2*eps)
            print(f"{eps:14g} {low:15.9%} {high:15.9%} {fd:21.9f} {fd-slope:+14.7f}", flush=True)
        np.testing.assert_allclose(fd, slope, rtol=1e-3, atol=1e-6)
