"""Compare the NumPy and JAX straight-channel solvers on CPU in float64."""
import jax
import jax.numpy as jnp
import numpy as np

from ..benchmarks.benchmark import benchmark
from ..physics.solver import C, CX, CY, OPPOSITE, W


def velocity(f, acceleration):
    rho = f.sum(axis=0)
    return rho, (CX * f).sum(axis=0) / rho + acceleration / 2, (CY * f).sum(axis=0) / rho


@jax.jit
def advance_100(f, acceleration, tau):
    """One convergence-check interval, with periodic x and halfway bounce-back in y."""
    def step(_, f):
        rho, ux, uy = velocity(f, acceleration)
        cu = CX * ux + CY * uy
        weights = W[:, None, None] * rho
        eq = weights * (1 + 3*cu + 4.5*cu**2 - 1.5*(ux**2 + uy**2))
        force = weights * acceleration * (3*(CX - ux) + 9*cu*CX)
        post = f + (eq - f) / tau + (1 - 0.5 / tau)*force
        populations = []
        for i, (dx, dy) in enumerate(C):
            pulled = jnp.roll(post[i], (dy, dx), axis=(0, 1))
            if dy:
                wall = 0 if dy == 1 else -1
                pulled = pulled.at[wall].set(post[OPPOSITE[i], wall])
            populations.append(pulled)
        return jnp.stack(populations)

    f = jax.lax.fori_loop(0, 100, step, f)
    _, ux, uy = velocity(f, acceleration)
    return f, jnp.stack((ux, uy))


def solve_channel(solid, acceleration, viscosity=1/6, tolerance=1e-9, max_steps=30000):
    if solid.any():
        raise ValueError("This benchmark supports the unobstructed straight channel only")
    initial = np.broadcast_to(W[:, None, None], (9, *solid.shape))
    f = jax.device_put(initial, jax.devices("cpu")[0])
    if f.dtype != np.float64:
        raise RuntimeError("Enable JAX float64 before running the benchmark")
    previous = np.zeros((2, *solid.shape))
    for steps in range(100, max_steps + 1, 100):
        f, field = advance_100(f, acceleration, 3 * viscosity + 0.5)
        field = np.asarray(field)
        residual = np.linalg.norm(field - previous) / max(np.linalg.norm(field), 1e-30)
        if not np.isfinite(residual):
            raise RuntimeError("Nonfinite flow field")
        if residual < tolerance:
            return field, steps
        previous = field
    raise RuntimeError("Steady-state tolerance was not reached")


def main():
    jax.config.update("jax_enable_x64", True)
    print("CPU, float64; profile error = relative L2 against the analytical profile")
    print(" H |   NumPy flow     JAX flow |  NumPy delta_p    JAX delta_p | NumPy error  JAX error")
    for height in (8, 16, 32):
        ref, ref_profile = benchmark(height)
        row, profile = benchmark(height, solver=solve_channel)
        print(f"{height:2} | {ref['flux']:12.9f} {row['flux']:12.9f} | "
              f"{ref['delta_p']:14.8g} {row['delta_p']:14.8g} | "
              f"{ref['profile_error']:10.6%} {row['profile_error']:10.6%}", flush=True)
        np.testing.assert_allclose(profile[:, 1], ref_profile[:, 1], rtol=1e-8, atol=1e-13)
        np.testing.assert_allclose(row["delta_p"], ref["delta_p"], rtol=1e-8, atol=0)
