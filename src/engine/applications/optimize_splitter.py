"""Fit the smooth 16-cell splitter's left ledge height to 60% left flow."""
import jax
import jax.numpy as jnp

from ..optimization.gradient_optimizer import optimize
from .jax_junction import smooth_run


def model(x):
    share, _, residual, _ = smooth_run(x[0], max_updates=240000)
    # Constant scaling conditions the objective without changing its minimum.
    loss = ((share - 0.60) / 0.06)**2
    jax.debug.print("height={h:.8f} cells, left={p:.8f}%, residual={r:.3e}",
                    h=x[0], p=100*share, r=residual)
    return jnp.array([jnp.where(residual < 1e-9, loss, jnp.nan)]), share


def main():
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]):
        result, share, calls = optimize(model, [2.0], [(0., 15.)])
    print(f"Smooth-model prediction: start 2.0 cells, selected {result.x[0]:.8f} cells; "
          f"left flow {share:.8%}; {calls} solver evaluations (including trial points).")
