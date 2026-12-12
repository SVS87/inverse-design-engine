"""Continuously size the catalog example's rectangular beam at fixed width."""
import jax
import jax.numpy as jnp
import numpy as np

from ..physics.structural import LENGTH, LOAD, MODULUS, evaluate
from ..optimization.gradient_optimizer import optimize


WIDTH, MAX_STRESS, MAX_DEFLECTION = 10, 35, 0.22


def model(x):
    beam = evaluate(WIDTH, x[0])
    return jnp.array([beam.mass_kg, 1 - beam.stress_mpa / MAX_STRESS,
                      1 - beam.deflection_mm / MAX_DEFLECTION]), (beam.stress_mpa, beam.deflection_mm)


def main():
    jax.config.update("jax_enable_x64", True)
    result, (stress, deflection), calls = optimize(model, [20.], [(5., 40.)])
    h_stress = (6 * LOAD * LENGTH / (WIDTH * MAX_STRESS))**0.5
    h_deflection = (4 * LOAD * LENGTH**3 / (MODULUS * WIDTH * MAX_DEFLECTION))**(1/3)
    expected = max(h_stress, h_deflection)
    np.testing.assert_allclose(result.x[0], expected, rtol=1e-8)
    print(f"Height {result.x[0]:.8f} mm; direct minimum {expected:.8f} mm "
          f"(stress: {h_stress:.8f}, deflection: {h_deflection:.8f}).")
    print(f"Mass {result.fun:.8f} kg; stress {stress:.8f} MPa; deflection "
          f"{deflection:.8f} mm; model evaluations {calls}.")
