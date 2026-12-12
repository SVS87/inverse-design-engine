"""Bounded optimization of small continuous designs using JAX and SciPy."""
import jax
import numpy as np
from scipy.optimize import minimize


def optimize(evaluate, initial, bounds):
    """evaluate(x) returns ([objective, nonnegative constraint margins...], diagnostics).

    Return the SciPy solution, diagnostics at that solution, and total model calls.
    """
    def with_values(x):
        values, diagnostics = evaluate(x)
        return values, (values, diagnostics)

    # Forward mode keeps memory bounded for long-running models with few inputs.
    differentiated = jax.jit(jax.jacfwd(with_values, has_aux=True))
    last_x = None
    calls = 0
    cached = None

    def at(x):
        nonlocal last_x, calls, cached
        if not np.array_equal(x, last_x):
            jac, (values, diagnostics) = differentiated(x)
            values, jac = np.asarray(values), np.asarray(jac)
            if not (np.isfinite(values).all() and np.isfinite(jac).all()):
                raise ValueError(f"Nonfinite model value or derivative at {x}")
            cached = values, jac, diagnostics
            last_x = np.array(x, copy=True)
            calls += 1
        return cached

    initial = np.asarray(initial, dtype=np.float64)
    constraints = []
    if len(at(initial)[0]) > 1:
        constraints.append(dict(type="ineq", fun=lambda x: at(x)[0][1:],
                                jac=lambda x: at(x)[1][1:]))
    result = minimize(lambda x: at(x)[0][0], initial, jac=lambda x: at(x)[1][0],
                      bounds=bounds, constraints=constraints, method="SLSQP",
                      options={"ftol": 1e-12, "maxiter": 100})
    if not result.success:
        raise RuntimeError(result.message)
    _, _, diagnostics = at(result.x)
    return result, diagnostics, calls
