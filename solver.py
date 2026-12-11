"""Isothermal D2Q9 BGK flow in lattice units. Arrays are (direction, y, x)."""
import numpy as np

C = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
     (1, 1), (-1, 1), (-1, -1), (1, -1))
OPPOSITE = (0, 3, 4, 1, 2, 7, 8, 5, 6)
W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
CX, CY = np.array(C).T[:, :, None, None]


def velocity(f, acceleration):
    rho = f.sum(axis=0)
    ux = (CX * f).sum(axis=0) / rho + acceleration / 2
    uy = (CY * f).sum(axis=0) / rho
    return rho, ux, uy


def solve(solid, acceleration, viscosity=1/6, tolerance=1e-9, max_steps=30000):
    """Periodic x, no-slip top/bottom and internal solids. Return converged velocity."""
    solid = np.asarray(solid, dtype=bool)
    if solid.ndim != 2 or solid.all() or min(solid.shape) < 2:
        raise ValueError("Expected a 2D mask with fluid cells")
    if viscosity <= 0 or tolerance <= 0:
        raise ValueError("Viscosity and tolerance must be positive")
    tau = 3 * viscosity + 0.5
    f = np.broadcast_to(W[:, None, None], (9, *solid.shape)).copy()
    # Pull streaming: a population whose source is a wall reflects locally.
    blocked = []
    for dx, dy in C:
        source_solid = np.roll(solid, (dy, dx), axis=(0, 1))
        if dy == 1:
            source_solid[0] = True
        if dy == -1:
            source_solid[-1] = True
        blocked.append(source_solid)
    previous = np.zeros((2, *solid.shape))
    for step in range(1, max_steps + 1):
        rho, ux, uy = velocity(f, acceleration)
        cu = CX * ux + CY * uy
        weights = W[:, None, None] * rho
        eq = weights * (1 + 3*cu + 4.5*cu**2 - 1.5*(ux**2 + uy**2))
        force = weights * acceleration * (3*(CX - ux) + 9*cu*CX)
        post = f + (eq - f)/tau + (1 - 0.5/tau)*force
        for i, (dx, dy) in enumerate(C):
            streamed = np.roll(post[i], (dy, dx), axis=(0, 1))
            f[i] = np.where(blocked[i], post[OPPOSITE[i]], streamed)
        f[:, solid] = W[:, None]
        if step % 100 == 0:
            _, ux, uy = velocity(f, acceleration)
            field = np.stack((ux, uy))
            field[:, solid] = 0
            residual = np.linalg.norm(field - previous) / max(np.linalg.norm(field), 1e-30)
            if not np.isfinite(residual):
                raise RuntimeError("Nonfinite flow field")
            if residual < tolerance:
                return field, step
            previous = field
    raise RuntimeError("Steady-state tolerance was not reached")
