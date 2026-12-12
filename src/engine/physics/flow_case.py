"""NumPy D2Q9 BGK solver for masked domains with flat velocity/pressure ports."""
from dataclasses import dataclass

import numpy as np

from ..physics.solver import C, CX, CY, OPPOSITE, W


@dataclass
class Port:
    """A straight face (basic slices in y,x), with an inward Cartesian normal.

    Supply normal speed for a velocity boundary, otherwise prescribe density.
    Tangential velocity is zero in both cases.
    """
    rows: int | slice
    cols: int | slice
    normal: tuple[int, int]
    speed: np.ndarray | float | None = None
    density: float = 1.0

    def inward_flux(self, ux, uy):
        nx, ny = self.normal
        return (nx * ux[self.rows, self.cols] + ny * uy[self.rows, self.cols]).sum()


@dataclass
class FlowCase:
    solid: np.ndarray
    ports: tuple[Port, ...]


def parabolic_inlet(width, mean_speed):
    y = (np.arange(width) + 0.5) / width
    profile = y * (1-y)
    profile *= mean_speed / profile.mean()
    return profile


def open_boundary(f, normal, speed=None, density=1.0):
    """Reconstruct three incoming populations on a flat Zou-He boundary.

    f is (9, port width). Tangential velocity is zero. Supply normal speed
    at the inlet or omit it for a prescribed-density outlet.
    """
    nx, ny = normal
    tx, ty = -ny, nx

    def index(n, t):
        return C.index((n * nx + t * tx, n * ny + t * ty))

    known = (f[0] + f[index(0, 1)] + f[index(0, -1)] +
             2 * sum(f[index(-1, t)] for t in (-1, 0, 1)))
    if speed is None:
        normal_momentum = density - known
    else:
        normal_momentum = known * speed / (1 - speed)
    f[index(1, 0)] = f[index(-1, 0)] + 2 * normal_momentum / 3
    tangent = (f[index(0, 1)] - f[index(0, -1)]) / 2
    for t in (-1, 1):
        f[index(1, t)] = f[index(-1, -t)] + normal_momentum / 6 - t * tangent


def solve_case(case, max_steps=40000):
    """Return steady density, x/y velocities, update count, and relative residual."""
    solid = case.solid
    f = np.broadcast_to(W[:, None, None], (9, *solid.shape)).copy()
    # Mark exterior sources as walls; port reconstruction below replaces
    # incoming populations at the case-defined open faces.
    blocked = []
    for dx, dy in C:
        mask = np.roll(solid, (dy, dx), axis=(0, 1))
        if dx:
            mask[:, 0 if dx > 0 else -1] = True
        if dy:
            mask[0 if dy > 0 else -1] = True
        blocked.append(mask)
    previous = None
    for step in range(1, max_steps + 1):
        rho = f.sum(axis=0)
        ux = (CX * f).sum(axis=0) / rho
        uy = (CY * f).sum(axis=0) / rho
        if step % 200 == 0:
            field = np.stack((ux, uy))
            if previous is not None:
                residual = np.linalg.norm(field - previous) / np.linalg.norm(field)
                if residual < 1e-8:
                    break
            previous = field
        cu = CX * ux + CY * uy
        # BGK tau=1, so post-collision populations equal equilibrium.
        post = W[:, None, None] * rho * (1 + 3*cu + 4.5*cu**2 - 1.5*(ux**2 + uy**2))
        for i, (dx, dy) in enumerate(C):
            pulled = np.roll(post[i], (dy, dx), axis=(0, 1))
            f[i] = np.where(blocked[i], post[OPPOSITE[i]], pulled)
        for port in case.ports:
            open_boundary(f[:, port.rows, port.cols], port.normal, port.speed, port.density)
        f[:, solid] = W[:, None]
    else:
        raise RuntimeError("Flow did not converge")

    return rho, ux, uy, step-1, residual
