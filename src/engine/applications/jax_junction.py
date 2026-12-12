"""Sharp and smooth CPU/float64 models of the fixed 16-cell, 3/6-arm junction."""
import jax
import jax.numpy as jnp
import numpy as np

from ..physics.solver import C, CX, CY, OPPOSITE, W


WIDTH = 16
FLOOR = 3 * WIDTH
STEM = slice(3 * WIDTH, 4 * WIDTH)
MEAN_SPEED = 0.008 / WIDTH
MAX_STEPS = 40000
def boundary(port, normal, speed=None):
    """Zou-He reconstruction with zero tangential velocity (unit outlet density)."""
    nx, ny = normal

    def i(n, t):
        return C.index((n * nx - t * ny, n * ny + t * nx))

    known = (port[0] + port[i(0, 1)] + port[i(0, -1)] +
             2 * sum(port[i(-1, t)] for t in (-1, 0, 1)))
    momentum = 1 - known if speed is None else known * speed / (1 - speed)
    tangent = (port[i(0, 1)] - port[i(0, -1)]) / 2
    port = port.at[i(1, 0)].set(port[i(-1, 0)] + 2 * momentum / 3)
    for t in (-1, 1):
        port = port.at[i(1, t)].set(port[i(-1, -t)] + momentum / 6 - t * tangent)
    return port


def fields(f):
    rho = f.sum(axis=0)
    return rho, (CX * f).sum(axis=0) / rho, (CY * f).sum(axis=0) / rho


@jax.jit
def advance(f, steps, solid, blocked, inlet):
    def step(_, f):
        rho, ux, uy = fields(f)
        cu = CX * ux + CY * uy
        post = W[:, None, None] * rho * (1 + 3*cu + 4.5*cu**2 - 1.5*(ux**2 + uy**2))
        f = jnp.stack([jnp.where(blocked[i], post[OPPOSITE[i]],
                                 jnp.roll(post[i], (dy, dx), axis=(0, 1)))
                       for i, (dx, dy) in enumerate(C)])
        f = f.at[:, 0, STEM].set(boundary(f[:, 0, STEM], (0, 1), inlet))
        f = f.at[:, FLOOR:, 0].set(boundary(f[:, FLOOR:, 0], (1, 0)))
        f = f.at[:, FLOOR:, -1].set(boundary(f[:, FLOOR:, -1], (-1, 0)))
        return jnp.where(solid, W[:, None, None], f)

    f = jax.lax.fori_loop(0, steps, step, f)
    return f, fields(f)


def solve_jax(height, length):
    solid = np.ones((4 * WIDTH, 10 * WIDTH), dtype=bool)
    solid[FLOOR:, :] = False
    solid[:, STEM] = False
    solid[FLOOR:FLOOR + height, STEM.start - length:STEM.start] = True
    blocked = []
    for dx, dy in C:
        mask = np.roll(solid, (dy, dx), axis=(0, 1))
        if dx:
            mask[:, 0 if dx > 0 else -1] = True
        if dy:
            mask[0 if dy > 0 else -1] = True
        blocked.append(mask)
    y = (np.arange(WIDTH) + 0.5) / WIDTH
    inlet = y * (1 - y)
    inlet *= MEAN_SPEED / inlet.mean()
    f = jnp.broadcast_to(jnp.asarray(W)[:, None, None], (9, *solid.shape))
    assert f.dtype == jnp.float64 and f.device.platform == "cpu"
    solid, blocked, inlet = map(jnp.asarray, (solid, np.stack(blocked), inlet))
    previous = None
    for step in range(200, MAX_STEPS + 1, 200):
        # NumPy checks before the update numbered 200, then every 200 updates.
        f, macros = advance(f, 199 if previous is None else 200, solid, blocked, inlet)
        rho, ux, uy = map(np.asarray, macros)
        field = np.stack((ux, uy))
        if previous is not None:
            residual = np.linalg.norm(field - previous) / np.linalg.norm(field)
            if residual < 1e-8:
                q_in = uy[0, STEM].sum()
                q_left, q_right = -ux[FLOOR:, 0].sum(), ux[FLOOR:, -1].sum()
                return dict(left_share=q_left / (q_left + q_right),
                            delta_p=(rho[0, STEM].mean() - 1) / 3,
                            flow_imbalance=abs(q_left + q_right - q_in) / q_in)
        previous = field
    raise RuntimeError("JAX junction did not converge")


def smooth_run(height, *, max_updates=60000):
    """Run 60,000 updates, optionally continuing until the velocity check passes."""
    if max_updates < 60000 or max_updates % 200:
        raise ValueError("max_updates must be at least 60000 and a multiple of 200")
    ny, nx = 4 * WIDTH, 10 * WIDTH
    y, x = jnp.indices((ny, nx))
    wall = (y < FLOOR) & ((x < STEM.start) | (x >= STEM.stop))
    ledge = (x >= STEM.start - 24) & (x < STEM.start)
    # Two-cell transition centered at the requested height (cell-center sampling).
    t = jnp.clip((y + 0.5 - FLOOR - height + 1) / 2, 0., 1.)
    fluid = jnp.where(wall, 0., jnp.where(ledge, t*t*(3 - 2*t), 1.))
    transmission = []
    for dx, dy in C:
        inside = (x-dx >= 0) & (x-dx < nx) & (y-dy >= 0) & (y-dy < ny)
        transmission.append(inside * fluid * jnp.roll(fluid, (dy, dx), axis=(0, 1)))

    yp = (jnp.arange(WIDTH) + 0.5) / WIDTH
    inlet = yp * (1 - yp)
    inlet *= MEAN_SPEED / inlet.mean()
    weights = W[:, None, None]

    def step(_, f):
        rho, ux, uy = fields(f)
        cu = CX * ux + CY * uy
        post = weights * rho * (1 + 3*cu + 4.5*cu**2 - 1.5*(ux**2 + uy**2))
        populations = []
        for i, (dx, dy) in enumerate(C):
            streamed = jnp.roll(post[i], (dy, dx), axis=(0, 1))
            reflected = post[OPPOSITE[i]]
            populations.append(transmission[i]*streamed + (1-transmission[i])*reflected)
        f = jnp.stack(populations)
        f = f.at[:, 0, STEM].set(boundary(f[:, 0, STEM], (0, 1), inlet))
        f = f.at[:, FLOOR:, 0].set(boundary(f[:, FLOOR:, 0], (1, 0)))
        f = f.at[:, FLOOR:, -1].set(boundary(f[:, FLOOR:, -1], (-1, 0)))
        return jnp.where(wall, weights, f)

    def readout(f):
        rho, ux, uy = fields(f)
        left, right = -ux[FLOOR:, 0].sum(), ux[FLOOR:, -1].sum()
        return left / (left + right), (rho[0, STEM].mean() - 1) / 3, jnp.stack((ux, uy))

    f = jnp.broadcast_to(jnp.asarray(weights), (9, ny, nx))
    def checked_block(f, updates):
        f = jax.lax.fori_loop(0, updates - 200, step, f)
        before, _, previous = readout(f)
        f = jax.lax.fori_loop(0, 200, step, f)
        share, drop, velocity = readout(f)
        residual = jnp.linalg.norm(velocity - previous) / jnp.linalg.norm(velocity)
        return f, share, drop, residual, before

    state = checked_block(f, 60000)
    if max_updates > 60000:
        def extend(state):
            updates, fields = state
            count = jnp.minimum(2000, max_updates - updates)
            return updates + count, checked_block(fields[0], count)

        _, state = jax.lax.while_loop(
            lambda s: (s[0] < max_updates) & (s[1][3] >= 1e-9),
            extend, (60000, state))
    _, share, drop, residual, before = state
    return share, drop, residual, before
