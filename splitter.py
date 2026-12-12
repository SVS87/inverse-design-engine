"""Steady low-Mach T-junction flow, in lattice units."""
import csv
from pathlib import Path

import numpy as np

from solver import C, CX, CY, OPPOSITE, W


def open_boundary(f, normal, speed=None):
    """Reconstruct three incoming populations on a flat Zou-He boundary.

    f is (9, port width). Tangential velocity is zero. Supply normal speed
    at the inlet or omit it for a reference-density (unit density) outlet.
    """
    nx, ny = normal
    tx, ty = -ny, nx

    def index(n, t):
        return C.index((n * nx + t * tx, n * ny + t * ty))

    known = (f[0] + f[index(0, 1)] + f[index(0, -1)] +
             2 * sum(f[index(-1, t)] for t in (-1, 0, 1)))
    if speed is None:
        normal_momentum = 1 - known
    else:
        normal_momentum = known * speed / (1 - speed)
    f[index(1, 0)] = f[index(-1, 0)] + 2 * normal_momentum / 3
    tangent = (f[index(0, 1)] - f[index(0, -1)]) / 2
    for t in (-1, 1):
        f[index(1, t)] = f[index(-1, -t)] + normal_momentum / 6 - t * tangent


def simulate(right_lengths, width=8, mean_speed=0.001, max_steps=40000, *,
             blocked_rows=0, blocked_length=None, left_length=3):
    """Outlet arm lengths exclude the junction; the inlet stem stays three widths."""
    left_cells, right_cells = left_length * width, right_lengths * width
    if not all(float(n).is_integer() and n > 0 for n in (left_cells, right_cells)):
        raise ValueError("Each arm must span a positive whole number of lattice cells")
    arm = int(left_cells)
    floor = 3 * width
    height = floor + width
    length = arm + width + int(right_cells)
    solid = np.ones((height, length), dtype=bool)
    solid[floor:, :] = False
    stem = slice(arm, arm + width)
    solid[:, stem] = False
    if not isinstance(blocked_rows, int) or not 0 <= blocked_rows < width:
        raise ValueError("blocked_rows must be an integer below the branch width and at least zero")
    if blocked_length is None:
        blocked_length = width
    if (not isinstance(blocked_length, int) or
            not 0 <= blocked_length <= arm):
        raise ValueError("blocked_length must be an integer from zero to the left arm length")
    # Raise the floor immediately left of the junction.  The default is one
    # branch width for compatibility with the original height-only study.
    solid[floor:floor + blocked_rows, arm - blocked_length:arm] = True
    f = np.broadcast_to(W[:, None, None], (9, height, length)).copy()
    y = (np.arange(width) + 0.5) / width
    inlet = y * (1-y)
    inlet *= mean_speed / inlet.mean()
    # Mark exterior sources as walls; port reconstruction below replaces
    # all populations entering through the three open faces.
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
        open_boundary(f[:, 0, stem], (0, 1), inlet)
        open_boundary(f[:, floor:, 0], (1, 0))
        open_boundary(f[:, floor:, -1], (-1, 0))
        f[:, solid] = W[:, None]
    else:
        raise RuntimeError("Flow did not converge")

    q_in = uy[0, stem].sum()
    q_left = -ux[floor:, 0].sum()
    q_right = ux[floor:, -1].sum()
    row = dict(left_arm_widths=left_length, right_arm_widths=right_lengths, steps=step-1, Q_in=q_in,
               Q_left=q_left, Q_right=q_right, left_share=q_left/(q_left+q_right),
               flow_imbalance=abs(q_left+q_right-q_in)/q_in, inlet_mean_density=rho[0, stem].mean(),
               residual=residual)
    return row, np.where(solid, np.nan, np.hypot(ux, uy))


def main():
    import matplotlib.pyplot as plt
    out = Path("results")
    out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    rows = []
    for ax, lengths in zip(axes, (3, 6)):
        row, speed = simulate(lengths)
        rows.append(row)
        print(row, flush=True)
        im = ax.imshow(speed, origin="lower", vmin=0, vmax=0.0016,
                       cmap="viridis", interpolation="nearest")
        ax.set_title(f"Left arm 3 widths, right arm {lengths} widths"
                     f"   |   {row['left_share']:.1%} exits left")
        ax.set_axis_off()
    fig.colorbar(im, ax=axes, label="Speed (lattice units)", shrink=0.8)
    fig.savefig(out / "splitter.png", dpi=160)
    with (out / "splitter.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if not (0.49 <= rows[0]["left_share"] <= 0.51 and
            rows[1]["left_share"] > 0.51 and
            all(r["flow_imbalance"] < 0.01 and min(r["Q_left"], r["Q_right"]) > 0
                for r in rows)):
        raise RuntimeError("Splitter benchmark failed")


if __name__ == "__main__":
    main()
