"""Steady low-Mach T-junction flow, in lattice units."""
import csv
from pathlib import Path

import numpy as np

from ..physics.flow_case import FlowCase, Port, open_boundary, parabolic_inlet, solve_case


def junction_case(right_lengths, width=8, mean_speed=0.001, *,
                  blocked_rows=0, blocked_length=None, left_length=3, restriction_side="left"):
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
    if restriction_side not in ("left", "right"):
        raise ValueError("restriction_side must be left or right")
    arm_cells = arm if restriction_side == "left" else int(right_cells)
    if not isinstance(blocked_length, int) or not 0 <= blocked_length <= arm_cells:
        raise ValueError("blocked_length must fit inside the restricted arm")
    start = arm - blocked_length if restriction_side == "left" else arm + width
    solid[floor:floor + blocked_rows, start:start + blocked_length] = True
    inlet = Port(0, stem, (0, 1), speed=parabolic_inlet(width, mean_speed))
    left = Port(slice(floor, None), 0, (1, 0))
    right = Port(slice(floor, None), -1, (-1, 0))
    return FlowCase(solid, (inlet, left, right))


def simulate(right_lengths, width=8, mean_speed=0.001, max_steps=40000, *,
             blocked_rows=0, blocked_length=None, left_length=3, restriction_side="left"):
    case = junction_case(right_lengths, width, mean_speed, blocked_rows=blocked_rows,
                         blocked_length=blocked_length, left_length=left_length,
                         restriction_side=restriction_side)
    inlet, left, right = case.ports
    rho, ux, uy, steps, residual = solve_case(case, max_steps)
    q_in = inlet.inward_flux(ux, uy)
    q_left = -left.inward_flux(ux, uy)
    q_right = -right.inward_flux(ux, uy)
    row = dict(left_arm_widths=left_length, right_arm_widths=right_lengths, steps=steps, Q_in=q_in,
               Q_left=q_left, Q_right=q_right, left_share=q_left/(q_left+q_right),
               flow_imbalance=abs(q_left+q_right-q_in)/q_in,
               inlet_mean_density=rho[inlet.rows, inlet.cols].mean(),
               residual=residual)
    return row, np.where(case.solid, np.nan, np.hypot(ux, uy))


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
