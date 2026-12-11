"""Compare the asymmetric T-junction at fixed Reynolds number and geometry."""
import csv
from pathlib import Path

from splitter import simulate


def main():
    # With fixed lattice viscosity, U * width must stay constant for fixed Re.
    flux = 0.008
    rows = []
    for width in (8, 12, 16):
        mean_speed = flux / width
        metrics, _ = simulate(6, width=width, mean_speed=mean_speed,
                              max_steps=40000 * (width // 4)**2)
        rows.append(dict(width=width, mean_speed=mean_speed, **metrics))
        print(f"{width} cells: {metrics['left_share']:.4%} left, "
              f"{metrics['flow_imbalance']:.4%} flow imbalance", flush=True)

    out = Path("results")
    out.mkdir(exist_ok=True)
    with (out / "grid_study.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()