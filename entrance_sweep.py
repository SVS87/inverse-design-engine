"""Left entrance restriction at fixed flux and branch lengths."""
import csv
from pathlib import Path

from splitter import simulate


def measure(width, blocked_rows, baseline_drop=None):
    metrics, _ = simulate(6, width=width, mean_speed=0.008 / width,
                          blocked_rows=blocked_rows, max_steps=200000)
    # Isothermal D2Q9 pressure = density / 3; both outlet densities equal 1.
    drop = (metrics["inlet_mean_density"] - 1) / 3
    if drop <= 0 or metrics["flow_imbalance"] >= 0.01:
        raise ValueError(f"Check pressure and flux at width {width}, blocked {blocked_rows}")
    row = dict(width=width, blocked_rows=blocked_rows,
               opening_fraction=1-blocked_rows/width, delta_p=drop,
               pressure_ratio=drop/baseline_drop if baseline_drop is not None else 1,
               **metrics)
    print(f"{width} cells, opening {row['opening_fraction']:.1%}: "
          f"{row['left_share']:.2%} left, pressure ratio {row['pressure_ratio']:.4f}",
          flush=True)
    return row


def main():
    coarse = [measure(8, 0)]
    for blocked in (1, 2, 3, 4):
        coarse.append(measure(8, blocked, coarse[0]["delta_p"]))
    best = min(coarse, key=lambda row: abs(row["left_share"] - 0.5))
    fine = [measure(16, 0)]
    if best["blocked_rows"]:
        fine.append(measure(16, 2 * best["blocked_rows"], fine[0]["delta_p"]))
    for first, second in zip(coarse, coarse[1:]):
        if (first["left_share"] - 0.5) * (second["left_share"] - 0.5) < 0:
            midpoint = first["blocked_rows"] + second["blocked_rows"]
            fine.append(measure(16, midpoint, fine[0]["delta_p"]))
            break
    out = Path("results")
    out.mkdir(exist_ok=True)
    with (out / "entrance_sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=coarse[0])
        writer.writeheader()
        writer.writerows(coarse + fine)


if __name__ == "__main__":
    main()
