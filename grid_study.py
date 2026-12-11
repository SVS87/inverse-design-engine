"""Search restriction height and length at fixed flow and Reynolds number."""
import argparse
import csv
from pathlib import Path

from splitter import simulate


COARSE_WIDTH = 8
RESULTS = Path("results/restriction_study.csv")


def ranked_candidates(rows, target, tolerance):
    """Compare only coarse-grid pressures; target and tolerance use percent units."""
    lower = (target - tolerance) / 100
    upper = (target + tolerance) / 100
    feasible = (row for row in rows if int(row["width"]) == COARSE_WIDTH
                and lower <= float(row["left_share"]) <= upper)
    return sorted(feasible, key=lambda row: float(row["delta_p"]))


def select_design(rows, target, tolerance):
    return next(iter(ranked_candidates(rows, target, tolerance)), None)


def query_saved(target, tolerance):
    with RESULTS.open(newline="") as stream:
        study = list(csv.DictReader(stream))
    candidates = ranked_candidates(study, target, tolerance)
    if not candidates:
        print(f"No tested coarse-grid geometry meets {target:g}% left "
              f"+/- {tolerance:g} percentage points.")
        return 1

    fine_width = 16
    scale = fine_width // COARSE_WIDTH
    cache = RESULTS.with_name("selector_checks.csv")
    for path in (RESULTS.with_name("entrance_sweep.csv"), cache):
        if path.exists():
            with path.open(newline="") as stream:
                study.extend(csv.DictReader(stream))
    # The older entrance sweep used a fixed length of one branch width.
    known = {}
    for row in study:
        if int(row["width"]) == fine_width:
            height = int(row["blocked_rows"])
            length = int(row.get("blocked_length_cells", fine_width)) if height else 0
            known[height, length] = row

    def fine_check(height, length, baseline=None):
        key = (height, length if height else 0)
        if key in known:
            return known[key], "reused"
        row = measure(fine_width, height, length, baseline)
        with cache.open("a+", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        known[key] = row
        return row, "simulated"

    control, _ = fine_check(0, 0)
    baseline = float(control["delta_p"])
    for row in candidates:
        height = int(row["blocked_rows"]) * scale
        length = int(row["blocked_length_cells"]) * scale if height else 0
        fine, source = fine_check(height, length, baseline)
        share = float(fine["left_share"])
        passed = (target - tolerance) / 100 <= share <= (target + tolerance) / 100
        print(f"{'Selected' if passed else 'Rejected'}: opening {1-height/fine_width:.1%}, "
              f"length {length/fine_width:g} branch widths; "
              f"coarse {float(row['left_share']):.2%} left, fine {share:.2%} left "
              f"({source}), fine pressure penalty {float(fine['delta_p'])/baseline-1:.2%}.")
        if passed:
            return 0
    print(f"All {len(candidates)} coarse-feasible candidates checked; none passed "
          f"at 16 cells for {target:g}% +/- {tolerance:g} percentage points.")
    # Refine at the lengths of the failed candidates, in their original order.
    lengths = dict.fromkeys(int(r["blocked_length_cells"]) * scale for r in candidates
                            if int(r["blocked_rows"]))
    for length in lengths:
        if refine_opening(fine_width, length, target, tolerance, known, fine_check, baseline):
            print(f"Adaptive design meets {target:g}% +/- {tolerance:g} points at 16 cells.")
            return 0
    print("No verified design found in the adaptive checks.")
    return 1


def refine_opening(width, length, target, tolerance, known, fine_check, baseline):
    lower, upper = (target - tolerance) / 100, (target + tolerance) / 100

    def evaluate(opening, step_length):
        row, source = fine_check(width - opening, step_length, baseline)
        share = float(row["left_share"])
        print(f"Adaptive: opening {opening}/{width}, length {step_length} cells: "
              f"{share:.2%} left ({source}), fine pressure penalty "
              f"{float(row['delta_p']) / baseline - 1:.2%}.")
        return share

    # A zero-height step is the fully open endpoint at every length.
    samples = {width: float(known[0, 0]["left_share"])}
    for (height, measured_length), row in known.items():
        if measured_length == length:
            samples[width - height] = float(row["left_share"])
    openings = sorted(samples)
    for opening in openings:
        if lower <= samples[opening] <= upper:
            evaluate(opening, length)
            return True
    for a, b in zip(openings, openings[1:]):
        if not (samples[a] < lower and samples[b] > upper):
            continue
        print(f"At length {length}, openings {a}/{width} and {b}/{width} "
              f"bracket the target ({samples[a]:.2%} and {samples[b]:.2%} left).")
        while b - a > 1:
            share = evaluate(a + 1, length)
            samples[a + 1] = share
            if lower <= share <= upper:
                return True
            if share > upper:
                b = a + 1
            else:
                a += 1
        print(f"Adjacent openings {a}/{width} ({samples[a]:.2%}) and "
              f"{b}/{width} ({samples[b]:.2%}) straddle the whole band at length {length}.")
        closer = min((a, b), key=lambda opening: abs(samples[opening] - target / 100))
        # Shorten the step to raise left flow; lengthen it to lower left flow.
        direction = -1 if samples[closer] < lower else 1
        for neighbor in (length + direction, length - direction):
            if closer < width and 0 < neighbor <= 3 * width:
                if lower <= evaluate(closer, neighbor) <= upper:
                    return True
    return False


def measure(width, blocked_rows, blocked_length, baseline_drop):
    """Run one shape and report pressure relative to its unrestricted control."""
    flux = 0.008
    metrics, _ = simulate(
        6, width=width, mean_speed=flux / width,
        max_steps=40000 * (width // 4) ** 2,
        blocked_rows=blocked_rows, blocked_length=blocked_length,
    )
    delta_p = (metrics["inlet_mean_density"] - 1) / 3
    row = dict(
        width=width,
        blocked_rows=blocked_rows,
        opening_fraction=1 - blocked_rows / width,
        blocked_length_cells=blocked_length,
        blocked_length_fraction=blocked_length / width,
        delta_p=delta_p,
        pressure_ratio=delta_p / baseline_drop if baseline_drop is not None else 1.0,
        **metrics,
    )
    print(f"{width} cells, height {blocked_rows}, length {blocked_length}: "
          f"{row['left_share']:.2%} left, pressure ratio "
          f"{row['pressure_ratio']:.4f}", flush=True)
    return row


def main():
    # U * width stays constant, so the Reynolds number is fixed as width changes.
    width = COARSE_WIDTH
    baseline_metrics, _ = simulate(6, width=width, mean_speed=0.008 / width,
                                   max_steps=40000 * (width // 4) ** 2)
    baseline_drop = (baseline_metrics["inlet_mean_density"] - 1) / 3
    rows = [measure(width, 0, width, baseline_drop)]

    # Include the original one-width step as a control, then vary both design
    # variables on a small, reproducible grid of lattice-cell geometries.
    for blocked_length in (width // 2, width, 3 * width // 2, 2 * width):
        for blocked_rows in range(1, width):
            if blocked_length == width and blocked_rows == 0:
                continue
            rows.append(measure(width, blocked_rows, blocked_length, baseline_drop))

    best = select_design(rows, 50, 1)
    if best is None:
        raise RuntimeError("No tested geometry meets the 49-51% left-flow target")
    print("Selected coarse design: "
          f"height {best['blocked_rows']}, length {best['blocked_length_cells']} "
          f"cells; {best['left_share']:.2%} left, "
          f"pressure ratio {best['pressure_ratio']:.4f}", flush=True)

    fine_width = 16
    scale = fine_width // width
    fine_baseline, _ = simulate(6, width=fine_width,
                                mean_speed=0.008 / fine_width,
                                max_steps=40000 * (fine_width // 4) ** 2)
    fine_baseline_drop = (fine_baseline["inlet_mean_density"] - 1) / 3
    fine = [measure(fine_width, 0, fine_width, fine_baseline_drop),
            measure(fine_width, best["blocked_rows"] * scale,
                    best["blocked_length_cells"] * scale,
                    fine_baseline_drop)]
    fine_best = fine[-1]
    if not 0.49 <= fine_best["left_share"] <= 0.51:
        print("Warning: the selected design misses the target on the finer grid",
              flush=True)

    out = Path("results")
    out.mkdir(exist_ok=True)
    with RESULTS.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows + fine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_subparsers(dest="command").add_parser(
        "select", help="verify coarse-feasible designs at 16 cells in coarse pressure order")
    select.add_argument("--target", required=True, type=float, help="percent flow left")
    select.add_argument("--tolerance", type=float, default=1,
                        help="inclusive tolerance in percentage points (default: 1)")
    args = parser.parse_args()
    if args.command == "select":
        if not (0 <= args.target <= 100 and 0 <= args.tolerance <= 100):
            select.error("target and tolerance must each be between 0 and 100")
        raise SystemExit(query_saved(args.target, args.tolerance))
    main()
