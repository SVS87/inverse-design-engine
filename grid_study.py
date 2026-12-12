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


def saved_rows(path, arms):
    if path.exists():
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                junction = (float(row.get("left_arm_widths") or 3),
                            float(row.get("right_arm_widths") or 6))
                if junction == arms:
                    yield row


def select_at_16(target, tolerance, run, allow_nearest=False, arms=(3, 6)):
    study = list(saved_rows(RESULTS, arms))
    candidates = ranked_candidates(study, target, tolerance)
    if not candidates:
        print(f"No tested coarse-grid geometry meets {target:g}% left "
              f"+/- {tolerance:g} percentage points.")
        if not allow_nearest:
            return None

    fine_width = 16
    scale = fine_width // COARSE_WIDTH
    cache = RESULTS.with_name("junction_checks.csv")
    for path in (RESULTS.with_name("entrance_sweep.csv"), RESULTS.with_name("selector_checks.csv"), cache):
        study.extend(saved_rows(path, arms))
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
        row = run(fine_width, height, length, baseline)
        with cache.open("a+", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        known[key] = row
        return row, "simulated"

    control, _ = fine_check(0, 0)
    baseline = float(control["delta_p"])
    if (target - tolerance) / 100 <= float(control["left_share"]) <= (target + tolerance) / 100:
        print(f"Selected unrestricted 16-cell junction: {float(control['left_share']):.4%} left.")
        return 0, 0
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
            return height, length
    print(f"All {len(candidates)} coarse-feasible candidates checked; none passed "
          f"at 16 cells for {target:g}% +/- {tolerance:g} percentage points.")
    # Refine at the lengths of the failed candidates, in their original order.
    lengths = dict.fromkeys(int(r["blocked_length_cells"]) * scale for r in candidates
                            if int(r["blocked_rows"]))
    for length in lengths:
        geometry = refine_opening(fine_width, length, target, tolerance, known, fine_check, baseline, arms[0])
        if geometry is not None:
            print(f"Adaptive design meets {target:g}% +/- {tolerance:g} points at 16 cells.")
            return geometry
    if allow_nearest:
        seed = min(known, key=lambda k: (abs(float(known[k]["left_share"]) - target / 100),
                                         float(known[k]["delta_p"])))
        print("Using the nearest measured 16-cell split as the 32-cell search seed.")
        return seed
    print("No verified design found in the adaptive checks.")
    return None


def query_saved(target, tolerance):
    """Legacy 16-cell query; the command-line selector also verifies at 32."""
    return int(select_at_16(target, tolerance, measure) is None)


def refine_opening(width, length, target, tolerance, known, fine_check, baseline, left_length=3):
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
            return width - opening, length if opening < width else 0
    for a, b in zip(openings, openings[1:]):
        if not (samples[a] < lower and samples[b] > upper):
            continue
        print(f"At length {length}, openings {a}/{width} and {b}/{width} "
              f"bracket the target ({samples[a]:.2%} and {samples[b]:.2%} left).")
        while b - a > 1:
            share = evaluate(a + 1, length)
            samples[a + 1] = share
            if lower <= share <= upper:
                return width - (a + 1), length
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
            if closer < width and 0 < neighbor < left_length * width:
                if lower <= evaluate(closer, neighbor) <= upper:
                    return width - closer, neighbor
    return None


def verify_at_32(seed, target, tolerance, run, arms=(3, 6)):
    width = 32
    known = {}
    baseline = None
    for path in RESULTS.parent.glob("fixed_*csv"):
        for row in saved_rows(path, arms):
            if int(row["width"]) != width:
                continue
            height = width - int(row["opening_cells"])
            known[height, int(row["restriction_length_cells"])] = row
            baseline = float(row["control_delta_p"])
            if row.get("control_left_share"):
                known[0, 0] = dict(left_share=row["control_left_share"], delta_p=baseline)

    cache = RESULTS.with_name("junction_checks.csv")
    for path in (RESULTS.with_name("selector_32.csv"), cache):
        for row in saved_rows(path, arms):
            if int(row["width"]) != width:
                continue
            key = int(row["blocked_rows"]), int(row["blocked_length_cells"])
            known[key] = row
            if key == (0, 0):
                baseline = float(row["delta_p"])

    def check(key):
        if key in known:
            return known[key], "reused"
        row = run(width, *key, baseline)
        with cache.open("a+", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        known[key] = row
        return row, "simulated"

    if baseline is None:
        control, _ = check((0, 0))
        baseline = float(control["delta_p"])
    lower, upper = (target - tolerance) / 100, (target + tolerance) / 100
    key = seed[0] * 2, seed[1] * 2
    if (0, 0) in known and lower <= float(known[0, 0]["left_share"]) <= upper:
        key = (0, 0)
    tried = {}
    while True:
        row, source = check(key)
        share = float(row["left_share"])
        passed = lower <= share <= upper
        height, length = key
        print(f"32-cell {'PASS' if passed else 'MISS'} ({source}): "
              f"opening {width-height}/{width}, length {length} cells; "
              f"{share:.4%} left, pressure penalty {float(row['delta_p']) / baseline - 1:.4%}.")
        if passed:
            return 0
        tried[key] = share
        # Expand from the closest measured miss first. Shortening or opening
        # the step should increase left flow; length gives the smaller change.
        neighbors = []
        for h, n in sorted(tried, key=lambda k: abs(tried[k] - target / 100)):
            direction = -1 if tried[h, n] < lower else 1
            moves = [(h, n + direction), (h + direction, n)]
            if h == 0 and direction == 1:
                moves = [(1, 1)]
            for hh, nn in moves:
                if hh == 0:
                    nn = 0
                if 0 <= hh < width and (hh == 0 or 1 <= nn < arms[0] * width):
                    if (hh, nn) not in tried:
                        neighbors.append((hh, nn))
        if not neighbors:
            print("No unchecked nearby geometry in the indicated direction; no 32-cell pass.")
            return 1
        # Use measured neighbors before spending budget; do not interpolate a pass.
        key = next((k for k in neighbors if k in known), neighbors[0])


class BudgetExhausted(Exception):
    pass


def select_verified(target, tolerance, budget, arms=(3, 6)):
    used = 0
    print(f"Junction: left {arms[0]:g}, right {arms[1]:g} branch widths.")

    def run(width, height, length, baseline):
        nonlocal used
        if used >= budget:
            raise BudgetExhausted(f"Budget exhausted before checking {width}-cell "
                                  f"opening {width-height}/{width}, length {length}.")
        used += 1
        return measure(width, height, length, baseline, arms=arms)

    try:
        seed = select_at_16(target, tolerance, run, allow_nearest=True, arms=arms)
        status = verify_at_32(seed, target, tolerance, run, arms)
    except BudgetExhausted as error:
        print(f"{error} No 32-cell pass verified.")
        status = 1
    print(f"New simulations: {used}/{budget}.")
    return status


def measure(width, blocked_rows, blocked_length, baseline_drop, *, arms=(3, 6)):
    """Run one shape and report pressure relative to its unrestricted control."""
    flux = 0.008
    metrics, _ = simulate(
        arms[1], left_length=arms[0], width=width, mean_speed=flux / width,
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
        "select", help="select a geometry and verify its split at 32 cells")
    select.add_argument("--target", required=True, type=float, help="percent flow left")
    select.add_argument("--tolerance", type=float, default=1,
                        help="inclusive tolerance in percentage points (default: 1)")
    select.add_argument("--budget", type=int, default=3,
                        help="maximum new simulations across all grids (default: 3; 0: saved only)")
    select.add_argument("--left-length", type=float, default=3, help="left arm in branch widths (default: 3)")
    select.add_argument("--right-length", type=float, default=6, help="right arm in branch widths (default: 6)")
    args = parser.parse_args()
    if args.command == "select":
        if not (0 <= args.target <= 100 and 0 <= args.tolerance <= 100):
            select.error("target and tolerance must each be between 0 and 100")
        if args.budget < 0:
            select.error("budget must be nonnegative")
        arms = (args.left_length, args.right_length)
        if not all(n > 0 and float(16 * n).is_integer() for n in arms):
            select.error("arm lengths must span a positive whole number of cells on the 16-cell grid")
        raise SystemExit(select_verified(args.target, args.tolerance, args.budget, arms))
    main()
