"""Search restriction height and length at fixed flow and Reynolds number."""
import argparse
import csv
from pathlib import Path

from ..optimization.design_selection import rank_feasible
from ..applications.splitter import simulate


COARSE_WIDTH = 8
RESULTS = Path(__file__).resolve().parents[3] / "results" / "restriction_study.csv"


def ranked_candidates(rows, target, tolerance):
    """Compare only coarse-grid pressures; target and tolerance use percent units."""
    lower = (target - tolerance) / 100
    upper = (target + tolerance) / 100
    coarse = (row for row in rows if int(row["width"]) == COARSE_WIDTH)
    return rank_feasible(coarse,
                         constraints=[lambda row: lower <= float(row["left_share"]) <= upper],
                         objective=lambda row: float(row["delta_p"]))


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


def geometry_key(side, height, length):
    """Within one junction and grid there is only one unrestricted control."""
    return (side, height, length) if height else ("none", 0, 0)


def cached_check(cache, known, run, width, side, height, length, baseline, report=None):
    key = geometry_key(side, height, length)
    if key in known:
        if report:
            report(dict(state="reused", grid=width, side=key[0], height=height, length=length,
                        left_share=float(known[key]["left_share"])))
        return known[key], "reused"
    row = run(width, height, length, baseline, restriction_side=side)
    with cache.open("a+", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    known[key] = row
    if report:
        report(dict(state="simulated", grid=width, side=key[0], height=height, length=length,
                    left_share=float(row["left_share"])))
    return row, "simulated"


def select_at_16(target, tolerance, run, allow_nearest=False, arms=(3, 6), report=None):
    coarse_study = list(saved_rows(RESULTS, arms))
    study = list(coarse_study)
    fine_width = 16
    scale = fine_width // COARSE_WIDTH
    cache = RESULTS.with_name("branch_checks.csv")
    for path in (RESULTS.with_name("entrance_sweep.csv"), RESULTS.with_name("selector_checks.csv"),
                 RESULTS.with_name("junction_checks.csv"), cache):
        study.extend(saved_rows(path, arms))
    # The older entrance sweep used a fixed length of one branch width.
    known = {}
    for row in study:
        if int(row["width"]) == fine_width:
            height = int(row["blocked_rows"])
            length = int(row.get("blocked_length_cells", fine_width)) if height else 0
            known[geometry_key(row.get("restriction_side", "left"), height, length)] = row

    side = "left"

    def fine_check(height, length, baseline=None):
        return cached_check(cache, known, run, fine_width, side, height, length, baseline, report)

    control, _ = fine_check(0, 0)
    baseline = float(control["delta_p"])
    control_share = float(control["left_share"])
    side = "left" if control_share > target / 100 else "right"
    if (target - tolerance) / 100 <= control_share <= (target + tolerance) / 100:
        print(f"Selected unrestricted 16-cell junction: {control_share:.4%} left.")
        return 0, 0, side
    print(f"Unrestricted split {control_share:.4%} left; restrict {side}.")
    candidates = ranked_candidates((r for r in coarse_study if r.get("restriction_side", "left") == side),
                                   target, tolerance)
    mirror = not candidates
    if mirror:
        # Reflection proposes geometry only. Never use a reflected row as a verified run.
        other = "left" if side == "right" else "right"
        candidates = ranked_candidates((r for r in saved_rows(RESULTS, arms[::-1])
                                        if r.get("restriction_side", "left") == other),
                                       100 - target, tolerance)
    for row in candidates:
        height = int(row["blocked_rows"]) * scale
        length = int(row["blocked_length_cells"]) * scale if height else 0
        fine, source = fine_check(height, length, baseline)
        share = float(fine["left_share"])
        passed = (target - tolerance) / 100 <= share <= (target + tolerance) / 100
        coarse_share = float(row["left_share"])
        if mirror:
            coarse_share = 1 - coarse_share
        print(f"{'Selected' if passed else 'Rejected'}: opening {1-height/fine_width:.1%}, "
              f"length {length/fine_width:g} branch widths; "
              f"{'mirrored coarse estimate' if mirror else 'coarse'} "
              f"{coarse_share:.2%} left, fine {share:.2%} left "
              f"({source}), fine pressure penalty {float(fine['delta_p'])/baseline-1:.2%}.")
        if passed:
            return height, length, side
    print(f"All {len(candidates)} coarse-feasible candidates checked; none passed "
          f"at 16 cells for {target:g}% +/- {tolerance:g} percentage points.")
    # Refine at the lengths of the failed candidates, in their original order.
    lengths = dict.fromkeys(int(r["blocked_length_cells"]) * scale for r in candidates
                            if int(r["blocked_rows"]))
    matching = {(h, n): r for (s, h, n), r in known.items() if s in (side, "none")}
    for length in lengths:
        geometry = refine_opening(fine_width, length, target, tolerance, matching, fine_check,
                                  baseline, arms[0 if side == "left" else 1], side)
        if geometry is not None:
            print(f"Adaptive design meets {target:g}% +/- {tolerance:g} points at 16 cells.")
            return (*geometry, side)
    if allow_nearest:
        matching = {(h, n): r for (s, h, n), r in known.items() if s in (side, "none")}
        seed = min(matching, key=lambda k: (abs(float(matching[k]["left_share"]) - target / 100),
                                            float(matching[k]["delta_p"])))
        print("Using the nearest measured 16-cell split as the 32-cell search seed.")
        return (*seed, side)
    print("No verified design found in the adaptive checks.")
    return None


def query_saved(target, tolerance):
    """Legacy 16-cell query; the command-line selector also verifies at 32."""
    return int(select_at_16(target, tolerance, measure) is None)


def refine_opening(width, length, target, tolerance, known, fine_check, baseline, arm_length=3, side="left"):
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
    openings = sorted(samples, reverse=side == "right")
    step = 1 if side == "left" else -1
    for opening in openings:
        if lower <= samples[opening] <= upper:
            evaluate(opening, length)
            return width - opening, length if opening < width else 0
    for a, b in zip(openings, openings[1:]):
        if not (samples[a] < lower and samples[b] > upper):
            continue
        print(f"At length {length}, openings {a}/{width} and {b}/{width} "
              f"bracket the target ({samples[a]:.2%} and {samples[b]:.2%} left).")
        while abs(b - a) > 1:
            share = evaluate(a + step, length)
            samples[a + step] = share
            if lower <= share <= upper:
                return width - (a + step), length
            if share > upper:
                b = a + step
            else:
                a += step
        print(f"Adjacent openings {a}/{width} ({samples[a]:.2%}) and "
              f"{b}/{width} ({samples[b]:.2%}) straddle the whole band at length {length}.")
        closer = min((a, b), key=lambda opening: abs(samples[opening] - target / 100))
        # Shortening increases flow in the restricted arm.
        direction = -step if samples[closer] < lower else step
        for neighbor in (length + direction, length - direction):
            if closer < width and 0 < neighbor < arm_length * width:
                if lower <= evaluate(closer, neighbor) <= upper:
                    return width - closer, neighbor
    return None


def verify_at_32(seed, target, tolerance, run, arms=(3, 6), report=None):
    width = 32
    seed_height, seed_length, side = seed
    known = {}
    baseline = None
    for path in RESULTS.parent.glob("fixed_*csv"):
        for row in saved_rows(path, arms):
            if int(row["width"]) != width:
                continue
            height = width - int(row["opening_cells"])
            known[geometry_key(row.get("restriction_side", "left"), height,
                               int(row["restriction_length_cells"]))] = row
            baseline = float(row["control_delta_p"])
            if row.get("control_left_share"):
                known["none", 0, 0] = dict(left_share=row["control_left_share"], delta_p=baseline)

    cache = RESULTS.with_name("branch_checks.csv")
    for path in (RESULTS.with_name("selector_32.csv"), RESULTS.with_name("junction_checks.csv"), cache):
        for row in saved_rows(path, arms):
            if int(row["width"]) != width:
                continue
            key = int(row["blocked_rows"]), int(row["blocked_length_cells"])
            known[geometry_key(row.get("restriction_side", "left"), *key)] = row
            if key == (0, 0):
                baseline = float(row["delta_p"])

    def check(key):
        return cached_check(cache, known, run, width, side, *key, baseline, report)

    control, _ = check((0, 0))
    baseline = float(control["delta_p"])
    lower, upper = (target - tolerance) / 100, (target + tolerance) / 100
    key = seed_height * 2, seed_length * 2
    control_share = float(control["left_share"])
    required_side = "left" if control_share > target / 100 else "right"
    if lower <= control_share <= upper or required_side != side:
        key = (0, 0)
    side = required_side
    tried = {}
    while True:
        row, source = check(key)
        share = float(row["left_share"])
        passed = lower <= share <= upper
        height, length = key
        print(f"32-cell {'PASS' if passed else 'MISS'} ({source}): "
              f"{side if height else 'unrestricted'} opening {width-height}/{width}, length {length} cells; "
              f"{share:.4%} left, pressure penalty {float(row['delta_p']) / baseline - 1:.4%}.")
        if passed:
            if report:
                report(dict(state="verified", grid=width, side=side if height else "none",
                            height=height, length=length, left_share=share,
                            pressure_penalty=float(row["delta_p"])/baseline - 1,
                            control_share=control_share, control_drop=baseline, source=source))
            return 0
        tried[key] = share
        # Expand from the closest measured miss first. Shortening or opening
        # the step should increase flow in the restricted arm.
        neighbors = []
        for h, n in sorted(tried, key=lambda k: abs(tried[k] - target / 100)):
            direction = -1 if tried[h, n] < lower else 1
            if side == "right":
                direction = -direction
            moves = [(h, n + direction), (h + direction, n)]
            if h == 0 and direction == 1:
                moves = [(1, 1)]
            for hh, nn in moves:
                if hh == 0:
                    nn = 0
                if 0 <= hh < width and (hh == 0 or 1 <= nn < arms[0 if side == "left" else 1] * width):
                    if (hh, nn) not in tried:
                        neighbors.append((hh, nn))
        if not neighbors:
            print("No unchecked nearby geometry in the indicated direction; no 32-cell pass.")
            return 1
        # Use measured neighbors before spending budget; do not interpolate a pass.
        key = next((k for k in neighbors if geometry_key(side, *k) in known), neighbors[0])


class BudgetExhausted(Exception):
    pass


def run_selection(target, tolerance, budget, arms=(3, 6), on_event=None):
    if not (0 <= target <= 100 and 0 <= tolerance <= 100):
        raise ValueError("Target and tolerance must be between 0 and 100.")
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("Simulation budget must be a nonnegative integer.")
    if not all(n > 0 and float(16*n).is_integer() for n in arms):
        raise ValueError("Arm lengths must span positive whole cells on the 16-cell grid.")
    history = []
    def report(event):
        history.append(event)
        if on_event:
            on_event(event)

    used = 0
    print(f"Junction: left {arms[0]:g}, right {arms[1]:g} branch widths.")

    def run(width, height, length, baseline, *, restriction_side):
        nonlocal used
        candidate = dict(grid=width, side=restriction_side if height else "none",
                         height=height, length=length)
        if used >= budget:
            report(dict(state="unverified", **candidate))
            raise BudgetExhausted(f"Budget exhausted before checking {width}-cell "
                                  f"opening {width-height}/{width}, length {length}.")
        used += 1
        report(dict(state="running", **candidate))
        return measure(width, height, length, baseline, arms=arms, restriction_side=restriction_side)

    try:
        seed = select_at_16(target, tolerance, run, allow_nearest=True, arms=arms, report=report)
        status = verify_at_32(seed, target, tolerance, run, arms, report)
    except BudgetExhausted as error:
        print(f"{error} No 32-cell pass verified.")
        status = 1
    print(f"New simulations: {used}/{budget}.")
    return dict(status=status, events=history, used=used, arms=arms, target=target,
                tolerance=tolerance, budget=budget)


def select_verified(target, tolerance, budget, arms=(3, 6)):
    return run_selection(target, tolerance, budget, arms)["status"]


def measure(width, blocked_rows, blocked_length, baseline_drop, *, arms=(3, 6), restriction_side="left"):
    """Run one shape and report pressure relative to its unrestricted control."""
    flux = 0.008
    metrics, _ = simulate(
        arms[1], left_length=arms[0], width=width, mean_speed=flux / width,
        max_steps=40000 * (width // 4) ** 2,
        blocked_rows=blocked_rows, blocked_length=blocked_length, restriction_side=restriction_side,
    )
    delta_p = (metrics["inlet_mean_density"] - 1) / 3
    row = dict(
        width=width,
        restriction_side=restriction_side if blocked_rows else "none",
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


def cli():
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
