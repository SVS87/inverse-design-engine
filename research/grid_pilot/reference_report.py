"""Print Markdown tables for the targeted study from the recorded histories."""
import csv
import math

from .pilot import HERE


def read(label):
    with (HERE/"reference_history"/f"{label}.csv").open(newline="") as stream:
        return [{k: float(v) for k,v in row.items() if k != "design"}
                for row in csv.DictReader(stream)]


def report():
    with (HERE/"measurements.csv").open(newline="") as stream:
        pilot = {(r["design"],int(r["n"])): float(r["outlet1_share"])*100
                 for r in csv.DictReader(stream)}
    designs = ("split29","split30")
    cold = {d:read(f"{d}_32") for d in designs}
    warm = {d:read(f"{d}_32_warm")[-1] for d in designs}
    fine = {d:read(f"{d}_64")[-1] for d in designs}
    print("### Stopping the same 32-cell trajectory earlier")
    print("\n|Design|First residual below|Updates|Left (%)|Change to final (points)|D|")
    print("|---|---:|---:|---:|---:|---:|")
    for d, rows in cold.items():
        end = rows[-1]["left_pct"]
        for tol in (1e-4,1e-6,1e-8,1e-9,1e-10):
            row = next(r for r in rows if r["residual"] < tol)
            share = row["left_pct"]
            print(f"|{d}|{tol:g}|{row['updates']:.0f}|{share:.9f}|{end-share:+.3g}|{row['D']:.9f}|")
    print("\n### Final measurements")
    print("\n|Design|N, start|Updates after start|Final residual|Left (%)|"
          "Margin above 54 (points)|D|Raw dp|Setup / total (s)|Peak MiB|")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in designs:
        for desc,row in (("32 rest",cold[d][-1]),("32 warm",warm[d]),("64 warm",fine[d])):
            print(f"|{d}|{desc}|{row['updates']:.0f}|{row['residual']:.3g}|"
                  f"{row['left_pct']:.9f}|{row['left_pct']-54:+.6f}|{row['D']:.8f}|"
                  f"{row['dp']:.10g}|{row['setup_seconds']:.1f} / {row['seconds']:.1f}|{row['peak_mib']:.1f}|")
    print("\n### Spatial sensitivity (percentage points)")
    print("\n|Design|64 minus 32|64 +/- one observed grid change (%)|"
          "Extrapolated left %, assumed p=1 / p=2|")
    print("|---|---:|---:|---:|")
    t128, m128 = 0., 0.
    for d in designs:
        row = fine[d]
        val = row["left_pct"]
        diff = val-cold[d][-1]["left_pct"]
        print(f"|{d}|{diff:+.6f}|{val-abs(diff):.5f} to {val+abs(diff):.5f}|"
              f"{val+diff:.5f} / {val+diff/3:.5f}|")
        t128 += 8*row["setup_seconds"] + 16*(row["seconds"]-row["setup_seconds"])
        m128 = max(m128,row["peak_mib"]**2/warm[d]["peak_mib"])
    s16 = pilot["split30",16]
    s32 = cold["split30"][-1]["left_pct"]
    s64 = fine["split30"]["left_pct"]
    ratio = (s16-s32)/(s32-s64)
    if ratio > 1:
        p = math.log2(ratio)
        print(f"\nExact-mask split30 triplet: observed p={p:.3f}; "
              f"one-term extrapolation {s64+(s64-s32)/(ratio-1):.5f}% left.")
    else:
        print("\nExact-mask split30 triplet does not support positive-order monotone extrapolation.")
    print(f"\nN=128 two-design planning scenario: {t128/3600:.2f} serial hours, "
          f"{m128/1024:.2f} GiB largest worker. Not measured.")


if __name__ == "__main__":
    report()
