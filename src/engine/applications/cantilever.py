"""Lightest rectangular cantilever under a transverse point load at its tip."""
from math import isfinite

from ..optimization.design_selection import rank_feasible
from ..physics.structural import LENGTH, LOAD, MODULUS, DENSITY, SectionResult, evaluate

CATALOG = ((12, 20), (5, 25), (25, 12), (10, 20))


def failures(row, stress_limit, deflection_limit):
    reasons = []
    if row.stress_mpa > stress_limit:
        reasons.append("Stress exceeds limit")
    if row.deflection_mm > deflection_limit:
        reasons.append("Deflection exceeds limit")
    return reasons


def lightest(results, stress_limit, deflection_limit):
    ranked = rank_feasible(results,
                           constraints=[lambda r: not failures(r, stress_limit, deflection_limit)],
                           objective=lambda r: r.mass_kg)
    return next(iter(ranked), None)


def size_catalog(sections=CATALOG, *, span_mm=200, load_n=100, modulus_gpa=200,
                 density_kg_m3=8000, stress_limit=35, deflection_limit=0.22):
    for name, value in (("Span", span_mm), ("Young's modulus", modulus_gpa),
                        ("Density", density_kg_m3), ("Stress limit", stress_limit),
                        ("Deflection limit", deflection_limit)):
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if not isfinite(load_n) or load_n < 0:
        raise ValueError("Tip load magnitude must be finite and nonnegative.")
    rows = []
    for b, h in sections:
        if not all(isfinite(v) and v > 0 for v in (b, h)):
            raise ValueError("Every section needs positive, finite width and bending height.")
        rows.append(evaluate(b, h, span_mm=span_mm, load_n=load_n, modulus_mpa=1000*modulus_gpa,
                             density_kg_mm3=density_kg_m3/1e9))
    if not rows:
        raise ValueError("Enter at least one section.")
    return lightest(rows, stress_limit, deflection_limit), [
        (r, failures(r, stress_limit, deflection_limit)) for r in rows]


def main():
    for limit in (0.22, 0.10):
        best, checks = size_catalog(deflection_limit=limit)
        print(f"Limits: 35 MPa and {limit:.2f} mm. ", end="")
        if best is None:
            print("No feasible section.")
            for row, reasons in checks:
                print(f"  {row.width_mm:g} x {row.depth_mm:g} mm: {', '.join(reasons)}")
        else:
            print(f"Lightest: {best.width_mm:g} x {best.depth_mm:g} mm, "
                  f"{best.mass_kg:.3f} kg, {best.stress_mpa:g} MPa, "
                  f"{best.deflection_mm:.3f} mm tip deflection, strain {best.strain:.6g} mm/mm.")
