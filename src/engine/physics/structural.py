"""Euler–Bernoulli rectangular cantilever, transverse tip load, no self-weight."""
from dataclasses import dataclass

LENGTH, LOAD, MODULUS, DENSITY = 200, 100, 200_000, 8e-6


@dataclass(frozen=True)
class SectionResult:
    width_mm: float
    depth_mm: float
    mass_kg: float
    stress_mpa: float
    deflection_mm: float
    strain: float


def evaluate(width, depth, *, span_mm=LENGTH, load_n=LOAD, modulus_mpa=MODULUS,
             density_kg_mm3=DENSITY):
    """Depth is measured in the bending direction. Strain is maximum magnitude."""
    inertia = width * depth**3 / 12
    stress = load_n * span_mm * depth / (2 * inertia)
    return SectionResult(width, depth, density_kg_mm3 * width * depth * span_mm,
                         stress, load_n * span_mm**3 / (3 * modulus_mpa * inertia),
                         stress / modulus_mpa)
