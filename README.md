# Channel Design Engine — first solver milestone

Compute the pressure drop required to push a specified flow through a straight 2D channel. The analytical parallel-plate solution gives us a known answer before we introduce shape optimization.

## Run

Use Python 3.10+ and NumPy. From this directory:

```bash
python -m pip install numpy
python benchmark.py
python -m unittest -v
```

The benchmark prints errors and writes the measured velocity profiles and summary to results/. The included CSVs come from an actual CPU run. All quantities are in lattice units.

## What the benchmark measures

The solver evolves nine particle populations per cell using a single-relaxation-time collision step, Guo body forcing and halfway bounce-back at walls. It uses a periodic streamwise boundary. A uniform acceleration drives the fluid around that periodic domain. The reported pressure loss is its equivalent driving pressure difference, density times acceleration times period length. The reference density is one.

The benchmark adjusts the acceleration until the computed flux per unit depth matches 0.08. Only then does it compare the required drive with the analytical prediction, Δp = 12νLQ/H³. It samples the analytical parabola at cell centers and reports relative L2 velocity error. The three heights resolve the same nondimensional, fully developed profile at fixed Q/ν. The eight-cell period is sufficient here because the exact solution is uniform along the channel. Complex geometries need their own length and grid studies.

solver.py accepts a 2D Boolean mask for internal stationary solids. The obstacle test checks for deflection and reduced flow at fixed drive. It is a regression test, not an accuracy benchmark for curved boundaries. The solver assumes low Mach number and uses a weakly compressible lattice model.

## First design experiment

Keep a fixed obstacle inside the channel and parameterize its outline while holding its area, the channel envelope, and the target flow fixed. Otherwise the optimizer can win simply by removing material. Compare the final shape against the starting shape on a finer grid. The current binary mask suits reference simulations. For geometry derivatives, introduce a smooth solid representation and compare autodiff sensitivities with centered finite differences before optimizing.

This milestone runs on CPU with NumPy. Geometry gradients, optimization and thermal transport are future milestones.

## T-junction baseline

Install Matplotlib alongside NumPy and run `python splitter.py` from this directory. This runs both cases, writes results/splitter.csv and results/splitter.png, and checks the split and total flow against the acceptance criteria.

The inlet is at the bottom. Its prescribed parabolic velocity profile has a mean of 0.001 lattice cells per time step. Both side outlets have the same reference density (equal lattice pressure) and zero tangential velocity. The outgoing normal velocities are solved for. Solid walls use halfway bounce-back. The channel is eight cells wide, with kinematic viscosity 1/6 (Re = 0.048 based on inlet width). Arm lengths exclude the junction itself. The second run doubles only the right arm length.

The CSV sums outward normal velocities across each outlet to obtain volume flux per unit depth. The imbalance is the absolute difference between total outlet and inlet flux divided by inlet flux. The solver stops when the relative L2 change in the velocity field over 200 steps falls below 1e-8. These tests check symmetry, flow balance and the direction of the response to a longer arm. The asymmetric split is a single-grid baseline and still needs a grid refinement study.
