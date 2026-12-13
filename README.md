# Inverse Design Engine

A local engineering workbench for sizing a cantilever, designing a flow splitter, and analyzing a fixed 90° bend. The browser and command-line tools call the same Python applications.

The separate [grid-discretization research pilot](research/grid_pilot/README.md) compares fixed splitter and curved-bend geometries. It does not modify the app or enable adaptive selection.

## Quick start

From the repository root in PowerShell, create and activate an environment, install the browser dependencies, and launch:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. On macOS/Linux, use `source .venv/bin/activate` for the activation step. JAX and SciPy are optional and are **not** required for any browser page.

| Try it | What to expect |
|---|---|
| **Cantilever:** leave the default catalog and load unchanged. Then change the deflection limit to 0.10 mm. | The lightest passing section is **10 × 20 mm**, mass **0.320 kg**, stress **30 MPa**, maximum surface strain **150 µε**, deflection **0.200 mm**. At the tighter limit, none pass; the table explains each rejection. |
| **Flow splitter:** click **Run splitter** with the default 60% ±1 point and budget zero. | Saved measurements verify **59.2523% left**, **+7.7833% pressure drop** on the **32-cell grid**. Editing the form does not run CFD. A positive budget permits new runs; the history distinguishes saved, new, and unverified checks. |
| **90° bend:** click **Run bend analysis**. | The fixed geometry has a pressure drop of **0.00161255352** in lattice units and **0.48404%** inlet–outlet imbalance. |

**Interpreting the answers.** Analysis predicts performance for a fixed geometry. Catalog selection ranks only the supplied sections. The splitter reports a verified feasible shape within the requested band, not a global pressure minimum. Optional [continuous optimization](#gradient-based-continuous-design) adjusts bounded variables using gradients; a smooth splitter prediction is not a sharp-wall grid check.

### Command-line quick start

The catalog CLI needs only Python; NumPy CFD and plotting need the two packages below. To request **55% left flow** with an inclusive **±1 percentage point** tolerance:

```sh
python -m pip install numpy matplotlib
python grid_study.py select --target 55 --tolerance 1 --budget 0
```

Expected: **PASS on the 32-cell grid** with a 24/32 opening and a 29-cell restriction: **54.0785% left flow** and **+14.1368% pressure drop** relative to the unrestricted junction at the same flow. The command ends with `New simulations: 0/0.` To request **65% left**, change only `--target 55` to `--target 65`.

![T-junction showing the inlet, both outlets, and the raised step](./docs/t-junction.svg)

### Example: 60% left flow

```sh
python grid_study.py select --target 60 --tolerance 1 --budget 2
```

The 32-cell design passed the inclusive 59–61% band: a 28/32 opening and a 48-cell restriction sent **59.2523%** of the flow left at **7.7833% extra pressure drop** relative to the unrestricted 32-cell junction. The first run used **two new simulations**, one [16-cell check](results/selector_checks.csv) and one [32-cell check](results/selector_32.csv). Repeating the same command with those results saved used **zero new simulations**.

### Example: equal-length arms

```sh
python grid_study.py select --left-length 3 --right-length 3 --target 50 --tolerance 1 --budget 2
```

Lengths are measured outward from the junction in branch widths; the inlet stem stays three widths long. Omitting the flags selects the original left/right lengths of 3/6. The selector checks the unrestricted geometry first and computes pressure penalties against the **same arm lengths on the same grid**.

### Example: mirror the 60% design

```sh
python grid_study.py select --left-length 6 --right-length 3 --target 40 --tolerance 1 --budget 4
```

If the unrestricted junction sends too little flow left, the selector raises a step in the **right** arm; if it sends too much left, it restricts the **left** arm. If the split is already in band, no step is needed. Swapping the arms of the 60% example suggests the same opening and length on the opposite side: 28/32 cells open for 48 cells of the right arm. Reflection predicts **40.7477% left** and **+7.7833% pressure drop**, but the selector requires a measurement of the requested junction to pass.

The unrestricted 6/3 control sent 34.5695% left at 32 cells. With the right-side step the solver measured **40.7477% left** and **+7.7833% pressure drop** against that control: a pass within 39–41%, matching the reflection prediction to four decimal places. The first run used four simulations (control and restricted, at 16 and 32 cells); replay with `--budget 0`.

New [branch measurements](results/branch_checks.csv) record the arm lengths and restriction side (`left`, `right`, or `none` for the unrestricted control). Older restricted results without a side are left-side designs. Matching dimensions on opposite sides are not interchangeable cache hits.

## Reusing the selector: cantilever beam

Run `python cantilever.py` (standard library only). The beam and splitter share
[rank_feasible](src/engine/optimization/design_selection.py): it applies all supplied constraints, then sorts
passing results by ascending objective, preserving input order on ties. Only the
splitter generates junctions, runs CFD, verifies grids, or retries geometries.

The [beam example](src/engine/applications/cantilever.py) compares solid rectangular sections of 12×20,
5×25, 25×12, and 10×20 mm (width × bending depth). For a fixed 200 mm cantilever
with a 100 N transverse tip load, use elastic modulus 200,000 MPa and density
0.000008 kg/mm³; neglect self-weight. With limits of 35 MPa root bending stress
and 0.22 mm tip deflection, the lightest feasible section is **10×20 mm**.
Hand check: `I = bh³/12 = 6666.67 mm⁴`; stress `FL(h/2)/I = 30 MPa`;
tip deflection `FL³/(3EI) = 0.200 mm`; mass `ρbhL = 0.320 kg`.
The lighter 5×25 fails stress and the 25×12 fails deflection. Tightening
the deflection limit to 0.10 mm leaves **no feasible section** in the list.

## Gradient-based continuous design

With CPU JAX and SciPy installed (tested with `python -m pip install "jax[cpu]==0.12.1" "scipy==1.18.1"`), run either example from the repository root:

```sh
python optimize_beam.py
python optimize_splitter.py
```

Both call the same [optimization function](src/engine/optimization/gradient_optimizer.py). Each case supplies its starting variables, bounds, objective, and any nonnegative constraint margins. JAX forward-mode AD computes the objective gradient and constraint Jacobian; SciPy SLSQP chooses the updates. Objective, derivatives, and diagnostics are computed together and reused when SciPy requests them again at the same point.

**Beam.** The [continuous sizing case](optimize_beam.py) fixes width at 10 mm and minimizes mass over heights of 5–40 mm, starting at 20 mm. It uses the catalog beam's material and load, with the 35 MPa and 0.22 mm limits. Mass increases with height, so the direct minimum is the larger of the stress minimum (18.51640200 mm) and deflection minimum (19.37458612 mm). The optimizer found **19.37458612 mm**, giving 0.30999338 kg, 31.968067 MPa, and 0.220000 mm in seven model evaluations.

**Splitter.** The [smooth-model case](optimize_splitter.py) starts at height 2 cells with a fixed 24-cell left ledge in the 16-cell 3/6 junction. It bounds height to 0–15 cells and minimizes squared error from 60% left flow (scaled by a constant for conditioning). Each trial starts from rest and runs the existing smooth JAX model for at least 60,000 updates. If needed it continues in blocks of 2,000, checking the last 200 updates against the same 1e-9 relative velocity tolerance; an unconverged trial at 240,000 updates fails. The evaluation count includes line-search trials; retrieving the final simulated split does not trigger another solve. This is a smooth-model prediction, not a verified sharp-wall design.

In the CPU float64 run, the starting height of **2.0 cells** sent **57.51421027%** left. SLSQP selected **1.53481866 cells**, which simulated at **59.99999974% left** with residual 6.87e-10. The completed optimization took **10 solver evaluations**, including its starting point and line-search trials.

## First design experiment

The right branch is twice as long as the left. Both outlets are held at the same pressure, so more fluid takes the shorter left branch. To bring the split closer to 50/50, the simulation raises a short section of the floor at the left entrance. Only the height of this step changes. Its length stays equal to one branch width.

| Left entrance opening | Flow left | Flow right | Extra pressure drop at the same inlet flow |
|---|---:|---:|---:|
| 100% of original width | 65.51% | 34.49% | Baseline |
| 75% | 53.77% | 46.23% | 14.7% |
| 68.75% | 49.28% | 50.72% | 20.0% |

These simulations use 16 cells across the unrestricted branch. The narrowest opening in the table leaves 11 of those cells open. It brought the split within one percentage point of the target. Pressure drop is the difference between mean inlet pressure and outlet pressure, compared with the unrestricted junction on the same grid.

## Run locally

Root scripts remain CLI entry points. Reusable [physics](src/engine/physics/) includes the structural equations and NumPy fluid solver. [Applications](src/engine/applications/) supply geometries, ports, loads, constraints, and workflows; [optimization](src/engine/optimization/) contains ranking and gradient-based updates. [Benchmarks](src/engine/benchmarks/) keep validation and sensitivity experiments separate. Run `python -m unittest discover -v` with the app dependencies installed to include browser workflow tests.

### NumPy open-boundary cases

The [shared solver](src/engine/physics/flow_case.py) takes a Boolean solid mask and a tuple of flat boundary ports. Each port specifies its grid face and inward normal, and either a normal velocity profile or a prescribed density (pressure = density/3). Other exterior links and links to solids bounce back. The case defines geometry and measurements; the solver handles collision, streaming, port reconstruction and convergence without knowing the case name.

The [T-junction](splitter.py) keeps its existing API and CLI. Run the [90° bend](bend.py) with `python bend.py`. It uses the same solver with one bottom inlet and one right outlet. At eight cells across, inlet flow 0.008 and unit outlet density, its measured pressure drop is **0.00161255352** lattice units. Outlet flow is **0.00803872328**, a **0.48404%** imbalance relative to inlet flow. This is a flow-balance demonstration, not an analytical accuracy benchmark for bends.

Use Python 3.10 or later. From the repository root, run each command on its own line.

```sh
python -m pip install numpy matplotlib
python -m unittest -v
python benchmark.py
python splitter.py
python entrance_sweep.py
python grid_study.py
```

The scripts write their output to `results/`. Open `splitter.png` there to see the velocity fields for the two baseline junctions. The restriction widths, outlet flows, and pressure drops are in `entrance_sweep.csv`.

### Compare NumPy and JAX on the straight channel

Install the optional CPU dependency with `python -m pip install "jax[cpu]==0.12.1"` (tested with Python 3.14.3 and NumPy 2.5.5). From the repository root, run:

```sh
python jax_benchmark.py
```

This runs both solvers in float64 at 8, 16, and 32 cells across the channel. Both use periodic streamwise boundaries, halfway bounce-back walls, D2Q9 BGK collision with Guo forcing, and viscosity 1/6. Each independently calibrates its acceleration to flux 0.08. Every 100 steps the solver compares the velocity field with the previous check and stops when the relative L2 change is below 1e-9. The table reports flux, pressure drop over the eight-cell period, and relative L2 error against the cell-centered analytical velocity profile.

### Compare NumPy and JAX on one fixed T-junction

With the same CPU JAX dependency installed, run:

```sh
python jax_junction_benchmark.py
```

This standalone benchmark runs fresh NumPy and JAX float64 solutions for the unrestricted 3/6 junction and a left ledge 2 cells high by 24 cells long (16 cells per branch width). Both use D2Q9 BGK with relaxation time 1, bounce-back walls, a parabolic inlet with flux 0.008, and two unit-density outlets. Both check the relative L2 change in the full velocity field after 199 updates and every 200 updates thereafter, stopping below 1e-8 with the same 40,000-step cap. The selector still uses NumPy.

The table compares left share of outlet flow, inlet-to-outlet pressure drop (mean inlet density minus one, divided by three), and absolute inlet–outlet flow mismatch divided by inlet flow. Checks use **unrounded** NumPy references with zero relative tolerance: absolute tolerance **1e-8** for both flow fractions and **1e-11 lattice units** for pressure drop. These tolerances test numerical agreement between implementations, not physical accuracy or an upper limit on the flow imbalance itself.

### Differentiate the left ledge height

Run `python jax_height_sensitivity.py` with the same CPU JAX dependency. Only the left ledge height varies; its length stays exactly 24 cells. The 16-cell 3/6 junction, sharp outer walls, collision model, parabolic inlet flux and equal-pressure outlets are unchanged.

Within the ledge footprint, let `z` be the cell-center height above the floor and `h` the requested ledge height. The fluid fraction is `t²(3−2t)`, with `t = clip((z−h+1)/2, 0, 1)`. The full transition is **two lattice cells thick**: solid below `h−1`, half fluid at `h`, and fully fluid above `h+1`. For a streaming link, the product of its endpoint fluid fractions is transmitted; the remainder bounces back. The same coefficient applies in both directions. Binary fractions recover ordinary streaming or bounce-back. This is a differentiable model of a wall, not a claim of exact sharp-wall placement.

The experiment compares the smooth and sharp ledges at `h=2`, then propagates a unit height tangent through the smooth solver with forward-mode JAX AD. Independent centered differences use two fresh solves per perturbation. Every smooth run starts from rest and takes exactly 60,000 updates; the last 200 updates must change the velocity field by less than 1e-9 in relative L2 norm. The central slope must also change by less than 1e-7 percentage points/cell over those updates. Slopes are for the **smooth** model, in percentage points of left flow per cell of added height.

At height 2.0, smoothing changed left flow from **59.415335% to 57.514210%** (−1.901125 percentage points) and pressure drop from **0.0003658126893 to 0.0003735047179** lattice units (+2.10272%). The AD slope was **−3.9239906 points/cell**. Centered differences at offsets of 0.1, 0.05, 0.025, and 0.0125 cells gave −3.9552739, −3.9319270, −3.9259816, and −3.9244888 points/cell respectively. Halving the offset reduced the discrepancy by about four each time.

## Checks on the solver

- **Straight channel.** The solver adjusts the driving force to reach a specified flow rate between parallel walls, then compares the required pressure drop with the analytical solution. At 8, 16, and 32 cells across the channel, the pressure errors were 1.54%, 0.39%, and 0.098%.
- **Symmetric junction.** With equal branch lengths and equal outlet pressures, the simulation produced a 50/50 split. Total outlet flow differed from inlet flow by 0.36% on the 8-cell grid.
- **Unequal branches.** With the unrestricted left entrance, the left share was 65.68%, 65.57%, and 65.51% at 8, 12, and 16 cells across the branch. The study kept the geometry proportions and Reynolds number fixed.

The solver runs on CPU with NumPy. It uses a low-Mach, nine-velocity lattice Boltzmann model with bounce-back walls. The straight-channel benchmark uses periodic boundaries and a uniform driving force. The junction uses a prescribed parabolic inlet profile and equal-pressure outlets. All reported quantities are in lattice units unless expressed as percentages.

## Height-and-length experiment

`grid_study.py` varies both the raised-floor height and length. It keeps the inlet flux at 0.008, the branch proportions fixed, and compares every restricted shape with an unrestricted junction on the same grid. The coarse sweep uses 8 cells per branch and tests heights of 1–7 cells with lengths of 0.5, 1, 1.5, and 2 branch widths.

The lowest-pressure tested shape in the inclusive 49–51% target band was:

| Grid | Opening | Step length | Flow left | Pressure drop | Pressure ratio |
|---|---:|---:|---:|---:|---:|
| 8 cells | 62.5% | 0.5 branch widths | 50.52% | 0.0015740 | 1.1922 |
| 16 cells, same proportions | 62.5% | 0.5 branch widths | 49.44% | 0.0004071 | 1.1992 |

The pressure ratio is relative to the unrestricted junction on the same grid. At 16 cells, the selected design costs 19.92% extra pressure versus 20.02% for the earlier one-width restriction. The difference is only 0.10 percentage points: the result demonstrates feasibility, not a resolved pressure advantage. Compare both designs on a finer grid before claiming one is more efficient.

The [study CSV](results/restriction_study.csv) has **31 data rows**, excluding the header: 1 unrestricted control and 28 restricted candidates on the 8-cell grid, then 1 unrestricted control and 1 selected design on the 16-cell grid.

### Select a flow split and verify it on the 32-cell grid

From the repository root:

```sh
python grid_study.py select --target 55 --tolerance 1 --budget 0
```

This asks for 55% left, within one percentage point (54–56% inclusive). Change either number for another objective. The budget caps **new solver runs per invocation**, including controls and 16-cell checks; cache hits are free. Zero means saved results only. Omit the flag for a budget of three runs.

After the unrestricted check, the selector checks coarse-feasible geometries in increasing coarse pressure order at 16 cells, then doubles the selected cell dimensions to preserve proportions at 32 cells. If no 16-cell geometry qualifies, the nearest measured 16-cell split can seed the search. A 32-cell miss guides one-cell changes to length or opening from the closest measured misses: shorten or open the restriction to increase flow through the restricted arm, or lengthen or narrow it to decrease that flow. Saved neighbors are preferred. Success (exit 0) requires a measured 32-cell pass, not a global pressure optimum. An unsuccessful or budget-limited search exits 1.

For the command above, the [saved 30-cell length](results/fixed_55_refinement.csv) gives 53.8814% left at 32 cells; the [29-cell length](results/fixed_55_length29.csv) gives 54.0785% left and passes, with a 14.1368% penalty relative to the unrestricted 32-cell control. Both openings are 24/32. No new simulations are needed.

For 50% ±1 point, the half-width-long, 62.5%-open design passes at 16 cells (49.44% left, 19.92% extra pressure), so no adaptive search runs.

For 55% ±1 point, the only coarse-feasible geometry has a 75% opening for one branch width: 54.40% left at 8 cells, but only 53.77% left at 16 cells (14.70% extra pressure). After a coarse candidate fails verification and none remain, the selector looks for a bracket in the saved 16-cell measurements at the failed restriction lengths. The unrestricted control is the fully open endpoint at any length. It increases the opening by one cell at a time within the bracket. If adjacent openings skip the entire band, it keeps the opening whose measured split is closer to the target and tries a one-cell length change, first in the direction expected to move the split toward the target. Only measured in-band designs pass.

