# Inverse Design Engine

How much extra pressure does it take to split flow evenly between two branches of unequal length? This project uses a 2D lattice Boltzmann flow solver to test changes to a T-junction at a fixed inlet flow rate.

## Quick start

From the repository root with Python 3.10 or later, install the dependencies and request **55% left flow** with an inclusive **±1 percentage point** tolerance:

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

Lengths are measured outward from the junction in branch widths; the inlet stem stays three widths long. Omitting the flags selects the original left/right lengths of 3/6. The selector checks the unrestricted geometry first and computes pressure penalties against the **same arm lengths on the same grid**. New measurements record both lengths in [junction_checks.csv](results/junction_checks.csv). The published legacy selector data belong to the 3/6 junction.

## First design experiment

The right branch is twice as long as the left. Both outlets are held at the same pressure, so more fluid takes the shorter left branch. To bring the split closer to 50/50, the simulation raises a short section of the floor at the left entrance. Only the height of this step changes. Its length stays equal to one branch width.

| Left entrance opening | Flow left | Flow right | Extra pressure drop at the same inlet flow |
|---|---:|---:|---:|
| 100% of original width | 65.51% | 34.49% | Baseline |
| 75% | 53.77% | 46.23% | 14.7% |
| 68.75% | 49.28% | 50.72% | 20.0% |

These simulations use 16 cells across the unrestricted branch. The narrowest opening in the table leaves 11 of those cells open. It brought the split within one percentage point of the target. Pressure drop is the difference between mean inlet pressure and outlet pressure, compared with the unrestricted junction on the same grid.

## Run locally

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

After the unrestricted check, the selector checks coarse-feasible geometries in increasing coarse pressure order at 16 cells, then doubles the selected cell dimensions to preserve proportions at 32 cells. If no 16-cell geometry qualifies, the nearest measured 16-cell split can seed the search. A 32-cell miss guides one-cell changes to length or opening from the closest measured misses: shorten or open the restriction to increase left flow, or lengthen or narrow it to decrease left flow. Saved neighbors are preferred. Success (exit 0) requires a measured 32-cell pass, not a global pressure optimum. An unsuccessful or budget-limited search exits 1.

For the command above, the [saved 30-cell length](results/fixed_55_refinement.csv) gives 53.8814% left at 32 cells; the [29-cell length](results/fixed_55_length29.csv) gives 54.0785% left and passes, with a 14.1368% penalty relative to the unrestricted 32-cell control. Both openings are 24/32. No new simulations are needed.

For 50% ±1 point, the half-width-long, 62.5%-open design passes at 16 cells (49.44% left, 19.92% extra pressure), so no adaptive search runs.

For 55% ±1 point, the only coarse-feasible geometry has a 75% opening for one branch width: 54.40% left at 8 cells, but only 53.77% left at 16 cells (14.70% extra pressure). After a coarse candidate fails verification and none remain, the selector looks for a bracket in the saved 16-cell measurements at the failed restriction lengths. The unrestricted control is the fully open endpoint at any length. It increases the opening by one cell at a time within the bracket. If adjacent openings skip the entire band, it keeps the opening whose measured split is closer to the target and tries a one-cell length change, first in the direction expected to move the split toward the target. Only measured in-band designs pass.

