# Grid pilot: does the same physical design give the same decision?

This is an offline experiment, not a change to the Kestrel selector. Compare pressure at fixed flow **within** each family. For the splitters also ask which designs meet the published 54–56% left-flow constraint. The five geometries are intentionally chosen challenge cases, not a random sample from a design space.

## Audit and experimental plan

- [Open-boundary solver](../../src/engine/physics/flow_case.py): float64 NumPy D2Q9, BGK relaxation time 1, link bounce-back against a Boolean solid mask, prescribed normal inlet velocity, prescribed outlet density and zero tangential velocity. It accepts a mask and ports. No new collision, streaming, or boundary code is needed.
- [Splitter](../../src/engine/applications/splitter.py): constructs an integer-cell ledge against the floor of a rectangular arm. [Bend](../../src/engine/applications/bend.py): the production bend is a sharp square elbow, **not** a finite-radius pipe. This experiment reuses the splitter builder and supplies new quarter-annular masks to the same solver. The sharp bend regression remains independent; it is not a radius-zero member of this family.
- [Ranking](../../src/engine/optimization/design_selection.py) filters measured candidates and sorts by objective; equal values preserve input order. [Grid selection](../../src/engine/applications/grid_study.py) owns coarse seeds, cache matching, simulation budget, retries and 32-cell verification. Its historical measurements are useful cross-checks. Do not use its search or caches to choose the pilot sample. Its optional gradient/smooth-wall counterpart is a different numerical model.
- [Existing tests](../../test_solver.py) check analytical parallel-plate refinement and the fixed bend; [selector tests](../../test_selector.py) cover geometry, mirroring and cache isolation. They do not certify continuum convergence of masked curved channels, pressure rankings or a target split.
- Run a fixed factorial matrix (five shapes × three grids); record scalar measurements only. Compare adjacent grids first, note ties separately from strict order reversals, then estimate larger-grid costs. No expensive run is launched by the analysis.

## Geometry and scaling

Lengths below are divided by channel width W. For splitters, stem/left/right arms are 3/3/6; pressure is measured at the ports, not directly across the ledge. For bends, the channel is a quarter annulus of centerline radius R and width 1 with tangent straight leads of length 1/4 at both ends. Thus changing R **also changes path length**: this is a total port-to-port drop, not an isolated minor-loss coefficient.

| Design | Physical dimensions | Feature being tested |
|---|---|---|
| split29 | left step height 1/4, length 29/32 | Small length difference near a constraint |
| split30 | left step height 1/4, length 30/32 | Same opening; compare with split29 |
| throat | left step height 5/8, length 1/4 | 3-cell clear gap and 2-cell ledge length at N=8 |
| tight | R=5/8 | Inner radius 1/8, just **one** coarse cell |
| wide | R=7/8 | Inner radius 3/8, three coarse cells |

The **nominal** shape is independent of N. Realized ledge faces use nearest grid face, ties toward increasing solid length. At N=16 both short-list designs have an identical 4×15-cell ledge. For bends, classify cell centers against the same circles at every resolution, not a scaled copy of a coarse bitmap. In the CSV, `feature_cells` is the realized ledge length or the analytical inner radius in grid units. `bore_cells` is nominal minimum width times N; it is not a fitted hydraulic diameter. Exact fluid areas are 13 − height × length (splitter) and 1/2 + πR/2 (bend), in W². The area discrepancy counts fluid pixels; zero area error does not imply a displacement-free wall or accurate pressure.

Set N=W/Δx. Hold reference density 1, lattice viscosity ν=1/6, and total inlet flux per unit depth Q=0.008 fixed; prescribe the cell-center parabolic profile with mean U=Q/N. Then Re=UN/ν=0.048 and Mach number decreases as 1/N. These are corresponding flows under **diffusive scaling**: Δt ∝ Δx² for a fixed physical viscosity. Each outlet is at density 1 (pressure ρ/3). Raw lattice pressure drops are not directly comparable: the dimensionless viscous pressure drop used for ranking is **D = Δp W/(ρνU) = Δp_lattice N²/(νQ)**. Smaller is better. The outlet share is first outlet volume flux divided by total outlet volume flux (left for splitters; trivially one for bends).

All solves start from rest. The production solver compares velocity fields every 200 updates using a relative L2 difference < 10⁻⁸. The per-grid update cap scales as N²; failure raises rather than returning a design score. This is an **iteration** test, not a mesh-error tolerance. Its 200-step window spans less physical time at larger N; tighter or physically scaled stopping tests would be needed to isolate time-convergence bias. Mean inlet density gives Δp relative to the prescribed outlet. Open faces are node-based, walls are link-based: port-to-port effective distances can drift by O(Δx). The short bend leads also leave inlet/outlet effects in the objective.

The CSV distinguishes volume imbalance |ΣQout−Qin|/Qin from mass imbalance computed with density-weighted normal velocity at the same ports (unit outlet density, prescribed inlet velocity). Neither is a bound on local flow error. Runtime is monotonic wall time for geometry, solve and readout, excluding interpreter startup. Peak memory is OS high-water resident set for a fresh worker, **including** interpreter and NumPy. Thread-count environment variables are set to one for worker BLAS/OpenMP libraries. Timing is host- and load-dependent.

For this pilot, screen for ≤1% change in D and ≤0.1 percentage point change in share on **both** adjacent refinements. This is an engineering repeatability screen, not proof of asymptotic convergence. A true reference for comparing near ties also needs uncertainty much smaller than the objective gap and distance to the constraint boundary. Do not convert a coarse/fine disagreement into a claim about which geometry is physically optimal.

## Reproduce

From the repository root, with NumPy installed:

```sh
python -m unittest -v research.grid_pilot.test_pilot
python -m research.grid_pilot.pilot --output research/grid_pilot/repeat.csv
python -m research.grid_pilot.summarize --input research/grid_pilot/repeat.csv
```

The default output is [measurements.csv](measurements.csv); existing design/N pairs are skipped. Use a **new output path** after changing geometry, solver, constants or environment; the file is a run checkpoint, not a version-aware simulation cache. Only one writer per output path. For a quick subset use e.g. `--designs tight wide --widths 8`; the summary requires the complete default matrix. No full fields or large datasets are needed. The production regression command remains `python -m unittest discover -v`.

## Run provenance and interpretation

**Result:** Refinement removed a pressure tie and changed a constraint decision. It did not strictly reverse any within-family pair by pressure, and it did not establish a continuum reference.

| Design | D at 8 | D at 16 | D at 32 | Outlet 1 share (%) at 8 / 16 / 32 | 32-cell solve (s) | Worker peak at 32 (MiB) |
|---|---:|---:|---:|---|---:|---:|
| split29 | 71.9107 | 74.4702 | 75.2692 | 55.2054 / 54.1648 / 54.0785 | 1086.4 | 53.1 |
| split30 | 72.5099 | 74.4702 | 75.4186 | 54.4006 / 54.1648 / 53.8814 | 999.8 | 53.2 |
| throat | 88.2163 | 92.0993 | 93.7007 | 33.5685 / 30.9687 / 29.9058 | 1090.1 | 53.6 |
| tight bend | 16.8174 | 17.5229 | 18.3520 | 100 / 100 / 100 | 5.2 | 30.0 |
| wide bend | 22.6937 | 22.2583 | 22.7262 | 100 / 100 / 100 | 14.9 | 30.8 |

Across the three splitter pairs and one bend pair, 8 vs 32 gave zero strict pressure inversions; 16 vs 32 gave zero strict inversions and one coarse tie. Do not pool unrelated families or interpret four comparisons as a population reversal rate. All 15 solves met their iteration criterion. The worst volume imbalance was 0.552%; worst mass imbalance was 0.000114%. At N=32 the worst volume imbalance was 0.0366%. Good balance did not guarantee grid-independent pressure.

**Reference status:** None passed the two-refinement screen. Even from 16 to 32, D changed by 1.07–1.74% for splitters and 2.10–4.73% for bends. The wide bend is nonmonotonic: 8 and 32 differ by only 0.14%, but 16 is appreciably lower than both. The signed area errors also do not decrease monotonically for both bends. A Richardson extrapolation with a presumed second-order rate would not be defensible here.

The pilot used the production solver from commit `5b4b453ca760c66bbbdb6fac17823d339b90af6e` on Windows 11 (build 26300), Intel Core Ultra 7 155H, Python 3.14.3 and NumPy 2.5.5. The two nearby splitter designs were chosen from an existing refinement example, so reproducing their fine-grid values is a regression check, **not independent validation of the physical model**. The test suite compares both fresh N=32 drops and shares to those saved results.

**A decision changes even though the solver converged.** At N=8 both nearby splitters pass 54–56% left. At N=16 both still pass at exactly 54.1648%, and have identical pressure. At N=32 the 29-cell ledge passes by only **0.0785 points** (54.0785%), while the 30-cell ledge misses by **0.1186 points** (53.8814%). Their dimensionless pressure drops are now 75.2692 and 75.4186. The coarse ambiguity is real: swapping the order of these two entries in a stable pressure sort would swap the N=16 winner. This is **a lost distinction plus a feasibility disagreement**, not a strict pressure-order reversal or proof that either decision is correct in the continuum.

Even before the final refinement, the throat illustrates the limits of fluid area as an accuracy indicator: its fluid area is represented exactly on all three grids, yet from 8 to 16 its left share changed from **33.5685% to 30.9687%**, and D rose from **88.2163 to 92.0993**. The two tight-bend masks at 8 and 16 have the same relative area error (+0.1773%), but their pressure drops differ by 4.19% in viscous units. A small signed area error is not evidence that the flow has converged. These observations do not establish a predictor or identify the dominant source of error.

For capacity planning, the analysis gives two **scenarios**, not confidence intervals. The empirical scenario continues each design's measured 16→32 runtime ratio for every further doubling. The diffusive-work scenario holds time per site-update fixed and assumes N² sites and N² updates to a fixed physical time (N⁴ total work). Neither accounts for paging, cache boundaries, CPU thermal throttling, or changes in convergence rate. Estimate resident memory separately as a fixed process baseline plus a term proportional to N², fitted to the two largest measured peaks. This is the largest single worker, not total system RAM: allow additional memory for the driver and OS. Extrapolations four doublings out are especially uncertain.

The 15 pilot solves took **58.4 minutes** of measured serial wall time in total. At N=32 the splitter allocates a 128×320 box (40,960 sites), versus 44×44 and 52×52 for the bends. This and the different iteration counts make a pooled per-candidate timing misleading.

| Projected cells per width | Empirical hours, all 5 | Diffusive-work hours, all 5 | Largest worker (MiB) |
|---:|---:|---:|---:|
| 64 | 11.5 | 14.2 | 127 |
| 128 | 153 | 227 | 422 |
| 256 | 2,070 | 3,640 | 1,602 |
| 512 | 28,600 | 58,200 | 6,322 |

**Next decision, not yet executed:** Before funding a full higher-resolution matrix, test sensitivity to the stopping window for the near-threshold splitter and repeat the cheap wide bend with independent grid refinements to investigate the nonmonotonic sequence. Compare fixed physical port locations/lead lengths and curvature rasterization before attributing pressure drift to the wall alone. Prioritize a reference whose uncertainty is smaller than the 0.0785-point feasibility margin; if that cannot be demonstrated, report the near-threshold classification as unresolved. No adaptive policy, predictive descriptor study or higher-resolution run is part of this pilot.
