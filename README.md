# Composite GP benchmarks for manufacturing and operating constraints

The [paper source](writeup/physical_benchmarks.latex) describes the benchmark motivation, Bayesian optimization methods, physical assumptions, and all 17 comparisons. Its benchmark appendix specifies the decision variables, input ranges, units, intermediate responses, dimensions, and final objective maps. The simulator implementations live in the benchmark scripts. The LaTeX source embeds the report plots, so it needs no separate figure files.

## Run the suite

```powershell
python -m pip install -r requirements.txt
python benchmark_shampoo.py --quick --output-dir benchmark_results/smoke/physical
Get-ChildItem -Filter 'benchmark_*.py' | ForEach-Object { python $_.FullName }
```

The defaults are 10 paired trials and 45 evaluations per method, including five shared initial points. Every script exposes `--help`. Results from the dimensional benchmarks are in `benchmark_results/physical`. Earlier dimensionless runs remain in their original results paths, and the earlier multi-objective code is in [old_benchmarks](old_benchmarks/README.md).

A smoke test is a short run that checks that a benchmark starts, fits its models, and writes data and plots. The quick defaults use one paired trial and seven total evaluations per method, including initialization. The historical `benchmark_results/smoke` folders contain development checks. The paper uses the full runs under `benchmark_results/physical`.

| Benchmark | Inputs → responses | Model |
|---|---:|---|
| [Shampoo](benchmark_shampoo.py) | 6 → 4 | Salt-dependent viscosity, wash proxy, fragrance capacity, and anionic-load proxy |
| [Injection molding](benchmark_injection_molding.py) | 6 → 5 | Plane-wall cooling, viscous fill, projected-area clamp force, and shrinkage bow |
| [Barrier coating](benchmark_barrier_coating.py) | 5 → 4 | Metered web-flow balance, viscocapillary coating limit, and dryer residence time |
| [Heat treatment](benchmark_heat_treatment.py) | 5 → 4 | Measured 42CrMo4 hardness and impact curve with dimensional temper and energy corrections |
| [Dryer energy](benchmark_dryer_energy.py) | 4 → 2 | Latent and sensible heat, blower power, and matched-prior covariance controls |
| [Wastewater](benchmark_wastewater.py) | 5 → 10 | Mixed-tank ammonia removal, molar iron dosing, and suspended-solids polishing |
| [Electronics cooling](benchmark_electronics_cooling.py) | 5 → 5 or 3 → 3 | Three-branch thermal resistance and airflow model with cubic fan power |
| [Warehouse dispatch](benchmark_warehouse_dispatch.py) | 5 → 21 | Discrete-event arrivals, order batching, picking, and packing across 20 scenarios |
| [Microgrid dispatch](benchmark_microgrid_dispatch.py) | 5 → 4 | 24-hour tariff and storage dispatch with two outage duty cycles |
| [Irrigation](benchmark_irrigation.py) | 5 → 6 | Two-layer root-zone water balance, runoff, and water-limited harvest |

The seven follow-ups can be reproduced with:

```powershell
python benchmark_shampoo.py --variant loose
python benchmark_shampoo.py --variant tight
python benchmark_shampoo.py --start feasible
python benchmark_shampoo.py --start all-rejected
python benchmark_electronics_cooling.py --variant ungated
python benchmark_dryer_energy.py --variant nonseparable
python benchmark_dryer_energy.py --variant separable-exponential
```

## Outputs and report

Each configuration writes `benchmark_data.npz`, `summary.json`, `objective_vs_evaluations.png`, and `auc_vs_evaluations.png`. Archive axes are method, trial, and evaluation, with a final input or response axis where relevant. `physical_designs` includes integer rounding for discrete controls. `designs` are the normalized GP inputs. Units and design bounds are archived. AUC is the trapezoidal area under the best-so-far trajectory, including the common initial evaluations. Larger AUC is favorable within a configuration.

Compile the paper source directly using `pdflatex writeup/physical_benchmarks.latex`. The embedded figures require PGFPlots with its fill-between library. The file can also be pasted into an Overleaf project's main document without uploading data files or images.
