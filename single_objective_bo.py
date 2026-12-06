"""Shared runner for paired single-objective GP optimization and reporting."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from threadpoolctl import threadpool_limits


Array = np.ndarray
METHODS = ("BlackBox-GP", "Composite GP")
COLORS = ("#1d5d9b", "#c65d18")


@dataclass(frozen=True)
class Benchmark:
    name: str
    slug: str
    input_names: tuple[str, ...]
    response_names: tuple[str, ...]
    responses: Callable[[Array], Array]
    score: Callable[[Array], Array]
    objective_label: str
    gated: bool = False
    diagnose: Callable[[Array, Array, Array], dict[str, float]] | None = None
    input_bounds: tuple[tuple[float, float], ...] = ()
    input_units: tuple[str, ...] = ()
    response_units: tuple[str, ...] = ()
    discrete_inputs: tuple[int, ...] = ()

    @property
    def dimension(self):
        return len(self.input_names)

    def evaluate(self, x):
        h = np.asarray(self.responses(x), dtype=float)
        if h.shape != (len(x), len(self.response_names)) or not np.isfinite(h).all():
            raise ValueError(f"{self.slug} returned invalid intermediate measurements")
        scores = np.asarray(self.score(h), dtype=float)
        if scores.shape != (len(x),) or not np.isfinite(scores).all():
            raise ValueError(f"{self.slug} returned invalid scores")
        if self.gated and np.any(scores < 0):
            raise ValueError(f"{self.slug} requires zero for rejection and a positive passing score")
        return h, scores


def physical_inputs(x, bounds):
    """Map normalized design rows to physical coordinates and unpack by input."""
    low, high = np.asarray(bounds).T
    return (low + (np.asarray(x) + 1) * (high - low) / 2).T


def sobol_points(count, dimension, seed):
    exponent = (count - 1).bit_length()
    return qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(exponent)[:count]


def initial_design(problem, count, start, seed):
    x = 2 * sobol_points(count, problem.dimension, seed) - 1
    h, scores = problem.evaluate(x)
    if start == "random" or (start == "feasible" and np.any(scores > 0)):
        return x, h, scores, 0
    if start == "all-rejected" and np.all(scores == 0):
        return x, h, scores, 0

    # Extend the same Sobol sequence. Screening measures a conditional starting
    # design and is recorded separately from each method's optimization budget.
    pool_size = max(256, 16 * count)
    pool = 2 * sobol_points(pool_size, problem.dimension, seed) - 1
    extra_h, extra_scores = problem.evaluate(pool[count:])
    pool_h = np.concatenate((h, extra_h))
    pool_scores = np.concatenate((scores, extra_scores))
    if start == "feasible":
        positive = np.flatnonzero(extra_scores > 0)
        if not len(positive):
            raise RuntimeError("No feasible point was found in the initialization pool")
        indices = np.append(np.arange(count - 1), count + positive[0])
    else:
        indices = np.flatnonzero(pool_scores == 0)[:count]
        if len(indices) < count:
            raise RuntimeError("Too few rejected points were found in the initialization pool")
    return pool[indices], pool_h[indices], pool_scores[indices], pool_size - count


def optimize_kernel(objective, initial, bounds):
    result = minimize(
        objective, initial, jac=True, bounds=bounds, method="L-BFGS-B",
        options={"maxiter": 30},
    )
    initial_value, _ = objective(initial)
    if not np.isfinite(result.fun) or result.fun > initial_value:
        return initial, initial_value
    return result.x, result.fun


def fit_models(x, outputs, previous_kernels, refit):
    models = []
    for j, y in enumerate(outputs.T):
        kernel = (
            ConstantKernel(1.0, (0.05, 20.0))
            * Matern(np.full(x.shape[1], 0.65), (0.12, 4.0), nu=2.5)
            if previous_kernels is None else previous_kernels[j]
        )
        # Constant initial scores contain no evidence for estimating length scales.
        optimizer = optimize_kernel if refit and np.ptp(y) > 1e-12 else None
        model = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-6, normalize_y=True, optimizer=optimizer,
        )
        models.append(model.fit(x, y))
    return models


def propose(problem, models, candidates, normal_samples, incumbent, composite):
    predictions = [model.predict(candidates, return_std=True) for model in models]
    means = np.column_stack([mean for mean, _ in predictions])
    stds = np.column_stack([std for _, std in predictions])
    improvement = np.empty(len(candidates))
    draws = normal_samples[:, None, :len(models)]
    for start in range(0, len(candidates), 256):
        subset = slice(start, start + 256)
        posterior = means[subset] + stds[subset] * draws
        posterior_scores = problem.score(posterior) if composite else posterior[..., 0]
        improvement[subset] = np.maximum(posterior_scores - incumbent, 0.0).mean(axis=0)
    return candidates[np.argmax(improvement)]


def optimize(problem, x0, h0, y0, candidates, normals, refit_interval, composite):
    initial = len(x0)
    budget = initial + len(candidates)
    x = np.empty((budget, x0.shape[1]))
    h = np.empty((budget, h0.shape[1]))
    scores = np.empty(budget)
    x[:initial], h[:initial], scores[:initial] = x0, h0, y0
    kernels = None
    incumbent = scores[:initial].max()
    started = perf_counter()
    for step, pool in enumerate(candidates):
        n = initial + step
        observed = h[:n] if composite else scores[:n, None]
        models = fit_models(x[:n], observed, kernels, step % refit_interval == 0)
        kernels = [model.kernel_ for model in models]
        x[n] = propose(problem, models, pool, normals[step], incumbent, composite)
        measurement, reward = problem.evaluate(x[n:n+1])
        h[n], scores[n] = measurement[0], reward[0]
        incumbent = max(incumbent, scores[n])
    return x, h, scores, perf_counter() - started


def plot_results(output, benchmark, variant, evaluations, scores, best, auc, initial):
    title = benchmark.name if variant == "default" else f"{benchmark.name} ({variant})"

    def plot_traces(ax, values):
        for label, color, traces in zip(METHODS, COLORS, values):
            mean = traces.mean(axis=0)
            ax.plot(evaluations, mean, label=label, color=color)
            if len(traces) > 1:
                se = traces.std(axis=0, ddof=1) / np.sqrt(len(traces))
                ax.fill_between(evaluations, mean-se, mean+se, color=color, alpha=0.15)
        ax.axvline(initial, color="#687382", linestyle=":", linewidth=1)
        ax.grid(alpha=0.21)

    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(8.3, 6.7), layout="constrained",
    )
    fig.suptitle(title, fontweight="bold")
    plot_traces(top, best)
    plot_traces(bottom, scores)
    top.set(title="Best value so far", ylabel=benchmark.objective_label)
    bottom.set(title="Value at each evaluation", ylabel="Observed score", xlabel="Function evaluations")
    top.legend(frameon=False)
    fig.savefig(output / "objective_vs_evaluations.png", dpi=170)
    plt.close(fig)

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.3, 6.7), layout="constrained", height_ratios=(2.1, 1),
    )
    fig.suptitle(title, fontweight="bold")
    plot_traces(top, auc)
    top.set(
        title="Area under the best-so-far objective curve",
        xlabel="Function evaluations", ylabel="Cumulative AUC",
    )
    top.legend(frameon=False)
    delta = auc[1, :, -1] - auc[0, :, -1]
    trial_numbers = np.arange(1, len(delta) + 1)
    bottom.scatter(trial_numbers, delta, color=COLORS[1], label="Paired difference")
    bottom.axhline(0, color="#687382", linewidth=1)
    if len(delta) > 1:
        bottom.axhline(delta.mean(), color=COLORS[1], linestyle="--", label="Mean difference")
    bottom.set(
        xlabel="Paired trial", ylabel="AUC difference", title="Composite GP minus BlackBox-GP",
    )
    if len(delta) <= 15:
        bottom.set_xticks(trial_numbers)
    bottom.grid(alpha=0.21)
    bottom.legend(frameon=False)
    fig.savefig(output / "auc_vs_evaluations.png", dpi=170)
    plt.close(fig)


def save_results(output, benchmark, args, data, diagnostics):
    scores = data["objective_values"]
    evaluations = np.arange(1, args.budget + 1)
    best = np.maximum.accumulate(scores, axis=-1)
    auc = cumulative_trapezoid(best, x=evaluations, axis=-1, initial=0)
    best_auc = auc[..., -1]
    average_best = best_auc / (args.budget - 1) if args.budget > 1 else best[..., -1]

    metadata = {
        "name": benchmark.name, "slug": benchmark.slug, "variant": args.variant,
        "gated": benchmark.gated, "objective": benchmark.objective_label,
        "start": args.start, "seed": args.seed, "trials": args.trials,
        "initial": args.initial, "budget": args.budget, "candidates": args.candidates,
        "posterior_draws": args.samples, "refit_interval": args.refit_interval,
    }
    data.update(
        methods=np.asarray(METHODS), evaluations=evaluations,
        input_names=np.asarray(benchmark.input_names),
        intermediate_names=np.asarray(benchmark.response_names),
        best_objective_values=best, cumulative_auc=auc, auc=best_auc,
        time_average_best_objective=average_best, metadata_json=np.asarray(json.dumps(metadata)),
    )
    if benchmark.input_bounds:
        bounds = np.asarray(benchmark.input_bounds)
        low, high = bounds.T
        physical_designs = low + (data["designs"] + 1) * (high - low) / 2
        if benchmark.discrete_inputs:
            physical_designs[..., benchmark.discrete_inputs] = np.rint(
                physical_designs[..., benchmark.discrete_inputs]
            )
        data.update(
            input_bounds=bounds, input_units=np.asarray(benchmark.input_units),
            intermediate_units=np.asarray(benchmark.response_units),
            physical_designs=physical_designs,
        )
    if benchmark.gated:
        successes = scores > 0
        data["feasible"] = successes
        data["first_feasible_eval"] = np.where(
            successes.any(axis=-1), successes.argmax(axis=-1) + 1, -1,
        )
    if diagnostics:
        data["diagnostic_names"] = np.asarray(tuple(diagnostics[0]))
        data["diagnostics"] = np.asarray([tuple(values.values()) for values in diagnostics])

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "benchmark_data.npz", **data)
    summary = {"configuration": metadata, "methods": {}}
    for m, name in enumerate(METHODS):
        stats = {
            "mean_final_best": float(best[m, :, -1].mean()),
            "mean_auc": float(best_auc[m].mean()),
            "mean_time_average_best": float(average_best[m].mean()),
            "mean_adaptive_seconds": float(data["adaptive_seconds"][m].mean()),
        }
        if benchmark.gated:
            first = data["first_feasible_eval"][m]
            stats["trials_with_feasible_design"] = int(np.count_nonzero(first > 0))
            stats["median_first_feasible_eval_among_successes"] = (
                float(np.median(first[first > 0])) if np.any(first > 0) else None
            )
        summary["methods"][name] = stats
    delta = best_auc[1] - best_auc[0]
    summary["paired_auc_difference"] = {
        "mean": float(delta.mean()),
        "standard_error": float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None,
        "composite_wins": int(np.count_nonzero(delta > 0)),
    }
    if diagnostics:
        summary["diagnostics_by_trial"] = diagnostics
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_results(output, benchmark, args.variant, evaluations, scores, best, auc, args.initial)


def run_benchmark(factory, variants=("default",)):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=variants, default=variants[0])
    parser.add_argument("--start", choices=("random", "feasible", "all-rejected"), default="random")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true", help="Use a small smoke-test configuration")
    parser.add_argument("--budget", type=int, help="Total evaluations per method (default: 45)")
    parser.add_argument("--initial", type=int, default=5, help="Shared Sobol points (default: 5)")
    parser.add_argument("--trials", type=int, help="Number of paired trials (default: 10)")
    parser.add_argument("--candidates", type=int, help="Shared candidates per decision (default: 1024)")
    parser.add_argument("--samples", type=int, help="Posterior draws for each candidate (default: 128)")
    parser.add_argument("--refit-interval", type=int, default=5)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "benchmark_results" / "physical",
        help="Root directory for results",
    )
    args = parser.parse_args()
    defaults = {"budget": (45, 7), "trials": (10, 1), "candidates": (1024, 128), "samples": (128, 64)}
    for key, values in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, values[args.quick])
    if min(args.initial, args.trials, args.candidates, args.samples, args.refit_interval) < 1:
        parser.error("initial, trials, candidates, samples, and refit interval must be positive")
    if args.budget < args.initial or args.seed < 0:
        parser.error("budget must be at least initial and seed must be nonnegative")

    benchmark = factory(args.variant, args.seed)
    if args.start != "random" and not benchmark.gated:
        parser.error("feasible and all-rejected starts are available only for gated variants")
    output = args.output_dir / benchmark.slug
    if args.variant != "default":
        output /= args.variant
    if args.start != "random":
        output /= args.start
    shape = (len(METHODS), args.trials, args.budget)
    trial_seeds = np.random.SeedSequence(args.seed).generate_state(args.trials)
    data = {
        "designs": np.empty(shape + (benchmark.dimension,)),
        "intermediates": np.empty(shape + (len(benchmark.response_names),)),
        "objective_values": np.empty(shape),
        "adaptive_seconds": np.empty(shape[:2]),
        "trial_seeds": trial_seeds,
        "initial_screening_calls": np.empty(args.trials, dtype=int),
    }
    diagnostics = []

    # Small exact GP systems run faster and more consistently with one BLAS thread.
    with threadpool_limits(limits=1, user_api="blas"):
        for trial, seed in enumerate(trial_seeds):
            problem = factory(args.variant, int(seed))
            rng = np.random.default_rng(seed)
            seeds = rng.integers(0, 2**32, size=(args.budget - args.initial + 1, 2))
            x0, h0, y0, screened = initial_design(problem, args.initial, args.start, int(seeds[0, 0]))
            data["initial_screening_calls"][trial] = screened
            candidates = [
                2 * sobol_points(args.candidates, problem.dimension, int(candidate_seed)) - 1
                for candidate_seed, _ in seeds[1:]
            ]
            normals = [
                ndtri(np.clip(
                    sobol_points(args.samples, len(problem.response_names), int(draw_seed)),
                    1e-12, 1-1e-12,
                ))
                for _, draw_seed in seeds[1:]
            ]
            if problem.diagnose is not None:
                probes = 2 * sobol_points(256, problem.dimension, int(seeds[0, 1])) - 1
                diagnostics.append(problem.diagnose(x0, h0, probes))
            for method, composite in enumerate((False, True)):
                x, h, y, seconds = optimize(
                    problem, x0, h0, y0, candidates, normals, args.refit_interval, composite,
                )
                data["designs"][method, trial] = x
                data["intermediates"][method, trial] = h
                data["objective_values"][method, trial] = y
                data["adaptive_seconds"][method, trial] = seconds
            print(f"{problem.slug} [{args.variant}] trial {trial+1}/{args.trials} done", flush=True)

    save_results(output, benchmark, args, data, diagnostics)
    print(f"Saved results to {output.resolve()}")
