"""Regenerate the contrast and weak-benefit plots used by the short-form paper.

The script reads the archived hypervolume traces without modifying them.  Solid
lines are Direct, dashed lines are Composite, and bands show one standard error.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "ablation_results"
OUTPUT = ROOT / "writeup"


@dataclass(frozen=True)
class Pair:
    filename: str
    direct_label: str
    composite_label: str
    color: str


@dataclass(frozen=True)
class PlotSpec:
    directory: str
    output: str
    title: str
    initial: int
    pairs: tuple[Pair, ...]


MORBO = Pair(
    "batched_morbo_-_composite_batched_morbo.npz",
    "MORBO",
    "Composite MORBO",
    "#9467bd",
)
TCHEBYCHEFF = Pair(
    "chebyshev_bo_-_composite_chebyshev_bo.npz",
    "Tchebycheff",
    "Composite Tchebycheff",
    "#2ca02c",
)
SPHERICAL_TCHEBYCHEFF = Pair(
    "spherical_chebyshev_bo_-_composite_spherical_chebyshev_bo.npz",
    "Spherical Tchebycheff",
    "Composite spherical Tchebycheff",
    "#2ca02c",
)
QLOGEHVI = Pair(
    "standard_mobo_-_composite_mobo.npz",
    "qLogEHVI",
    "Composite qLogEHVI",
    "#9467bd",
)


SPECS = (
    PlotSpec(
        "rcm40_2obj_34d",
        "rcm40_graph.png",
        "RCM40 optimal power flow (2 objectives, 34 dimensions)",
        10,
        (SPHERICAL_TCHEBYCHEFF, MORBO),
    ),
    PlotSpec(
        "rcm46_4obj_34d",
        "rcm46_graph.png",
        "RCM46 optimal power flow (4 objectives, 34 dimensions)",
        10,
        (TCHEBYCHEFF, MORBO),
    ),
    PlotSpec(
        "five_ackley_5obj_6d",
        "five_ackley_graph.png",
        "Five shifted Ackley objectives (5 objectives, 6 dimensions)",
        5,
        (TCHEBYCHEFF, MORBO),
    ),
    PlotSpec(
        "moopf_5obj_34d",
        "moopf_graph.png",
        "MOOPF (5 objectives, 34 dimensions)",
        10,
        (TCHEBYCHEFF, MORBO),
    ),
    PlotSpec(
        "nanoparticle_rgb_3obj_6d",
        "nanoparticle_rgb_graph.png",
        "RGB-selective multilayer nanoparticle (3 objectives, 6 dimensions)",
        5,
        (QLOGEHVI, TCHEBYCHEFF),
    ),
    PlotSpec(
        "summit_snar_2obj_4d",
        "snar_graph.png",
        "Summit SNAr reaction (2 objectives, 4 dimensions)",
        5,
        (QLOGEHVI, TCHEBYCHEFF),
    ),
)


def _as_float(archive: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    values = np.asarray(archive[key], dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"{key} must be a finite trials-by-evaluations array")
    return values


def _draw_trace(
    ax: plt.Axes,
    traces: np.ndarray,
    *,
    label: str,
    color: str,
    linestyle: str,
) -> None:
    mean = traces.mean(axis=0)
    sem = traces.std(axis=0, ddof=1) / np.sqrt(traces.shape[0])
    evaluations = np.arange(1, traces.shape[1] + 1)
    ax.plot(
        evaluations,
        mean,
        color=color,
        linestyle=linestyle,
        linewidth=2.4,
        label=label,
    )
    ax.fill_between(
        evaluations,
        mean - sem,
        mean + sem,
        color=color,
        alpha=0.18,
        linewidth=0,
    )


def make_plot(spec: PlotSpec) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 6.4), constrained_layout=True)
    longest = 0
    for pair in spec.pairs:
        path = RESULTS / spec.directory / pair.filename
        with np.load(path, allow_pickle=True) as archive:
            direct = _as_float(archive, "direct_traces")
            composite = _as_float(archive, "composite_traces")
        longest = max(longest, direct.shape[1], composite.shape[1])
        _draw_trace(
            ax,
            direct,
            label=pair.direct_label,
            color=pair.color,
            linestyle="-",
        )
        _draw_trace(
            ax,
            composite,
            label=pair.composite_label,
            color=pair.color,
            linestyle="--",
        )

    ax.axvline(
        spec.initial,
        color="#666666",
        linestyle="--",
        linewidth=1.0,
        alpha=0.75,
        label="End of initial design",
    )
    ax.set_title(spec.title, fontsize=14, pad=10)
    ax.set_xlabel("Total function evaluations")
    ax.set_ylabel("Dominated hypervolume")
    ax.set_xlim(1, longest)
    ax.grid(True, alpha=0.25)
    ax.margins(x=0.01)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    target = OUTPUT / spec.output
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    for plot_spec in SPECS:
        make_plot(plot_spec)
