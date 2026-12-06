"""Thin-wall polypropylene molding with thermal, fill, and clamp checks."""

import numpy as np

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((190, 240), (25, 60), (25, 80), (2, 9), (4, 17), (10, 35))


def responses(x):
    melt, wall, pack, hold, cooling, flow = physical_inputs(x, BOUNDS)
    # One-term plane-wall solution for centerline temperature after packing and cooling.
    thickness_mm, diffusivity = 2.5, 0.09
    ejection_temp = wall + (4 / np.pi) * (melt - wall) * np.exp(
        -np.pi**2 * diffusivity * (hold + cooling) / thickness_mm**2
    )
    # Parallel-plate viscous pressure drop plus a runner/gate allowance.
    viscosity = 145 * np.exp(3300 * (1 / (melt + 273.15) - 1 / 488.15)) * (flow / 20)**-0.4
    fill_pressure = 18 + 12 * viscosity * 0.10 * (flow * 1e-6) / (0.060 * 0.0018**3) / 1e6
    flow_window = 1.0 + 0.008 * (melt - 200) + 0.011 * (wall - 35)
    fill_ratio = np.minimum.reduce((np.ones_like(flow), flow * flow_window / 18, 82 / fill_pressure))
    opening_force = 8 * np.maximum(pack, fill_pressure)  # MPa x 0.008 m^2, expressed in kN.
    differential_cooling = 0.14 * (ejection_temp - wall) + 0.06 * np.abs(melt - 215)
    bow = 1000 * 1.2e-4 * differential_cooling * 0.10**2 / (8 * 0.0025)
    rate = 3600 / (18 / flow + hold + cooling + 3.0)
    return np.column_stack((rate, ejection_temp, fill_ratio, opening_force, bow))


def score(h):
    rate, temp, fill, force, bow = np.moveaxis(h, -1, 0)
    passes = (temp <= 95) & (fill >= 0.99) & (force <= 440) & (bow <= 0.55)
    return np.where(passes, rate, 0.0)


def problem(variant, seed):
    return Benchmark(
        "Polypropylene injection molding", "injection_molding",
        ("melt_temp", "mold_wall_temp", "pack_pressure", "hold_time", "cool_time", "fill_flow"),
        ("cycle_rate", "ejection_temp", "cavity_fill", "opening_force", "part_bow"),
        responses, score, "Accepted parts per hour", gated=True,
        input_bounds=BOUNDS, input_units=("deg C", "deg C", "MPa", "s", "s", "cm^3/s"),
        response_units=("parts/h", "deg C", "fraction", "kN", "mm"),
    )


if __name__ == "__main__":
    run_benchmark(problem)
