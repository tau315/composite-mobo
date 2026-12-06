"""Forced-air electronics cooling with a three-branch thermal network."""

import numpy as np

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((0.35, 1.0), (0.55, 1.0), (0.22, 0.75), (0.010, 0.026), (0.02, 0.22))
HOTSPOTS = ("branch_1_junction", "branch_2_junction", "branch_3_junction")


def responses(x):
    load, fan, split, gap, recirculation = physical_inputs(x, BOUNDS)
    dissipated = np.column_stack((15 + 85 * load, 12 + 68 * load, 9 + 49 * load))
    delivered_air = 0.052 * fan / (1 + 0.45 * (0.014 / gap - 1)**2)
    branch_share = np.column_stack((0.68 * split, 0.68 * (1 - split), np.full(len(x), 0.32)))
    branch_flow = ((1 - recirculation) * delivered_air)[:, None] * branch_share
    inlet_temp = 25 + recirculation * dissipated.sum(axis=1) / (1200 * delivered_air)
    convective_resistance = np.asarray((0.48, 0.44, 0.53)) * (0.017 / branch_flow)**0.66
    junction_temp = inlet_temp[:, None] + dissipated * (0.14 + convective_resistance)
    fan_power = 6.0 * fan**3 * (1 + 0.20 * (0.014 / gap - 1)**2)
    return np.column_stack((420 * load, junction_temp, fan_power))


def gated_score(h):
    passes = (h[..., 1:4].max(axis=-1) <= 82) & (h[..., 4] <= 5.2)
    return np.where(passes, h[..., 0], 0.0)


def fixed_setting_temperatures(x):
    return responses(np.column_stack((np.zeros((len(x), 2)), x)))[:, 1:4]


def negative_maximum(h):
    return -h.max(axis=-1)


def problem(variant, seed):
    air_controls = ("airflow_split", "duct_gap", "recirculation")
    air_units = ("fraction", "m", "fraction")
    if variant == "ungated":
        return Benchmark(
            "Electronics cooling at fixed load and fan speed", "electronics_cooling",
            air_controls, HOTSPOTS, fixed_setting_temperatures, negative_maximum,
            "Negative peak temperature (deg C)",
            input_bounds=BOUNDS[2:], input_units=air_units, response_units=("deg C",) * 3,
        )
    return Benchmark(
        "Electronics cooling under thermal and fan limits", "electronics_cooling",
        ("compute_load", "relative_fan_speed", *air_controls), ("throughput", *HOTSPOTS, "fan_power"),
        responses, gated_score, "Supported compute throughput (jobs/s)", gated=True,
        input_bounds=BOUNDS, input_units=("fraction", "fraction", *air_units),
        response_units=("jobs/s", "deg C", "deg C", "deg C", "W"),
    )


if __name__ == "__main__":
    run_benchmark(problem, variants=("gated", "ungated"))
