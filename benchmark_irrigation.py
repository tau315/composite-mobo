"""Two-layer greenhouse root-zone water balance for a lettuce bed."""

import numpy as np

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((5, 18), (1, 4), (0.05, 0.45), (0.22, 0.58), (0.24, 0.31))
DAYS = 14
DEPTH = np.asarray((120, 180))
WILTING = np.asarray((0.13, 0.15))
SATURATION = 0.43


def responses(x):
    dose, interval, deep_share, drainage, field_capacity = physical_inputs(x, BOUNDS)
    interval = np.rint(interval).astype(int)
    field = np.column_stack((field_capacity, field_capacity + 0.018))
    water = DEPTH * field
    min_moisture = field.copy()
    max_moisture = field.copy()
    runoff = np.zeros(len(x))
    effective_et = np.zeros(len(x))
    potential_et = 0.0
    for day in range(DAYS):
        pulse = dose * (day % interval == 0)
        surface_application = pulse * (1 - deep_share)
        infiltration = np.minimum(surface_application, 12 + 0.60 * np.maximum(DEPTH[0] * field[:, 0] - water[:, 0], 0))
        runoff += surface_application - infiltration
        water[:, 0] += infiltration
        water[:, 1] += pulse * deep_share
        excess_shallow = np.maximum(water[:, 0] - SATURATION * DEPTH[0], 0)
        runoff += excess_shallow
        water[:, 0] -= excess_shallow
        percolation = drainage * np.maximum(water[:, 0] - DEPTH[0] * field[:, 0], 0)
        water[:, 0] -= percolation
        water[:, 1] += percolation
        # Excess at depth leaves via drainage, separate from surface runoff.
        water[:, 1] = np.minimum(water[:, 1], SATURATION * DEPTH[1])
        max_moisture = np.maximum(max_moisture, water / DEPTH)
        moisture = water / DEPTH
        stress = np.clip((moisture - WILTING) / (0.70 * (field - WILTING)), 0, 1)
        aeration = 1 - 0.7 * np.clip((moisture - 0.34) / (SATURATION - 0.34), 0, 1)
        demand = 3.2 + 0.65 * np.sin(2 * np.pi * day / DAYS) + 0.10 * np.cos(2 * np.pi * day / DAYS)
        uptake = np.minimum(demand * np.asarray((0.65, 0.35)) * stress * aeration,
                            np.maximum(water - DEPTH * WILTING, 0))
        water -= uptake
        water[:, 1] -= drainage * np.maximum(water[:, 1] - DEPTH[1] * field[:, 1], 0)
        min_moisture = np.minimum(min_moisture, water / DEPTH)
        potential_et += demand
        effective_et += uptake.sum(axis=1)
    harvest = 4.2 * effective_et / potential_et
    return np.column_stack((harvest, min_moisture, max_moisture, runoff))


def score(h):
    harvest, shallow_min, deep_min, shallow_max, deep_max, runoff = np.moveaxis(h, -1, 0)
    passes = (shallow_min >= 0.188) & (deep_min >= 0.194)
    passes &= (shallow_max <= 0.38) & (deep_max <= 0.38) & (runoff <= 6)
    return np.where(passes, harvest, 0.0)


def problem(variant, seed):
    return Benchmark(
        "Greenhouse lettuce irrigation", "irrigation",
        ("pulse_depth", "pulse_interval", "deep_delivery_share", "drainage_fraction", "upper_field_capacity"),
        ("predicted_harvest", "shallow_min", "deep_min", "shallow_max", "deep_max", "cumulative_runoff"),
        responses, score, "Released harvest (kg/m^2)", gated=True,
        input_bounds=BOUNDS, input_units=("mm", "days", "fraction", "fraction/day", "m^3/m^3"),
        response_units=("kg/m^2", *(("m^3/m^3",) * 4), "mm"),
        discrete_inputs=(1,),
    )


if __name__ == "__main__":
    run_benchmark(problem)
