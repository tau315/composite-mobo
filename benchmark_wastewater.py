"""Activated-sludge and tertiary-polishing design over three influent scenarios."""

import numpy as np

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((3500, 8500), (1.0, 3.5), (0.3, 1.0), (7, 26), (15, 42))
SCENARIOS = (
    (1.00, 20, 28, 6.0, 65),  # Flow multiplier, deg C, mg N/L, mg P/L, mg TSS/L.
    (1.28, 18, 31, 7.1, 85),
    (1.05, 12, 32, 6.4, 72),
)


def responses(x):
    flow, oxygen, recycle, ferric, settling_velocity = physical_inputs(x, BOUNDS)
    outputs = [flow]
    for multiplier, temperature, ammonia, phosphorus, solids in SCENARIOS:
        scenario_flow = multiplier * flow
        residence_hours = 24 * 2500 / scenario_flow
        oxidation_rate = 1.15 * 1.072**(temperature - 20) * oxygen / (0.5 + oxygen)
        oxidation_rate *= 0.80 + 0.34 * recycle
        # Steady mixed-tank balance, with temperature and DO corrections on the rate.
        effluent_ammonia = ammonia / (1 + oxidation_rate * residence_hours)
        iron_to_phosphorus = 30.974 / 55.845
        effluent_phosphorus = np.maximum(0.15, phosphorus - 0.72 * iron_to_phosphorus * ferric)
        surface_rate = scenario_flow / 590
        polished_solids = 4 + (solids + 0.65 * ferric - 4) / (1 + (settling_velocity / surface_rate)**2)
        outputs.extend((effluent_ammonia, effluent_phosphorus, polished_solids))
    return np.column_stack(outputs)


def score(h):
    pollutants = h[..., 1:].reshape(h.shape[:-1] + (3, 3))
    passes = np.all(pollutants <= (5.2, 1.20, 24), axis=(-2, -1))
    return np.where(passes, h[..., 0], 0.0)


def problem(variant, seed):
    measurements = tuple(
        f"{scenario}_{pollutant}"
        for scenario in ("normal", "peak", "cold")
        for pollutant in ("ammonia_n", "phosphorus", "suspended_solids")
    )
    return Benchmark(
        "Wastewater nutrient removal and polishing", "wastewater",
        ("nominal_flow", "dissolved_oxygen", "recycle_ratio", "iron_dose", "settling_velocity"),
        ("nominal_throughput", *measurements),
        responses, score, "Compliant throughput (m^3/day)", gated=True,
        input_bounds=BOUNDS, input_units=("m^3/day", "mg O2/L", "ratio", "mg Fe/L", "m/day"),
        response_units=("m^3/day", *(("mg N/L", "mg P/L", "mg TSS/L") * 3)),
    )


if __name__ == "__main__":
    run_benchmark(problem)
