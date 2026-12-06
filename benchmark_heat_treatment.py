"""42CrMo4 tempering with measured hardness and impact-energy anchors."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((490, 558), (1.25, 3.0), (0.82, 1.18), (30, 46), (120, 360))
# Çalık et al. (2020), Table 2, 38 mm oil-quenched specimens tempered for 2 h.
TEMPERATURES = np.array([480, 500, 530, 550, 570])
HARDNESS = PchipInterpolator(TEMPERATURES, [373, 364, 362, 357, 354], extrapolate=False)
IMPACT = PchipInterpolator(TEMPERATURES, [40, 42, 45, 50, 54], extrapolate=False)


def responses(x):
    temp, dwell, severity, diameter, load = physical_inputs(x, BOUNDS)
    equivalent_temp = (temp + 273.15) * (20 + np.log10(dwell)) / (20 + np.log10(2)) - 273.15
    relative_quench = severity * (38 / diameter)**0.7
    hardness = HARDNESS(equivalent_temp) + 24 * (relative_quench - 1)
    impact = IMPACT(equivalent_temp) - 4 * np.maximum(1 - relative_quench, 0)
    runout = 0.11 * relative_quench**1.8 * (diameter / 38)
    energy = 0.49 * ((870 - 25) + (temp - 25)) / (3600 * 0.56) + (3.8 + 4.4 * dwell) / load
    return np.column_stack((hardness, impact, runout, energy))


def score(h):
    hardness, impact, runout, energy = np.moveaxis(h, -1, 0)
    ductile = (348 <= hardness) & (hardness <= 357.5) & (impact >= 47) & (runout <= 0.14)
    wear = (363 <= hardness) & (hardness <= 378) & (impact >= 40) & (runout <= 0.13)
    return np.select((ductile, wear), (1.35 - 0.13 * energy, 1.65 - 0.13 * energy), default=0.0)


def problem(variant, seed):
    return Benchmark(
        "Two-grade 42CrMo4 heat treatment", "heat_treatment",
        ("temper_temperature", "temper_dwell", "relative_quench_severity", "section_diameter", "batch_mass"),
        ("vickers_hardness", "impact_energy", "runout", "specific_energy"),
        responses, score, "Released value less energy (USD/kg)", gated=True,
        input_bounds=BOUNDS, input_units=("deg C", "h", "ratio", "mm", "kg"),
        response_units=("HV", "J", "mm", "kWh/kg"),
    )


if __name__ == "__main__":
    run_benchmark(problem)
