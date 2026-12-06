"""Roll-to-roll slot-die coating with a viscocapillary low-flow limit."""

import numpy as np

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((3, 16), (50, 240), (90, 230), (55, 100), (0.24, 0.42))


def responses(x):
    speed, flow, gap, dryer_temp, solids = physical_inputs(x, BOUNDS)
    web_width = 0.35
    wet_thickness = flow / (web_width * speed)  # mL per m^2 is numerically micrometres.
    dry_thickness = solids * wet_thickness
    viscosity = 0.009 * (solids / 0.32)**1.5
    capillary = viscosity * (speed / 60) / 0.034
    minimum_film = gap / (1 + 1.49 * capillary**(-2 / 3))
    # First-order moisture loss in a 3 m dryer, at the assumed material-specific rate.
    drying_rate = 0.14 * np.exp((dryer_temp - 70) / 33) * (60 / wet_thickness)**0.55
    residual_water = (1 - solids) / solids * np.exp(-drying_rate * (180 / speed))
    return np.column_stack((60 * speed * web_width, dry_thickness, wet_thickness / minimum_film, residual_water))


def score(h):
    rate, thickness, margin, residual = np.moveaxis(h, -1, 0)
    premium = (thickness >= 18) & (thickness <= 22) & (margin >= 1.25) & (residual <= 0.045)
    standard = (thickness >= 12) & (thickness <= 30) & (margin >= 1.08) & (residual <= 0.12)
    return rate * np.select((premium, standard), (0.72, 0.55), default=0.0)


def problem(variant, seed):
    return Benchmark(
        "Slot-die barrier coating", "barrier_coating",
        ("web_speed", "solution_flow", "die_gap", "dryer_temp", "solids_volume_share"),
        ("coated_area_rate", "dry_film_thickness", "low_flow_ratio", "residual_water"),
        responses, score, "Released coating value (USD/h)", gated=True,
        input_bounds=BOUNDS, input_units=("m/min", "mL/min", "um", "deg C", "fraction"),
        response_units=("m^2/h", "um", "ratio", "kg/kg dry solids"),
    )


if __name__ == "__main__":
    run_benchmark(problem)
