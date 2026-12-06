"""Shampoo release with a salt-curve rheology model and formulation balances."""

import numpy as np

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((8, 15), (0.15, 0.40), (0.45, 2.4), (0.10, 0.65), (0.10, 1.2), (4.9, 6.3))
# Apparent-viscosity bounds are in Pa s. All release bands are benchmark specifications.
RELEASE = {
    "loose": (0.83, 0.13, 2.5, 18.0),
    "medium": (0.68, 0.075, 3.0, 15.0),
    "tight": (0.58, 0.035, 4.0, 12.0),
}


def responses(x):
    active, betaine_share, salt, fragrance, solubilizer, ph = physical_inputs(x, BOUNDS)
    # Active surfactant, fragrance, salt, and solubilizer are blended in water.
    # This is an illustrative soil-removal assay model, not a clinical endpoint.
    cleaning = 100 * -np.expm1(-0.16 * active * (1 - 0.32 * betaine_share) - 0.05 * solubilizer)
    diluted_anionic_index = active * (1 - betaine_share) / (10 * (1 + 1.3 * betaine_share))
    fragrance_capacity = (0.012 * active + 0.50 * solubilizer) * np.exp(-0.28 * salt)
    free_fragrance = np.maximum(fragrance - fragrance_capacity, 0.0)
    peak_salt = 1.42 + 1.1 * (betaine_share - 0.20)
    salt_width = 0.48 + 0.25 * betaine_share
    viscosity = 0.60 + 14 * (active / 10)**1.7 * np.exp(
        -((salt - peak_salt) / salt_width)**2 - 0.16 * (ph - 5.5)**2
    )
    return np.column_stack((cleaning, diluted_anionic_index, free_fragrance, viscosity))


def problem(variant, seed):
    exposure_cap, fragrance_cap, viscosity_low, viscosity_high = RELEASE[variant]

    def score(h):
        cleaning, exposure, fragrance, viscosity = np.moveaxis(h, -1, 0)
        passes = (exposure <= exposure_cap) & (fragrance <= fragrance_cap)
        passes &= (viscosity_low <= viscosity) & (viscosity <= viscosity_high)
        return np.where(passes, cleaning, 0.0)

    return Benchmark(
        "Shampoo batch release", "shampoo",
        ("total_active_surfactant", "betaine_share", "sodium_chloride", "fragrance", "solubilizer", "ph"),
        ("soil_removal", "diluted_anionic_index", "unincorporated_fragrance", "apparent_viscosity"),
        responses, score, "Released soil removal (%)", gated=True,
        input_bounds=BOUNDS, input_units=("wt%", "fraction", "wt%", "wt%", "wt%", "pH"),
        response_units=("%", "wt%-equivalent index", "wt%", "Pa s"),
    )


if __name__ == "__main__":
    run_benchmark(problem, variants=("medium", "loose", "tight"))
