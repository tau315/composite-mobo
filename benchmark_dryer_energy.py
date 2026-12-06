"""Affine dryer-energy benchmark with matched induced objective priors."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


FREQUENCIES = 128
NU = 2.5
BOUNDS = ((0.45, 0.90), (65, 105), (8, 22), (0.05, 0.42))
SIGMA_SHORT = 0.003
SIGMA_LONG = 0.045
HEATER_SHARE = 0.995


def mean_energy(x):
    airflow, supply_temp, residence, recirculation = physical_inputs(x, BOUNDS)
    evaporation = 18 / (60 * residence)  # kg/s, from the fixed water load in the dryer.
    sensible_kw = 1.06 * 1.01 * airflow * (1 - recirculation) * (supply_temp - 20)
    heater_kw = (2350 * evaporation + sensible_kw) / 0.88
    pressure_drop = 1300 + 850 * (airflow / 0.60)**2 * (1 + 0.35 * recirculation)
    blower_kw = pressure_drop * airflow / (1000 * 0.60)
    return np.column_stack((heater_kw, blower_kw)) / (3600 * evaporation[:, None])


def feature_map(seed, lengthscale, sigma):
    """Fixed Fourier basis for a Matérn-5/2 kernel on normalized inputs."""
    rng = np.random.default_rng(seed)
    frequencies = rng.normal(size=(4, FREQUENCIES))
    frequencies /= np.sqrt(rng.chisquare(2 * NU, size=FREQUENCIES) / (2 * NU)) * lengthscale

    def features(x):
        phase = x @ frequencies
        return sigma / np.sqrt(FREQUENCIES) * np.column_stack((np.cos(phase), np.sin(phase)))

    return features


def conditioning_terms(train, cross, residual):
    # Relative numerical jitter preserves proportional covariance matrices in
    # the separable setting and stabilizes nearly repeated training points.
    train = train + (1e-10 * train[0, 0]) * np.eye(len(train))
    factor = cho_factor(train, lower=True)
    shift = cross @ cho_solve(factor, residual)
    reduction = np.einsum("ij,ji->i", cross, cho_solve(factor, cross.T))
    return shift, reduction


def lognormal_moments(mean, variance):
    return np.exp(mean + variance / 2), np.exp(2*mean + variance) * np.expm1(variance)


def problem(variant, seed):
    short = feature_map(271828, 0.25, SIGMA_SHORT)
    long = feature_map(314159, 0.80, SIGMA_LONG)
    rng = np.random.default_rng(seed)
    ws, wl, contrast_s, contrast_l = rng.normal(size=(4, 2 * FREQUENCIES))
    separable = variant != "nonseparable"
    exponential = variant == "separable-exponential"

    def responses(x):
        fs, fl = short(x), long(x)
        energy = mean_energy(x)
        if separable:
            total = fs @ ws + fl @ wl
            contrast = np.sqrt(HEATER_SHARE * (1 - HEATER_SHARE)) * (fs @ contrast_s + fl @ contrast_l)
            energy[:, 0] += HEATER_SHARE * total + contrast
            energy[:, 1] += (1 - HEATER_SHARE) * total - contrast
        else:
            energy[:, 0] += fl @ wl
            energy[:, 1] += fs @ ws
        return energy

    def score(h):
        affine = -h.sum(axis=-1)
        return np.exp(affine) if exponential else affine

    def diagnose(x, h, probes):
        fs, fl = short(x), long(x)
        ks, kl = fs @ fs.T, fl @ fl.T
        cs, cl = short(probes) @ fs.T, long(probes) @ fl.T
        residual = h - mean_energy(x)
        prior_mean = -mean_energy(probes).sum(axis=-1)
        prior_variance = SIGMA_SHORT**2 + SIGMA_LONG**2

        # Scalar-only conditioning is on the observed sum, which the
        # exponential observation also determines through its logarithm.
        induced_shift, induced_reduction = conditioning_terms(ks + kl, cs + cl, residual.sum(axis=-1))
        if separable:
            heater_cov, blower_cov = HEATER_SHARE * (ks + kl), (1 - HEATER_SHARE) * (ks + kl)
            heater_cross, blower_cross = HEATER_SHARE * (cs + cl), (1 - HEATER_SHARE) * (cs + cl)
        else:
            heater_cov, blower_cov = kl, ks
            heater_cross, blower_cross = cl, cs
        heat_shift, heat_reduction = conditioning_terms(heater_cov, heater_cross, residual[:, 0])
        blow_shift, blow_reduction = conditioning_terms(blower_cov, blower_cross, residual[:, 1])
        induced_mean = prior_mean - induced_shift
        composite_mean = prior_mean - heat_shift - blow_shift
        induced_var = np.maximum(prior_variance - induced_reduction, 0)
        composite_var = np.maximum(prior_variance - heat_reduction - blow_reduction, 0)
        if exponential:
            induced_mean, induced_var = lognormal_moments(induced_mean, induced_var)
            composite_mean, composite_var = lognormal_moments(composite_mean, composite_var)
        return {
            "posterior_mean_max_abs_difference": float(np.max(np.abs(induced_mean - composite_mean))),
            "posterior_variance_max_abs_difference": float(np.max(np.abs(induced_var - composite_var))),
            "mean_variance_reduction_from_intermediates": float(np.mean(induced_var - composite_var)),
        }

    return Benchmark(
        "Industrial dryer energy", "dryer_energy",
        ("airflow", "heater_setting", "residence_time", "recirculation"),
        ("heater_energy", "blower_energy"), responses, score,
        "exp(negative specific energy)" if exponential else "Negative specific energy (kWh/kg water)",
        diagnose=diagnose, input_bounds=BOUNDS, input_units=("m^3/s", "deg C", "min", "fraction"),
        response_units=("kWh/kg water", "kWh/kg water"),
    )


if __name__ == "__main__":
    run_benchmark(problem, variants=("separable", "nonseparable", "separable-exponential"))
