"""Chronological commercial microgrid storage with two outage duty cycles."""

import numpy as np

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((30, 140), (140, 720), (0.32, 0.88), (0, 0.18), (0.15, 1.0))
CHARGE_EFFICIENCY = 0.95
DISCHARGE_EFFICIENCY = 0.94
HOUR = np.arange(24)
LOAD = 60 + 45 * np.maximum(np.sin(np.pi * (HOUR - 6) / 16), 0)
PV = 80 * np.maximum(np.sin(np.pi * (HOUR - 6) / 12), 0)
PRICE = np.where((HOUR >= 16) & (HOUR < 22), 0.31, np.where(HOUR < 7, 0.11, 0.17))
SHORT_OUTAGE = (107, 127)
LONG_OUTAGE = (42, 45, 46, 46, 47, 43, 43, 38, 37, 39)


def outage_unserved(power, capacity, start, flexible, net_critical_load):
    state = start.copy()
    unserved = np.zeros_like(state)
    for load in net_critical_load:
        demand = (1 - flexible) * load
        discharge = np.minimum(np.minimum(demand, power), DISCHARGE_EFFICIENCY * (state - 0.10 * capacity))
        state = np.maximum(0.10 * capacity, state - discharge / DISCHARGE_EFFICIENCY)
        unserved += demand - discharge
    return unserved


def responses(x):
    power, capacity, reserve, flexible, dispatch = physical_inputs(x, BOUNDS)
    start = reserve * capacity
    state = start.copy()
    bill = np.zeros_like(state)
    for hour, (load, pv, price) in enumerate(zip(LOAD, PV, PRICE)):
        demand = load - pv
        charge_request = max(-demand, 0) + (0.40 * power if hour < 7 else 0)
        charge = np.minimum(np.minimum(power, charge_request), (capacity - state) / CHARGE_EFFICIENCY)
        discharge_request = dispatch * max(demand, 0) if 16 <= hour < 22 else 0.0
        discharge = np.minimum(np.minimum(power, discharge_request), DISCHARGE_EFFICIENCY * (state - start))
        bill += price * np.maximum(demand + charge - discharge, 0)
        state += CHARGE_EFFICIENCY * charge - discharge / DISCHARGE_EFFICIENCY
        state = np.clip(state, start, capacity)
    # Close the representative-day energy balance with unused energy valued at the off-peak tariff.
    bill -= (state - start) * DISCHARGE_EFFICIENCY * 0.11
    savings = 445 - bill - 0.095 * capacity - 0.17 * power
    short = outage_unserved(power, capacity, start, flexible, SHORT_OUTAGE)
    long = outage_unserved(power, capacity, start, flexible, LONG_OUTAGE)
    usable_reserve = DISCHARGE_EFFICIENCY * (start - 0.10 * capacity)
    return np.column_stack((savings, short, long, usable_reserve))


def score(h):
    savings, short, long, reserve = np.moveaxis(h, -1, 0)
    passes = (short <= 30) & (long <= 70) & (reserve >= 160)
    return np.where(passes, savings, 0.0)


def problem(variant, seed):
    return Benchmark(
        "Commercial microgrid dispatch and resilience", "microgrid_dispatch",
        ("inverter_power", "nameplate_storage", "initial_reserve", "authorized_flexible_load", "dispatch_fraction"),
        ("avoided_daily_cost", "short_outage_unserved", "long_outage_unserved", "usable_reserve"),
        responses, score, "Avoided daily cost (USD/day)", gated=True,
        input_bounds=BOUNDS, input_units=("kW", "kWh", "fraction", "fraction", "fraction"),
        response_units=("USD/day", "kWh", "kWh", "kWh"),
    )


if __name__ == "__main__":
    run_benchmark(problem)
