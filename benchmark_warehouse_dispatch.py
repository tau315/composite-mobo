"""Order batching, picking, and packing with deterministic evaluation scenarios."""

import numpy as np

from single_objective_bo import Benchmark, physical_inputs, run_benchmark


BOUNDS = ((2, 6), (2, 9), (2, 12), (1, 3), (52, 80))
SCENARIO_COUNT = 20
ORDER_COUNT = 72
PERCENTILE_INDEX = 18


def scenario_inputs():
    """Fixed common random numbers for synthetic arrivals and order lines."""
    rng = np.random.default_rng(734)
    orders_per_min = np.linspace(0.95, 1.85, SCENARIO_COUNT)
    interarrival = rng.gamma(2, 0.5, (SCENARIO_COUNT, ORDER_COUNT)) / orders_per_min[:, None]
    arrivals = interarrival.cumsum(axis=1)
    lines = rng.poisson(1.4, interarrival.shape) + 1
    return arrivals, lines


ARRIVALS, LINES = scenario_inputs()


def simulate(pickers, batch_limit, timeout, packers, walking_speed, arrivals, lines):
    picker_free = np.zeros(pickers)
    packer_free = np.zeros(packers)
    completion = np.empty(ORDER_COUNT)
    picked_batches = []
    first = 0
    while first < ORDER_COUNT:
        last = min(first + batch_limit, ORDER_COUNT)
        timeout_at = arrivals[first] + timeout
        if last - first == batch_limit and arrivals[last - 1] <= timeout_at:
            released = arrivals[last - 1]
        else:
            released = timeout_at
            last = min(last, np.searchsorted(arrivals, released, side="right"))
        items = lines[first:last].sum()
        travel = 30 + 12 * np.sqrt(items) + 4.0 * items
        picker = np.argmin(picker_free)
        finished = max(released, picker_free[picker]) + 0.65 + travel / walking_speed + 0.38 * items
        picker_free[picker] = finished
        picked_batches.append((finished, first, last))
        first = last
    for finished, first, last in sorted(picked_batches):
        packer = np.argmin(packer_free)
        start_pack = max(finished, packer_free[packer])
        completion[first:last] = start_pack + np.cumsum(0.48 + 0.24 * lines[first:last])
        packer_free[packer] = completion[last - 1]
    order_p95 = np.partition(completion - arrivals, 68)[68]  # ceil(0.95 * 72) = 69.
    throughput = 60 * len(arrivals) / (completion.max() - arrivals[0])
    return throughput, order_p95


def responses(x):
    controls = physical_inputs(x, BOUNDS).T
    result = np.empty((len(x), SCENARIO_COUNT + 1))
    for i, (pickers, batch_limit, timeout, packers, speed) in enumerate(controls):
        scenarios = [
            simulate(round(pickers), round(batch_limit), timeout, round(packers), speed, arrivals, lines)
            for arrivals, lines in zip(ARRIVALS, LINES)
        ]
        throughput, delays = np.asarray(scenarios).T
        result[i, 0] = throughput.mean()
        result[i, 1:] = delays
    return result


def score(h):
    delays = h[..., 1:]
    stress_delay = np.partition(delays, PERCENTILE_INDEX, axis=-1)[..., PERCENTILE_INDEX]
    return np.where(stress_delay <= 28, h[..., 0], 0.0)


def problem(variant, seed):
    return Benchmark(
        "Warehouse picking and dispatch", "warehouse_dispatch",
        ("pickers", "batch_limit", "dispatch_timeout", "packers", "walking_speed"),
        ("mean_throughput", *(f"delay_p95_scenario_{j:02d}" for j in range(1, SCENARIO_COUNT + 1))),
        responses, score, "Throughput within delay limit (orders/h)", gated=True,
        input_bounds=BOUNDS, input_units=("count", "orders", "min", "count", "m/min"),
        response_units=("orders/h", *(("min",) * SCENARIO_COUNT)),
        discrete_inputs=(0, 1, 3),
    )


if __name__ == "__main__":
    run_benchmark(problem)
