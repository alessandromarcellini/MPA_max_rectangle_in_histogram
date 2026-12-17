"""Run the experiments and write the CSV files."""

import argparse
import csv
import math
import os
import statistics
import time
import numpy as np

from pathlib import Path
from mpa_solution import main as mpc
from mpa_solution.spark_utils import create_spark_context
from sequential_solutions.divide_and_conquer import divide_and_conquer
from sequential_solutions.monotonic_stack import largest_rectangle_stack

DATA = Path(__file__).resolve().parent.parent / "dataset" / "data"
RESULTS = Path(__file__).resolve().parent / "results"
SYNTHETIC = ["uniform_small", "uniform_large", "uniform_float", "equal", "increasing",
             "decreasing", "spike", "two_spikes", "sawtooth", "skew", "mountain"]
DATASETS = SYNTHETIC + ["power"]                                  # power = real data (UCI)
SHOWCASE = ["uniform_large", "increasing", "mountain", "power"]   # random, monotone, adversarial, real
REPEATS = 3                                                       # every time is the median of 3 runs


def load(name, n):
    """Load the histogram of size n from the dataset folder."""
    folder = "real" if name == "power" else "synthetic"
    return np.loadtxt(DATA / folder / f"{name}_n{n}.txt").tolist()


def median_time(f, *args):
    """Median wall time of REPEATS calls, and the output of the last one."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        out = f(*args)
        times.append(time.perf_counter() - start)
    return statistics.median(times), out


def write(name, rows):
    """Write the rows of a measurement to a CSV file."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", RESULTS / f"{name}.csv")


def spark(cores):
    """SparkContext plus one warm-up run, so that JVM start-up is not timed."""
    sc = create_spark_context(cores=cores)
    mpc.largest_rectangle_mpc(sc, load("uniform_small", 10**3))
    return sc


def simulate(h, seed=0):
    """Run main.STEPS without Spark (as tests/mpc_simulator.py) and record for every step
    the largest inbox of a machine and the local computation time of the machines."""
    n = len(h)
    B = math.isqrt(n - 1) + 1
    p = -(-n // B)
    q = min(1.0, 6 * p * math.log(max(n, 2)) / (4 * n))
    states = [{"block": h[b * B:(b + 1) * B], "lo": b * B, "n": n, "B": B,
               "p": p, "q": q, "seed": seed} for b in range(p)]
    inboxes = [[] for _ in range(p)]
    steps = []
    for s, step in enumerate(mpc.STEPS, start=1):
        outboxes = [[] for _ in range(p)]
        times = []
        for b in range(p):
            start = time.perf_counter()
            states[b], messages = step(b, states[b], inboxes[b])
            times.append(time.perf_counter() - start)
            for dest, msg in messages:
                outboxes[dest].append(msg)
        steps.append({"step": s, "max_inbox": max(len(x) for x in inboxes),
                      "local_max": max(times), "local_sum": sum(times)})
        inboxes = outboxes
    return states[0]["result"], steps, p


def exp_memory(sizes):
    """Largest inbox of one machine over all rounds, against sqrt(n) (simulator, no Spark)."""
    rows = []
    for n in sizes:
        for name in DATASETS:
            h = load(name, n)
            (area, _, _), steps, p = simulate(h)
            assert area == largest_rectangle_stack(h)[0], (name, n)
            worst = max(steps, key=lambda r: r["max_inbox"])
            rows.append({"dataset": name, "n": n, "p": p, "max_inbox": worst["max_inbox"],
                         "worst_step": worst["step"],
                         "per_sqrt_n": worst["max_inbox"] / math.sqrt(n),
                         "per_sqrt_n_log_n": worst["max_inbox"] / (math.sqrt(n) * math.log(n))})
            print(rows[-1])
    write("memory", rows)


def exp_scaling(sizes, cores):
    """Time vs n on every dataset: MPC on Spark against the sequential stack and D&C."""
    sc = spark(cores)
    rows = []
    for n in sizes:
        for name in DATASETS:
            h = load(name, n)
            t_stack, (area, _, _) = median_time(largest_rectangle_stack, h)
            t_mpc, r = median_time(mpc.largest_rectangle_mpc, sc, h)
            assert r["area"] == area and r["n_rounds"] == 8, (name, n)
            # D&C is quadratic on monotone inputs: skip it beyond 1e5
            t_dc = median_time(divide_and_conquer, h)[0] if n <= 10**5 else ""
            rows.append({"dataset": name, "n": n, "cores": cores, "rounds": r["n_rounds"],
                         "time_mpc": t_mpc, "time_stack": t_stack, "time_dc": t_dc})
            print(rows[-1])
    sc.stop()
    write("scaling", rows)


def exp_speedup(n, core_list):
    """Same inputs with 1, 2, 4, 8 cores: speedup = T(1 core) / T(k cores)."""
    rows = []
    for cores in core_list:
        sc = spark(cores)
        for name in SHOWCASE + ["equal"]:  # equal is the worst case for D&C, but not for our algorithm
            t, _ = median_time(mpc.largest_rectangle_mpc, sc, load(name, n))
            rows.append({"dataset": name, "n": n, "cores": cores, "time_mpc": t})
            print(rows[-1])
        sc.stop()
    write("speedup", rows)


def exp_rounds(n, cores):
    """Time of every round on Spark next to the local computation of the machines."""
    mpc.TIME_SINGLE_ROUNDS = True        # main.py then runs and times one round at a time
    sc = spark(cores)
    rows = []
    for name in SHOWCASE:
        h = load(name, n)
        spark_times = [mpc.largest_rectangle_mpc(sc, h)["round_times"] for _ in range(REPEATS)]
        _, steps, _ = simulate(h)
        for s, r in enumerate(steps):
            rows.append({"dataset": name, "n": n, "cores": cores, "step": r["step"],
                         "spark_time": statistics.median(t[s] for t in spark_times),
                         "local_max": r["local_max"], "local_sum": r["local_sum"],
                         "max_inbox": r["max_inbox"]})
        print(name, "done")
    sc.stop()
    mpc.TIME_SINGLE_ROUNDS = False
    write("rounds", rows)

def dc_rounds(h):
    """Count the number of rounds of divide and conquer over blocks of size B = ceil(sqrt(n))."""
    h = np.asarray(h)
    n = len(h)
    B = math.isqrt(n - 1) + 1
    levels, todo = 0, [(0, n - 1, 1)]
    while todo:
        l, r, depth = todo.pop()
        if r - l + 1 <= B:                  # fits in one machine: solved in the last round
            continue
        levels = max(levels, depth)
        m = l + int(np.argmin(h[l:r + 1]))
        todo.append((l, m - 1, depth + 1))
        todo.append((m + 1, r, depth + 1))
    return levels + 1


def exp_dc(sizes):
    """Count the number of rounds of divide and conquer over blocks of size B = ceil(sqrt(n))."""
    rows = []
    for n in sizes:
        for name in DATASETS:
            rows.append({"dataset": name, "n": n, "B": math.isqrt(n - 1) + 1,
                         "rounds_dc": dc_rounds(load(name, n)), "rounds_ours": 8})
            print(rows[-1])
    write("dc", rows)

def main():
    """Run the experiments and write the CSV files."""
    global REPEATS
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*",
                        default=["memory", "scaling", "speedup", "rounds", "dc"])
    parser.add_argument("--full", action="store_true", help="also n = 1e6 on Spark (slow)")
    parser.add_argument("--cores", type=int, default=min(8, os.cpu_count()))
    parser.add_argument("--repeats", type=int, default=REPEATS, help="runs per measurement")
    parser.add_argument("--n", type=int, default=10**5, help="n of the speedup and rounds runs")
    args = parser.parse_args()

    REPEATS = args.repeats
    sizes = [10**3, 10**4, 10**5] + ([10**6] if args.full else [])
    if "memory" in args.experiments:
        exp_memory([10**3, 10**4, 10**5, 10**6])
    if "scaling" in args.experiments:
        exp_scaling(sizes, args.cores)
    if "speedup" in args.experiments:
        exp_speedup(args.n, [k for k in (1, 2, 4, 8) if k <= os.cpu_count()])
    if "rounds" in args.experiments:
        exp_rounds(args.n, args.cores)
    if "dc" in args.experiments:
        exp_dc([10**3, 10**4, 10**5])


if __name__ == "__main__":
    main()