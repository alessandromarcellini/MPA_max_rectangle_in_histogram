# Exact Largest Rectangle in a Histogram in the MPC Model

## The problem

We are given a histogram of $n$ consecutive bars. Every bar has width 1 and height $h_1, h_2, \dots, h_n \ge 0$. The goal is to find the rectangle of maximum area that fits entirely inside the histogram:

$$
A^\star = \max_{1 \le i \le j \le n} (j - i + 1) \cdot \min_{i \le k \le j} h_k
$$

together with the indices $(i^\star, j^\star)$ that attain it.

On a single machine this takes $O(n)$ time with a monotonic stack. This project solves the **distributed** version **exactly**, with no approximation.

### Computational model (MPC)

- $p = \sqrt{n}$ machines.
- Local memory per machine: $S = O(\sqrt{n} \cdot \mathrm{polylog}\, n)$.
- Total memory: $p \cdot S = O(n \cdot \mathrm{polylog}\, n)$, which is just enough to hold the input with a polylogarithmic overhead.
- In each round, every machine computes locally and then exchanges messages. A machine may send and receive at most $S$ words per round.
- The input is distributed in **consecutive blocks** of $\sqrt{n}$ bars, one block per machine.
- Goal: as few rounds as possible, ideally $O(1)$.

### Why it is hard

Each machine can find the best rectangle inside its own block. However, the global optimum can **cross many block boundaries**, so local optima are not enough. Looking only at pairs of adjacent blocks is not enough either. The naive fix is to send boundary information to a single machine, but that machine can end up holding $\Theta(n)$ data, which exceeds $S$.

## The algorithm (high level)

**Reduction.** For every bar $i$, let $L_i$ be the nearest bar to the left that is strictly lower than $h_i$, and $R_i$ the nearest such bar to the right. If none exists, use $0$ and $n+1$. The rectangle of height $h_i$ spanning $L_i+1 \dots R_i-1$ is valid, and the optimum is

$$
A^\star = \max_i \; h_i \cdot (R_i - L_i - 1).
$$

So it is enough to compute all $L_i$ and $R_i$ (the *All Nearest Smaller Values* problem) in MPC. The algorithm has four phases.

1. **Local stack.** Each machine runs the monotonic stack on its block. Every bar that finds a lower bar inside its own block is resolved. The unresolved bars form two monotone "staircases", one still looking right and one still looking left. Each machine also computes:
   - its block minimum $M[b]$;
   - its **records**: the bars that are strictly lower than every earlier bar in the block (prefix records, used for right walls), and the same read from the right (suffix records, used for left walls).

2. **Table of block minima.** Every machine sends $M[b]$ to all the others (all-to-all, $O(\sqrt{n})$ words per machine). For an unresolved bar of height $h$ in block $b$, its right wall lies in the **first block $b' > b$ with $M[b'] < h$**. Every block in between has minimum $\ge h$ and is skipped. The left wall is found symmetrically. Each machine computes this locally with a binary search.

3. **Answering without hotspots (sorting).** Many bars can target the same block, possibly $\Theta(n)$ queries, which would exceed $S$. Inside the target block, the wall of a bar of height $h$ is **the highest record of that block that is strictly lower than $h$**. So the algorithm:
   - creates *query* items `(block b', h, bar i)` and *record* items `(block b, h_j, bar j)`;
   - sorts all of them by (direction, block, height), placing queries before records at equal height, with an MPC **sample sort** in $O(1)$ rounds;
   - lets each query take **the last record before it** in sorted order. If a query has no record before it on its own machine, it uses the last record of the closest preceding machine that has one, which is exchanged all-to-all.
   - sends each answer back to the machine that owns the bar.

   After sorting, every machine holds $O(\sqrt{n})$ items with high probability, so no machine exceeds $S$.

4. **Combine.** Each machine computes $h_i (R_i - L_i - 1)$ for its bars and sends its local maximum, with indices, to a coordinator, which returns the global maximum $A^\star$ and $(i^\star, j^\star)$.

## Project structure

- `mpa_solution/`: the MPC algorithm in PySpark (`main.py`, `largest_rectangle_mpc`, 8 rounds)
- `sequential_solutions/`: monotonic stack, divide and conquer, brute force
- `dataset/`: `synthetic.py` (synthetic histograms), `cleaning.py` (real data)
- `tests/`: correctness tests against brute force (`test_sequential.py`, `test_mpa.py`)
- `experiments/`: `run_experiments.py` and `plot.py`; results in `experiments/results/`

## How to run

Requires Python 3.12 and Java (for PySpark). From the project root:

```bash
pip install -r requirements.txt
python dataset/synthetic.py            # -> dataset/data/synthetic/
python dataset/cleaning.py             # needs household_power_consumption.txt in the project root
python -m mpa_solution.main            # example of the project description
python -m pytest tests -q              # correctness tests (MPA_SPARK_CASES=1000 runs all random cases on Spark)
python -m experiments.run_experiments  # memory, scaling, speedup, rounds, dc (options: --repeats, --n, --full)
python -m experiments.plot             # figures in experiments/results/*.pdf
```

Real data: UCI "Individual Household Electric Power Consumption"
(https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

### Resources

| | Bound |
|---|---|
| Rounds | $O(1)$ (8 rounds) |
| Local memory | $O(\sqrt{n} \log n)$, w.h.p. |
| Total memory / communication | $O(n)$ |
| Total work | $O(n \log n)$ (the log factor comes from sorting) |
