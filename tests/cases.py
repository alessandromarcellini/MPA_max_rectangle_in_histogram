"""Test inputs: random small histograms and the patterns of the brief."""

import random
import numpy as np
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "dataset" / "data" / "synthetic"
NAMES = [
    "uniform_small",
    "uniform_large",
    "uniform_float",
    "equal",
    "increasing",
    "decreasing",
    "spike",
    "two_spikes",
    "sawtooth",
    "skew",
    "mountain",
]

def random_cases(count=1000, seed=0):
    """Random small histograms, used for correctness tests."""
    rnd =  random.Random(seed)
    cases = []
    for _ in range(count):
        n=rnd.randint(1, 100)
        kind = rnd.choice(["small", "large", "float", "binary"])
        if kind == "small":
            h = [rnd.randint(0, 10) for _ in range(n)]
        elif kind == "large":
            h = [rnd.randint(0, 10**6) for _ in range(n)]
        elif kind == "float":
            h = [rnd.random() for _ in range(n)]
        else:
            h = [rnd.randint(0, 1) for _ in range(n)]
        cases.append(h)
    return cases

def patterns(n):
    """The adversarial patterns of the brief, for a given size n."""
    i = np.arange(n)
    B = int(np.ceil(np.sqrt(n)))
    last = ((n - 1) // B) * B
    skew = 10 + i
    skew[last:] = i[last:] % 10
    spike = np.ones(n, dtype=int); spike[n // 2] = n
    two_spikes = np.ones(n, dtype=int); two_spikes[[n // 3, 2 * n // 3]] = n
    return {
        "uniform_small": np.random.default_rng(0).integers(0, 11, n),
        "uniform_large": np.random.default_rng(0).integers(0, 10**6 + 1, n),
        "uniform_float": np.random.default_rng(0).random(n),
        "zeros": np.zeros(n, dtype=int),
        "equal": np.full(n, 5),
        "increasing": i + 1,
        "decreasing": n - i,
        "spike": spike,
        "two_spikes": two_spikes,
        "sawtooth": i % 7 + 1,
        "skew": skew,
        "mountain": np.minimum(i + 1, n - i),
    }

def patterns_cases(sizes=(1,2,3,4,5,9,10,17,50,99,100)):
    """Patterns on small sizes, checked against brute force."""
    return [(f"{name}_n{n}", h.tolist()) for n in sizes for name, h in patterns(n).items()]

def dataset_cases(sizes=(10**3, 10**4)):
    """The synthetic dataset, checked against monotonic stack."""
    return [(f"{name}_n{n}", np.loadtxt(DATA / f"{name}_n{n}.txt").tolist()) for n in sizes for name in NAMES]

def is_valid(h,result):
    """The rectangle (area, i, j) lies inside the histogram and has that area."""
    area, i, j = result
    if area==0:
        return True
    return 1 <= i <= j <= len(h) and area == min(h[i-1:j]) * (j - i + 1)
    