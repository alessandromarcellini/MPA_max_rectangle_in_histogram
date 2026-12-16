import numpy as np

from pathlib import Path
OUT = Path(__file__).parent / "data" / "syntethic"
OUT.mkdir(parents=True, exist_ok=True)
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent / "data" / "syntethic"
OUT.mkdir(parents=True, exist_ok=True)


def patterns(n, rng):
    i = np.arange(n)
    B = int(np.ceil(np.sqrt(n)))
    last = ((n - 1) // B) * B
    skew = 10 + i
    skew[last:] = i[last:] % 10
    spike = np.ones(n, dtype=int); spike[n // 2] = n
    two_spikes = np.ones(n, dtype=int); two_spikes[[n // 3, 2 * n // 3]] = n
    return {
        "uniform_small": rng.integers(0, 11, n),
        "uniform_large": rng.integers(0, 10**6 + 1, n),
        "uniform_float": rng.random(n),
        "equal": np.full(n, 5),
        "increasing": i + 1,
        "decreasing": n - i,
        "spike": spike,
        "two_spikes": two_spikes,
        "sawtooth": i % 100 + 1,
        "skew": skew,
        "mountain": np.minimum(i + 1, n - i),
    }


for n in [10**3, 10**4, 10**5, 10**6]:
    rng = np.random.default_rng(0)
    for name, h in patterns(n, rng).items():
        fmt = "%.6f" if h.dtype.kind == "f" else "%d"
        np.savetxt(OUT / f"{name}_n{n}.txt", h, fmt=fmt)
        print("saved", f"{name}_n{n}.txt")