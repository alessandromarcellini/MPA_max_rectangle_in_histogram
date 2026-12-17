"""O(n^2) brute force, used only as ground truth in the correctness tests."""

import numpy as np
from pathlib import Path

def brute_force(h):
    """Find the largest rectangle in a histogram using a brute force approach."""
    n = len(h)
    best = (0, 1, 1)
    for i in range(n):
        lowest = h[i]
        for j in range(i, n):
            if h[j] < lowest:
                lowest = h[j]
            area = lowest * (j - i + 1)
            if area > best[0]:
                best = (area, i + 1, j + 1)
    return best

if __name__ == "__main__":
    data = Path(__file__).parent.parent / "dataset" / "data" / "synthetic"
    h = np.loadtxt(data / "equal_n1000.txt").tolist()
    print(brute_force(h))