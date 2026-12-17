"""Divide and conquer approach to find the largest rectangle in a histogram."""

import numpy as np

def divide_and_conquer(h, return_depth=False):
    """Find the largest rectangle in a histogram using a divide and conquer approach."""
    h = np.asarray(h)
    n = len(h)
    best, max_depth = (0, 1, 1), 0
    todo = [(0, n - 1, 1)]
    while todo:
        l, r, depth = todo.pop()
        if l > r:
            continue
        max_depth = max(max_depth, depth)
        m = l + int(np.argmin(h[l:r + 1]))
        area = (h[m] * (r - l + 1)).item()
        if area > best[0]:
            best = (area, l + 1, r + 1)
        todo.append((l, m - 1, depth + 1))
        todo.append((m + 1, r, depth + 1))
    return (best, max_depth) if return_depth else best


if __name__ == "__main__":
    print(divide_and_conquer([2, 1, 3, 4, 3, 2, 2, 1]))   # (10, 3, 7)