"""Alg. 4: sample sort (sampling, splitters, routing)."""
import random
from bisect import bisect_left


def sample_map(b, items, q, seed):
    """Map 1: send each item to the coordinator with probability q.

    The generator depends only on (seed, b), so a task recomputed by Spark
    draws the same sample.
    """
    rng = random.Random(f"{seed}-{b}")
    return [(0, x) for x in items if rng.random() < q]


def choose_splitters(sample, p):
    """Reduce 1 (coordinator): s_k = element of rank ceil(k|S|/p), sent to the k-th machine."""
    if not sample:                       # no splitters: every item goes to machine 0
        return []
    S = sorted(sample)
    return [(k - 1, (k, S[-(-k * len(S) // p) - 1])) for k in range(1, p)]


def broadcast_splitters(inbox, p):
    """Map 2: forward the received (k, s_k) to all the machines."""
    return [(dest, splitter) for splitter in inbox for dest in range(p)]


def route_map(items, splitters):
    """Map 3: send x to the slice k with s_{k-1} < x <= s_k."""
    return [(bisect_left(splitters, x), x) for x in items]


def sort_reduce(inbox):
    """Reduce 2: the slice X_k in lexicographic order."""
    return sorted(inbox)
