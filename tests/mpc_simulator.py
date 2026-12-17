"""Simulate the MPC protocol for a given histogram."""

import math
from mpa_solution.main import STEPS

def simulate_mpc(h, seed=0):
    """Simulate the MPC protocol for a given histogram h and return the result and statistics."""
    n = len(h)
    B = math.isqrt(n-1) + 1
    p= -(-n // B) 
    q = min(1.0, 6*p*math.log(max(n,2))/(4*n))
    states = [{"block": list(h[b*B:(b+1)*B]), "lo": b*B, "n": n, "B": B, "p": p, "q": q, "seed": seed} for b in range(p)]
    inboxes = [[] for _ in range(p)]
    max_inbox=[]
    for r, step in enumerate(STEPS):
        if r > 0:
            max_inbox.append(max(len(x) for x in inboxes))
        outboxes = [[] for _ in range(p)]
        for b in range(p):
            states[b], messages = step(b, states[b], inboxes[b])
            for (dest, msg) in messages:
                outboxes[dest].append(msg)
        inboxes = outboxes
    area, i, j= states[0]["result"]
    return {"area": area, "left_index": i, "right_index": j, "n_rounds": len(STEPS)-1, "max_inbox": max(max_inbox), "p": p, "B": B, "q": q, "seed": seed}