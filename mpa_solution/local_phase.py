"""Algoritmh 2: local stack, staircases, records and block minimum M[b]."""


def unresolved_bars(h, order, wall, lo):
    """Run the monotonic stack on h in the given scan order.

    Fills wall[] (global 1-based indices) for the bars that meet a strictly
    lower bar in the block and returns the offsets of the bars that do not.
    """
    stack = []
    for x in order:
        while stack and h[stack[-1]] > h[x]:
            wall[stack.pop()] = lo + x + 1
        stack.append(x)
    return stack


def strict_records(h, order):
    """Offsets of the bars strictly lower than every bar scanned before them"""
    m, records = float("inf"), []
    for x in order:
        if h[x] < m:
            m = h[x]
            records.append(x)
    return records


# actual algorithm
def local_phase(b, block, lo, p):
    """Alg. 2 Map. Offset x in the block is the global bar lo + x + 1.

    Returns the local state (walls, staircases U, records P) and the messages
    that send (b, M[b]) to all the p machines.
    """
    h = block.tolist() if hasattr(block, "tolist") else list(block) # list of heights

    # create the list of order of computation of bars
    forward = range(len(h)) # for right to left computation
    backward = range(len(h) - 1, -1, -1) # for left to right computation
    L, R = [None] * len(h), [None] * len(h)
    state = {
        "block": h, "L": L, "R": R,
        "U_right": unresolved_bars(h, forward, R, lo), # compute the bars that don't have a local right wall
        "U_left": unresolved_bars(h, backward, L, lo), # compute the bars that don't have a local left wall
        "P_right": strict_records(h, forward),      # prefix records
        "P_left": strict_records(h, backward),      # suffix records
    }
    M_b = min(h)  # minimum of the block
    return state, [(k, (b, M_b)) for k in range(p)]
