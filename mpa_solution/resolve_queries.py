"""Alg 5: scan the sorted items, apply the carry, send answers back to the owners."""
from mpa_solution.build_items import RECORD, RIGHT


def resolve_local(k, X, p):
    """Map 1: answer each query with the last record before it in the slice X_k.

    Returns the answers (d, i, j), with j = None if the slice has no record
    before the query, and the messages (k, last record) for the later slices.
    """
    last, answers = None, []
    for d, _, _, kind, i in X:
        if kind == RECORD:
            last = i
        else:
            answers.append((d, i, last))
    return answers, [(dest, (k, last)) for dest in range(k + 1, p)]


def send_answers(k, answers, inbox, B):
    """Map 2: fill the missing answers with the carry, send each one to own(i)."""
    # inbox only holds earlier slices: take the closest one that has a record
    _, carry = max(((s, last) for s, last in inbox if last is not None),
                   default=(None, None))
    return [((i - 1) // B, (d, i, carry if j is None else j)) for d, i, j in answers]


def set_walls(st, inbox):
    """Reduce: store the received walls in L and R."""
    for d, i, j in inbox:
        wall = st["R"] if d == RIGHT else st["L"]
        wall[i - st["lo"] - 1] = j
