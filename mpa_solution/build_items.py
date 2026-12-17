"""Algorithm 3: build query and record items, find the target block of each query.

An item is (direction, block, height, type, bar). Tuples compare
lexicographically, and QUERY < RECORD puts a query before a record of equal height.
"""

from bisect import bisect_right # binary search for sorted list
from itertools import accumulate

LEFT, RIGHT = 0, 1 # direction codes. LEFT < RIGHT in the sort order
QUERY, RECORD = 0, 1 # type codes. at equal height a query sorts before a record


def target_finder(M, blocks):
    """Return find(h): the first block of `blocks` with M[block] < h, or None.

    The running minimum along `blocks` is non-increasing, so its negation is
    sorted and each lookup is a binary search.
    """
    neg_min = [-m for m in accumulate((M[k] for k in blocks), min)]  # -(min of M over the first blocks), non-decreasing

    def find(h): # closure: reuses neg_min for every query of this side
        pos = bisect_right(neg_min, -h) # first pos with -runmin > -h, i.e. runmin < h
        return blocks[pos] if pos < len(blocks) else None  # map position -> block id; None if no block is lower
    return find # hand the lookup function back to the caller


# actual algorithm
def build_items(b, st, M):
    """Map. Returns I_b, multiset of queries and records; bars with no lower bar on a side get the border as wall."""
    h, lo = st["block"], st["lo"] # local heights and global offset of the block
    items = [] # local I_b, the items this machine produces
    sides = [ # one row per direction, so both are handled by the same loop
        (RIGHT, st.pop("U_right"), st.pop("P_right"),  # right: staircase still looking right, prefix records
         range(b + 1, len(M)), st["R"], st["n"] + 1),
        (LEFT, st.pop("U_left"), st.pop("P_left"),     # left: staircase still looking left, suffix records
         range(b - 1, -1, -1), st["L"], 0)
    ] # pop: U and P as they are no longer needed in the state
    for d, unresolved, records, blocks, wall, border in sides:  # process RIGHT, then LEFT
        find = target_finder(M, blocks) #binary search helper for this direction
        for x in unresolved: # for every bar without a wall inside the block
            t = find(h[x]) # first block in direction d whose minimum is < h[x]
            if t is None: # no lower bar on this side of the whole histogram so we set it to the border
                wall[x] = border
            else: # the wall is inside block t
                items.append((d, t, h[x], QUERY, lo + x + 1)) # append the query to the local items

        # process the prefix/suffix records of hte block
        for x in records:
            items.append((d, b, h[x], RECORD, lo + x + 1)) # record,candidate wall for queries aimed at block b
    return items # I_b, ready for the sample sort