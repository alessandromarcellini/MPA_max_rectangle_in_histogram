"""Alg. 6: local maximum and global maximum."""


def best(rectangles):
    """Largest area; ties go to the leftmost rectangle, so the result is deterministic."""
    return min(rectangles, key=lambda r: (-r[0], r[1], r[2]))


def local_best(st):
    """Map: best (area, first bar, last bar) among the bars of the block."""
    return best((h * (r - l - 1), l + 1, r - 1)
                for h, l, r in zip(st["block"], st["L"], st["R"]))


def global_best(inbox):
    """Reduce (coordinator): best of the local maxima."""
    return best(inbox)
