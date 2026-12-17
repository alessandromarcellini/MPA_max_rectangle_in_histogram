"""Find the largest rectangle in a histogram using a monotonic stack."""

def largest_rectangle_stack(h):
    """Find the largest rectangle in a histogram using a monotonic stack."""
    n = len(h)
    stack, best = [], (0, 1, 1)
    for i in range(n + 1):
        x = h[i] if i < n else float("-inf")
        while stack and h[stack[-1]] > x:
            t = stack.pop()
            left = stack[-1] if stack else -1
            area = h[t] * (i - left - 1)
            if area > best[0]:
                best = (area, left + 2, i)
        if i < n:
            stack.append(i)
    return best

if __name__ == "__main__":
    import numpy as np
    h = np.loadtxt("dataset/data/synthetic/equal_n1000.txt").tolist()
    print(largest_rectangle_stack(h))