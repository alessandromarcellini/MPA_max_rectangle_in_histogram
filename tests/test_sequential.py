"""Sequential baselines vs brute force."""

import pytest
from sequential_solutions.brute_force import brute_force
from sequential_solutions.divide_and_conquer import divide_and_conquer
from sequential_solutions.monotonic_stack import largest_rectangle_stack
from tests.cases import patterns_cases, dataset_cases, random_cases, is_valid

SMALL = ([("example", [2, 1, 3, 4, 3, 2, 2, 1])] + [(f"random_{i}", h) for i, h in enumerate(random_cases())] + patterns_cases())
DATASET = dataset_cases()
ALGOS = {"stack": largest_rectangle_stack, "divide_and_conquer": divide_and_conquer}

def test_brute_force_example():
    """The brute force algorithm returns the correct result on the example."""
    result = brute_force([2, 1, 3, 4, 3, 2, 2, 1])
    assert result == (10, 3, 7)

@pytest.mark.parametrize("algo", list(ALGOS.values()), ids=list(ALGOS.keys()))
@pytest.mark.parametrize("name,h", SMALL, ids=[name for name, _ in SMALL])

def test_small_cases(algo, name, h):
    """The algorithm returns the same area as brute force and a valid rectangle."""
    result = algo(h)
    assert result[0] == brute_force(h)[0]
    assert is_valid(h, result)

@pytest.mark.parametrize("name,h", DATASET, ids=[name for name, _ in DATASET])
def test_dataset_cases(name, h):
    """The algorithm returns the same area as the stack-based approach and a valid rectangle."""
    expected = largest_rectangle_stack(h)[0]
    for algo in ALGOS.values():
        result = algo(h)
        assert result[0] == expected
        assert is_valid(h, result)