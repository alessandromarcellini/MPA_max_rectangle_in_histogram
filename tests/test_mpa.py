"""MPC solution vs brute force: at least 1000 random cases plus the patterns of the brief."""

import os
import numpy as np
import pytest

from sequential_solutions.brute_force import brute_force
from sequential_solutions.monotonic_stack import largest_rectangle_stack
from tests.cases import random_cases, patterns_cases, is_valid, patterns
from tests.mpc_simulator import simulate_mpc

RANDOM = [(f"random_{i}", h) for i, h in enumerate(random_cases())]
PATTERNS = [("example", [2, 1, 3, 4, 3, 2, 2, 1])] + patterns_cases()
SPARK = (RANDOM[:int(os.environ.get("MPA_SPARK_CASES", 30))] + [("example", [2, 1, 3, 4, 3, 2, 2, 1])] + patterns_cases(sizes=(1,2,10,50,100)))

def check(h,r):
    """Check that the result r is correct for histogram h."""
    got = (r["area"], r["left_index"], r["right_index"])
    expected = brute_force(h)
    assert got[0] == expected[0]
    assert is_valid(h, got)
    if expected[0] > 0:
        assert got == expected
    assert r["n_rounds"]==8

@pytest.mark.parametrize("name,h", RANDOM + PATTERNS, ids=[c[0] for c in RANDOM + PATTERNS])
def test_simulated_mpc(name, h):
    """Test the simulated MPC protocol."""
    check(h, simulate_mpc(h))


@pytest.mark.parametrize("n", [1000, 10_000])
@pytest.mark.parametrize("name", list(patterns(10)) + ["random"])
def test_simulated_mpc_large(name, n):
    """Test the simulated MPC protocol on larger histograms."""
    h = (np.random.default_rng(n).integers(0, 1000, n) if name == "random"
         else patterns(n)[name]).tolist()
    assert simulate_mpc(h)["area"] == largest_rectangle_stack(h)[0]


@pytest.fixture(scope="module")
def sc():
    """Create a SparkContext for the tests that need it."""
    from mpa_solution.spark_utils import create_spark_context
    context = create_spark_context(cores=2)
    yield context
    context.stop()


@pytest.mark.parametrize("name,h", SPARK, ids=[c[0] for c in SPARK])
def test_spark_mpc(sc, name, h):
    """Test the Spark MPC implementation."""
    from mpa_solution.main import largest_rectangle_mpc
    check(h, largest_rectangle_mpc(sc, h))