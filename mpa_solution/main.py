"""Alg. 1: run the MPC rounds on Spark and count them (one shuffle = one round)."""
import math
import time
from mpa_solution.local_phase import local_phase
from mpa_solution.build_items import build_items
from mpa_solution import sample_sort as ss
from mpa_solution.resolve_queries import resolve_local, send_answers, set_walls
from mpa_solution.combine import local_best, global_best


def machine_id(k):
    """Partitioner: key k -> partition (machine) k."""
    return k


def as_spark_step(step):
    """Wrap step(b, state, inbox) -> (state, messages) as a partition function."""
    def run(b, iterator):
        state, inbox = None, []
        for _, (tag, value) in iterator:
            if tag == "state":
                state = value
            else:
                inbox.append(value)
        state, messages = step(b, state, inbox)
        yield (b, ("state", state))           # the machine keeps its memory
        for dest, msg in messages:
            yield (dest, ("msg", msg))        # delivered in the next round
    return run

# one small adapter per round
def step1(b, st, inbox):
    """Run the local phase on each machine."""
    local, msgs = local_phase(b, st["block"], st["lo"], st["p"])   # Algorithm 2 Map
    st.update(local)                                                # keep n, B, p, q, seed
    return st, msgs

def step2(b, st, inbox):
    """Run the sample sort on each machine."""
    M = dict(inbox)                                                 # Algorithm 2 Reduce
    st["items"] = build_items(b, st, M)                             # Algorithm 3
    return st, ss.sample_map(b, st["items"], st["q"], st["seed"])   # Algorithm 4 Map 1

def step3(b, st, inbox):
    return st, ss.choose_splitters(inbox, st["p"]) if b == 0 else []

def step4(b, st, inbox):
    return st, ss.broadcast_splitters(inbox, st["p"])

def step5(b, st, inbox):
    splitters = [s for _, s in sorted(inbox)]
    return st, ss.route_map(st.pop("items"), splitters)

def step6(b, st, inbox):
    X = ss.sort_reduce(inbox)                                       # Algoritmh 4 Reduce 2
    st["answers"], msgs = resolve_local(b, X, st["p"])              # Algorithm 5 Map 1
    return st, msgs

def step7(b, st, inbox):
    return st, send_answers(b, st.pop("answers"), inbox, st["B"])   # Alg 5 Map 2

def step8(b, st, inbox):
    set_walls(st, inbox)                                            # Algorithm 5 Reduce
    return st, [(0, local_best(st))]                                # Alg 6 Map

def step9(b, st, inbox):
    if b == 0:
        st["result"] = global_best(inbox)                           # Alg. 6 Reduce
    return st, []

STEPS = [step1, step2, step3, step4, step5, step6, step7, step8, step9]


# Actual algorithm 
def largest_rectangle_mpc(sc, h): # sc is the spark context
    n = len(h) # find the number of bars of the histogram
    B = math.isqrt(n - 1) + 1          # number of bars per machine: ceil(sqrt(n))
    p = -(-n // B)                     # number of machines: ceil(n / B)
    q = min(1.0, 6 * p * math.log(max(n, 2)) / (4 * n)) # sampling probability for sample sort

    # creation of the starting rdd with p partitions (one per machine) (key=b from 1 to p, value=tuple with state represented as as dictionary)
    rdd = sc.parallelize(
        [(b, ("state",
              {
                "block": h[b*B:(b+1)*B], # block of bars for the machine
                "lo": b*B, # lowest index
                "n": n, # number of total bars
                "B": B, # number of bars per machine
                "p": p, # number of machines
                "q": q, # sample probability for sorting
                "seed": 0
            }))
         for b in range(p)], p)

    rounds, round_times = 0, [] # counter for the nunber of rounds
    for i, step in enumerate(STEPS): # execute each step
        start = time.perf_counter() # start the timer
        rdd = rdd.partitionBy(p, machine_id) # shuffle
        if i > 0: # don't count the first shuffle as a round (its just the distribution of the histogram between the machines)
            rounds += 1

        rdd = rdd.mapPartitionsWithIndex(as_spark_step(step)).cache() # make every machine process locally its data with the current step
        if TIME_SINGLE_ROUNDS: # force execution only if we care about the single step time
            rdd.count() # forces execution with a useless rdd action, we need this as spark lazily evaluates the operations and we want to time each round 
            round_times.append(time.perf_counter() - start) # stop the timer and save the time for this round


    state0 = rdd.filter(lambda kv: kv[0] == 0 and kv[1][0] == "state").first()[1][1]
    area, i_star, j_star = state0["result"]
    return {
        "area": area,
        "left_index": i_star,
        "right_index": j_star,
        "n_rounds": rounds,
        "round_times": round_times if TIME_SINGLE_ROUNDS else None,
    }

# ----------------------------------------------------------------------------------------------------------------

from mpa_solution.spark_utils import create_spark_context
import os
# constants
N_CORES = 8
TIME_SINGLE_ROUNDS: bool = False # to True is useful as the report asks to evaluate how much the local computations take up in time


if __name__ == "__main__":
    print(f"Number of available cores: {os.cpu_count()}")
    # create the spark context passing the number of cores we want
    sc = create_spark_context(cores=N_CORES)
    # execute the MPC algorithm and print the result
    histogram = [2, 1, 3, 4, 3, 2, 2, 1]
    print(largest_rectangle_mpc(sc, histogram))
    sc.stop()
