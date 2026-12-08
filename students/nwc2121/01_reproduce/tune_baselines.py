# the paper doesn't give settings for banditron, LinUCB or CTS, so we pick them here.
# each value is tried on 500k stationary rounds with seeds 100 and 101 (not used in run.py),
# and we keep the one with the best accuracy on the last 100k rounds.
#
#   python 01_reproduce/tune_baselines.py      (about 5 minutes on 8 cores)

import os
from multiprocessing import Pool

import numpy as np

from algorithms import ALGORITHMS
from forest_cover_data import load_forest_cover
from run import run_bandit

GRID = {
    "linucb": ("alpha", [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]),
    "cts": ("v", [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]),
    "banditron": ("gamma", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]),
}
SEEDS = [100, 101]
T = 500_000

data = None


def try_one(job):
    algo, param, value, seed = job
    global data
    if data is None:
        data = load_forest_cover()
    active, y = data
    rng = np.random.default_rng(seed)
    policy = ALGORITHMS[algo](7, rng, n_features=94, **{param: value})
    rewards, _, _ = run_bandit(policy, active, y, T, seed)
    return algo, value, seed, rewards[-100_000:].mean()


if __name__ == "__main__":
    jobs = [(algo, param, v, s) for algo, (param, values) in GRID.items() for v in values for s in SEEDS]
    with Pool(os.cpu_count()) as pool:
        results = pool.map(try_one, jobs)

    for algo, (param, values) in GRID.items():
        scores = {v: np.mean([acc for a, val, s, acc in results if a == algo and val == v]) for v in values}
        best = max(scores, key=scores.get)
        print(f"{algo}: best {param} = {best}   " + "  ".join(f"{v}: {100 * s:.1f}%" for v, s in scores.items()))
