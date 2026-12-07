# step 1: reproduce the forest cover experiments from the paper (section 5, figure 1)
#
# run from the project folder:
#   python 01_reproduce/run.py            # full run: 2.5M rounds x 10 seeds (about 2-3 hours on 8 cores)
#   python 01_reproduce/run.py --quick    # 100k rounds x 2 seeds, a few minutes
#
# every run is saved to 01_reproduce/results/<setting>/<algorithm>/seed<k>.npz
# runs that already exist are skipped, so the script can be restarted

import argparse
import json
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np

from algorithms import ALGORITHMS
from forest_cover_data import load_forest_cover

# settings from the paper (section 5)
T = 2_500_000          # the paper doesn't say T; figure 1 ends around 2.5M rounds
DRIFT_EVERY = 500_000  # in the drift setting the classes rotate 1->2->...->7->1 every 500k rounds
SEEDS = list(range(10))  # 10 runs, each starting at a random position in the dataset
N_ACTIONS = 7
N_FEATURES = 94
RESULTS_DIR = "01_reproduce/results"

# name -> (algorithm, settings). gamma, gamma_model and the 15-model grid come from the paper.
# the baseline settings were picked by tune_baselines.py (the paper gives none).
METHODS = {
    "random": ("random", {}),
    "banditron": ("banditron", {"gamma": 0.05}),
    "linucb": ("linucb", {"alpha": 1.0}),
    "cts": ("cts", {"v": 0.1}),
    # as written in the paper: the update is divided by P(played action)
    "neuralbandit1": ("neuralbandit1", {"hidden": 100, "lr": 1.0, "gamma": 0.005}),
    "neuralbandit2": ("neuralbandit2", {"gamma": 0.005, "gamma_model": 0.1}),
    "neuralbandit3": ("neuralbandit3", {"gamma": 0.005, "gamma_model": 0.1}),
    # the same without dividing by P(played action) (see section 2 of the paper for why)
    "neuralbandit1_noiw": ("neuralbandit1", {"hidden": 100, "lr": 1.0, "gamma": 0.005, "importance_weighting": False}),
    "neuralbandit2_noiw": ("neuralbandit2", {"gamma": 0.005, "gamma_model": 0.1, "importance_weighting": False}),
    "neuralbandit3_noiw": ("neuralbandit3", {"gamma": 0.005, "gamma_model": 0.1, "importance_weighting": False}),
}

data = None  # each worker process loads the dataset once


def run_bandit(policy, active, y, T, seed, drift_every=None, snapshot_every=50_000):
    # play the dataset in a loop from a random start, like the paper
    start = int(np.random.default_rng(seed).integers(len(y)))
    rewards = np.zeros(T, dtype=np.uint8)
    actions = np.zeros(T, dtype=np.int8)
    snapshots = []
    for t in range(T):
        i = (start + t) % len(y)
        correct = int(y[i])
        if drift_every:
            correct = (correct + t // drift_every) % N_ACTIONS  # rotate the classes
        x = active[i]
        a, p = policy.select(x)
        r = float(a == correct)
        policy.update(x, a, r, p)
        rewards[t] = r
        actions[t] = a
        # save which committee member EXP3 trusts, to plot later
        if hasattr(policy, "snapshot") and (t + 1) % snapshot_every == 0:
            snapshots.append(policy.snapshot()["model_probs"])
    return rewards, actions, np.array(snapshots)


def run_one(job):
    name, setting, seed, T, out_dir = job
    path = f"{out_dir}/{setting}/{name}/seed{seed}"
    if os.path.exists(path + ".npz"):
        return f"skip {path}"

    global data
    if data is None:
        data = load_forest_cover()
    active, y = data

    algo, params = METHODS[name]
    # each (seed, method) gets its own random numbers; the stream start only depends on the seed
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    if algo == "random":
        policy = ALGORITHMS[algo](N_ACTIONS, rng)
    else:
        policy = ALGORITHMS[algo](N_ACTIONS, rng, n_features=N_FEATURES, **params)

    drift = DRIFT_EVERY if setting == "drift" else None
    if T < DRIFT_EVERY and drift:
        drift = T // 4  # quick mode: still show a few drifts
    t0 = time.time()
    rewards, actions, snaps = run_bandit(policy, active, y, T, seed, drift)
    seconds = time.time() - t0

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path + ".npz", reward=rewards, action=actions, snap_model_probs=snaps)
    info = {"name": name, "setting": setting, "seed": seed, "horizon": T, "drift_every": drift,
            "params": params, "seconds": round(seconds, 1), "accuracy": float(rewards.mean())}
    with open(path + ".json", "w") as f:
        json.dump(info, f, indent=2)
    return f"done {path} acc={rewards.mean():.3f} ({seconds:.0f}s)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="100k rounds, 2 seeds")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--only", nargs="*", help="only run these methods")
    args = parser.parse_args()

    horizon, seeds, out_dir = T, SEEDS, RESULTS_DIR
    if args.quick:
        horizon, seeds, out_dir = 100_000, [0, 1], RESULTS_DIR + "_quick"

    jobs = []
    for name in METHODS:
        if args.only and name not in args.only:
            continue
        for setting in ["stationary", "drift"]:
            for seed in seeds:
                jobs.append((name, setting, seed, horizon, out_dir))
    # start the slow committee runs first so the cores finish at about the same time
    jobs.sort(key=lambda j: "neuralbandit2" not in j[0] and "neuralbandit3" not in j[0])

    print(f"{len(jobs)} runs on {args.workers} cores", flush=True)
    with Pool(args.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)
