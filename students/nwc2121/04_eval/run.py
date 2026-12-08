# step 4: compare the original NeuralBandit, our method (NB CNN) and a standard CNN on fashion-MNIST
#
# run from the project folder:
#   python 04_eval/run.py                          # everything (main methods + ablations)
#   python 04_eval/run.py --only ours supervised   # just some methods
#   python 04_eval/run.py --quick                  # 3k rounds, 1 seed, to check it runs
#
# every run is saved to 04_eval/results/<setting>/<method>/seed<k>.npz
# runs that already exist are skipped, so the script can be restarted

import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import get_context

import numpy as np
import torch

sys.path.append("01_reproduce")  # NeuralBandit from step 1
sys.path.append("03_nb_cnn_extension")     # fashion-MNIST data and models from step 3
from algorithms import NeuralBandit1, NeuralBandit2
from fashion_mnist_data import load_fashion_mnist
from models import BootstrapCNN, PerArmCNN, Supervised

T = 50_000            # rounds per run (a bit less than one pass over the 60k training images)
DRIFT_EVERY = 12_500  # in the drift setting the classes rotate c -> c+1 (mod 10) every 12.5k rounds
SEEDS = [0, 1, 2, 3, 4]
N_ACTIONS = 10
RESULTS_DIR = "04_eval/results"

# NB1_LR was picked by tune.py on a seed (100) that isn't used here (see tune_output.txt)
METHODS = {
    # main comparison: run on the stationary stream and the drifting stream
    "ours": {"settings": ["stationary", "drift"]},
    "neuralbandit1": {"settings": ["stationary", "drift"]},
    "neuralbandit2": {"settings": ["stationary", "drift"]},
    "supervised": {"settings": ["stationary", "drift"]},
    # ablations: stationary stream only
    "per_arm_cnn": {"settings": ["stationary"]},  # one CNN per action, no shared CNN, no heads
    "ours_1_head": {"settings": ["stationary"]},
    "ours_5_heads": {"settings": ["stationary"]},
}
PRIOR_SCALE = 1.0  # randomized prior scale beta (tune.py tried 0-4: no clear winner, so we kept 1)
NB1_LR = 0.1       # NeuralBandit1 learning rate on pixels (tune.py tried 0.01, 0.1, 1)


def make_method(name, seed, device):
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    if name == "ours":
        return BootstrapCNN(N_ACTIONS, rng, seed, device, n_heads=10, prior_scale=PRIOR_SCALE)
    if name == "ours_1_head":
        return BootstrapCNN(N_ACTIONS, rng, seed, device, n_heads=1, prior_scale=PRIOR_SCALE)
    if name == "ours_5_heads":
        return BootstrapCNN(N_ACTIONS, rng, seed, device, n_heads=5, prior_scale=PRIOR_SCALE)
    if name == "per_arm_cnn":
        return PerArmCNN(N_ACTIONS, rng, seed, device)
    if name == "supervised":
        return Supervised(N_ACTIONS, rng, seed, device)
    # the original method on raw pixels, without dividing by P (step 1 shows why)
    if name == "neuralbandit1":
        return NeuralBandit1(N_ACTIONS, rng, 784, hidden=100, lr=NB1_LR, importance_weighting=False, dense=True)
    if name == "neuralbandit2":
        return NeuralBandit2(N_ACTIONS, rng, 784, importance_weighting=False, dense=True)
    raise ValueError(name)


def play(policy, x, x_flat, y, T, seed, drift_every=None):
    # play the stream from a random start; NeuralBandit (numpy) gets flat pixel vectors,
    # the torch models get image tensors
    start = int(np.random.default_rng(seed).integers(len(y)))
    numpy_input = isinstance(policy, (NeuralBandit1, NeuralBandit2))
    rewards = np.zeros(T, dtype=np.uint8)
    for t in range(T):
        i = (start + t) % len(y)
        correct = int(y[i])
        if drift_every:
            correct = (correct + t // drift_every) % N_ACTIONS
        xi = x_flat[i] if numpy_input else x[i]
        a, p = policy.select(xi)
        r = float(a == correct)
        if getattr(policy, "full_information", False):
            policy.update(xi, a, r, p, correct=correct)
        else:
            policy.update(xi, a, r, p)
        rewards[t] = r
    return rewards


def run_one(job):
    name, setting, seed, T, device, out_dir = job
    path = f"{out_dir}/{setting}/{name}/seed{seed}"
    if os.path.exists(path + ".npz"):
        return f"skip {path}"
    torch.set_num_threads(1)

    x, y, _ = load_fashion_mnist()
    device = "cpu" if name.startswith("neuralbandit") else device  # NeuralBandit is numpy code
    x_flat = x.reshape(len(x), -1).numpy()
    x = x.to(device)

    policy = make_method(name, seed, device)
    drift = DRIFT_EVERY if setting == "drift" else None
    if drift and T < DRIFT_EVERY:
        drift = T // 4  # quick mode
    t0 = time.time()
    rewards = play(policy, x, x_flat, y, T, seed, drift)
    seconds = time.time() - t0

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path + ".npz", reward=rewards)
    info = {"name": name, "setting": setting, "seed": seed, "horizon": T, "drift_every": drift,
            "device": device, "seconds": round(seconds, 1), "accuracy": float(rewards.mean())}
    with open(path + ".json", "w") as f:
        json.dump(info, f, indent=2)
    return f"done {path} acc={rewards.mean():.3f} ({seconds:.0f}s)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3k rounds, 1 seed")
    parser.add_argument("--only", nargs="*", help="only run these methods")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="*", help="only run these seeds (in this order)")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                        ("cuda" if torch.cuda.is_available() else "cpu"))
    args = parser.parse_args()

    horizon, seeds, out_dir = T, SEEDS, RESULTS_DIR
    if args.quick:
        horizon, seeds, out_dir = 3_000, [0], RESULTS_DIR + "_quick"
    if args.seeds:
        seeds = args.seeds

    jobs = []
    for seed in seeds:
        for name, spec in METHODS.items():
            if args.only and name not in args.only:
                continue
            for setting in spec["settings"]:
                jobs.append((name, setting, seed, horizon, args.device, out_dir))

    print(f"{len(jobs)} runs, {args.workers} workers, device {args.device}", flush=True)
    with get_context("spawn").Pool(args.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)
