# settings picked before the real runs, on seeds that run.py doesn't use (100 and 101).
# every value is tried on 5k stationary rounds and we look at the average reward.
#   1. NeuralBandit1's learning rate on pixels (seed 100): the best one goes into NB1_LR in run.py
#   2. the prior scale beta of our method (seeds 100 and 101): no value was best on both seeds,
#      so the runs are too noisy to pick beta and we kept PRIOR_SCALE = 1
#
#   python 04_eval/tune.py > 04_eval/tune_output.txt      (about 5 minutes)

import sys
from multiprocessing import get_context

import torch

sys.path.append("04_eval")
import run  # reuse make_method / play from run.py

T = 5_000
JOBS = [("neuralbandit1", "NB1_LR", v, 100) for v in [0.01, 0.1, 1.0]] + \
       [("ours", "PRIOR_SCALE", v, seed) for seed in [100, 101] for v in [0.0, 1.0, 2.0, 3.0, 4.0]]


def try_one(job):
    name, setting_name, value, seed, device = job
    torch.set_num_threads(1)
    setattr(run, setting_name, value)  # change the constant in run.py for this try
    x, y, _ = run.load_fashion_mnist()
    device = "cpu" if name.startswith("neuralbandit") else device
    policy = run.make_method(name, seed, device)
    rewards = run.play(policy, x.to(device), x.reshape(len(x), -1).numpy(), y, T, seed)
    return name, setting_name, value, seed, rewards.mean()


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    with get_context("spawn").Pool(3) as pool:
        results = pool.map(try_one, [job + (device,) for job in JOBS])
    for name, setting_name, value, seed, acc in results:
        print(f"{name:14s} seed {seed}  {setting_name} = {value:<5}  average reward {100 * acc:.1f}%")
