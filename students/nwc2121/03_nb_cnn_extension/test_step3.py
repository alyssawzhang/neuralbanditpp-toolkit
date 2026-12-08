# quick checks that every model in models.py can learn an easy image bandit
#   python -m pytest 03_nb_cnn_extension

import numpy as np
import pytest
import torch

from models import BootstrapCNN, PerArmCNN, Supervised

K = 4


def easy_images(n=400):
    # class k = one bright quarter of a 28x28 image, plus a bit of noise
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, K, (n,), generator=g)
    x = 0.1 * torch.randn((n, 1, 28, 28), generator=g)
    for i, c in enumerate(y.tolist()):
        row, col = divmod(c, 2)
        x[i, 0, 14 * row:14 * row + 14, 14 * col:14 * col + 14] += 1.0
    return x, y.numpy()


def play(policy, x, y, T=1500):
    hits = []
    for t in range(T):
        i = t % len(y)
        a, p = policy.select(x[i])
        r = float(a == y[i])
        if getattr(policy, "full_information", False):
            policy.update(x[i], a, r, p, correct=int(y[i]))
        else:
            policy.update(x[i], a, r, p)
        hits.append(r)
    return np.mean(hits[-500:])


def make(name):
    rng = np.random.default_rng(0)
    small = dict(batch_size=16, buffer_size=500, lr=3e-3)
    if name == "ours":
        return BootstrapCNN(K, rng, 0, "cpu", n_heads=5, epsilon=0.05, **small)
    if name == "per_arm":
        return PerArmCNN(K, rng, 0, "cpu", epsilon=0.05, **small)
    if name == "supervised":
        return Supervised(K, rng, 0, "cpu", **small)


@pytest.mark.parametrize("name", ["ours", "per_arm", "supervised"])
def test_model_learns_easy_images(name):
    x, y = easy_images()
    assert play(make(name), x, y) > 0.7


def test_probability_of_chosen_action_is_valid():
    x, _ = easy_images(5)
    a, p = make("ours").select(x[0])
    assert 0 <= a < K and 0 < p <= 1
