# quick checks that the step 1 code does what we think it does
#   python -m pytest 01_reproduce

import numpy as np
import pytest
from scipy.special import expit

from algorithms import CTS, Banditron, Committee, EXP3, LinUCB, NeuralBandit1, NeuralBandit2, NeuralBandit3

D, K = 20, 4


def loss_of(net, x, k, m, r):
    # squared error of model m's network for action k, computed from scratch
    end = net.starts[m + 1] if m + 1 < net.M else net.W1.shape[2]
    h = expit(net.W1[k, x, net.starts[m]:end].sum(0))
    out = expit(net.w2[k, net.starts[m]:end] @ h)
    return 0.5 * (out - r) ** 2


def test_network_update_matches_numerical_gradient():
    lr = 1e-4
    net = Committee(D, K, [3, 5], [lr, lr], np.random.default_rng(0))
    x, k, r = np.array([1, 4, 7]), 2, 1.0
    w2_before = net.w2.copy()
    net.forward(x)
    net.update(x, k, r, scale=1.0)
    for m, j in [(0, 0), (1, 3)]:
        # nudge one weight and see how much the loss changes
        other = Committee(D, K, [3, 5], [lr, lr], np.random.default_rng(0))
        base = loss_of(other, x, k, m, r)
        other.w2[k, j] += 1e-6
        numerical = (loss_of(other, x, k, m, r) - base) / 1e-6
        used = (w2_before[k, j] - net.w2[k, j]) / lr
        assert used == pytest.approx(numerical, rel=1e-3)


def test_exp3_draws_match_probabilities():
    e = EXP3(5, 0.1, np.random.default_rng(0))
    e.log_w[:] = [0, 0, 5, 0, 0]
    p = e.probs()
    counts = np.bincount([int(e.draw()[0]) for _ in range(20_000)], minlength=5) / 20_000
    assert p.sum() == pytest.approx(1)
    assert np.allclose(counts, p, atol=0.01)


def test_linucb_matches_ridge_regression():
    rng = np.random.default_rng(0)
    pol = LinUCB(K, rng, D)
    rows, rewards = [], []
    for _ in range(200):
        x = np.sort(rng.choice(D, 3, replace=False))
        r = float(rng.random() < 0.5)
        pol.update(x, 1, r, 1.0)
        dense = np.zeros(D)
        dense[x] = 1
        rows.append(dense)
        rewards.append(r)
    X, r = np.array(rows), np.array(rewards)
    assert np.allclose(pol.theta[1], np.linalg.solve(np.eye(D) + X.T @ X, X.T @ r))


def play_easy_problem(policy, rng, T=6000):
    # action k is correct whenever feature k is on; returns accuracy over the last 2000 rounds
    hits = []
    for _ in range(T):
        y = int(rng.integers(K))
        x = np.array(sorted({y, int(rng.integers(K, D))}))
        a, p = policy.select(x)
        r = float(a == y)
        policy.update(x, a, r, p)
        hits.append(r)
    return np.mean(hits[-2000:])


@pytest.mark.parametrize("cls", [NeuralBandit1, NeuralBandit2, NeuralBandit3, LinUCB, CTS, Banditron])
def test_every_algorithm_learns_an_easy_problem(cls):
    rng = np.random.default_rng(1)
    if cls in (NeuralBandit1, NeuralBandit2, NeuralBandit3):
        policy = cls(K, rng, D, gamma=0.05, importance_weighting=False)
    else:
        policy = cls(K, rng, D)
    assert play_easy_problem(policy, rng) > 0.9


def test_dividing_by_p_breaks_neuralbandit1():
    # our main reproduction finding: dividing the update by P(action) (up to K / gamma) saturates
    # the sigmoid of any action whose exploration failed, and that network stops learning
    with_iw = play_easy_problem(NeuralBandit1(K, np.random.default_rng(1), D, gamma=0.05), np.random.default_rng(1))
    without = play_easy_problem(NeuralBandit1(K, np.random.default_rng(1), D, gamma=0.05, importance_weighting=False),
                                np.random.default_rng(1))
    assert without > 0.9
    assert with_iw < without - 0.2
