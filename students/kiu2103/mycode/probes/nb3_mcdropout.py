"""
probes/nb3_mcdropout.py - MC dropout ADDED TO the fixed NeuralBandit3.

Used only by the short probe in the paper's Discussion ("adding dropout inside
the repaired committee did not help"). It is kept here, not in algorithms/,
because it is not one of the reported methods, but was used for prelim checks.

Identical to NeuralBandit3 with the fix (15 models, one EXP3 per action that
scores all 15 models of the played action, importance weight capped at 10),
except for how each action is scored:
    NeuralBandit3      score = the chosen model's prediction
    NeuralBandit3MCD   score = the chosen model's prediction from ONE random
                       dropout pass (a Thompson sample), so an action the
                       networks are unsure about sometimes scores highest.
The paper's gamma = 0.005 random exploration is kept on top. EXP3 judges the
models on their mean (no-dropout) predictions.
"""

import numpy as np

from models.mlp_bank import NetworkBank, sigmoid
from algorithms.neural_bandit import NeuralBandit3, paper_grid
from exploration.paper import EXP3, egreedy_draw, egreedy_prob


class DropoutNetworkBank(NetworkBank):
    """The paper's bank of networks with dropout on the hidden layer.
    forward() returns two predictions per action and model:
        mean     no dropout -> used to judge the models
        sample   one random dropout pass -> used to choose the action
    update() trains through the same mask (ordinary dropout training) or
    with train_mask=False through no mask (dropout only for choosing).
    """

    def __init__(self, n_actions, n_features, hidden_sizes, lrs, rng,
                 p_drop=0.2, train_mask=True, **kwargs):
        super().__init__(n_actions, n_features, hidden_sizes, lrs, rng, **kwargs)
        self.p, self.train_mask, self._rng = p_drop, train_mask, rng

    def forward(self, x_idx):
        H = sigmoid(self.W1[:, :, x_idx, :].sum(axis=2) + self.b1) # (K, M, C)
        keep = 1.0 - self.p
        mask = (self._rng.random(H.shape) < keep) / keep # one pass
        mean = sigmoid((H * self.W2).sum(axis=2) + self.b2) # (K, M)
        sample = sigmoid((H * mask * self.W2).sum(axis=2) + self.b2) # (K, M)
        if self.train_mask:
            self._O = sample
        else: # dropout only for choosing
            mask = np.ones_like(H)
            self._O = mean
        self._H, self._mask, self._mean = H, mask, mean
        return mean, sample

    def update(self, x_idx, k, y, iw, models=None):
        if self.clip_iw is not None:
            iw = min(iw, self.clip_iw)
        h, m, o = self._H[k], self._mask[k], self._O[k]
        d_out = (o - y) * o * (1 - o)
        d_hid = d_out[:, None] * self.W2[k] * m * h * (1 - h)
        step = (self.lr * iw)[:, None]
        self.W2[k] -= step * d_out[:, None] * (h * m) * self.mask
        if self.use_bias:
            self.b2[k] -= step[:, 0] * d_out
            self.b1[k] -= step * d_hid
        self.W1[k][:, x_idx, :] -= (step * d_hid)[:, None, :]


class NeuralBandit3MCD(NeuralBandit3):
    def __init__(self, n_actions, n_features, rng, gamma=0.005, gamma_model=0.1,
                 p_drop=0.2, clip_iw=10, train_mask=True, use_bias=False):
        hidden_sizes, lrs = paper_grid()
        self.K, self.gamma, self.rng = n_actions, gamma, rng
        self.update_rule, self.exp3_reward = "played", "full"
        self.bank = DropoutNetworkBank(n_actions, n_features, hidden_sizes, lrs, rng,
                                       p_drop=p_drop, train_mask=train_mask,
                                       clip_iw=clip_iw, use_bias=use_bias)
        self.exp3s = [EXP3(self.bank.M, gamma_model, rng) for _ in range(n_actions)]

    def select(self, x_idx):
        mean, sample = self.bank.forward(x_idx)
        self.mk = np.array([e.draw() for e in self.exp3s])
        self.greedy = int(sample[np.arange(self.K), self.mk].argmax()) # Thompson
        return egreedy_draw(self.greedy, self.K, self.gamma, self.rng)

    def update(self, x_idx, arm, reward):
        p = egreedy_prob(arm, self.greedy, self.K, self.gamma)
        self.bank.update(x_idx, arm, reward, 1.0 / p)
        self.exp3s[arm].update_all(1.0 - (self.bank._mean[arm] - reward) ** 2)
