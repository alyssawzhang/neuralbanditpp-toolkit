"""
models/mlp_bank.py - Many small multi-layer perceptrons (MLPs), computed at once.

What one network is:
Each action k has its own network:   94 inputs -> C hidden units -> 1 output.
Every unit uses the sigmoid  s(z) = 1 / (1 + e^-z),  so the output lies in
(0, 1) and is read as estimated chance that action k is right here.

Training = one step of back-propagation on the squared error 0.5*(out - y)^2,
exactly as in the paper.  Weights start uniform in (-0.5, 0.5).

Why a 'bank': 
NeuralBandit2/3 keep M = 15 models (hidden sizes 1,5,25,50,100 x learning
steps 0.01,0.1,1), ie 15 x 7 = 105 networks.  Looping over 105 networks in
Python each round is slow, so all of them live in a few stacked arrays and
one numpy operation updates them all:

    W1 : (K, M, D, C)   input  -> hidden       C = largest hidden size (100)
    b1 : (K, M, C)      hidden biases  (all zero unless use_bias=True)
    W2 : (K, M, C)      hidden -> output
    b2 : (K, M)         output biases

Where K,M,D and C are each dimensions (Which action, which model config, which input features, which hidden unit).
A 5 unit model is stored as a 100 unit model whose 95 extra units have output
weight 0 and are never allowed to learn (masked), so it behaves exactly like a
5 unit network.  Following the paper (N = dim(X)*C + C connections), the
networks have NO bias terms by default; use_bias=True adds them.

Sparse Inputs:
Contexts are binary with exactly 12 ones out of 94, passed as the list of
those 12 positions (x_idx).  W1 times x is then just the sum of 12 rows
of W1, and only those 12 rows receive a gradient.  Same, but faster.

The importance weight and the optional cap: 
update(..., iw) multiplies the gradient by iw = 1/P(action was played)
(paper eq 1).  With gamma = 0.005 and 7 actions iw can reach ~1,400; a single
such step pushes a sigmoid to exactly 0 or 1: vanishing gradient.  `clip_iw` caps iw (None = paper) to between -30/+30. 
"""

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class NetworkBank:
    def __init__(self, n_actions, n_features, hidden_sizes, lrs, rng, clip_iw=None, use_bias=False):
        assert len(hidden_sizes) == len(lrs)
        self.K, self.D, self.M = n_actions, n_features, len(hidden_sizes)
        self.hidden_sizes = list(hidden_sizes)
        C = max(hidden_sizes)
        self.mask = np.zeros((self.M, C))
        for m, h in enumerate(hidden_sizes):
            self.mask[m, :h] = 1.0
        u = lambda *s: rng.uniform(-0.5, 0.5, size=s)
        self.W1 = u(self.K, self.M, self.D, C) # input to hidden
        self.W2 = u(self.K, self.M, C) * self.mask# hidden to output
        # The paper counts N = dim(X)*C + C connections per network: no biases.
        # use_bias=True adds them.
        self.use_bias = use_bias
        self.b1 = u(self.K, self.M, C) if use_bias else np.zeros((self.K, self.M, C))
        self.b2 = u(self.K, self.M) if use_bias else np.zeros((self.K, self.M))
        self.lr = np.asarray(lrs, dtype=float)
        self.clip_iw = clip_iw

    def n_params(self):
        """Real (un-padded) number of weights, for the memory comparison."""
        extra = lambda h: (h + 1) if self.use_bias else 0
        return int(sum(self.K * (self.D * h + h + extra(h)) for h in self.hidden_sizes))

    def forward(self, x_idx):
        """Outputs O (K, M) for every action and model; caches hidden layer."""
        z1 = self.W1[:, :, x_idx, :].sum(axis=2) + self.b1
        H = sigmoid(z1)
        O = sigmoid((H * self.W2).sum(axis=2) + self.b2)
        self._H, self._O = H, O
        return O

    def update(self, x_idx, k, y, iw, models=None):
        """One back-prop step on action k's network in all M models.
        models (optional boolean array of length M) restricts the step to
        some models only. Call right after forward() on the same context."""
        if self.clip_iw is not None:
            iw = min(iw, self.clip_iw)
        h, o = self._H[k], self._O[k]
        d_out = (o - y) * o * (1 - o) # output error x sigmoid slope
        if models is not None:
            d_out = d_out * models # zero error = no step for other models
        d_hid = d_out[:, None] * self.W2[k] * h * (1 - h) # error sent back to hidden units
        step = (self.lr * iw)[:, None]
        self.W2[k] -= step * d_out[:, None] * h * self.mask
        if self.use_bias:
            self.b2[k] -= step[:, 0] * d_out
            self.b1[k] -= step * d_hid
        self.W1[k][:, x_idx, :] -= (step * d_hid)[:, None, :]
