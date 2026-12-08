"""
models/mc_dropout_mlp.py - One small network per action, with dropout, used to
measure how unsure the model is. 

The network is the same shape as the paper's, so the comparison is fair.
    94 binary inputs -> C hidden sigmoid units -> 1 sigmoid output per action,
    no bias terms, weights initialised uniformly in (-0.5, 0.5).

WHAT DROPOUT ADDS
    Dropout randomly switches off each hidden unit with probability p
    (default 0.2) and scales the survivors up by 1/(1-p) so the average
    signal is unchanged.  Normally dropout is only used during training.
    MC dropout ALSO uses it when predicting: run the same input through the
    network S times (default 10), each time with a different random set of
    switched off units, and look at the S answers.
      * their MEAN  = the prediction (chance this action is right)
      * their SPREAD (standard deviation) = how unsure the model is.
    If the network has learned something solid, removing a few units
    barely changes the answer, ie small spread.  If the answer depends on a
    few fragile weights, the S answers disagree, ie large spread.

THE LOSS
    loss="mse"  (default)  the paper's squared error 0.5*(out - y)^2.  Its
                           gradient contains out*(1-out), which is 0 when the
                           output saturates at 0 or 1 - the freezing found in
                           the reproduction of the original methods. 
    loss="bce"             binary cross-entropy.  With a sigmoid output its
                           gradient is simply (out - y): it never vanishes,
                           so a saturated network can still recover.
    The loss is a separate switch so experiments can tell apart what the
    uncertainty-based exploration fixes and what the loss fixes.

Sparse inputs
    As in models/mlp_bank.py, a context is the list of its 12 active
    features (x_idx), so W1^T x is a sum of 12 rows of W1.

Shapes (K actions, D = 94 inputs, C hidden units, S passes):
    W1 : (K, D, C)      W2 : (K, C)
"""

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class MCDropoutMLP:
    def __init__(self, n_actions, n_features, hidden, lr, rng,
                 p_drop=0.2, n_passes=10, loss="mse"):
        self.K, self.D, self.C = n_actions, n_features, hidden
        self.lr, self.p, self.S, self.loss = lr, p_drop, n_passes, loss
        self.rng = rng
        self.W1 = rng.uniform(-0.5, 0.5, (n_actions, n_features, hidden))
        self.W2 = rng.uniform(-0.5, 0.5, (n_actions, hidden))

    def n_params(self):
        return self.W1.size + self.W2.size

    def predict(self, x_idx):
        """S dropout passes for every action at once.
        Returns
          mean   (K,)   average prediction per action
          std    (K,)   spread of the S predictions per action (uncertainty)
          passes (S, K) all individual predictions (used by Thompson sampling)
        """
        H = sigmoid(self.W1[:, x_idx, :].sum(axis=1)) # (K, C), no dropout yet
        keep = 1.0 - self.p
        masks = (self.rng.random((self.S, self.K, self.C)) < keep) / keep
        passes = sigmoid(((H[None] * masks) * self.W2[None]).sum(axis=2))   # (S, K)
        self._H, self._mask = H, masks[0] # pass 0s mask is reused for training
        return passes.mean(axis=0), passes.std(axis=0), passes

    def update(self, x_idx, k, y, iw=1.0):
        """One back-propagation step on action k's network, through the
        dropout mask of pass 0 (standard dropout training).
        iw = importance weight 1/P(k was played)."""
        h = self._H[k]
        m = self._mask[k]
        hd = h * m # dropped-out hidden layer
        o = sigmoid(hd @ self.W2[k])
        if self.loss == "bce":
            d_out = o - y # cross-entropy + sigmoid
        else:
            d_out = (o - y) * o * (1 - o) # paper's squared error
        d_hid = d_out * self.W2[k] * m * h * (1 - h)
        step = self.lr * iw
        self.W2[k] -= step * d_out * hd
        self.W1[k][x_idx, :] -= step * d_hid[None, :]
