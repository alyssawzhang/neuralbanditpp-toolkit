"""
nonstationary/stream.py - Turns the dataset into an online contextual-bandit.

At each round t:
  1. The environment shows a context x_t (one row of the dataset).
  2. The algorithm picks one of the 7 actions (a guess of the cover type).
  3. The environment reveals ONLY the reward of that action:
        1 if the guess is the correct class, else 0.
     The algorithm never learns what the correct class was when it is wrong.
     That missing information is what makes this a bandit problem and not
     ordinary supervised classification.

Paper details reproduced here:
  * the dataset is played in loop -> row index wraps around with %.
  * each run began at a random position -> random start offset per run.
  * Non-stationary version: swapping classes with a circular cycle
    (1->2, 2->3, ..., 7->1) every 500,000 iterations.  After the first
    drift, the action that earns reward for a true class c is (c+1) mod 7;
    after the second drift it is (c+2) mod 7, and so on.
"""

import numpy as np


class BanditStream:
    # stores the data and picks a random starting row from the seed
    def __init__(self, X_idx, y, n_actions=7, nonstationary=False,
                 drift_every=500_000, seed=0): 
        self.X_idx = X_idx
        self.y = y
        self.n = len(y)
        self.K = n_actions
        self.nonstationary = nonstationary
        self.drift_every = drift_every # in 2.5M rounds, about 4 drifts. 
        rng = np.random.default_rng(seed) # makes the paired comparisons fair. 
        self.start = int(rng.integers(self.n)) # random starting row
        self.t = 0

    def correct_action(self, t):
        """The single action that earns reward 1 at round t. 
        Method never sees it, which is what makes it a bandit problem."""
        label = int(self.y[(self.start + t) % self.n])
        if self.nonstationary:
            shift = (t // self.drift_every) % self.K
            label = (label + shift) % self.K
        return label

    def context(self, t):
        """The 12 active feature indices of the context at round t.
        Wrapping around to the top after the last row (ie played in a loop, as in the paper)."""
        return self.X_idx[(self.start + t) % self.n]
