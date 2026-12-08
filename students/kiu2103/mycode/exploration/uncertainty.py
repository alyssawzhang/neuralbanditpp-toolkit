"""
exploration/uncertainty.py - Exploration that follows how unsure the model is.

The paper explores with a fixed gamma = 0.005: the same small amount of random
play whether the model has just started, is well trained, or has just been
hit by a drift.  This file replaces that with a gamma_t that changes every
round, from two signals:

1. EPISTEMIC UNCERTAINTY  sigma_t  (from MC dropout)
   The spread of the S dropout predictions for the action the model would
   pick. Large early on, shrinks as the network learns.

2. SURPRISE  s_t  (from the model's recent prediction errors)
   Why a second signal?  In this dataset's drift the contexts do not change,
   only which action is right.  The network can therefore stay confident
   (small sigma) while being wrong.  What does change at once is the error
   between predicted and received reward.  The code tracks two running averages of
   the squared prediction error:
       err_fast  - reacts within ~100 rounds    (rate a_fast = 0.01)
       err_slow  - reacts within ~2,000 rounds  (rate a_slow = 0.0005)
   s_t = max(0, err_fast - err_slow) is positive only when the error has
   recently jumped above its usual level, ie something changed.

Exploration rate:
   gamma_t = clip( gamma_min + k_sigma * sigma_t + k_surprise * s_t,
                   gamma_min, gamma_max )

Setting k_surprise = 0 gives the MC dropout only ablation; setting both
ks to 0 gives back a fixed gamma = gamma_min.

Two ways to turn gamma_t into an action, both returning the exact probability
of every action (needed for the importance weight):

  adaptive_egreedy  P(k) = (1 - gamma_t) 1[k = best mean] + gamma_t / K
  thompson          P(k) = (1 - gamma_t) * (share of the S dropout passes in
                    which k was the best) + gamma_t / K
                    ie sample a plausible network, play its best action. 
"""

import numpy as np


class UncertaintyExploration:
    def __init__(self, n_actions, gamma_min=0.005, gamma_max=0.2,
                 k_sigma=1.0, k_surprise=5.0, a_fast=0.01, a_slow=0.0005,
                 mode="adaptive_egreedy"):
        self.K = n_actions
        self.gamma_min, self.gamma_max = gamma_min, gamma_max
        self.k_sigma, self.k_surprise = k_sigma, k_surprise
        self.a_fast, self.a_slow = a_fast, a_slow
        self.mode = mode
        self.err_fast = self.err_slow = 0.25  # start as unsure
        self.gamma = gamma_max

    def surprise(self):
        return max(0.0, self.err_fast - self.err_slow)

    def probabilities(self, mean, std, passes):
        """Action probabilities P (K,) for this round, also stores gamma_t."""
        best = int(mean.argmax())
        sigma = float(std[best])
        g = self.gamma_min + self.k_sigma * sigma + self.k_surprise * self.surprise()
        self.gamma = float(np.clip(g, self.gamma_min, self.gamma_max))
        if self.mode == "thompson":
            winners = np.bincount(passes.argmax(axis=1), minlength=self.K) / len(passes)
            P = (1 - self.gamma) * winners + self.gamma / self.K
        else:
            P = np.full(self.K, self.gamma / self.K)
            P[best] += 1 - self.gamma
        return P

    def observe(self, predicted, reward):
        """Feed back the prediction error of the action that was played."""
        e = (predicted - reward) ** 2
        self.err_fast += self.a_fast * (e - self.err_fast)
        self.err_slow += self.a_slow * (e - self.err_slow)
