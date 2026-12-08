"""
exploration/paper.py - The paper's two exploration tools (used by the REPRODUCTION).

1. EPSILON-GREEDY, the paper's rule for choosing an action:
       P(k) = (1 - gamma) * 1[k = greedy]  +  gamma / K
   Ie Usually play the action you think is best; with a small probability gamma,
   play a uniformly random action instead. egreedy_prob() returns P(k),
   needed for the importance weight 1/P.

2. EXP3 (Auer et al. 2002), paper equations 2 and 3.  NeuralBandit2 and 3 use it to
   choose which neural network model (hidden size / learning rate) to trust.
   Each model is an arm of EXP3:
       P(m) = (1 - g) * w_m / sum_i w_i  +  g / M                         (2)
       w_m <- w_m * exp( g * reward / (P(m) * M) )   for the chosen m only  (3)
   Over millions of rounds the weights would overflow (exp(10,000)), so code
   stores log(w_m) and subtracts the largest before exponentiating. 
   Train 15 models at once, let a second, small bandit learn which one to trust. 

The improvement's exploration lives separately in exploration/uncertainty.py.
"""

import numpy as np


# epsilon greedy
def egreedy_draw(greedy, K, gamma, rng):
    """Makes the choise, ie sample an action from P(k). Uses one random number, not rng.choice (faster).
    With prob gamma, a random action, otherwise the best looking action. """
    if rng.random() < gamma:
        return int(rng.integers(K))
    return int(greedy)


def egreedy_prob(action, greedy, K, gamma):
    """P(action) under the rule above - needed for the importance weight 1/P."""
    return (1 - gamma) * (action == greedy) + gamma / K


# EXP3
class EXP3:
    def __init__(self, n_arms, gamma, rng):
        self.M = n_arms
        self.gamma = gamma
        self.logw = np.zeros(n_arms) # all weights start at 1 (log 1 = 0), trust is stored as a log to prevent overflow of raw weights. 
        self.rng = rng
        self._p = None

    def probs(self):
        # turns the weights into probabilities, so every model keeps some chance (paper equation 2)
        w = np.exp(self.logw - self.logw.max())
        self._p = (1 - self.gamma) * w / w.sum() + self.gamma / self.M
        return self._p

    def draw(self):
        # pick one model using probabilities.
        p = self.probs()
        # inverse-CDF sampling: faster than rng.choice inside a tight loop
        m = int(np.searchsorted(np.cumsum(p), self.rng.random() * p.sum()))
        return min(m, self.M - 1)

    def update(self, m, reward):
        """Importance-weighted update of the arm that was actually used. If the chosen
        model's choice earned a reward, trust goes up. Surprising successes count more. 
        If reward is 0, nothing happens. """
        if reward:
            self.logw[m] += self.gamma * reward / (self._p[m] * self.M)

    def update_all(self, rewards):
        """Full-information update: every arm's reward is known this round
        (used by NeuralBandit3's "full" fix), so no importance weight is needed."""
        self.logw += self.gamma * np.asarray(rewards)
