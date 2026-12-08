"""
algorithms/baselines.py - implementing the four comparison methods of the paper's Figure 1.

select(x_idx): look at the context and return an action (0-6).
update(x_idx, arm, reward): learn from the 1/0 for the action that was played.

Random: Plays a uniformly random action every round: the dotted line in Figure 1, 
the worst sensible policy, just chooses randomly, does not learn anything. 

The three linear baselines below all score an action as a weighted sum of the 94 binary features, so
they cannot represent interactions, the limitation NeuralBandit removes.  
The paper does not report their hyper-parameters, so they were chosen semi- arbitrarily. 

Banditron (Kakade et al. 2008): Perceptron + epsilon-greedy. Guess = highest score. 
After playing action a:
        W[a]     += x / P(a)   if rewarded
        W[guess] -= x          always
which on average equals the full info perceptron update. Exploration in terms of gamma.

LinUCB, ie Linear Upper Confidence Bound (Li et al. 2010): 
    Per action, ridge regression. Accounts for uncertainty. Asks both what action is currently known as best
    as well as what actions we have little knowledge about. 

CTS Contextual Thompson Sampling (Agrawal & Goyal 2013):
    CTS uses linear regression to estimate rewards and uncertainty, just like LinUCB. 
    But instead of adding a fixed uncertainty bonus, it randomly adjusts each predicted reward according
    to its uncertainty and chooses the action with the highest sampled score.
"""

import numpy as np

from exploration.paper import egreedy_prob


class RandomPolicy:
    def __init__(self, n_actions, n_features, rng):
        self.K, self.rng = n_actions, rng

    def n_params(self):
        # does not learn, so no params. 
        return 0

    def select(self, x_idx):
        # x_idx not even used here, because does not care about the context. 
        return int(self.rng.integers(self.K))

    def update(self, x_idx, arm, reward):
        pass


class Banditron:
    def __init__(self, n_actions, n_features, rng, gamma=0.005):
        self.K, self.gamma, self.rng = n_actions, gamma, rng
        self.W = np.zeros((n_actions, n_features))

    def n_params(self):
        return self.W.size

    def select(self, x_idx):
        s = self.W[:, x_idx].sum(axis=1)
        self.greedy = int(self.rng.choice(np.flatnonzero(s == s.max())))   # random tie break
        if self.rng.random() < self.gamma:
            return int(self.rng.integers(self.K))
        return self.greedy

    def update(self, x_idx, arm, reward):
        # arm is actual action selected, self.greedy is just the best guess.
        # uses importance weighting as well.
        if reward:
            self.W[arm, x_idx] += 1.0 / egreedy_prob(arm, self.greedy, self.K, self.gamma)
        # always decrease greedy actions weight 
        self.W[self.greedy, x_idx] -= 1.0


class _RidgeStats:
    def __init__(self, n_actions, n_features, rng):
        self.K, self.D, self.rng = n_actions, n_features, rng
        # one identity matrix for each action, so that we can find the estimated weights. 
        # can also be used to estimate uncertainty. 
        self.Ainv = np.tile(np.eye(n_features), (n_actions, 1, 1))
        # matrix with one row per action and one column per feature. 
        self.b = np.zeros((n_actions, n_features))
        # estimated ridge weights. 
        self.theta = np.zeros((n_actions, n_features))

    def n_params(self):
        return self.Ainv.size + self.b.size + self.theta.size

    def _mean_var(self, x_idx):
        # calculates the predicted mean reward.
        mean = self.theta[:, x_idx].sum(axis=1)
        # the uncertainty associated with that prediction.
        var = self.Ainv[:, x_idx][:, :, x_idx].sum(axis=(1, 2))
        return mean, var

    def update(self, x_idx, arm, reward):
        # only played action gets updated. 
        Ai = self.Ainv[arm]
        u = Ai[:, x_idx].sum(axis=1)
        q = u[x_idx].sum()
        Ai -= np.outer(u, u) / (1.0 + q)
        self.b[arm, x_idx] += reward
        # recalculate theta after accounting for reward weights. 
        self.theta[arm] = Ai @ self.b[arm]


class LinUCB(_RidgeStats):
    def __init__(self, n_actions, n_features, rng, alpha=0.2):
        # OLS + L2 penalty, each action has its own regression model.
        super().__init__(n_actions, n_features, rng)
        # exploration for linucb
        self.alpha = alpha

    def select(self, x_idx):
        # score(a)= mu_a + alpha * sqrt(var_a), and then selects highest scoring action.
        mean, var = self._mean_var(x_idx)
        return int((mean + self.alpha * np.sqrt(var)).argmax())


class CTS(_RidgeStats):
    def __init__(self, n_actions, n_features, rng, v=0.1):
        super().__init__(n_actions, n_features, rng)
        # size of randomness during action selection. 
        self.v = v

    def select(self, x_idx):
        # e_a: random adjustment, allows CTS to explore actions with high uncertainty. 
        # score(a)= mu_a + v * sqrt(var_a) * e_a
        mean, var = self._mean_var(x_idx)
        return int((mean + self.v * np.sqrt(var) * self.rng.standard_normal(self.K)).argmax())
