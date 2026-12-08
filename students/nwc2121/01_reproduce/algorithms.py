# all the bandit algorithms used in the reproduction
#
# every algorithm has the same two functions:
#   select(x)                         -> (action, probability that action was chosen)
#   update(x, action, reward, prob)   -> learn from the reward of the action we played
#
# for forest cover, x is the list of 12 active feature indices (see data.py).
# NeuralBandit can also take a normal dense vector (used for images in step 4).

import numpy as np
from scipy.special import expit  # sigmoid that doesn't overflow


class Random:
    def __init__(self, n_actions, rng):
        self.n_actions = n_actions
        self.rng = rng

    def select(self, x):
        return int(self.rng.integers(self.n_actions)), 1.0 / self.n_actions

    def update(self, x, action, reward, prob):
        pass


class Banditron:
    # multiclass perceptron with bandit feedback (Kakade et al. 2008)
    def __init__(self, n_actions, rng, n_features, gamma=0.05):
        self.n_actions = n_actions
        self.rng = rng
        self.gamma = gamma
        self.W = np.zeros((n_actions, n_features))

    def select(self, x):
        scores = self.W[:, x].sum(axis=1)
        best = np.flatnonzero(scores == scores.max())
        self.greedy = int(best[0]) if len(best) == 1 else int(self.rng.choice(best))
        P = np.full(self.n_actions, self.gamma / self.n_actions)
        P[self.greedy] += 1 - self.gamma
        a = int(self.rng.choice(self.n_actions, p=P))
        return a, float(P[a])

    def update(self, x, action, reward, prob):
        # push the greedy action down, and the played action up if it was correct
        self.W[self.greedy, x] -= 1.0
        if reward > 0:
            self.W[action, x] += 1.0 / prob


class LinUCB:
    # one ridge regression per action (Li et al. 2010)
    # score = theta . x + alpha * sqrt(x^T A^-1 x)
    def __init__(self, n_actions, rng, n_features, alpha=1.0, thompson=False, v=0.1):
        self.n_actions = n_actions
        self.rng = rng
        self.alpha = alpha
        self.thompson = thompson  # True turns this into contextual thompson sampling (CTS)
        self.v = v
        d = n_features
        self.A = np.array([np.eye(d) for _ in range(n_actions)])
        self.A_inv = np.array([np.eye(d) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, d))
        self.theta = np.zeros((n_actions, d))
        self.n_updates = np.zeros(n_actions, dtype=int)

    def select(self, x):
        # x is binary, so theta . x is just a sum over the active indices
        mean = self.theta[:, x].sum(axis=1)
        var = self.A_inv[:, x][:, :, x].sum(axis=(1, 2))
        std = np.sqrt(np.maximum(var, 0))
        if self.thompson:
            # CTS samples theta ~ N(theta, v^2 A^-1). we only need x . theta, which is
            # N(mean, v^2 var), so we sample that one number per action (same thing, much faster)
            scores = mean + self.v * std * self.rng.standard_normal(self.n_actions)
        else:
            scores = mean + self.alpha * std
        best = np.flatnonzero(scores == scores.max())
        a = int(best[0]) if len(best) == 1 else int(self.rng.choice(best))
        return a, 1.0

    def update(self, x, action, reward, prob):
        k = action
        # sherman-morrison: update A^-1 directly instead of inverting a 94x94 matrix every round
        u = self.A_inv[k][:, x].sum(axis=1)
        self.A_inv[k] -= np.outer(u, u) / (1.0 + u[x].sum())
        self.A[k][np.ix_(x, x)] += 1.0
        self.b[k, x] += reward
        self.n_updates[k] += 1
        # re-invert from A now and then so rounding errors don't build up over millions of rounds
        if self.n_updates[k] % 50_000 == 0:
            self.A_inv[k] = np.linalg.inv(self.A[k])
        self.theta[k] = self.A_inv[k] @ self.b[k]


def CTS(n_actions, rng, n_features, v=0.1):
    # contextual thompson sampling (Agrawal & Goyal 2013) shares all the bookkeeping with LinUCB
    return LinUCB(n_actions, rng, n_features, thompson=True, v=v)


class EXP3:
    # adversarial bandit used to pick which model to trust (paper eq. 2 and 3)
    # several EXP3s can be stacked in one array (one row each), which NeuralBandit3 uses
    def __init__(self, n_arms, gamma, rng, n_copies=None):
        self.n_arms = n_arms
        self.gamma = gamma
        self.rng = rng
        shape = (n_arms,) if n_copies is None else (n_copies, n_arms)
        # we keep log(weights): the raw weights overflow after a few million rounds
        self.log_w = np.zeros(shape)

    def probs(self):
        w = np.exp(self.log_w - self.log_w.max(axis=-1, keepdims=True))
        return (1 - self.gamma) * w / w.sum(axis=-1, keepdims=True) + self.gamma / self.n_arms

    def draw(self):
        p = self.probs()
        cdf = np.cumsum(p, axis=-1)
        u = self.rng.random(p.shape[:-1] + (1,)) * cdf[..., -1:]
        arms = (u > cdf).sum(axis=-1)
        return arms, p

    def update(self, arms, rewards, p_arms):
        gain = self.gamma * np.asarray(rewards, dtype=float) / (np.asarray(p_arms) * self.n_arms)
        if self.log_w.ndim == 1:
            self.log_w[arms] += gain
        else:
            self.log_w[np.arange(self.log_w.shape[0]), arms] += gain


class Committee:
    # M small networks for each of the K actions, all stored together so one round is fast.
    # each network: input -> C sigmoid hidden units -> 1 sigmoid output, no biases,
    # squared error loss, weights start uniform in (-0.5, 0.5) like the paper.
    # all models' hidden units are put side by side in one array of shape (K, d, total hidden).
    def __init__(self, n_features, n_actions, hidden_sizes, learning_rates, rng, dense=False):
        self.M = len(hidden_sizes)
        self.K = n_actions
        self.dense = dense
        self.starts = np.concatenate([[0], np.cumsum(hidden_sizes)[:-1]])  # where each model begins
        total = int(np.sum(hidden_sizes))
        self.model_of_unit = np.repeat(np.arange(self.M), hidden_sizes)
        self.lr_of_unit = np.array(learning_rates, dtype=float)[self.model_of_unit]

        # with dense inputs (pixels) uniform(-0.5, 0.5) would saturate every sigmoid,
        # so we shrink the first layer to keep the same scale as forest cover
        r = np.sqrt(3.0 / n_features) if dense else 0.5
        self.W1 = rng.uniform(-r, r, size=(n_actions, n_features, total))
        self.w2 = rng.uniform(-0.5, 0.5, size=(n_actions, total))

    def forward(self, x):
        # output of every (action, model) network, shape (K, M)
        if self.dense:
            hidden_in = np.tensordot(x, self.W1, axes=([0], [1]))
        else:
            hidden_in = self.W1[:, x, :].sum(axis=1)  # x is binary: just add the active rows
        self.h = expit(hidden_in)
        self.x = x
        self.out = expit(np.add.reduceat(self.w2 * self.h, self.starts, axis=1))
        return self.out

    def update(self, x, k, reward, scale):
        # one SGD step on (output - reward)^2 / 2 for every model's network of action k
        assert x is self.x, "call forward first"
        h = self.h[k]
        out = self.out[k]
        d_out = ((out - reward) * out * (1 - out))[self.model_of_unit]  # backprop through output sigmoid
        d_hidden = d_out * self.w2[k] * h * (1 - h)                    # backprop through hidden sigmoid
        step = self.lr_of_unit * scale
        self.w2[k] -= step * d_out * h
        if self.dense:
            self.W1[k] -= np.outer(x, step * d_hidden)
        else:
            self.W1[k, x, :] -= step * d_hidden


def gamma_greedy(greedy, K, gamma):
    # P(k) = (1 - gamma) * 1[k = greedy] + gamma / K, for one greedy action or one per model
    P = np.full(np.shape(greedy) + (K,), gamma / K)
    if np.ndim(greedy) == 0:
        P[greedy] += 1 - gamma
    else:
        P[np.arange(len(greedy)), greedy] += 1 - gamma
    return P


def committee_grid(hidden_grid=(1, 5, 25, 50, 100), lr_grid=(0.01, 0.1, 1.0)):
    # the paper's 5 x 3 = 15 models
    hidden = [h for h in hidden_grid for _ in lr_grid]
    lrs = [lr for _ in hidden_grid for lr in lr_grid]
    return hidden, lrs


class NeuralBandit1:
    # one network per action, gamma-greedy, update only the played action's network.
    # importance_weighting=True divides the step by P(played action) like paper eq. 1.
    def __init__(self, n_actions, rng, n_features, hidden=100, lr=1.0, gamma=0.005,
                 importance_weighting=True, dense=False):
        self.n_actions = n_actions
        self.rng = rng
        self.gamma = gamma
        self.iw = importance_weighting
        self.net = Committee(n_features, n_actions, [hidden], [lr], rng, dense)

    def select(self, x):
        out = self.net.forward(x)[:, 0]
        P = gamma_greedy(int(np.argmax(out)), self.n_actions, self.gamma)
        a = int(self.rng.choice(self.n_actions, p=P))
        return a, float(P[a])

    def update(self, x, action, reward, prob):
        self.net.update(x, action, reward, 1.0 / prob if self.iw else 1.0)


class NeuralBandit2:
    # EXP3 picks one of the 15 models each round, that model picks the action,
    # then all 15 models update their network for the played action
    def __init__(self, n_actions, rng, n_features, gamma=0.005, gamma_model=0.1,
                 importance_weighting=True, dense=False):
        self.n_actions = n_actions
        self.rng = rng
        self.gamma = gamma
        self.iw = importance_weighting
        self.hidden, self.lrs = committee_grid()
        self.net = Committee(n_features, n_actions, self.hidden, self.lrs, rng, dense)
        self.exp3 = EXP3(len(self.hidden), gamma_model, rng)

    def select(self, x):
        out = self.net.forward(x)
        P_models = gamma_greedy(np.argmax(out, axis=0), self.n_actions, self.gamma)  # one row per model
        m, q = self.exp3.draw()
        m = int(m)
        a = int(self.rng.choice(self.n_actions, p=P_models[m]))
        self.chosen_model = m
        self.p_model = float(q[m])
        # the true probability of playing a, averaged over EXP3's choice of model
        prob = float(q @ P_models[:, a])
        return a, prob

    def update(self, x, action, reward, prob):
        self.net.update(x, action, reward, 1.0 / prob if self.iw else 1.0)
        self.exp3.update(self.chosen_model, reward, self.p_model)

    def snapshot(self):
        return {"model_probs": self.exp3.probs()}


class NeuralBandit3:
    # one EXP3 per action: each action's EXP3 picks which model scores that action
    # every action's EXP3 gets the round's reward (paper alg. 3, "update of each EXP3 weight vectors")
    def __init__(self, n_actions, rng, n_features, gamma=0.005, gamma_model=0.1,
                 importance_weighting=True, dense=False):
        self.n_actions = n_actions
        self.rng = rng
        self.gamma = gamma
        self.iw = importance_weighting
        self.hidden, self.lrs = committee_grid()
        self.net = Committee(n_features, n_actions, self.hidden, self.lrs, rng, dense)
        self.exp3 = EXP3(len(self.hidden), gamma_model, rng, n_copies=n_actions)

    def select(self, x):
        out = self.net.forward(x)
        models, q = self.exp3.draw()
        scores = out[np.arange(self.n_actions), models]
        P = gamma_greedy(int(np.argmax(scores)), self.n_actions, self.gamma)
        a = int(self.rng.choice(self.n_actions, p=P))
        self.models = models
        self.p_models = q[np.arange(self.n_actions), models]
        return a, float(P[a])

    def update(self, x, action, reward, prob):
        self.net.update(x, action, reward, 1.0 / prob if self.iw else 1.0)
        rewards = np.full(self.n_actions, reward)
        self.exp3.update(self.models, rewards, self.p_models)

    def snapshot(self):
        return {"model_probs": self.exp3.probs()}


ALGORITHMS = {
    "random": Random,
    "banditron": Banditron,
    "linucb": LinUCB,
    "cts": CTS,
    "neuralbandit1": NeuralBandit1,
    "neuralbandit2": NeuralBandit2,
    "neuralbandit3": NeuralBandit3,
}
