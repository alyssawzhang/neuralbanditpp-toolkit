"""
algorithms/neural_bandit.py -  NeuralBandit1, 2 and 3 (the paper's method).

Every algorithm in this repository has the same two methods:
    arm = algo.select(x_idx)            choose an action for this context
    algo.update(x_idx, arm, reward)     learn from the single revealed reward

NeuralBandit1 
    One model = one network per action (fixed hidden size and learning step).
    Play the highest-scoring action with prob. 1-gamma, a random one with
    prob. gamma. Train only the played action's network, with the gradient
    divided by the probability it was played.

NeuralBandit2 
    15 NeuralBandit1 models (hidden 1,5,25,50,100 x step 0.01,0.1,1) and ONE
    EXP3 that picks which model chooses the action each round.  All models
    train on every observed reward.
    Documented choice: the importance weight uses the true probability that
    the action was played,  P(k) = sum_m P_exp3(m) * P_m(k),  which keeps the
    update unbiased for the committee as a whole.

NeuralBandit3 
    One EXP3 PER ACTION: for each action its own EXP3 picks which model's
    network scores it, so different actions can use different models.
    Documented choice: only the played action's EXP3 is updated, because
    only it observed a reward for the model it picked. A frozen network that always says 1
    loses weight every time its action is wrong; with reward it is
    never penalised and can take over. 
    NeuralBandit3 trains all 15 neural networks belonging to the 
    played action, not just the model selected by that action's EXP3.

`clip_iw` (default None = paper) caps the importance weight.

`update_rule` - two readings of the paper:
    "played"      (default, = the paper) Algorithm 1: train the network of the
                  action that was played, gradient divided by P(played).
    "greedy_only" DIAGNOSTIC ONLY.  eq 1's indicator printed as 1[k_hat = k]
                  taken literally (train only when the played action was the
                  best guess).  
`exp3_reward` (NeuralBandit3 only) - two readings of "update each EXP3":
    "reward"   (default) the played action's EXP3 gets the 0/1 reward (not accounting for confidence of prediction)
    "accuracy" the played action's EXP3 gets 1 - (prediction - reward)^2: a
               model is trusted for how well it predicted the outcome, not
               for whether the action happened to be right.
    "full"     THE FIX (not in the paper). Every model's prediction for the
               played action is known, so the played action's EXP3 scores all
               15 models at once, each by 1 - (prediction - reward)^2
               (EXP3.update_all). A frozen network that always says 1 loses
               trust every time its action is wrong. It allows EXP3 to learn which neural network
               configuration makes better predictions for each action, rather than only evaluating 
               the configuration it happened to select.
"""

import numpy as np

from models.mlp_bank import NetworkBank
from exploration.paper import EXP3, egreedy_draw, egreedy_prob

PAPER_HIDDEN = (1, 5, 25, 50, 100)
PAPER_LRS = (0.01, 0.1, 1.0)


def paper_grid():
    # to generate every possible combination architecture 
    hidden = [h for h in PAPER_HIDDEN for _ in PAPER_LRS]
    lrs = [l for _ in PAPER_HIDDEN for l in PAPER_LRS]
    return hidden, lrs


class NeuralBandit1:
    def __init__(self, n_actions, n_features, rng, gamma=0.005, hidden=25, lr=0.1, clip_iw=None,
                 update_rule="played", use_bias=False):
        self.K, self.gamma, self.rng = n_actions, gamma, rng
        self.update_rule = update_rule
        # creating the network bank. Only one model config, but one network per action. 
        self.bank = NetworkBank(n_actions, n_features, [hidden], [lr], rng, clip_iw, use_bias)

    def n_params(self):
        return self.bank.n_params()

    def select(self, x_idx):
        # epsilon greedy exploration. 
        self.greedy = int(self.bank.forward(x_idx)[:, 0].argmax())
        return egreedy_draw(self.greedy, self.K, self.gamma, self.rng)

    def update(self, x_idx, arm, reward):
        if self.update_rule == "greedy_only" and arm != self.greedy:
            # mask identifying the models whose preferred action matches the action that was actually played.
            return
        # importance weight calculation for unequal observation probability compensation. 
        p = egreedy_prob(arm, self.greedy, self.K, self.gamma)
        # uses backprop +iw to update network weights. 
        self.bank.update(x_idx, arm, reward, 1.0 / p)


class NeuralBandit2:
    def __init__(self, n_actions, n_features, rng, gamma=0.005, gamma_model=0.1,
                 hidden_sizes=None, lrs=None, clip_iw=None, update_rule="played", use_bias=False):
        if hidden_sizes is None:
            hidden_sizes, lrs = paper_grid()
        self.K, self.gamma, self.rng = n_actions, gamma, rng
        self.update_rule = update_rule
        # each model configurations for each actions, so K*M models total
        self.bank = NetworkBank(n_actions, n_features, hidden_sizes, lrs, rng, clip_iw, use_bias)
        self.exp3 = EXP3(self.bank.M, gamma_model, rng)

    def n_params(self):
        return self.bank.n_params()

    def select(self, x_idx):
        # get predictions from all networks. 
        O = self.bank.forward(x_idx) # (K, M)
        self.greedy_per_model = O.argmax(axis=0) # find best action according to each model. 
        self.m = self.exp3.draw()
        return egreedy_draw(self.greedy_per_model[self.m], self.K, self.gamma, self.rng) # best action according to the EXP3-selected model. 

    def update(self, x_idx, arm, reward):
        pm = self.exp3._p # model selection probabilities
        p = (1 - self.gamma) * pm[self.greedy_per_model == arm].sum() + self.gamma / self.K # probability that the observed action was played
        models = None
        if self.update_rule == "greedy_only": # only models whose best guess was played
            models = (self.greedy_per_model == arm).astype(float)
        self.bank.update(x_idx, arm, reward, 1.0 / p, models)
        self.exp3.update(self.m, reward)


class NeuralBandit3:
    def __init__(self, n_actions, n_features, rng, gamma=0.005, gamma_model=0.1,
                 hidden_sizes=None, lrs=None, clip_iw=None, update_rule="played",
                 exp3_reward="reward", use_bias=False):
        if hidden_sizes is None:
            hidden_sizes, lrs = paper_grid()
        self.K, self.gamma, self.rng = n_actions, gamma, rng
        self.update_rule, self.exp3_reward = update_rule, exp3_reward
        # EXP3 algorithms for each action, each managing all possible model configs. 
        self.bank = NetworkBank(n_actions, n_features, hidden_sizes, lrs, rng, clip_iw, use_bias)
        self.exp3s = [EXP3(self.bank.M, gamma_model, rng) for _ in range(n_actions)]

    def n_params(self):
        return self.bank.n_params()

    def select(self, x_idx):
        O = self.bank.forward(x_idx)
        self.mk = np.array([e.draw() for e in self.exp3s]) # each exp3 chooses one model config
        # Retrieve the prediction from each action's selected model, then choose action with highest prediction
        self.greedy = int(O[np.arange(self.K), self.mk].argmax())
        return egreedy_draw(self.greedy, self.K, self.gamma, self.rng)

    def update(self, x_idx, arm, reward):
        m = self.mk[arm] # Identify which model was selected for the played action
        pred = self.bank._O[arm, m] # chosen model's prediction (before training)
        if not (self.update_rule == "greedy_only" and arm != self.greedy):
            p = egreedy_prob(arm, self.greedy, self.K, self.gamma)
            self.bank.update(x_idx, arm, reward, 1.0 / p)
        if self.exp3_reward == "full":
            # every model's prediction for the played action is known, so score all 15
            self.exp3s[arm].update_all(1.0 - (self.bank._O[arm] - reward) ** 2)
            return
        r = reward if self.exp3_reward == "reward" else 1.0 - (pred - reward) ** 2
        self.exp3s[arm].update(m, r)
