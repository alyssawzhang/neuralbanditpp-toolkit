"""
algorithms/mc_dropout_bandit.py - The proposed improvement: MCDropoutBandit.

Same game, same interface as every other method:
    arm = algo.select(x_idx)
    algo.update(x_idx, arm, reward)

Every round:
  1. models/mc_dropout_mlp.py runs S dropout passes for every action, 
     and finds the mean prediction and uncertainty (spread) per action.
  2. exploration/uncertainty.py turns uncertainty + recent surprise into this
     round's exploration rate gamma_t and the exact probability P(k) of
     every action.
  3. An action is drawn from P.
  4. After the reward, the played action's network takes one gradient step,
     weighted by 1/P(played) as in the paper's eq. (1) (so Theorem 1's
     unbiasedness argument still applies), and the exploration module is
     told how wrong the prediction was.

DEFAULT = the configuration chosen after the calibration probes
(see IMPROVEMENT.md, section 3):
  mode="thompson", p_drop=0.5   explore the actions the network is unsure about:
                                each of the S dropout passes is a plausible
                                network; an action is played with the share of
                                passes in which it was the best (plus a
                                gamma_min = 0.005 floor of uniform exploration).
  importance_weight=False       no 1/P weight: with the paper's weights the
                                networks saturate and freeze (reproduction
                                finding). 

Why this should help (the project's hypothesis):
    After a drift the network's answers change from pass to pass while it
    relearns, so Thompson sampling automatically spreads its plays over the
    candidate actions - directed exploration exactly when it is needed.
    Without 1/P weights no single step can saturate a network, so nothing
    freezes and the method can keep adapting.

Ablation switches (combined into named versions in variants at the bottom):
  k_sigma=0                 surprise only exploration (no MC dropout signal)
  k_surprise=0              MC dropout only exploration (no surprise signal)
  k_sigma=k_surprise=0      fixed gamma = gamma_min  (= "dropout network,
                            paper-style exploration")
  mode="thompson"           Thompson-style choice instead of adaptive e-greedy
  importance_weight=False   drop the 1/P weight
  loss="bce"                cross-entropy instead of the paper's squared error
"""

import numpy as np

from models.mc_dropout_mlp import MCDropoutMLP
from exploration.uncertainty import UncertaintyExploration


class MCDropoutBandit:
    def __init__(self, n_actions, n_features, rng,
                 hidden=50, lr=0.1, p_drop=0.5, n_passes=10, loss="mse",
                 gamma_min=0.005, gamma_max=0.2, k_sigma=0.0, k_surprise=0.0,
                 mode="thompson", importance_weight=False, clip_iw=None):
        self.K, self.rng = n_actions, rng
        self.net = MCDropoutMLP(n_actions, n_features, hidden, lr, rng, p_drop, n_passes, loss)
        self.explore = UncertaintyExploration(n_actions, gamma_min, gamma_max,
                                              k_sigma, k_surprise, mode=mode)
        self.importance_weight = importance_weight
        self.clip_iw = clip_iw
        self.gamma_log = []                       # gamma_t every 1,000 rounds, for plots
        self._t = 0

    def n_params(self):
        return self.net.n_params()

    def select(self, x_idx):
        mean, std, passes = self.net.predict(x_idx)
        self._P = self.explore.probabilities(mean, std, passes)
        self._mean = mean
        u = self.rng.random() * self._P.sum()
        arm = int(np.searchsorted(np.cumsum(self._P), u))
        if self._t % 1000 == 0:
            self.gamma_log.append(self.explore.gamma)
        self._t += 1
        return min(arm, self.K - 1)

    def update(self, x_idx, arm, reward):
        iw = 1.0 / self._P[arm] if self.importance_weight else 1.0
        if self.clip_iw is not None:
            iw = min(iw, self.clip_iw)
        self.explore.observe(self._mean[arm], reward)
        self.net.update(x_idx, arm, reward, iw)


# ------------------------------------------------------------------------------
# VARIANTS - every version of the method, by name.  main.py looks names up
# here, so to try a new idea add one entry and run  python main.py run --algos <name>
#
# The main method and its ABLATIONS (each changes ONE thing, so a difference in
# results can be credited to that one thing):
#   MCDropoutTS        the proposed method: MC-dropout Thompson sampling,
#                      dropout 0.5, no importance weight
#   Abl-FixedGamma     same dropout network, but act greedily on the MEAN
#                      prediction with the paper's fixed gamma = 0.005
#                      -> is using the uncertainty what helps?
#   Abl-WithIW         proposed method + the paper's 1/P importance weight
#                      -> is removing the weight what helps?
#   Abl-AdaptiveGamma  the original abstract's idea: e-greedy whose rate gamma_t
#                      rises with MC-dropout uncertainty and with "surprise"
#   Abl-Dropout0.2     proposed method with a smaller dropout rate
#                      -> how sensitive is it to p?
# Tuned versions (tuned on seeds 10-13; reported runs use seeds 0-9):
#   MCDropoutTS-Tuned      learning step 1, dropout 0.1
#   MCDropoutTS-Tuned-BCE  same + cross-entropy loss, so confident networks
#                          can still unlearn after a drift
# Ablations of the tuned BCE version:
#   Abl-BCE-FixedGamma     act greedily on the MEAN, fixed gamma
#                          -> is using the uncertainty what helps?
#   Abl-BCE-NoDropout      no dropout at all (all passes identical)
#                          -> does dropout help at all?
# ------------------------------------------------------------------------------
MAIN = dict(hidden=50, lr=0.1, n_passes=10, gamma_min=0.005,
            mode="thompson", p_drop=0.5, importance_weight=False)

VARIANTS = {
    "MCDropoutTS":       dict(MAIN),
    "Abl-FixedGamma":    dict(MAIN, mode="adaptive_egreedy", k_sigma=0.0, k_surprise=0.0),
    "Abl-WithIW":        dict(MAIN, importance_weight=True),
    "Abl-AdaptiveGamma": dict(MAIN, mode="adaptive_egreedy", p_drop=0.2,
                              k_sigma=0.1, k_surprise=5.0, gamma_max=0.2),
    "Abl-Dropout0.2":    dict(MAIN, p_drop=0.2),
    "MCDropoutTS-Tuned": dict(MAIN, p_drop=0.1, lr=1.0),
    "MCDropoutTS-Tuned-BCE": dict(MAIN, p_drop=0.1, lr=1.0, loss="bce"),
    "Abl-BCE-FixedGamma": dict(MAIN, p_drop=0.1, lr=1.0, loss="bce",
                               mode="adaptive_egreedy", k_sigma=0.0, k_surprise=0.0),
    "Abl-BCE-NoDropout":  dict(MAIN, p_drop=0.0, lr=1.0, loss="bce"),
}
