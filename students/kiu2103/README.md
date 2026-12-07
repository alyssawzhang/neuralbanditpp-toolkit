# Kaveri Uberoy (kiu2103): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**My paper:** *Stable Training, Not Uncertainty: Revisiting the Neural Networks Committee for Contextual Bandits* (`paper.pdf` in this folder)

## 1. Summary

I reproduced the Neural Networks Committee (NeuralBandit1, 2 and 3) and the paper's baselines on Forest Cover Type, diagnosed why the committee fails as published, and repaired it. I then replaced the 15-model committee with a single network per action that explores by **Thompson sampling over Monte Carlo dropout** (MCDropoutTS). The final version, MCDropoutTS-Tuned-BCE, has lower regret under drift than the repaired committee (517k vs. 568k, p < 0.001), recovers 2–5× faster after each drift, and uses 11× fewer parameters. Ablations show the gain comes from **stable training, not uncertainty**: removing dropout entirely lowers regret further, to 495k.

## 2. What I changed vs. NeuralBandit

**Exploration and model (the extension)**
- **One network per action instead of a committee of 15 models × 7 actions.** Each network has the paper's shape: 94 inputs → 50 hidden sigmoid units → 1 output, no biases. It is trained with dropout.
- **Uncertainty-directed exploration instead of fixed ε-greedy.** The hidden layer is computed once and 10 dropout masks are applied to it. Each action is played with probability (1 − γ) × (share of passes in which it is best) + γ/7, with γ = 0.005 as in the paper.

**Update rule**
- **No importance weight.** The paper divides each update by P(action), about 1/1,400 for an explored action. That multiplies the gradient by ~1,400, saturates the sigmoid output, and freezes the network. Each update is now one plain gradient step.
- **Learning step 1** instead of 0.1, chosen by tuning.
- **Cross-entropy loss** instead of squared error. Its gradient (o − r) has no o(1 − o) factor, so it does not vanish at saturated outputs and the network can unlearn after a drift.

**Repairs to the reproduction (approved by the professor, not in the paper)**
- **Importance weight capped at 10** (`--clip_iw 10`).
- **Full-information feedback for NeuralBandit3's EXP3** (`--nb3_exp3_reward full`). All 15 models of the played action are scored by prediction accuracy, so a frozen model loses trust every time it is wrong.

**Files holding the extension** (the reproduction's files were not changed to add it):

| File | Role |
|---|---|
| `mycode/models/mc_dropout_mlp.py` | networks with dropout; returns mean, std and all 10 passes; squared-error or cross-entropy loss |
| `mycode/exploration/uncertainty.py` | turns the dropout passes into action probabilities (Thompson, or adaptive ε-greedy for the ablation) |
| `mycode/algorithms/mc_dropout_bandit.py` | the new bandit; `VARIANTS` holds every version and ablation by name |

All code is in `mycode/`. Shared with the reproduction: `main.py` (run / cost / report), `evaluation/` (metrics, statistics, figures), `data/covertype.py`, `nonstationary/stream.py`. More detail is in `mycode/IMPROVEMENT.md`; the reproduction (faithfulness choices, PASS/FAIL checks, file-by-file explanation) is described in `mycode/README.md`.

## 3. Why I expected it to help

The committee explores at a fixed rate whether its networks are untrained, well trained, or have just been made wrong by a drift. It also relies on 1/P importance weights, which turned out to be what makes it unstable.

Keeping dropout on at prediction time approximates sampling from a Bayesian posterior (Gal & Ghahramani, 2016), so each dropout pass is a plausible version of the network. Collier & Urdiales Llorens (2018) used a dropout pass as a Thompson sample in a contextual bandit and reported lower regret than ε-greedy networks. The expectation was that the method would exploit when the passes agree and, when they disagree (for example after a drift), try the actions it is unsure about rather than random ones.

**How the design evolved.** My first design used the uncertainty to set *how much* to explore: an adaptive γ_t driven by the dropout spread and a "surprise" signal, as in VDBE (Tokic, 2010). In this dataset's drift the labels rotate but the contexts stay the same, so input-based uncertainty need not rise at a drift. I therefore made Thompson sampling (choosing *which* action to explore) the method and kept adaptive γ_t as an ablation.

## 4. Setup and how to run my code

- Dependencies: see `requirements.txt`
- Install (from this folder):
  ```bash
  pip install -r requirements.txt
  ```
- All commands below are run from inside `mycode/`:
  ```bash
  cd mycode
  ```
- Quick code check on synthetic data (about 2 minutes; the numbers are meaningless):
  ```bash
  python main.py run --synthetic --steps 50000 --runs 2 --out results/test
  ```
- Run the main result (final method and its ablations, 10 runs × 2.5M rounds):
  ```bash
  python main.py run --runs 10 --out results/capped --algos MCDropoutTS-Tuned MCDropoutTS-Tuned-BCE Abl-BCE-FixedGamma Abl-BCE-NoDropout
  ```
  Repeat with `--nonstationary` for the drifting stream. Then build the tables, figures and cost:
  ```bash
  python main.py cost --out results/capped --algos MCDropoutTS-Tuned MCDropoutTS-Tuned-BCE Abl-BCE-FixedGamma Abl-BCE-NoDropout
  python main.py report --results results/capped results/reproduction --baseline MCDropoutTS-Tuned-BCE
  ```
  `python main.py report` rebuilds every table, figure and PASS/FAIL check from the saved per-round rewards without rerunning. The commands for the comparison methods are in `mycode/README.md` (section 1). `python main.py run --help` lists every option. `probes/run_probe.py` reproduces the short tuning probes, with the exact commands in `mycode/probes/README.md`.
- Data: without `--data`, Covertype is downloaded from UCI with `ucimlrepo` and cached in `mycode/data/`. `--data path/to/covtype.data.gz` uses a local copy.
- Random seeds: **0–9** for every reported run (run *i* of every method uses the same seed and starting row, so runs are paired). Seeds **10–13** were used only for tuning.

## 5. Data

**Forest Cover Type** (UCI; Blackard & Dean, 1999): 581,012 rows, each a 30 m × 30 m patch of Colorado forest.

- **Contexts:** each of the 10 continuous measurements is cut into 5 equal-frequency bins (50 binary features), plus the 44 binary wilderness and soil columns, giving **94 binary features**. Every row has exactly 12 active features. As in the paper, there is no standardization and no train/test split.
- **Actions:** the 7 cover types. The classes are unbalanced: types 1 and 2 cover 36.5% and 48.8% of rows, and type 4 only 0.5%. Always playing type 2 would reach 48.8% accuracy, against 14.3% for uniform random play.
- **Reward:** 1 if the chosen action is the true cover type, 0 otherwise. The learner sees only the reward for the action it played.
- **Stream:** rows are shuffled once and played in a loop for 2.5M rounds, starting at a random row per run.
- **Non-stationary version:** every 500k rounds the classes rotate (1→2, …, 7→1), giving 4 drifts.
- **Regret:** Σ(0.93 − r_t), where 0.93 is the accuracy of an offline classifier, as in the paper.

## 6. Results

10 runs × 2.5M rounds per method, paired by seed (`mycode/results/capped/`). Regret is in thousands, ± is a **95% confidence interval** over 10 runs, and lower regret is better. Acc. = accuracy over the last 100k rounds. Recovery = rounds (thousands) after each drift until the 10k-round moving accuracy is back to 95% of its pre-drift level.

| Method | Stationary regret | Acc. | Drifting regret | Acc. | Recovery after drifts 1–4 |
|---|---|---|---|---|---|
| LinUCB | 527 ± 1 | 71.9% | 1,289 ± 39 | 52.7% | never, 302, 195, 209 |
| NeuralBandit2 (baseline, as published) | 612 ± 18 | 69.9% | 773 ± 11 | 64.8% | 241, 156, 177, 172 |
| NB2 + cap | 438 ± 5 | 77.9% | 579 ± 11 | 68.3% | 70, 84, 72, 364 |
| NB3 + cap + full (repaired committee) | **367 ± 8** | 81.0% | 568 ± 19 | 70.8% | 117, 145, 138, 329 |
| MCDropoutTS-Tuned (squared error) | **367 ± 1** | 80.4% | 670 ± 84 | 68.0% | 107, 214, 238, 255 |
| **My Neural Bandit++ (MCDropoutTS-Tuned-BCE)** | 423 ± 1 | 77.8% | 517 ± 1 | 73.9% | **56, 62, 68, 65** |
| Plain network (Abl-BCE-NoDropout) | 401 ± 2 | 78.7% | **495 ± 3** | 75.0% | 56, 71, 73, 67 |

**Main findings**
- **Under drift,** MCDropoutTS-Tuned-BCE beats the repaired committee (−51k, p < 0.001) and recovers in 56k–68k rounds, against 117k–329k for the committee.
- **On stationary data,** it is 56k worse than the committee (p < 0.001), which is the cost of cross-entropy. The squared-error version ties the committee (367k vs. 367k, p = 0.96) but froze in 2 of 10 drift runs.
- **Both MC-dropout versions beat LinUCB** and the published NeuralBandit2 in both settings (p < 0.001).
- **The uncertainty is not what helps.** Acting greedily on the mean prediction lowers regret by 11k–13k (p < 0.001), and removing dropout entirely lowers it by a further 9k–12k. The plain network has the lowest drifting regret of every method.
- **Why not:** random exploration is under 3% of regret on this benchmark (about 11k of 400k–500k). Most regret comes from how fast the networks learn.

**Ablations of the final version**

| Version | Stationary regret (Δ, p) | Drifting regret (Δ, p) |
|---|---|---|
| MCDropoutTS-Tuned-BCE | 423 | 517 |
| greedy on mean, fixed γ | 412 (−11, <0.001) | 504 (−13, <0.001) |
| no dropout at all | 401 (−23, <0.001) | 495 (−22, <0.001) |

**Cost**

| Method | Latency p50 | Parameters | Model memory |
|---|---|---|---|
| LinUCB | 73 µs | 63k | 494 KB |
| NeuralBandit2 | 386 µs | 361k | 7,888 KB |
| NB3 + cap + full | 539 µs | 361k | 7,889 KB |
| MCDropoutTS-Tuned-BCE | 247 µs | 33k | 260 KB |
| Plain network | ≤ 240 µs | 33k | 260 KB |

**Plot**

| Stationary | Drifting |
|---|---|
| ![Stationary cumulative regret](mycode/results/capped/figures/stationary_cumulative_regret.png) | ![Drifting cumulative regret](mycode/results/capped/figures/nonstationary_cumulative_regret.png) |

Cumulative regret (vs. the 93% reference) on stationary (left) and drifting (right) data, mean ± 1 std over 10 runs. Under drift, the single-network methods stay below the repaired committee and recover quickly after each class rotation, while LinUCB never recovers from the first drift.

## 7. Limitations

- **One dataset and one kind of drift.** The label rotation leaves the contexts unchanged, so input-based uncertainty cannot detect it. Untested: drift that changes the contexts, many actions, and sparse rewards, where exploration is a larger share of regret.
- **The final method is worse than the repaired committee on stationary data** (423k vs. 367k).
- **The loss switch was not fully blind.** Tuning used separate seeds (10–13), but the switch to cross-entropy followed a collapse seen on reporting seeds 0–2. Seeds 3–9 of the final comparison are fresh.
- **Early design probes are not reproducible.** They were run on an earlier version of the code. With the released code, Thompson sampling and fixed γ recover alike after drifts (`mycode/probes/README.md`).
- **Some comparisons have only 3 runs.** This applies to the first MCDropoutTS version and its first ablations, and to the faithful and capped-only NeuralBandit3. With 3 runs, several comparisons had p-values between 0.02 and 0.05; 10 runs were needed for firm conclusions.
- **Baseline settings are my choice.** The paper gives no α for LinUCB, v for CTS or γ for Banditron, so I used 0.2, 0.1 and 0.005. CTS under drift comes out 18% better than in the paper.
- **The Figure 1 values were read off the published plot by eye,** hence the 15% tolerance in the reproduction checks.
- **Partial reproduction.** As published, NeuralBandit2 does not beat LinUCB on stationary data, and NeuralBandit3 is near-random. The paper's claims hold only with the two repairs.
- **The repaired committee recovers much more slowly from the last drift** (329k rounds). I did not find the cause.
- **The plain network's latency is an upper bound,** because it still runs 10 identical passes.

## 8. References

1. Agrawal, S. & Goyal, N. (2013). Thompson Sampling for Contextual Bandits with Linear Payoffs. *ICML*, PMLR 28, 127–135.
2. Allesiardo, R. (2020). NeuralBandit: Code of the NeuralBandit paper. https://github.com/TheAmazingElys/NeuralBandit (PyPI `neuralbandit` v0.1.2). Used only to settle ambiguities.
3. Allesiardo, R., Féraud, R. & Bouneffouf, D. (2014). A Neural Networks Committee for the Contextual Bandit Problem. *ICONIP 2014*, LNCS 8834, 374–381.
4. Auer, P., Cesa-Bianchi, N., Freund, Y. & Schapire, R. E. (2002). The Nonstochastic Multiarmed Bandit Problem. *SIAM J. Comput.* 32(1), 48–77.
5. Blackard, J. A. & Dean, D. J. (1999). Comparative Accuracies of Artificial Neural Networks and Discriminant Analysis in Predicting Forest Cover Types from Cartographic Variables. *Computers and Electronics in Agriculture* 24, 131–151.
6. Collier, M. & Urdiales Llorens, H. (2018). Deep Contextual Multi-armed Bandits. arXiv:1807.09809.
7. Féraud, R., Allesiardo, R., Urvoy, T. & Clérot, F. (2016). Random Forest for the Contextual Bandit Problem. *AISTATS*, PMLR 51, 93–101.
8. Gal, Y. & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. *ICML*, PMLR 48, 1050–1059.
9. Garivier, A. & Moulines, E. (2011). On Upper-Confidence Bound Policies for Switching Bandit Problems. *ALT 2011*, LNCS 6925, 174–188.
10. Kakade, S. M., Shalev-Shwartz, S. & Tewari, A. (2008). Efficient Bandit Algorithms for Online Multiclass Prediction. *ICML*, 440–447.
11. Li, L., Chu, W., Langford, J. & Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. *WWW 2010*, 661–670.
12. Riquelme, C., Tucker, G. & Snoek, J. (2018). Deep Bayesian Bandits Showdown: An Empirical Comparison of Bayesian Deep Networks for Thompson Sampling. *ICLR*.
13. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. & Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR* 15(56), 1929–1958.
14. Tokic, M. (2010). Adaptive ε-Greedy Exploration in Reinforcement Learning Based on Value Differences. *KI 2010*, LNCS 6359, 203–210.
15. Zhang, W., Zhou, D., Li, L. & Gu, Q. (2021). Neural Thompson Sampling. *ICLR*.
16. Zhou, D., Li, L. & Gu, Q. (2020). Neural Contextual Bandits with UCB-based Exploration. *ICML*, PMLR 119, 11492–11502.

Code and raw per-round rewards: https://github.com/kaveriuberoy/NeuralBanditPP
