# John Wang (jw4835): MC-NeuralBandit

**Course:** Deep Learning for Data Science (COMS W4726)  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
MC-NeuralBandit (`MC-NB1/2/3`) modifies the original `NeuralBandit` by replacing uniform $\gamma$-greedy exploration and inverse propensity score (IPS) weighting with Monte Carlo Dropout Thompson Sampling. Keeping dropout turned on during action selection lets each forward pass act like a rough posterior sample, so the agent naturally explores arms it is less sure about. This avoids IPS gradient blowup, lowers cumulative regret, runs slightly faster, and stops `NeuralBandit3` from collapsing after concept drift.

## 2. What I changed vs. NeuralBandit
- **Exploration:** Replaced uniform $\gamma$-greedy with a single inverted dropout forward pass ($p = 0.1$) per arm and picked the arm with the highest sampled score.
- **Update rule:** Removed the $1 / P_t(\tilde{k}_t)$ IPS multiplier from SGD. With $\gamma = 0.005$ and $K = 7$, that weight reaches $1400\times$ on exploratory pulls and saturates the sigmoid units. Without uniform random exploration, regular online SGD with the same dropout mask works directly.
- **Baseline fix:** To keep the comparison fair, I clipped the importance weights in the reproduced `NB2` and `NB3` baselines at $10.0$ so they converge instead of stalling out.
- **Files:** All model code (`Banditron`, `LinUCB`, `NB1–3`, `MC-NB1–3`), data preprocessing, benchmarks, ablations, and plots are in `mc_neural_bandit.ipynb`.

## 3. Why I expected it to help
Uniform $\gamma$-greedy picks non-greedy arms completely at random, regardless of how confident the model is. That causes two problems: small $\gamma$ values blow up the IPS gradient weights, and after concept drift, the agent rarely samples newly optimal arms—which starves per-action committees like `NB3` of updates. Based on Gal & Ghahramani (2016), leaving dropout on at test time gives a simple approximation to Bayesian uncertainty. Using that for Thompson Sampling lets the model focus exploration on uncertain or shifted arms without needing $\gamma$ or IPS weights.

## 4. Setup and how to run my code
- **Environment:** Python 3.9+ (see `requirements.txt` for `numpy`, `scikit-learn`, `matplotlib`, and `jupyter`).
- **Install:**
  ```bash
  pip install -r requirements.txt
  ```
- **Run (reproduces all main results and plots):**
  ```bash
  jupyter nbconvert --to notebook --execute --inplace mc_neural_bandit.ipynb
  ```
- **Random seed:** `4726`
- **Runtime:** Roughly 25–30 minutes total on a standard CPU for the full notebook (stationary 100k, drift 300k, and dropout ablations). On its own, `MC-NB2` takes ~112s for 100k stationary steps and ~344s for the 300k drift run.

## 5. Data
- **Dataset:** UCI Forest Cover Type (581,012 rows, 7 classes), downloaded automatically via `sklearn.datasets.fetch_covtype`.
- **Contexts ($d = 94$):** The 10 continuous features are split into 5 equal-frequency binary bins and combined with the 44 native binary features.
- **Actions ($K = 7$):** One arm per forest cover class.
- **Rewards & regret:** Reward is `1` if the chosen arm matches the true class and `0` otherwise. Cumulative regret is measured against the paper's $93\%$ offline oracle.
- **Drift setup:** Data is shuffled with seed `4726` and streamed for 300,000 steps, with cyclic class shifts ($k \mapsto (k + 1) \bmod 7$) every 100,000 steps.

## 6. Results

| Method | 100k Acc (%) | 200k Acc (%) (Post-Drift 1) | 300k Acc (%) (Post-Drift 2) | Total Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| Banditron | 56.95 | 57.67 | 52.48 | **12.4** |
| LinUCB | 69.42 | 36.26 | 3.45 | 21.9 |
| NeuralBandit2 (clipped IPS) | 69.68 | 69.51 | 70.46 | 373.1 |
| NeuralBandit3 (clipped IPS) | 38.95 | 49.95 | 37.66 | 520.2 |
| **MC-NeuralBandit2 ($p=0.1$)** | **72.27** | **70.70** | **70.98** | **343.5** |
| **MC-NeuralBandit3 ($p=0.1$)** | 63.42 | 64.06 | 64.62 | 489.5 |

*Numbers are trailing 10k accuracy on seed `4726`. In the 100k stationary ablation, `MC-NB2` got 72.32% at $p=0.05$, 72.27% at $p=0.10$, 71.35% at $p=0.20$, and 70.64% at $p=0.30$.*

![Non-Stationary Drift Benchmark](fig_2_cumulativeregret.png)

**What the plot shows:** Across 300k steps with drifts at 100k and 200k, `MC-NB2` keeps the lowest cumulative regret and highest accuracy throughout, while `MC-NB3` avoids the post-drift collapse that hits `NB3` and `LinUCB`.

## 7. Limitations
- **No theoretical regret bounds:** Like the original `NeuralBandit`, the neural objective is non-convex, so there are no closed-form regret guarantees.
- **Fixed dropout rate:** Keeping $p$ constant means exploration noise never fully decays over time. Annealing $p$ with a drift detector is a natural next step I did not test here.
- **Single dataset and seed:** Everything was run on UCI Forest Cover Type with seed `4726`. Testing across multiple seeds and comparing against ensembles or last-layer Laplace approximations would make the evaluation stronger.

## 8. References
- Allesiardo, R., Féraud, R., & Bouneffouf, D. (2014). *A Neural Networks Committee for the Contextual Bandit Problem*. ICONIP.
- Gal, Y., & Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning*. ICML.
- Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). *The Nonstochastic Multiarmed Bandit Problem*. SIAM J. Comput.
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW.
- Agrawal, S., & Goyal, N. (2013). *Thompson Sampling for Contextual Bandits with Linear Payoffs*. ICML.
- Kakade, S. M., Shalev-Shwartz, S., & Tewari, A. (2008). *Efficient Bandit Algorithms for Online Multiclass Prediction*. ICML.