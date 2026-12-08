# Alana Winston-Khan (aw3825): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
I investigate how to improve the recovery of neural contextual bandits following concept drift. After evaluating changes to the exploration rate and neural network weights in NeuralBandit1, I propose Adaptive NeuralBandit2, which resets the EXP3 weights used to select model configurations.

## 2. What I changed vs. NeuralBandit
- Added a reward-based concept drift detector that compares recent and historical accuracy.
- Evaluated adaptive exploration, full network resets, and output layer resets in NeuralBandit1.
- Modified NeuralBandit2 to reset the EXP3 weights following drift detection while preserving all neural network parameters.

File with modifications: `AdaptiveNeuralBandit.ipynb`.

## 3. Why I expected it to help
In the baseline experiments, NeuralBandit2 frequently assigned approximately 90.67% selection probability to a single model configuration. Following concept drift, the previously preferred configuration may no longer be the most effective.

Resetting the EXP3 weights allows the committee to reconsider alternative configurations without discarding what the neural networks have already learned.

## 4. Setup and how to run my code
- Python version and dependencies: see `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run: Open AdaptiveNeuralBandit.ipynb in Google Colab and select Runtime > Run all.
- The dataset is downloaded automatically, and checkpoints are saved to Google Drive.
- Random seed(s) used: 42, 43, 44
- Approximate run time: Training took multiple hours and was completed across multiple Google Colab sessions. Checkpoints are saved throughout training to allow experiments to resume across sessions.

## 5. Data
The experiments use the [Forest Cover Type dataset](https://archive.ics.uci.edu/dataset/31/covertype), containing 581,012 observations.

- Contexts: 94 binary features obtained by discretizing the 10 continuous features into five approximately equal-frequency bins and retaining the original binary features.
- Actions: Seven possible forest cover classifications.
- Rewards: 1 for selecting the correct class and 0 otherwise.
- Concept drift: Class labels are shifted circularly every 500,000 rounds in nonstationary experiments.

## 6. Results
| Method | Metric | Mean ± std over seeds |
|---|---|---|
| NeuralBandit2 (baseline) | Accuracy | 55.24% ± 1.88% |
| My Neural Bandit++ | Accuracy | 57.18% ± 2.65% |

![Accuracy following initial concept drift](first-drift.png)

Adaptive NeuralBandit2 recovers more quickly following concept drift, achieving higher average accuracy during the recovery period across three independent runs.

## 7. Limitations
- A decrease in observed rewards does not necessarily indicate concept drift. In the continuous adaptation experiment, a false detection at round 977,000 prevented a reset following the actual drift at round 1,000,000 due to the cooldown period.
- The controlled experiments use the known environmental shift to restrict when drift detection can trigger a reset.
- Detector parameters and cooldown duration were not optimized.
- Experiments were limited to one dataset and one type of abrupt concept drift.
- Improvements varied across the three independent runs.

## 8. References
- Allesiardo, Féraud & Bouneffouf (2014). [A Neural Networks Committee for the Contextual Bandit Problem](https://arxiv.org/abs/1409.8191).
- Auer et al. (2002). The Nonstochastic Multiarmed Bandit Problem.
- Besbes, Gur & Zeevi (2014). Stochastic Multi-Armed-Bandit Problem with Non-stationary Rewards.
- Allesiardo & Féraud (2015). EXP3 with Drift Detection for the Switching Bandit Problem.
- Kakade, Shalev-Shwartz & Tewari (2008). Efficient Bandit Algorithms for Online Multiclass Prediction.
- [UCI Machine Learning Repository: Covertype](https://archive.ics.uci.edu/dataset/31/covertype).
