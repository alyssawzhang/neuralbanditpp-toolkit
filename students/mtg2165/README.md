# Madison Gambon (mtg2165): Neural Bandit++ Extension

**Extension:** Uncertainty-Aware NeuralBandit with Monte Carlo Dropout

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary

This project extends the original NeuralBandit algorithm by incorporating Monte Carlo (MC) Dropout to estimate predictive uncertainty and guide exploration. Rather than relying exclusively on predicted rewards and randomized exploration, the proposed method incorporates uncertainty into action selection. The extension is evaluated under both stationary and non-stationary environments to determine whether uncertainty-aware exploration improves learning performance, stability, and adaptation.

## 2. What I changed vs. NeuralBandit

The original NeuralBandit algorithm uses separate neural networks to estimate the expected reward of each action. Its exploration strategy does not explicitly account for uncertainty in these predictions.

My extension introduces the following modifications:

- Added dropout layers to the neural network architecture.
- Enabled dropout during inference to generate multiple stochastic reward predictions for each action.
- Estimated predictive uncertainty using the standard deviation of these predictions.
- Incorporated an uncertainty bonus into the action-selection score, combining the mean predicted reward with a weighted uncertainty estimate.
- Introduced an exploration parameter, α, to control the influence of uncertainty on action selection.
- Evaluated different uncertainty strengths and introduced a non-stationary environment to test adaptation.

The implementation and experiments are organized into three notebooks:

- `01_neuralbandit_reproduction.ipynb`: Reproduction and evaluation of the original NeuralBandit algorithms.
- `02_mc_dropout_extension.ipynb`: Implementation of the uncertainty-aware extension and preliminary experiments.
- `03_committee_and_final_experiments.ipynb`: Multi-seed comparisons, uncertainty ablation studies, non-stationary experiments, and final evaluation.

## 3. Why I expected it to help

The original NeuralBandit exploration strategy does not distinguish between actions with reliable reward estimates and actions for which the model has limited information. Consequently, exploration may be inefficient, particularly when the model has not observed enough examples or when the environment changes.

Monte Carlo Dropout provides an approximate Bayesian approach to estimating predictive uncertainty without requiring a fully Bayesian neural network (Gal & Ghahramani, 2016).

By incorporating uncertainty into action selection, the proposed extension is designed to encourage exploration of actions with less reliable reward estimates while continuing to exploit actions with high predicted rewards. I expected this approach to improve sample efficiency, reduce variability across random seeds, and potentially improve adaptation in non-stationary environments.

## 4. Setup and how to run my code

**Environment:** Developed and tested in Google Colab using a CPU runtime.

- **Python version:** 3.13.18
- **PyTorch version:** 2.14.1+cpu
- **Dependencies:** See `requirements.txt`.

**Install:**

`pip install -r requirements.txt`

**Run:**

Execute the project notebooks in sequential order using Jupyter Notebook or Google Colab. The final notebook generates the main experimental comparisons, ablation results, and evaluation plots.

1. `01_neuralbandit_reproduction.ipynb`
2. `02_mc_dropout_extension.ipynb`
3. `03_committee_and_final_experiments.ipynb`

The final notebook generates the main experimental comparisons, ablation results, and evaluation plots.

The dataset should be made available as `forest_covertype_UCI.zip`, containing `covtype.data.gz`, when running the notebooks in Google Colab.

**Experimental configuration:**

- Random seeds: 42, 123, and 2026
- Number of rounds per experiment: 10,000
- Dropout probability: 0.2
- Monte Carlo forward passes per prediction: 20
- Uncertainty strengths evaluated: α = 0, 1, 3, and 5

**Approximate runtime per stationary experiment:**

| Method | Runtime |
|---|---:|
| NeuralBandit1 | 14.81 seconds |
| NeuralBandit2 | 39.89 seconds |
| MC Dropout (α = 0) | 119.58 seconds |
| MC Dropout (α = 1) | 118.45 seconds |

Runtime may vary depending on hardware and execution environment.

## 5. Data

The experiments use the Forest Covertype dataset from the UCI Machine Learning Repository, which contains cartographic features used to predict seven forest cover types.

The dataset was transformed into a contextual bandit problem as follows:

- **Contexts:** The original 10 continuous features were discretized into 50 binary features and combined with the existing 44 binary indicators, producing a 94-dimensional context vector.
- **Actions:** The seven forest cover types were mapped to actions indexed from 0 to 6.
- **Rewards:** A reward of 1 is received when the selected action matches the true forest cover type, and a reward of 0 is received otherwise.
- **Feedback:** The algorithm observes only the reward associated with its selected action and updates its reward estimator accordingly.

Two experimental environments were considered:

- **Stationary:** The relationship between contexts and rewards remains unchanged throughout the experiment.
- **Non-stationary:** After 5,000 rounds, the target labels are cyclically shifted by one class to simulate an abrupt change in the reward structure.

## 6. Results

### Stationary environment

Results are averaged across three random seeds, with 10,000 rounds per seed.

| Method | Metric | Mean ± std over seeds |
|---|---|---:|
| NeuralBandit1 (baseline) | Average reward / accuracy | 42.39% ± 1.91% |
| NeuralBandit2 (baseline) | Average reward / accuracy | 41.68% ± 2.70% |
| MC Dropout (α = 0) | Average reward / accuracy | 42.04% ± 1.84% |
| MC Dropout (α = 1) | Average reward / accuracy | 42.05% ± 1.56% |

The uncertainty-aware extension achieved comparable average reward to the original NeuralBandit1 baseline, while exhibiting lower variability across random seeds. However, it did not improve overall average reward and required substantially more computation.

### Non-stationary environment

| Method | Overall accuracy | Mean ± std over seeds |
|---|---:|---:|
| NeuralBandit1 (baseline) | Average reward | 39.69% ± 1.60% |
| MC Dropout (α = 0) | Average reward | 39.54% ± 1.64% |
| MC Dropout (α = 1) | Average reward | 39.37% ± 1.50% |

The uncertainty-aware extension did not demonstrate a clear adaptation advantage following the abrupt change in the reward structure.

### Cumulative regret

![Multi-seed cumulative regret](results/multiseed_cumulative_regret.png)

The cumulative regret curves compare the learning performance of the original NeuralBandit and the proposed extension over 10,000 rounds. The results indicate that incorporating predictive uncertainty produces comparable performance but does not consistently reduce cumulative regret.

### Uncertainty strength ablation

![Uncertainty strength ablation](results/uncertainty_strength_ablation.png)

The ablation study shows that increasing the uncertainty bonus does not necessarily improve performance. Larger values of α resulted in lower average rewards in the single-seed ablation, suggesting that excessive uncertainty-driven exploration may interfere with exploitation.

## 7. Limitations

- The proposed extension did not outperform the original NeuralBandit1 baseline in either the stationary or non-stationary environment.
- Monte Carlo Dropout requires multiple stochastic forward passes, resulting in approximately eight times the runtime of NeuralBandit1.
- Experiments were conducted on a single dataset, limiting the generalizability of the findings.
- Only three random seeds were used for the main comparisons, limiting the strength of conclusions regarding performance variability.
- The uncertainty parameter was fixed throughout each experiment rather than adapting dynamically as the model learned.
- The non-stationary experiment considered a single abrupt label shift rather than gradual drift or recurring environmental changes.
- Neither the original NeuralBandit nor the proposed extension surpassed the stationary majority-class benchmark of 48.55% accuracy.

Future work could investigate adaptive uncertainty weighting, alternative uncertainty estimation methods, additional datasets, and more computationally efficient exploration strategies.

## 8. References

1. Allesiardo, R., Féraud, R., & Bouneffouf, D. (2014). A neural networks committee for the contextual bandit problem. *International Conference on Neural Information Processing (ICONIP)*.

2. Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. *Proceedings of the 33rd International Conference on Machine Learning*, 1050–1059. https://proceedings.mlr.press/v48/gal16.html

3. UCI Machine Learning Repository. Covertype Dataset. https://archive.ics.uci.edu/dataset/31/covertype

4. PyTorch Documentation. https://pytorch.org/docs/stable/index.html

5. Project repository: `uncertainty-aware-neuralbandit`.
