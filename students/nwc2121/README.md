# Nate Chaoweeraprasit (nwc2121): Neural Bandit++ extension: NB CNN

**Course:** Deep Learning for Data Science (Columbia, Fall 2026)  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014, [arXiv:1409.8191](https://arxiv.org/abs/1409.8191))  

## 1. Summary (abstract pulled directly from paper)
We set out to analyze the problem of contextual bandits, where a learning process selects from one of a set of responses (actions), and only gets a yes/no reward from the specific action it selected, without any learned knowledge of what specifically the correct action was. We started with the paper *A Neural Networks Committee for the Contextual Bandit Problem* by Allesiardo et al. and to the best of our ability reproduced the NeuralBandit methodology outlined in the paper to classify Forest Cover Types. First by looking at their baselines and then the three specified NB procedures, we were able to mostly reproduce their numbers and figures (the baselines matched to within about 1 point, while the NB procedures as written came out lower than the paper's). Both stationary and non-stationary data (with concept drift) was used when feeding in our input data, and a slight tweak to the weight update (no longer dividing it by the probability of the played action) was able to dramatically improve our numbers on its own. The goal after that was to modify and extend our approach to be able to get good results in a contextual bandit constraint on classifying images, which would require a more nuanced approach over a flat vector. We settled on a singular CNN architecture that would feed into a 10-headed system that would allow us to pick from one of multiple heads and randomly explore votes based on a committee, and the image library we chose was the Fashion-MNIST set. In the end we were able to surpass the capabilities of the NeuralBandit approaches outlined in the paper by achieving higher accuracy (88.3% vs 83.7% and 81.3%) at a lower cumulative regret. This isn't purely in a vacuum, as progress in non-stationary data is slower to accelerate up to the achieved level, but in the end our process over time was able to overtake and perform better than the NeuralBandits specified in the paper.

## 2. What I changed vs. NeuralBandit
| NeuralBandit | NB CNN (ours) | Where |
|---|---|---|
| one small sigmoid MLP per action, trained only on rounds where its action was played | **one CNN shared by all actions**, trained on every round | `03_nb_cnn_extension/models.py` (`BootstrapCNN`) |
| the committee of networks is only used to pick one set of hyperparameters (via EXP3) | **10 heads on the shared CNN, each trained on a bootstrap mask and with its own fixed random prior network**. Each round, a random head picks the action (Thompson sampling), plus ε = 1% random actions | `03_nb_cnn_extension/models.py` |
| fixed exploration rate γ | exploration comes from the heads disagreeing (more where data is thin) | `03_nb_cnn_extension/models.py` |
| update divided by P(played action) | **no 1/P**. One Adam step per round on 32 rounds sampled from a 10k-round buffer | `03_nb_cnn_extension/models.py` |

Other files:
- `01_reproduce/`: our NeuralBandit 1/2/3 and baselines (Banditron, LinUCB, CTS)
  (`algorithms.py`), plus the Forest Cover experiment (`run.py`, `plots.py`, `nb1_collapse.py`)
- `02_gap/`: empty for now
- `03_nb_cnn_extension/`: the method, the ablation models (one CNN per action, 1 or 5 heads) and the
  standard supervised CNN, plus the Fashion-MNIST loader
- `04_eval/`: the Fashion-MNIST experiments (`run.py`, `tune.py`, `plots.py`)

`01_reproduce/`, `03_nb_cnn_extension/` and `04_eval/` each have a `notes.md` with more detail.

## 3. Why I expected it to help
  I just initially set out the goal to make this process applicable to classifying images, and in order to do so a fair number of things in the process would have to change. A shared CNN was kind of necesssary to be able to learn the more complex features in images, which a flat vector input like the Forest Cover dataset could get away without. The 10 heads with bootstrap masks and random priors come from Osband et al. (2016, 2018), which use them so the model explores more where it is unsure. This and a few tweaks to the procedures laid out in the paper were able to yield some decent results. 

## 4. Setup and how to run my code
install (Python 3.12; exact versions are in `requirements.txt`):
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

run to reproduce every result in the README and the paper:
```bash
python reproduce.py
```
`python reproduce.py --quick` is a quickcheck that runs shortened processes in a few minutes (instead of potentially hours). these are NOT the reported numbers

reproduce.py processes:

| step | process | time approx |
|---|---|---|
| tests | 14 unit tests (`01_reproduce`, `03_nb_cnn_extension`) | ~1 min |
| step 1 | tune the baselines, 200 runs on Forest Cover (10 methods × 2 settings × 10 seeds), tables and figures | ~2.5–3 h on 8 cores (22 CPU-hours) |
| step 4 | tuning, 55 runs on Fashion-MNIST, tables and figures | ~5 min with the included runs; ~16 h of compute to retrain (a few hours on a GPU) |

**notes**
- the datasets (forest cover, fashion-mnist) download into `data/` the first time.
- seeds are numbered 0–9 for step 1 and 0–4 for step 4. Each dataset is shuffled once with seed 0.
- step 4 prioritizes cuda or apple mps if available, otherwise cpu.
- the step 4 runs are already included in `04_eval/results/`, so step 4 just prints `skip ...` for each run and redraws the tables. to retrain them, delete `04_eval/results/stationary` and `04_eval/results/drift` first.
- the step 1 runs are too big to include (~190 MB), so those get rerun.
- figures are saved to `images/`.

## 5. Data

We used Forest Cover Type to replicate the paper, and then Fashion-MNIST when adapting this using NB CNN to work on images. In each round, the learner only looks at a single context example, selects an action/class, and then the class selection (with a chance of random class) is evaluated a flat 0 or 1 if it's correct; it never learns the status or extra information about the correct answer itself other than if the choice it made was correct or not. 

For Forest Cover Type, the input is a 94-vector of binary features (each of the 10 continuous columns split into 5 bins, plus the 4 wilderness area and 40 soil type columns), and there are 7 actions, one per cover type. For Fashion-MNIST, the input is a raw 28x28 grayscale image and there are 10 actions, one per clothing class. NB CNN processes the image through the CNN, while NB1 and NB2 just see it flattened into 784 pixels. 

For each we also used stationary and non-stationary data. For Forest Cover this is as specified in the paper (the labels rotate every 500k rounds), and for Fashion-MNIST we set it up the same way ourselves, with the labels shifting by one every 12,500 rounds. 

## 6. Results (more clear in paper)
**Main result: Fashion-MNIST, 50k rounds, 5 seeds (mean ± std over seeds)**

| Method | stationary: cumulative regret | stationary: accuracy, last 10k | non-stat: cumulative regret | non-stat: accuracy, last 10k |
|---|---|---|---|---|
| NB1 (raw image) | 10,070 ± 329 | 83.7% ± 0.5 | 35,553 ± 656 | 10.5% ± 2.4 |
| NB2 (raw image) | 11,294 ± 88 | 81.3% ± 0.5 | 31,644 ± 1,256 | 29.3% ± 6.8 |
| **NB CNN (ours, 10 heads)** | **7,963 ± 868** | **88.3% ± 0.3** | **30,129 ± 826** | **38.6% ± 5.9** |
| standard CNN trained on true labels (upper bound benchmark, not a bandit) | 5,382 ± 58 | 90.6% ± 0.2 | 20,418 ± 100 | 60.8% ± 0.5 |

**Ablations: Fashion-MNIST, stationary, 5 seeds (mean ± std)**

| Variant | Cumulative regret | Accuracy, last 10k |
|---|---|---|
| NB CNN, 10 heads | 7,963 ± 868 | 88.3% ± 0.3 |
| NB CNN, 5 heads | 8,297 ± 1,963 | 88.3% ± 0.2 |
| NB CNN, 1 head | 12,749 ± 2,650 | 83.0% ± 5.9 |
| one CNN per action (no shared CNN, no heads) | 8,977 ± 1,850 | 88.5% ± 2.3 |

![Cumulative regret on Fashion-MNIST](images/step4_regret.png)

The plot shows that NB CNN has the lowest regret of the bandit methods on the stationary
stream. Under drift, it is the slowest to recover right after each label rotation, but it
overtakes NB2 about 5k rounds later and keeps improving. NB1 and NB2 barely recover.

**Reproduction: Forest Cover, 2.5M rounds, 10 seeds, accuracy over the last 100k rounds,
stationary.** The baselines match the paper: LinUCB 72.0% (paper 72%), CTS 71.9% (73%), Banditron
58.3% (57%). NeuralBandit exactly as written does not: NB2 69.4% (76%), NB3 62.4% (73%), and NB1
collapses to 33.4%. Without the division by P(action), NB1/2/3 reach 81–82% and the paper's
conclusions hold. The full tables, including drift, are in `01_reproduce/results/summary.md`.

note: the tables here use mean ± std over seeds, while the paper uses ± 1.96 standard errors, so the ± values in the paper are a bit smaller.

## 7. Limitations

NB CNN is slow to transition/adapt after a non-stationary label switch, and right after each switch it is slower to improve accuraracy than NB1 or NB2 (it only overtakes NB2 about 5k rounds later). NB3 was not run on Fashion-MNIST due to time. Preferably more head values could be run when testing ablations but we settled on 1, 5, and 10. 

Time was a large constraint (especially due to unforseen circumstnaces), I would have liked to look at different levels of scaling the random CNN being incorporated into our head outcomes, as they were a necessary part of spreading out and preventing premature overconfidence. The model works by ensuring that early on different heads don't agree to avoid being averse to early exploration. Potentially different beta values can be run that scales how much each head's fixed random network adds to its output (this stays for the whole run, not just the start) and I can learn more about how these affect the end result. 

Some of the step 4 runs used the GPU (apple mps), which isn't fully deterministic, so retraining them can give slightly different numbers than the tables. 

## 8. References
- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. E. Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM J. Computing, 2002. (EXP3)
- L. Li, W. Chu, J. Langford, R. E. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010. (LinUCB)
- S. Agrawal, N. Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013. (CTS)
- S. M. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction. ICML 2008. (Banditron)
- I. Osband, C. Blundell, A. Pritzel, B. Van Roy. Deep Exploration via Bootstrapped DQN. NeurIPS 2016.
- I. Osband, J. Aslanides, A. Cassirer. Randomized Prior Functions for Deep Reinforcement Learning. NeurIPS 2018.
- J. A. Blackard, D. J. Dean. Comparative Accuracies of Artificial Neural Networks and Discriminant Analysis in Predicting Forest Cover Types from Cartographic Variables. 1999. (Forest Cover dataset)
- H. Xiao, K. Rasul, R. Vollgraf. Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. 2017.
