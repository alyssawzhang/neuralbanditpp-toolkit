# Step 1: Reproducing NeuralBandit on Forest Cover

Paper: Allesiardo, Féraud, Bouneffouf, *A Neural Networks Committee for the Contextual Bandit
Problem*, ICONIP 2014 (arXiv:1409.8191). We redo their Section 5 and Figure 1.

```bash
python 01_reproduce/tune_baselines.py   # baseline settings, ~5 min
python 01_reproduce/run.py              # 200 runs of 2.5M rounds, a few hours on 8 cores
python 01_reproduce/plots.py            # results/summary.md + figures
python -m pytest 01_reproduce           # checks
```

Add `--quick` to `run.py` / `plots.py` for a 100k-round, 2-seed version.

## Files

- `forest_cover_data.py`: downloads Forest Cover and builds the 94 binary features.
- `algorithms.py`: NeuralBandit 1/2/3, EXP3, Banditron, LinUCB, CTS, Random.
- `run.py`: plays every method on the data stream and saves the rewards.
- `tune_baselines.py`: picks the baseline settings on seeds we don't use later.
- `plots.py`: makes the table and figures.
- `test_step1.py`: checks the gradient, EXP3 sampling, LinUCB against ridge regression, that
  every method can learn an easy problem, and the 1/P problem below.

## Setup

- **Data:** 581,012 rows and 7 classes. The 10 numeric columns are each split into 5
  equal-size bins, and the 44 category columns are kept as 0/1, which gives 94 features. Every
  row has exactly 12 features turned on. Always guessing the most common class gets 48.8%.
- **The bandit:** each round shows one row, the method picks a class, and it gets reward 1 if
  the class is right, else 0. The shuffled data is played in a loop for 2.5M rounds, starting
  at a random row.
- **Seeds and drift:** 10 seeds. In the drift setting the class labels shift by one
  (1→2→…→7→1) every 500k rounds.
- **Regret:** like the paper, 0.93·t minus total reward (0.93 is the paper's offline
  classifier). Accuracy is measured over the last 100k rounds.
- **NeuralBandit settings:** γ = 0.005 and γ_model = 0.1, with the paper's 15 models
  (hidden size 1/5/25/50/100 × learning rate 0.01/0.1/1). For NB1 alone we used hidden 100
  and lr 1, the model EXP3 ends up preferring.

## Things the paper doesn't say, and what we picked

| question | our choice | why |
|---|---|---|
| Which network gets updated? | the one for the action we played | eq. 1 says the greedy action, but we only see the reward of the played one |
| Biases? | none | the paper's weight count has no biases |
| NB2: divide by which probability? | the real chance of the played action, averaged over EXP3's model choice | makes the paper's theorem hold |
| NB3: which EXP3s get the reward? | all of them | Algorithm 3 says "update of each EXP3 weight vectors" |
| Baseline settings? | tuned on seeds 100–101, 500k rounds | the paper gives none |

Tuning results (last-100k accuracy): LinUCB α = 1.0 (72.0%), CTS v = 0.1 (71.9%), Banditron
γ = 0.05 (58.1%). LinUCB and CTS hardly changed across their grids (71.4–72.0%).

## The 1/P problem

The paper divides each network update by P(played action). On an exploration round that's
γ/K = 0.005/7, so the update is 1400 times bigger than normal. Exploring usually picks a wrong
class (reward 0), so one huge step pushes that network's sigmoid output to about 0. There the
gradient is also about 0, so the network never learns again.

Because of this, every NeuralBandit was run both ways, "paper" and "no 1/P" (`test_step1.py`
also checks this on a small problem).

**Which class it locks onto (full runs, `nb1_collapse.py`).** In the 2.5M-round runs, NB1 with 1/P
always ends up playing one class 99.5% of the time (= 1 − γ + γ/K), but it's the most common class
in only 3 of 10 seeds: class 1 in 5 seeds, class 2 in 3, class 3 and class 4 once each, so accuracy
is 36%, 48%, 6% or 0.5%, and 33.4% on average. Replaying seed 0 shows why: a lucky exploration
(reward 1, step × 1400) pushes a network's output to exactly 1 for every input, and the sigmoid's
gradient is 0 there, so it never comes down. In seed 0 the networks of actions 2 and 3 both get stuck
at 1 around round 7.5k, and np.argmax breaks the tie toward action 2. Without 1/P the plays follow
the class shares and every seed reaches 81–83%. Numbers in `results/nb1_collapse.md`, figure in
`images/step1_nb1_collapse.pdf`.

## Results (2.5M rounds, 10 seeds, ± 1.96 standard errors)

Stationary:

| method | accuracy | paper | regret | paper |
|---|---|---|---|---|
| LinUCB | 72.0 ± 0.1 | 72 | 0.53M | 0.53M |
| CTS | 71.9 ± 0.1 | 73 | 0.53M | 0.53M |
| Banditron | 58.3 ± 0.4 | 57 | 0.87M | 0.93M |
| Random | 14.4 | – | 1.97M | 2.00M |
| NB1, paper | 33.4 ± 10.4 | – | 1.46M | – |
| NB2, paper | 69.4 ± 0.7 | 76 | 0.63M | 0.47M |
| NB3, paper | 62.4 ± 0.6 | 73 | 0.82M | 0.53M |
| NB1, no 1/P | 82.2 ± 0.3 | – | 0.34M | – |
| NB2, no 1/P | 81.1 ± 0.3 | – | 0.36M | – |
| NB3, no 1/P | 80.9 ± 0.3 | – | 0.37M | – |

Drift:

| method | accuracy | regret | paper |
|---|---|---|---|
| NB3, no 1/P | 73.8 ± 0.8 | 0.53M | – |
| NB2, no 1/P | 71.6 ± 0.7 | 0.57M | – |
| NB2, paper | 64.9 ± 1.1 | 0.78M | 0.76M |
| NB3, paper | 52.0 ± 2.7 | 1.09M | 0.67M |
| Banditron | 57.8 ± 0.5 | 0.91M | 1.08M |
| LinUCB | 59.7 ± 2.8 | 1.16M | 1.48M |
| CTS | 50.6 ± 8.0 | 1.25M | 1.58M |

The paper's regret numbers are read off its Figure 1, so they're approximate. The full table is
in `results/summary.md`. The figures are in
`images/step1_*`.

## What this means

- **The baselines match the paper** to within about 1 point, and the random policy's regret
  matches too. So the data, features, number of rounds and regret are set up the same way as
  the paper's.
- **NeuralBandit as written doesn't match.** NB2 is 7 points low and NB3 11 points low, and NB1
  collapses. Under drift, NB2's regret (0.78M) is close to the paper's (0.76M).
- **Without 1/P, the paper's conclusions hold.** All three NeuralBandits beat the linear
  methods by about 9 points, and NB3/NB2 are the best methods under drift. Our numbers (81–82%)
  are higher than the paper's (73–76%), so we only claim the ranking, not the exact numbers.
- **LinUCB and CTS adapt slowly to drift.** They weight all past data equally, so they lose
  12-21 points under drift while the committees lose 7-10 (no 1/P).
- **EXP3 settles on one model and stays there.** Each run ends with about 0.91 probability on a
  single model, always one with lr = 1 and 25–100 hidden units. Drift doesn't change this,
  because EXP3 adds up rewards over the whole run. Models with lr ≤ 0.1 or hidden ≤ 5 are
  dropped in the first ~100k rounds. So the committee is only used to pick hyperparameters.

## Implementation notes

- For each action, the 15 models' hidden units are stored side by side in one array, so a
  round of NB2/NB3 is a few numpy operations. With only 12 features on per row, a forward pass
  just adds 12 rows of the weight matrix.
- EXP3 stores log-weights, because the normal weights overflow after a few million rounds.
- CTS samples the score x·θ directly instead of sampling θ (same result, much faster).
  LinUCB/CTS recompute the inverse matrix every 50k updates so rounding errors don't build up.
- With the same seed, every method starts at the same row, so methods are compared on the same
  stream.
