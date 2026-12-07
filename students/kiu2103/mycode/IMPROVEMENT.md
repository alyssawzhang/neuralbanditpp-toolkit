# Improvement: MC-dropout Thompson sampling (MCDropoutTS)

This is step 5 of the project workflow. The improvement's code lives in its own
files, marked (I) in the README's file tree. The reproduction's files were not
changed to add it. 
`reproduction-v1`.

**Summary of the outcome.** The proposed extension, MC-dropout Thompson
sampling, was tested in three stages: a first version (section 6a), a tuned
version (6b) and its ablations (6c). The tuned single-network bandit is the
most drift-robust method of all, at a fraction of the committee's cost. But the
ablations show that the gain comes from how the network is trained (no
importance weight, a learning step of 1, cross-entropy loss), not from the
MC-dropout uncertainty: removing dropout altogether lowers regret further.
Section 7 explains why uncertainty-guided exploration has little to win here.

## 1. The gap this addresses

From the reproduction (README, section 5):

- NeuralBandit explores with a **fixed** rate γ = 0.005, whether the model is
  untrained, well trained, or has just been made wrong by a drift.
- Its updates are multiplied by 1/P(action). For an explored action that is
  about **1,400**. One such step pushes a sigmoid output to exactly 0 or 1,
  where the squared-error gradient is zero, so the network **freezes**.
- As a result, the published NeuralBandit2 loses to LinUCB on stationary data
  (612k vs 527k regret, 10 runs), and NeuralBandit3 collapses.

## 2. The method in plain terms

1. **One small network per action**, the same shape as the paper's (94 -> 50
   hidden sigmoid units -> 1 output, no biases), but trained **with dropout**.
   Dropout randomly switches off half of the hidden units at each step.
2. **Monte Carlo dropout.** To decide, the network is run **10 times** with
   different random units switched off. Each of the 10 runs is a *plausible
   version* of the network.
3. **Thompson sampling.** Each action is played with probability equal to the
   share of those 10 versions that rank it best. A 0.5% floor of uniformly
   random play (the paper's γ) is added.
   - When the model is confident, all 10 versions agree, so it exploits.
   - When it is unsure, typically after a drift, the versions disagree, so it
     **tries the actions it is unsure about**, not random ones.
4. **No importance weight.** Each update is a plain gradient step, which
   removes the freezing. 

## 3. How the design was chosen (calibration probes)

Before the full experiments, short probes were run on the real data: 450k
rounds, drifts every 150k, one seed. These are design evidence; the full
experiments in section 6 are the results. Accuracy is per 30k-round block.

| Design | Calm-period acc. | First 30k after a drift | Next 30k | Verdict |
|---|---|---|---|---|
| Adaptive γ_t from uncertainty, **with** 1/P weight | 36–38% | 7–10% | — | freezes, as in the paper |
| Adaptive γ_t (abstract's original idea), no 1/P | 68% | 38% | 45% | no better than fixed γ |
| Adaptive γ_t + "surprise" signal, no 1/P | 68% | 36–38% | 45% | surprise keeps γ high, no faster recovery |
| Fixed γ = 0.005, dropout net, no 1/P | 69–70% | 39% | 42% | strong simple baseline |
| **Thompson, dropout 0.5, no 1/P** | 67% | **52–53%** | **63–64%** | **much faster recovery** |
| Thompson, dropout 0.2, no 1/P | 69% | 38–42% | 52% | in between |

Note: these design probes were run on an earlier version of the code and are
not reproduced by `probes/run_probe.py`. With the released code (seed 10, same
protocol), Thompson sampling and fixed gamma recover alike: accuracy in the
first 30k rounds after each drift is 55% / 48% vs. 53% / 50%
(`probes/README.md`). The paper reports the reproducible numbers.

**Findings that shaped the design**

1. Removing 1/P is what stops the freezing. It also makes a plain fixed-γ
   network competitive.
2. Using the uncertainty to set **how much** to explore (adaptive γ_t) did not
   help. The dropout spread barely changes over training (median ≈ 0.065),
   and in this dataset's drift the contexts do not change, only the correct
   answer, so input-based uncertainty does not jump at a drift.
3. Using the uncertainty to decide **which action** to explore (Thompson) did
   help, clearly so after drifts, at a cost of about 2 points in calm periods.

So the proposal shifted from the abstract's "adaptive exploration rate" to
"uncertainty-*directed* exploration". The original idea stays in as an ablation
(`Abl-AdaptiveGamma`), so its result can be reported honestly.

### 3b. Tuning (after the first full runs, section 6a)

The first version lost to LinUCB on stationary data, so the settings were
tuned. Tuning used **seeds 10-13 only**; every reported run uses seeds 0-9.
Probes: 600k rounds; stationary regret on seed 10 unless noted (lower is better).
Every probe in this section can be rerun with `probes/run_probe.py`; the exact
commands are in `probes/README.md`.
For reference, the fixed NeuralBandit3 (NeuralBandit3+clip10+full) scores 113k.

| Setting | Regret |
|---|---|
| first version (dropout 0.5, learning step 0.1) | 152k |
| dropout 0.2 | 138k |
| dropout 0.2, learning step 0.5 / 1 / 2 | 118k / 112k / 112k |
| dropout 0.5 / 0.3 / **0.1**, learning step 1 | 127k / 117k / **108k** |
| dropout 0.2, learning step 1, hidden 100 | 113k |
| dropout 0.2, 1/P capped at 10 | 132k |
| dropout 0.1-0.5, learning step 1, 1/P capped at 10 | 219k-250k |

The learning step is what matters: 1 instead of 0.1. The importance weight
hurts even when capped. Result: **MCDropoutTS-Tuned** (dropout 0.1, learning
step 1).

**The loss.** In its full drift runs (section 6b) MCDropoutTS-Tuned collapsed
in one of its first three runs (seeds 0-2). The reason is the freezing found
in the reproduction: with a learning step of 1 the outputs reach 0 or 1, where
the squared-error gradient out*(1-out) vanishes, so after a drift a confident
network cannot unlearn. Cross-entropy has no such factor. This was checked on
the tuning seeds before any further full runs (drift every 200k, 600k rounds):

| Seed | Squared error | Cross-entropy |
|---|---|---|
| 10 | 130k | 135k |
| 11 | 188k (collapsed) | 133k |
| 12 | 155k | 136k |
| 13 | 185k (collapsed) | 133k |

Cross-entropy never collapsed. Result: **MCDropoutTS-Tuned-BCE**. The switch to cross-entropy 
was prompted by a collapse seen on reporting seeds 0-2; seeds 3-9 of the final 10-run 
comparison are fresh.

## 4. Experiments

The protocol is identical to the reproduction: 2.5M rounds, stationary and
non-stationary data (classes rotate every 500k), and the same run seeds, so
run i of every method is paired with run i of every other method.

| Name | What changes | Question it answers |
|---|---|---|
| **MCDropoutTS** | first version (dropout 0.5, learning step 0.1) | Does it beat NeuralBandit2 and LinUCB? |
| Abl-FixedGamma | act greedily on the mean, fixed γ = 0.005 | Does using the uncertainty matter? |
| Abl-WithIW | put the paper's 1/P weight back | Does removing the weight matter? |
| Abl-AdaptiveGamma | e-greedy with uncertainty- and surprise-driven γ_t | Did the abstract's original idea work? |
| Abl-Dropout0.2 | dropout 0.2 instead of 0.5 | How sensitive is it to the dropout rate? |
| **MCDropoutTS-Tuned** | dropout 0.1, learning step 1 | Does tuning close the gap to LinUCB? |
| **MCDropoutTS-Tuned-BCE** | same + cross-entropy loss (final version) | Does it survive drift? |
| Abl-BCE-FixedGamma | Tuned-BCE, but greedy on the mean, fixed γ | Does the uncertainty matter at the tuned settings? |
| Abl-BCE-NoDropout | Tuned-BCE with no dropout at all | Does dropout matter at all? |

The first five were run with 3 runs (`results/improvement/`). The tuned
versions and their ablations were run with 10 runs, together with 10-run
reruns of every comparison method (`results/capped/`):

```bash
python main.py run --runs 10 --out results/capped --algos MCDropoutTS-Tuned MCDropoutTS-Tuned-BCE Abl-BCE-FixedGamma Abl-BCE-NoDropout
python main.py run --runs 10 --out results/capped --algos MCDropoutTS-Tuned MCDropoutTS-Tuned-BCE Abl-BCE-FixedGamma Abl-BCE-NoDropout --nonstationary
python main.py cost --out results/capped --algos MCDropoutTS-Tuned MCDropoutTS-Tuned-BCE Abl-BCE-FixedGamma Abl-BCE-NoDropout
python main.py report --results results/capped results/reproduction --baseline MCDropoutTS-Tuned-BCE   # -> REPORT_ablations.md
```

(The README lists the commands for the comparison methods.)
`results/capped/` holds three reports: `REPORT.md` (t-tests against LinUCB),
`REPORT_vs_NB3fix.md` (against the fixed NeuralBandit3) and
`REPORT_ablations.md` (against MCDropoutTS-Tuned-BCE).

## 5. File-by-file explanation of the improvement's files

### `models/mc_dropout_mlp.py` — the network that knows when it is unsure

- **Weights.** `W1` (actions × 94 × hidden) and `W2` (actions × hidden), drawn
  uniformly from (−0.5, 0.5) as in the paper, with no biases.
- **`predict(x_idx)`.** It computes each hidden layer once. Then it makes 10
  random dropout masks (each unit kept with probability 1 − p and scaled by
  1/(1 − p)), and produces 10 outputs per action. It returns their **mean**
  (the prediction), their **standard deviation** (uncertainty) and all 10
  passes (for Thompson sampling). All 10 passes × 7 actions are one numpy
  operation.
- **`update(...)`.** One back-propagation step on the played action's
  network, through the dropout mask of the first pass. That is ordinary
  dropout training: switched-off units do not learn this step.
- **`loss`.** `"mse"` is the paper's squared error. `"bce"` is cross-entropy,
  whose gradient never vanishes. With 1/P weights it did not help in the first
  probes; with the tuned settings it is what keeps the network from freezing
  after a drift, so the final version uses it (section 3b).

### `exploration/uncertainty.py` — turning uncertainty into action probabilities

- **`probabilities(mean, std, passes)`** returns P(k) for every action, the
  *exact* probability with which it will be played.
  - **`mode="thompson"`:** P(k) = (1 − γ) × (share of passes where k is
    best) + γ/7.
  - **`mode="adaptive_egreedy"`:** P(best) gets 1 − γ_t, and every action
    gets γ_t/7.
- **γ_t** = γ_min + k_σ × (uncertainty of the best action) + k_surprise ×
  (surprise), clipped to [γ_min, γ_max]. With both k's at 0 it is the fixed
  γ_min. The main method uses that, with Thompson providing the
  uncertainty-driven part.
- **Surprise.** Two running averages of the squared prediction error are
  kept: a fast one (~100 rounds) and a slow one (~2,000 rounds). Surprise is
  how far the fast one has risen above the slow one, meaning "errors just
  jumped". `observe(...)` feeds them after every round.

### `algorithms/mc_dropout_bandit.py` — the new bandit

It has the same `select` / `update` interface as every other method.

- **`select`:** predict, get P from the exploration module, then draw an
  action from P with one random number.
- **`update`:** tell the exploration module the prediction error, then take
  one gradient step. It is multiplied by 1/P only if `importance_weight=True`
  (the ablation).
- **`gamma_log`** records γ_t every 1,000 rounds, for plotting how
  exploration changes over time.
- **`VARIANTS`**, at the bottom of the file, holds every version by name.
  `MAIN` is the first version's settings, and each other entry changes one
  or two things (section 4).
  To try a new idea, add one entry there and run
  `python main.py run --algos <name>`.

### Shared files the improvement uses

- **`main.py`** looks every name up in `VARIANTS`, and its `--algos
  IMPROVEMENT` shortcut and `report --improvement` preset run and report
  them.
- **`evaluation/`** measures and reports them exactly as it does the
  reproduction's methods: same metrics, same statistics, same figures.

## 6. Results

Regret is cumulative (0.93 - reward), so lower is better. ± is a 95%
confidence interval; p-values are paired t-tests by run seed.

### 6a. First version (3 runs, `results/improvement/REPORT.md`)

| Method | Stationary regret | vs LinUCB | Drifting regret | vs NeuralBandit2 |
|---|---|---|---|---|
| LinUCB (reproduced) | 526k | — | 1,258k | worse |
| NeuralBandit2 (reproduced, as published) | 607k | worse (p = 0.014) | 780k | — |
| **MCDropoutTS** | 543k | worse (p = 0.003) | **696k** | **better (p = 0.005)** |
| Abl-FixedGamma | 518k | tie (p = 0.38) | **663k** | better (p = 0.006) |
| Abl-WithIW | 1,317k | freezes | 1,580k | freezes |
| Abl-AdaptiveGamma (abstract's idea) | **514k** | **better (p = 0.026)** | 682k | better (p = 0.059) |
| Abl-Dropout0.2 | **488k** | **better (p < 0.001)** | 902k | not significant |

The first version beat the published NeuralBandit2 in both settings, but not
LinUCB on stationary data. Two findings carried forward: the 1/P weight must go
(Abl-WithIW freezes), and ignoring the uncertainty (Abl-FixedGamma) was already
as good as using it.

### 6b. Tuned versions (10 runs, `results/capped/REPORT.md`)

| Method | Stationary regret | Drifting regret | Recovery after drifts 1-4 (rounds) |
|---|---|---|---|
| LinUCB | 527k | 1,289k | never, 302k, 195k, 209k |
| NeuralBandit2 (as published) | 612k | 773k | 241k, 156k, 177k, 172k |
| NeuralBandit2+clip10 | 438k ± 5k | 579k ± 11k | 70k, 84k, 72k, 364k |
| NeuralBandit3+clip10+full (fixed) | 367k ± 8k | 568k ± 19k | 117k, 145k, 138k, 329k |
| MCDropoutTS-Tuned | **367k ± 1k** | 670k ± 84k | 107k, 214k, 238k, 255k |
| MCDropoutTS-Tuned-BCE | 423k ± 1k | **517k ± 1k** | **56k, 62k, 68k, 65k** |

Against the fixed NeuralBandit3 (`REPORT_vs_NB3fix.md`):

- **MCDropoutTS-Tuned** ties it on stationary data (-168, p = 0.96) but is
  worse under drift (+102k, p = 0.012): it collapsed in 2 of 10 drift runs
  (last-100k accuracy 51-53%).
- **MCDropoutTS-Tuned-BCE** is better under drift (-51k, p < 0.001) and
  recovers 2-5x faster after every drift, but worse on stationary data
  (+56k, p < 0.001).
- Both beat LinUCB in both settings (p < 0.001), and both beat the published
  NeuralBandit2 in both settings.

### 6c. Ablations of the final version (10 runs, `results/capped/REPORT_ablations.md`)

| Method | Stationary regret | vs Tuned-BCE | Drifting regret | vs Tuned-BCE | Recovery after drifts 1-4 |
|---|---|---|---|---|---|
| MCDropoutTS-Tuned-BCE | 423k | — | 517k | — | 56k, 62k, 68k, 65k |
| Abl-BCE-FixedGamma (ignore the uncertainty) | 412k | -11k (p < 0.001) | 504k | -13k (p < 0.001) | 59k, 69k, 66k, 69k |
| **Abl-BCE-NoDropout (no dropout at all)** | **401k** | **-23k (p < 0.001)** | **495k** | **-22k (p < 0.001)** | 56k, 71k, 73k, 67k |

Both parts of MC dropout cost regret: choosing actions by Thompson sampling
over the dropout passes costs about 11k, and training with dropout costs about
11k more. The plain network (Abl-BCE-NoDropout) has the **lowest drifting
regret of every method**: 73k below the fixed NeuralBandit3 and 794k below
LinUCB, with the same fast recovery. On stationary data it beats LinUCB
(-127k) and NeuralBandit2+clip10 (-38k), but not the fixed NeuralBandit3
(401k vs 367k).

### 6d. Cost (`results/capped/cost.csv`)

| Method | Latency p50 | Parameters | Model memory |
|---|---|---|---|
| LinUCB | 73 µs | 63k | 494 KB |
| NeuralBandit2 | 386 µs | 361k | 7,888 KB |
| NeuralBandit3+clip10+full | 539 µs | 361k | 7,889 KB |
| MCDropoutTS-Tuned-BCE | 247 µs | 33k | 260 KB |
| Abl-BCE-NoDropout | 240 µs | 33k | 260 KB |

The single-network methods use 11x fewer parameters and 30x less memory than
the committee, and decide 2.2x faster. Abl-BCE-NoDropout still runs all 10
(identical) passes, so 240 µs is an upper bound: one pass is enough without
dropout.

## 7. What the results say

1. **The extension improves on the published method**: smaller, faster, and
   lower regret than NeuralBandit2 in both settings, and the final version
   is the most robust to drift of all the paper's methods.
2. **The improvement comes from training, not from uncertainty.** Every
   ablation that removed the MC-dropout signal did as well or better: in the
   first version (Abl-FixedGamma), and at the tuned settings
   (Abl-BCE-FixedGamma, Abl-BCE-NoDropout). What matters is: no 1/P weight
   (with it the network freezes), a learning step of 1 (faster learning), and
   cross-entropy (no freezing after a drift).
3. **Why uncertainty-guided exploration has little to win here.**
   - Exploration is a tiny share of the regret. With γ = 0.005 a method
     explores at random 0.5% of the time; even perfect exploration could save
     at most about 0.5% x 6/7 of the rounds, roughly 11k of 400k+ regret.
     Most regret comes from how fast the networks learn.
   - In this drift the contexts do not change, only the correct answer, so
     input-based uncertainty does not jump at a drift (section 3, finding 2).
     Recovery is driven by the observed rewards, which a plain network uses
     just as well.
   - Adding MC dropout to the fixed NeuralBandit3 instead (one dropout pass
     per action used as a Thompson sample, short probes on the tuning seeds;
     code in `probes/nb3_mcdropout.py`) also did not help: 116k-126k
     vs 113k stationary, and 139k vs 142k under drift on the one seed with a
     reference run.
4. **The loss sets the trade-off between calm and drifting data.** Squared
   error gives the lowest stationary regret (MCDropoutTS-Tuned, 367k) but can
   freeze after a drift; cross-entropy costs some stationary regret but never
   freezes.

### HSummary for the write-up

The research question was whether MC-dropout uncertainty makes exploration
better. The answer, on this benchmark, is no: a single network trained
stably beats the committee under drift at a fraction of the cost, and the
MC-dropout part of the method can be removed with a small gain. The
tuned MC-dropout method is the proposed method, the ablations are the main
finding, and the plain network is the recommended simplification. 
Tuning used seeds 10-13, and that the switch to cross-entropy followed a
collapse observed on seeds 0-2. Future work: drift that changes the contexts
(where input-based uncertainty should matter), settings where exploration is
a larger share of regret (more actions, sparser rewards), and better
uncertainty estimates than dropout.