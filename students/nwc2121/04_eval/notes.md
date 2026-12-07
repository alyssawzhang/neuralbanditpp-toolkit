# Step 4: Evaluating on Fashion-MNIST

```bash
python 04_eval/tune.py > 04_eval/tune_output.txt   # NB1 learning rate + prior scale check, ~5 min
python 04_eval/run.py      # 55 runs of 50k rounds, ~16 h of compute in total
python 04_eval/plots.py    # results/summary.md + images/step4_*
```

`run.py --seeds 4 3 --device cpu` runs only those seeds on the CPU. We ran a second batch this
way next to the GPU (Apple MPS) batch, so some runs used the GPU and some the CPU. Each run's
`.json` says which device it used and how long it took.

## Setup

- **The bandit:** each round shows one Fashion-MNIST training image. There are 10 actions (the
  classes), and the reward is 1 if the action is the right class.
- **Rounds and seeds:** 50,000 rounds starting at a random image of the shuffled stream, with
  seeds 0–4 (tuning used seeds 100 and 101).
- **Drift:** the labels shift by one (c → c+1 mod 10) every 12,500 rounds.
- **Regret:** the number of wrong answers. Accuracy is over the last 10k rounds.

## Tuning (`tune.py`, 5k stationary rounds, all values in `tune_output.txt`)

- **NB1 learning rate on pixels** (seed 100): 0.01 → 53.8%, 0.1 → 63.8%, 1 → 19.7%, so 0.1.
- **Prior scale β of NB CNN** (seeds 100 and 101, β = 0 to 4): 60.6–74.8%, with no value best
  on both seeds (e.g. β = 3 is the worst on seed 100 and the best on seed 101). The runs
  are too short and noisy to pick β, so we kept β = 1.

## Main results (5 seeds, ± 1.96 standard errors)

| method | regret, stationary | acc. last 10k | regret, drift | acc. last 10k |
|---|---|---|---|---|
| standard CNN, true labels (upper bound) | 5,382 ± 51 | 90.6 | 20,418 ± 87 | 60.8 |
| NB CNN | 7,963 ± 761 | 88.3 | 30,129 ± 724 | 38.6 |
| NB1 (pixels) | 10,070 ± 288 | 83.7 | 35,553 ± 575 | 10.5 |
| NB2 (pixels) | 11,294 ± 77 | 81.3 | 31,644 ± 1,101 | 29.3 |

**Drift.** Accuracy after each label shift (average of 3 shifts × 5 seeds):

| rounds after shift | 0–2.5k | 2.5–5k | 5–10k | 10–12.5k |
|---|---|---|---|---|
| standard CNN | 0.07 | 0.30 | 0.63 | 0.87 |
| NB CNN | 0.04 | 0.11 | 0.32 | 0.64 |
| NB2 | 0.14 | 0.23 | 0.29 | 0.33 |
| NB1 | 0.08 | 0.12 | 0.17 | 0.19 |

- **Even the standard CNN needs ~10k rounds**, because the buffer still holds 10k rounds with the
  old labels.
- **NB CNN is the slowest right after a shift** (4%, worse than random), because all heads
  learned the old labels from the same buffer, agree, and barely explore. It overtakes NB2 in
  the 5–10k window and reaches 64% before the next shift; NB1 and NB2 never really recover.

## Ablations (stationary, 5 seeds)

| variant | regret | acc. first 10k | acc. last 10k | worst seed, last 10k |
|---|---|---|---|---|
| NB CNN, 10 heads | 7,963 ± 761 | 71.9 | 88.3 ± 0.2 | 88.0 |
| 5 heads | 8,297 ± 1,720 | 72.1 | 88.3 ± 0.2 | 87.9 |
| 1 head | 12,749 ± 2,323 | 54.6 | 83.0 ± 5.2 | 74.7 |
| one CNN per action | 8,977 ± 1,622 | 68.3 | 88.5 ± 2.0 | 84.4 |

- **The number of heads matters most.** With 1 head the method is nearly greedy and one seed
  ends at 74.7%. 5 heads fixes most of that, and 10 heads makes the regret more consistent
  across seeds.
- **One CNN per action** starts slower and varies more across seeds, but ends at about the same
  accuracy. Its regret is higher on 3 seeds and lower on 2, so the difference (~1,000) is within
  the noise.
- **This ablation changes two things:** `PerArmCNN` has no heads (plain ε-greedy, ε = 0.01), so
  it removes the shared CNN *and* the committee together.
