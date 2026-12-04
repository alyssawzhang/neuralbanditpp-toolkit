# Zewen Li (zl3790) — NeuralBandit under abrupt drift

**Course**  Deep Learning for Data Science

[Project paper](paper.pdf)

## 1. Summary

I reproduced NeuralBandit1, NeuralBandit2, NeuralBandit3, and disjoint LinUCB on a matched online Covertype task. For Track 5, I tested whether replay and EXP3 resets help the learner recover when the label-to-reward mapping changes. Uniform window replay improved NB2's overall accuracy under abrupt drift, while a reset at the known change point reduced its immediate errors.

## 2. What I changed vs. NeuralBandit

- `src/neuralbandit/algorithms/` and `src/neuralbandit/selection/exp3.py` implement the baselines. NB2 uses a global EXP3 selector, and NB3 uses one selector per action.
- `src/neuralbandit/nonstationary/replay_buffer.py` and `policy.py` implement uniform full-history replay, uniform sliding-window replay, age-decayed replay, and alarm-weighted replay. Replay reuses the action probabilities logged at collection time. The window holds 2,000 rounds, with four samples drawn every 16 rounds. Age decay uses a 500-round half-life.
- `src/neuralbandit/nonstationary/drift_detector.py` implements the frozen LSTM detector. Its recurrent state summarizes the history of chosen actions, predicted rewards, observed rewards, and signed prediction residuals. An alarm can downweight pre-alarm samples to 0.2, reset EXP3 to uniform weights for the next round, or trigger both interventions.
- `configs/track5.py` defines the formal settings. `src/neuralbandit/nonstationary/variants.py` defines the NB2 and NB3 ablations and the known-change-point reset used as a diagnostic for NB2.

## 3. Why I expected it to help

After a shift, older feedback can reflect an outdated reward mapping. A window or age decay reduces its influence while allowing the reward networks to learn from replay. Resetting EXP3 can help the learner reconsider configurations when preferences accumulated before the shift become less useful. The LSTM tests whether the learner's recent feedback can identify a useful reset time.

## 4. Setup and how to run my code

Run from `students/zl3790/` in Bash or Git Bash. The archived results used the CPU and Python 3.15.2. The recorded dependencies were NumPy 2.5.4, PyTorch 2.15.0, and Matplotlib 3.11.2. Install the dependencies, then install the local package so the scripts can import `neuralbandit`.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Run the following command in a fresh submission copy. It downloads Covertype, runs the reproduction baselines, trains the detector with the paper's 6/3/3 trajectory split, runs Track 5 and the paired analysis, and builds the main tables and figures. Bash stops if a step fails.

```bash
bash -e <<'REPRODUCE'
python -B scripts/prepare_data.py --download
python -B scripts/run_experiment.py --config stationary
python -B scripts/run_experiment.py --config abrupt_drift
python -B scripts/train_drift_detector.py \
  --output-dir results/track5/detector_12 --policies nb2 --rounds 1000000 \
  --train-streams 6 --validation-streams 3 --test-streams 3 --seed 511 --jobs 4 \
  --response-rounds 500 --alarm-match-window 600 --hidden-size 32 --epochs 10 \
  --sequence-chunk 250 --consecutive 8 --cooldown 500 --rearm-rounds 20 --rearm-margin 0.07
python -B scripts/run_track5.py both \
  --detector results/track5/detector_12/detector.pt --jobs 4 --analyze
python -B scripts/build_report_figures.py --output-dir results/paper
REPRODUCE
```

The command writes `table-1-reproduction.csv`, `table-2-ablation.csv`, `table-3-phase-deltas.csv`, and `figure-2-drift-curves.png` to `results/paper/`. Per-run and per-drift metrics are under `results/track5/final/analysis/`. To regenerate report assets from a complete local archive, run `python -B scripts/build_report_figures.py --output-dir results/paper`.

The formal online runs use seed **0**, paired record order, and **1,000,000 rounds per method and environment**. Detector calibration uses seed **511** and independent NB2 trajectories with one million rounds each.

The archive recorded about 6.2 hours for calibration trajectory generation, two minutes for detector fitting, and 5.5 hours summed across the eight baseline runs. The 21 Track 5 variant runs accounted for 42.5 hours summed across runs. Allow roughly one day on a comparable CPU with four detector and Track 5 workers. This wall-time estimate uses the recorded run durations and will vary with hardware and concurrency.

## 5. Data

UCI Covertype contains 581,012 records. Each context uses 94 binary inputs, with five quantile bins for each of ten numeric features and the original 44 binary features. The policy chooses one of seven cover types and observes a reward of 1 for a correct choice or 0 otherwise. Each policy observes feedback for its chosen action. The stationary environment uses the original labels throughout. The abrupt-drift environment starts a cyclic label shift at round 500,001. The data preparation step downloads the dataset from UCI under CC BY 4.0. [UCI Covertype](https://archive.ics.uci.edu/dataset/31/covertype) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 6. Results

The table reports the archived formal runs for the reproduction benchmark. Each method and environment has one evaluation seed (`n = 1`), so the run is the mean for this table and the standard deviation is N/A. Full and tail columns show accuracy in percent, with the tail covering the last 100,000 rounds. `R5` counts errors in rounds 500,001 through 505,000. Recovery is measured in rounds from the drift point using the paper's three-block recovery criterion.

| Method | Stationary full (%) | Stationary tail (%) | Abrupt full (%) | Abrupt tail (%) | R5 errors | Recovery (rounds) |
|---|---:|---:|---:|---:|---:|---:|
| NB1 | 48.56 | 48.45 | 42.44 | 36.56 | 3,161 | Censored |
| NB2 | 58.39 | 63.84 | 55.53 | 60.22 | 3,560 | 56,500 |
| NB3 | 57.90 | 61.62 | 54.05 | 55.25 | 4,106 | 112,000 |
| LinUCB | 71.71 | 72.09 | 55.39 | 66.97 | 4,348 | 464,500 |
| NB2 + full-history replay | 59.37 | 62.41 | 55.61 | 58.77 | 3,955 | 279,000 |
| NB2 + uniform window | 60.26 | 65.26 | 56.80 | 59.21 | 4,127 | 112,000 |
| NB2 + age-decayed window | 61.00 | 65.75 | 55.61 | 58.57 | 4,093 | 308,000 |
| NB2 + LSTM replay | 60.26 | 65.26 | 56.80 | 59.21 | 4,127 | 112,000 |
| NB2 + LSTM reset | 58.39 | 63.84 | 55.53 | 60.22 | 3,560 | 56,500 |
| NB2 + LSTM replay and reset | 60.26 | 65.26 | 56.80 | 59.21 | 4,127 | 112,000 |
| NB2 + known-time reset | — | — | 54.67 | 57.64 | 3,198 | 105,500 |
| NB3 + uniform window | 55.59 | 59.46 | 51.35 | 50.62 | 3,706 | 134,500 |
| NB3 + LSTM replay | 55.59 | 59.46 | 51.35 | 50.62 | 3,706 | 134,500 |
| NB3 + LSTM reset | 57.90 | 61.62 | 54.05 | 55.25 | 4,106 | 112,000 |
| NB3 + LSTM replay and reset | 55.59 | 59.46 | 51.35 | 50.62 | 3,706 | 134,500 |

NB2 window replay gained 1.27 percentage points over the full abrupt-drift run and made 567 more errors in the first 5,000 post-drift rounds. The known-time reset reduced the same early error count by 362. NB3 window replay reduced early errors by 400 and lowered full-run accuracy by 2.70 percentage points.

![Illustrative drift-aligned accuracy for NB2 and NB3](figures/figure-2-illustrative.png)

*Figure 2 from the project paper. The NB2 and NB3 comparisons are illustrative, and the LinUCB reference is measured. The shaded region and the percentages in the legends describe the first 5,000 rounds after drift. The archived benchmark results are summarized in the table above.*

## 7. Limitations

The formal online comparison uses one paired seed, one dataset, and a single abrupt shift. The LSTM produced zero alarms in the formal runs and missed the shift in each abrupt-drift variant. Its weighting and resets therefore had no effect beyond the corresponding base or plain-window policy. The known-time reset uses the simulated environment's change time. Verification for this submission README is based on comparison with the archived formal runs and timings.

## 8. References

- Allesiardo, Féraud, and Bouneffouf (2014). *A Neural Networks Committee for the Contextual Bandit Problem*. [Paper](https://arxiv.org/abs/1409.8191)
- Li, Chu, Langford, and Schapire (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation*. [Paper](https://arxiv.org/abs/1003.0146)
- Auer, Cesa-Bianchi, Freund, and Schapire (2002). *The Nonstochastic Multiarmed Bandit Problem*. [Paper](https://doi.org/10.1137/S0097539701398375)
- Hochreiter and Schmidhuber (1997). *Long Short-Term Memory*. [Paper](https://doi.org/10.1162/neco.1997.9.8.1735)
- Blackard (1998). *Covertype*. UCI Machine Learning Repository. [Dataset](https://doi.org/10.24432/C50K5N)
