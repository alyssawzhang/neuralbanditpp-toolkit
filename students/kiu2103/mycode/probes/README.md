# probes/ - the short experiments behind the paper's probe tables

The full results (10 runs x 2.5M rounds) come from `main.py`. The paper also
reports a few short, single-seed probes used to tune and test the method. This
folder reproduces every one of them.

- `run_probe.py` runs one method on one seed and prints its accuracy and
  cumulative regret (`sum(0.93 - reward)`, as in `main.py`).
- `nb3_mcdropout.py` is MC dropout added inside the fixed NeuralBandit3 (paper,
  Section 7). It is kept here, not in `algorithms/`, because it is not one of
  the reported methods.

Tuning used seeds 10-13 only; the reported `main.py` runs use seeds 0-9.
Run everything from the repository root. 

## Table 5 - tuning (seed 10, 600k stationary rounds)

| Paper row | Command | Regret |
|---|---|---|
| first version (dropout 0.5, step 0.1) | `python probes/run_probe.py --method mcd --variant MCDropoutTS` | 152k |
| dropout 0.2, step 0.1 | `python probes/run_probe.py --method mcd --set p_drop=0.2` | 138k |
| dropout 0.2, step 0.5 / 1 / 2 | `python probes/run_probe.py --method mcd --set p_drop=0.2 lr=0.5` (then `lr=1.0`, `lr=2.0`) | 118k / 112k / 112k |
| dropout 0.5 / 0.3 / 0.1, step 1 | `python probes/run_probe.py --method mcd --set p_drop=0.5 lr=1.0` (then `p_drop=0.3`, `p_drop=0.1`) | 127k / 117k / 108k |
| dropout 0.2, step 1, 100 hidden units | `python probes/run_probe.py --method mcd --set p_drop=0.2 lr=1.0 hidden=100` | 113k |
| dropout 0.2, step 0.1, 1/P capped at 10 | `python probes/run_probe.py --method mcd --set p_drop=0.2 importance_weight=True clip_iw=10` | 132k |
| dropout 0.1-0.5, step 1, 1/P capped at 10 | `python probes/run_probe.py --method mcd --set p_drop=0.2 lr=1.0 importance_weight=True clip_iw=10` (then `p_drop=0.5`, `p_drop=0.1`) | 219k-250k |
| reference: fixed NeuralBandit3 | `python probes/run_probe.py --method nb3 --set clip_iw=10 exp3_reward=full` | 113k |

`--method mcd` starts from `MCDropoutTS` (the `MAIN` settings) unless
`--variant` names another entry of `VARIANTS`; `--set` overrides settings.

## Table 6 - loss (600k rounds, drift every 200k, seeds 10-13)

```bash
python probes/run_probe.py --method mcd --variant MCDropoutTS-Tuned     --drift_every 200000 --seed 10
python probes/run_probe.py --method mcd --variant MCDropoutTS-Tuned-BCE --drift_every 200000 --seed 10
```

Repeat with `--seed 11`, `12` and `13`. Squared error: 130k, 188k, 155k, 185k.
Cross-entropy: 135k, 133k, 136k, 133k. Without `--drift_every` (stationary),
seeds 10 and 11 give 108k / 107k (squared error) and 117k / 118k (cross-entropy).

## Section 5 - Thompson vs. fixed exploration after a drift (450k rounds, drift every 150k)

```bash
python probes/run_probe.py --method mcd --variant MCDropoutTS    --steps 450000 --drift_every 150000 --block 30000
python probes/run_probe.py --method mcd --variant Abl-FixedGamma --steps 450000 --drift_every 150000 --block 30000
```

`--block 30000` prints accuracy per 30k-round block; blocks 6 and 11 are the
first 30k rounds after each drift (MCDropoutTS 0.55 and 0.48, fixed gamma 0.53
and 0.50 on seed 10).

## Section 7 - MC dropout inside the fixed NeuralBandit3 (600k stationary rounds)

```bash
python probes/run_probe.py --method nb3mcd --set p_drop=0.1 --seed 10
```

Seed 10 / 11: dropout 0.1 -> 121k / 116k; dropout 0.2 -> 126k / 121k;
dropout 0.05 -> 119k (seed 10); `train_mask=False` (dropout only for choosing)
-> 120k / 118k. The fixed NeuralBandit3 scores 113k on both seeds.
