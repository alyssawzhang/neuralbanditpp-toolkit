
### stationary

| method | seeds | final regret | accuracy, last 10k rounds | accuracy, all rounds |
|---|---|---|---|---|
| standard CNN (true labels) | 5 | 5,382 ± 51 | 90.6% ± 0.2 | 89.2% ± 0.1 |
| NB CNN (10 heads) | 5 | 7,963 ± 761 | 88.3% ± 0.2 | 84.1% ± 1.5 |
| NB CNN, 5 heads | 5 | 8,297 ± 1,720 | 88.3% ± 0.2 | 83.4% ± 3.4 |
| one CNN per action | 5 | 8,977 ± 1,622 | 88.5% ± 2.0 | 82.0% ± 3.2 |
| NB1 (raw input) | 5 | 10,070 ± 288 | 83.7% ± 0.5 | 79.9% ± 0.6 |
| NB2 (raw input) | 5 | 11,294 ± 77 | 81.3% ± 0.5 | 77.4% ± 0.2 |
| NB CNN, 1 head | 5 | 12,749 ± 2,323 | 83.0% ± 5.2 | 74.5% ± 4.6 |

### drift

| method | seeds | final regret | accuracy, last 10k rounds | accuracy, all rounds |
|---|---|---|---|---|
| standard CNN (true labels) | 5 | 20,418 ± 87 | 60.8% ± 0.4 | 59.2% ± 0.2 |
| NB CNN (10 heads) | 5 | 30,129 ± 724 | 38.6% ± 5.2 | 39.7% ± 1.4 |
| NB2 (raw input) | 5 | 31,644 ± 1,101 | 29.3% ± 5.9 | 36.7% ± 2.2 |
| NB1 (raw input) | 5 | 35,553 ± 575 | 10.5% ± 2.1 | 28.9% ± 1.1 |

± = 1.96 standard errors over seeds.

## Numbers for the paper's tables 3-5

### accuracy after each label rotation (drift)

| method | 0-2.5k | 2.5-5k | 5-10k | 10-12.5k |
|---|---|---|---|---|
| NB1 (raw input) | 0.08 | 0.12 | 0.17 | 0.19 |
| NB2 (raw input) | 0.14 | 0.23 | 0.29 | 0.33 |
| NB CNN (10 heads) | 0.04 | 0.11 | 0.32 | 0.64 |
| standard CNN (true labels) | 0.07 | 0.30 | 0.63 | 0.87 |

### ablations (stationary)

| method | first 10k | last 10k | all rounds | worst seed, last 10k | regret |
|---|---|---|---|---|---|
| NB CNN (10 heads) | 71.9 | 88.3 ± 0.2 | 84.1 | 88.0 | 7,963 ± 761 |
| NB CNN, 5 heads | 72.1 | 88.3 ± 0.2 | 83.4 | 87.9 | 8,297 ± 1,720 |
| NB CNN, 1 head | 54.6 | 83.0 ± 5.2 | 74.5 | 74.7 | 12,749 ± 2,323 |
| one CNN per action | 68.3 | 88.5 ± 2.0 | 82.0 | 84.4 | 8,977 ± 1,622 |

regret of one CNN per action minus ours, per seed: 3,098, 1,772, 1,047, -841, -7 (mean 1,014 ± 1,344)
last-10k accuracy per seed, ours: 88.0, 88.3, 88.0, 88.2, 88.7
last-10k accuracy per seed, one CNN per action: 84.4, 89.6, 89.4, 89.5, 89.8