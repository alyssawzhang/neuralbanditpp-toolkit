# Diagnostics (1.5M rounds, NOT the reproduction)

## Stationary

![](figures/stationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against LinUCB (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Δ regret vs LinUCB (p) |
|---|---|---|---|---|---|---|---|---|
| Banditron | 3 | 556,059 ± 3,754 | 661,059 ± 3,754 | 838,941 ± 3,754 | 57.6 ± 4.9% | 0.429 ± 0.024 | n/a | +239,921 (p=0.000) |
| LinUCB | 3 | 316,138 ± 596 | 421,138 ± 596 | 1,078,862 ± 596 | 72.0 ± 0.4% | 0.279 ± 0.003 | 10,000 ± 0 | — |
| CTS | 3 | 317,160 ± 1,549 | 422,160 ± 1,549 | 1,077,840 ± 1,549 | 71.9 ± 0.4% | 0.279 ± 0.004 | 10,000 ± 0 | +1,022 (p=0.133) |
| NeuralBandit1 | 3 | 666,264 ± 65 | 771,264 ± 65 | 728,736 ± 65 | 48.7 ± 0.6% | 0.514 ± 0.011 | n/a | +350,126 (p=0.000) |
| NeuralBandit1+clip10 | 3 | 283,385 ± 4,101 | 388,385 ± 4,101 | 1,111,615 ± 4,101 | 77.0 ± 0.7% | 0.227 ± 0.007 | 19,317 ± 13,069 | -32,754 (p=0.001) |
| NeuralBandit1+eq1 | 3 | 275,834 ± 4,297 | 380,834 ± 4,297 | 1,119,166 ± 4,297 | 77.2 ± 0.6% | 0.225 ± 0.003 | 14,387 ± 2,998 | -40,305 (p=0.001) |
| NeuralBandit2 | 3 | 422,024 ± 37,536 | 527,024 ± 37,536 | 972,976 ± 37,536 | 67.1 ± 3.6% | 0.326 ± 0.033 | 273,046 ± 665,310 | +105,885 (p=0.007) |
| NeuralBandit2+clip10 | 3 | 285,428 ± 13,387 | 390,428 ± 13,387 | 1,109,572 ± 13,387 | 76.7 ± 0.6% | 0.228 ± 0.009 | 16,891 ± 11,287 | -30,710 (p=0.011) |
| NeuralBandit2+clip5 | 2 | 262,228 ± 11,016 | 367,228 ± 11,016 | 1,132,772 ± 11,016 | 78.3 ± 3.3% | 0.214 ± 0.048 | 13,816 ± 22,471 | — |
| NeuralBandit2+clip50 | 2 | 326,288 ± 37,725 | 431,288 ± 37,725 | 1,068,712 ± 37,725 | 73.8 ± 7.6% | 0.261 ± 0.010 | 31,369 ± 86,110 | — |
| NeuralBandit2+eq1 | 3 | 321,039 ± 9,884 | 426,039 ± 9,884 | 1,073,961 ± 9,884 | 72.5 ± 0.7% | 0.269 ± 0.010 | 15,701 ± 3,040 | +4,900 (p=0.181) |
| NeuralBandit3 | 3 | 786,637 ± 237,264 | 891,637 ± 237,264 | 608,363 ± 237,264 | 40.4 ± 15.4% | 0.594 ± 0.155 | n/a | +470,499 (p=0.013) |
| NeuralBandit3+clip10 | 3 | 705,989 ± 1,010,041 | 810,989 ± 1,010,041 | 689,011 ± 1,010,041 | 46.4 ± 73.8% | 0.542 ± 0.761 | 89,548 | +389,851 (p=0.239) |
| NeuralBandit3+clip10+acc | 3 | 686,611 ± 687,755 | 791,611 ± 687,755 | 708,389 ± 687,755 | 46.7 ± 53.9% | 0.533 ± 0.527 | 191,908 | +370,473 (p=0.146) |

## Nonstationary

![](figures/nonstationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against LinUCB (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Recovery after drift 1 | Recovery after drift 2 | Δ regret vs LinUCB (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| Banditron | 3 | 599,620 ± 24,386 | 704,620 ± 24,386 | 795,380 ± 24,386 | 56.3 ± 4.5% | 0.432 ± 0.048 | n/a | 104,134 ± 101,835 | 136,594 ± 108,144 | -80,348 (p=0.010) |
| LinUCB | 3 | 679,968 ± 58,339 | 784,968 ± 58,339 | 715,032 ± 58,339 | 59.8 ± 9.7% | 0.391 ± 0.094 | 10,000 ± 0 | never | 266,993 ± 345,758 | — |
| CTS | 3 | 698,811 ± 150,778 | 803,811 ± 150,778 | 696,189 ± 150,778 | 59.5 ± 27.3% | 0.383 ± 0.193 | 10,000 ± 0 | 413,895 | 394,485 ± 204,757 | +18,842 (p=0.607) |
| NeuralBandit1 | 3 | 952,395 ± 221 | 1,057,395 ± 221 | 442,605 ± 221 | 3.6 ± 0.1% | 0.962 ± 0.002 | n/a | never | never | +272,426 (p=0.002) |
| NeuralBandit1+clip10 | 3 | 533,852 ± 372,226 | 638,852 ± 372,226 | 861,148 ± 372,226 | 58.5 ± 30.8% | 0.403 ± 0.288 | 19,317 ± 13,069 | 220,920 | 80,308 ± 36,308 | -146,116 (p=0.208) |
| NeuralBandit2 | 3 | 487,045 ± 93,209 | 592,045 ± 93,209 | 907,955 ± 93,209 | 64.0 ± 6.3% | 0.349 ± 0.029 | 119,357 ± 374,439 | 115,055 ± 81,485 | 129,873 ± 140,546 | -192,924 (p=0.031) |
| NeuralBandit2+clip10 | 3 | 353,197 ± 29,152 | 458,197 ± 29,152 | 1,041,803 ± 29,152 | 71.8 ± 1.3% | 0.279 ± 0.023 | 16,891 ± 11,287 | 85,059 ± 83,869 | 78,339 ± 66,529 | -326,772 (p=0.003) |
| NeuralBandit3 | 3 | 1,088,665 ± 288,258 | 1,193,665 ± 288,258 | 306,335 ± 288,258 | 5.0 ± 4.5% | 0.950 ± 0.043 | n/a | never | 10,000 | +408,697 (p=0.037) |
| NeuralBandit3+clip10 | 3 | 755,497 ± 731,633 | 860,497 ± 731,633 | 639,503 ± 731,633 | 34.9 ± 72.7% | 0.650 ± 0.730 | 89,548 | 64,593 ± 693,670 | 95,335 | +75,529 (p=0.688) |

## Reproduction check (paper's Figure 1 claims)

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2 regret < LinUCB | **FAIL** | 422,024 vs 316,138 |
| S2 | NeuralBandit2 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **FAIL** | highest = NeuralBandit3 |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3 accuracy ≈ paper 73% | **FAIL** | ours 40.4% |
| S5 | NeuralBandit2 accuracy ≈ paper 76% | **FAIL** | ours 67.1% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit3 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N2 | NeuralBandit2 and NeuralBandit3 < Banditron | **FAIL** | NeuralBandit2 487,045, NeuralBandit3 1,088,665, Banditron 599,620 |
| N3 | NeuralBandit3 < NeuralBandit2 | **FAIL** | 1,088,665 vs 487,045 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | NeuralBandit2 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | NeuralBandit3 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

### Same checks with the `+clip10` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+clip10 regret < LinUCB | **PASS** | 285,428 vs 316,138 |
| S2 | NeuralBandit2+clip10 lowest regret | **PASS** | lowest = NeuralBandit2+clip10 |
| S3 | Banditron highest regret | **FAIL** | highest = NeuralBandit3+clip10 |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3+clip10 accuracy ≈ paper 73% | **FAIL** | ours 46.4% |
| S5 | NeuralBandit2+clip10 accuracy ≈ paper 76% | **PASS** | ours 76.7% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2+clip10 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit3+clip10 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N2 | NeuralBandit2+clip10 and NeuralBandit3+clip10 < Banditron | **FAIL** | NeuralBandit2+clip10 353,197, NeuralBandit3+clip10 755,497, Banditron 599,620 |
| N3 | NeuralBandit3+clip10 < NeuralBandit2+clip10 | **FAIL** | 755,497 vs 353,197 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | NeuralBandit2+clip10 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | NeuralBandit3+clip10 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

### Same checks with the `+clip5` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+clip5 regret < LinUCB | **PASS** | 262,228 vs 316,138 |
| S2 | NeuralBandit2+clip5 lowest regret | **PASS** | lowest = NeuralBandit2+clip5 |
| S3 | Banditron highest regret | **PASS** | highest = Banditron |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit2+clip5 accuracy ≈ paper 76% | **PASS** | ours 78.3% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2+clip5 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

### Same checks with the `+clip50` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+clip50 regret < LinUCB | **FAIL** | 326,288 vs 316,138 |
| S2 | NeuralBandit2+clip50 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **PASS** | highest = Banditron |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit2+clip50 accuracy ≈ paper 76% | **PASS** | ours 73.8% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2+clip50 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

### Same checks with the `+eq1` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+eq1 regret < LinUCB | **FAIL** | 321,039 vs 316,138 |
| S2 | NeuralBandit2+eq1 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **PASS** | highest = Banditron |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit2+eq1 accuracy ≈ paper 76% | **FAIL** | ours 72.5% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2+eq1 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

## Cost: inference, training, latency, memory

| Method | Inference µs/round | Training µs/round | Latency p50 µs | Latency p95 µs | Rounds/s | Parameters | Model memory KB | Peak alloc. KB |
|---|---|---|---|---|---|---|---|---|
| Banditron | 31 | 6 | 33 | 58 | 23,516 | 658 | 5 | 2 |
| LinUCB | 32 | 49 | 74 | 111 | 11,621 | 63,168 | 494 | 199 |
| CTS | 39 | 52 | 80 | 129 | 10,421 | 63,168 | 494 | 199 |
| NeuralBandit1 | 70 | 81 | 142 | 190 | 6,394 | 16,807 | 132 | 22 |
| NeuralBandit2 | 401 | 167 | 548 | 799 | 1,735 | 365,001 | 7,888 | 1,152 |
| NeuralBandit3 | 606 | 159 | 751 | 1,072 | 1,292 | 365,001 | 7,889 | 1,153 |
| NeuralBandit1+clip10 | 62 | 71 | 119 | 193 | 7,226 | 16,807 | 132 | 22 |
| NeuralBandit2+clip10 | 367 | 151 | 506 | 658 | 1,904 | 365,001 | 7,888 | 1,152 |
| NeuralBandit3+clip10 | 596 | 159 | 735 | 1,020 | 1,310 | 365,001 | 7,889 | 1,153 |
