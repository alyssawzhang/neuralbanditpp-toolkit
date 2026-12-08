# NeuralBandit++ — results report

## Stationary

![](figures/stationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against LinUCB (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Δ regret vs LinUCB (p) |
|---|---|---|---|---|---|---|---|---|
| Random | 3 | 1,967,764 ± 1,319 | 2,142,764 ± 1,319 | 357,236 ± 1,319 | 14.4 ± 0.1% | 0.855 ± 0.008 | n/a | +1,442,119 (p=0.000) |
| Banditron | 3 | 897,482 ± 4,301 | 1,072,482 ± 4,301 | 1,427,518 ± 4,301 | 58.7 ± 2.2% | 0.413 ± 0.049 | n/a | +371,838 (p=0.000) |
| LinUCB | 3 | 525,644 ± 1,304 | 700,644 ± 1,304 | 1,799,356 ± 1,304 | 72.0 ± 0.3% | 0.280 ± 0.015 | 10,000 ± 0 | — |
| CTS | 3 | 527,233 ± 1,216 | 702,233 ± 1,216 | 1,797,767 ± 1,216 | 71.9 ± 0.2% | 0.280 ± 0.017 | 10,000 ± 0 | +1,589 (p=0.103) |
| NeuralBandit2 | 3 | 614,593 ± 55,778 | 789,593 ± 55,778 | 1,710,407 ± 55,778 | 70.1 ± 2.6% | 0.297 ± 0.015 | 103,705 ± 203,723 | +88,948 (p=0.020) |
| NeuralBandit3 | 3 | 1,589,752 ± 1,398,018 | 1,764,752 ± 1,398,018 | 735,248 ± 1,398,018 | 29.5 ± 55.7% | 0.708 ± 0.555 | n/a | +1,064,108 (p=0.082) |

## Nonstationary

![](figures/nonstationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against LinUCB (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Recovery after drift 1 | Recovery after drift 2 | Recovery after drift 3 | Recovery after drift 4 | Δ regret vs LinUCB (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random | 3 | 1,968,037 ± 1,451 | 2,143,037 ± 1,451 | 356,963 ± 1,451 | 14.2 ± 0.1% | 0.858 ± 0.004 | n/a | 10,000 ± 0 | 10,000 ± 0 | 10,000 ± 0 | 10,000 ± 0 | +709,625 (p=0.002) |
| Banditron | 3 | 1,007,471 ± 22,759 | 1,182,471 ± 22,759 | 1,317,529 ± 22,759 | 56.7 ± 2.3% | 0.432 ± 0.040 | n/a | 104,134 ± 101,835 | 136,594 ± 108,144 | 86,715 ± 25,713 | 161,585 ± 392,562 | -250,941 (p=0.016) |
| LinUCB | 3 | 1,258,412 ± 147,929 | 1,433,412 ± 147,929 | 1,066,588 ± 147,929 | 53.6 ± 20.8% | 0.447 ± 0.238 | 10,000 ± 0 | never | 266,993 ± 345,758 | 300,176 ± 523,667 | never | — |
| CTS | 3 | 1,281,513 ± 132,492 | 1,456,513 ± 132,492 | 1,043,487 ± 132,492 | 48.4 ± 23.5% | 0.502 ± 0.253 | 10,000 ± 0 | 413,895 | 394,485 ± 204,757 | 263,039 ± 690,442 | 346,508 | +23,101 (p=0.755) |
| NeuralBandit2 | 3 | 773,054 ± 55,589 | 948,054 ± 55,589 | 1,551,946 ± 55,589 | 64.0 ± 3.9% | 0.353 ± 0.038 | 103,705 ± 203,723 | 319,125 ± 298,511 | 185,600 ± 319,984 | 92,544 ± 97,563 | 201,152 ± 137,819 | -485,358 (p=0.008) |
| NeuralBandit3 | 3 | 1,943,667 ± 308,064 | 2,118,667 ± 308,064 | 381,333 ± 308,064 | 4.2 ± 7.2% | 0.958 ± 0.068 | n/a | never | 56,646 ± 429,476 | 10,000 | never | +685,255 (p=0.004) |

## Reproduction check (paper's Figure 1 claims)

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2 regret < LinUCB | **FAIL** | 614,593 vs 525,644 |
| S2 | NeuralBandit2 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **FAIL** | highest = NeuralBandit3 |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 58.7% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3 accuracy ≈ paper 73% | **FAIL** | ours 29.5% |
| S5 | NeuralBandit2 accuracy ≈ paper 76% | **FAIL** | ours 70.1% |
| S6 | Random regret ≈ Figure 1 (~2,000k) | **PASS** | ours 1,968k |
| S6 | Banditron regret ≈ Figure 1 (~945k) | **PASS** | ours 897k |
| S6 | LinUCB regret ≈ Figure 1 (~545k) | **PASS** | ours 526k |
| S6 | CTS regret ≈ Figure 1 (~545k) | **PASS** | ours 527k |
| S6 | NeuralBandit2 regret ≈ Figure 1 (~460k) | **FAIL** | ours 615k |
| S6 | NeuralBandit3 regret ≈ Figure 1 (~545k) | **FAIL** | ours 1,590k |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 945,315, LinUCB 1,292,052, CTS 1,314,750 |
| N2 | NeuralBandit2 and NeuralBandit3 < Banditron | **FAIL** | NeuralBandit2 773,054, NeuralBandit3 1,943,667, Banditron 1,007,471 |
| N3 | NeuralBandit3 < NeuralBandit2 | **FAIL** | 1,943,667 vs 773,054 |
| N4 | Random regret ≈ Figure 1 (~1,970k) | **PASS** | ours 1,968k |
| N4 | Banditron regret ≈ Figure 1 (~1,070k) | **PASS** | ours 1,007k |
| N4 | LinUCB regret ≈ Figure 1 (~1,490k) | **FAIL** | ours 1,258k |
| N4 | CTS regret ≈ Figure 1 (~1,570k) | **FAIL** | ours 1,282k |
| N4 | NeuralBandit2 regret ≈ Figure 1 (~765k) | **PASS** | ours 773k |
| N4 | NeuralBandit3 regret ≈ Figure 1 (~665k) | **FAIL** | ours 1,944k |

## Cost: inference, training, latency, memory

| Method | Inference µs/round | Training µs/round | Latency p50 µs | Latency p95 µs | Rounds/s | Parameters | Model memory KB | Peak alloc. KB |
|---|---|---|---|---|---|---|---|---|
| Random | 5 | 2 | 6 | 7 | 83,306 | 0 | 0 | 1 |
| Banditron | 32 | 13 | 43 | 52 | 19,921 | 658 | 5 | 4 |
| LinUCB | 28 | 46 | 73 | 77 | 12,641 | 63,168 | 494 | 199 |
| CTS | 32 | 46 | 78 | 82 | 12,051 | 63,168 | 494 | 199 |
| NeuralBandit2 | 287 | 105 | 386 | 444 | 2,515 | 361,095 | 7,888 | 1,152 |
| NeuralBandit3 | 456 | 103 | 550 | 637 | 1,773 | 361,095 | 7,889 | 1,153 |
