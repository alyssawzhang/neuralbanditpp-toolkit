# NeuralBandit++ — results report

## Stationary

![](figures/stationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against NeuralBandit3+clip10+full (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Δ regret vs NeuralBandit3+clip10+full (p) |
|---|---|---|---|---|---|---|---|---|
| Random | 10 | 1,967,901 ± 338 | 2,142,901 ± 338 | 357,099 ± 338 | 14.3 ± 0.1% | 0.859 ± 0.002 | n/a | +1,600,917 (p=0.000) |
| Banditron | 10 | 890,395 ± 12,275 | 1,065,395 ± 12,275 | 1,434,605 ± 12,275 | 58.6 ± 1.2% | 0.405 ± 0.021 | 1,506,454 | +523,411 (p=0.000) |
| LinUCB | 10 | 527,281 ± 1,079 | 702,281 ± 1,079 | 1,797,719 ± 1,079 | 71.9 ± 0.1% | 0.281 ± 0.003 | 10,000 ± 0 | +160,296 (p=0.000) |
| CTS | 10 | 527,619 ± 829 | 702,619 ± 829 | 1,797,381 ± 829 | 71.9 ± 0.1% | 0.281 ± 0.003 | 10,000 ± 0 | +160,634 (p=0.000) |
| NeuralBandit2 | 10 | 611,813 ± 18,012 | 786,813 ± 18,012 | 1,713,187 ± 18,012 | 69.9 ± 1.0% | 0.300 ± 0.009 | 88,852 ± 31,612 | +244,829 (p=0.000) |
| NeuralBandit2+clip10 | 10 | 438,365 ± 5,314 | 613,365 ± 5,314 | 1,886,635 ± 5,314 | 77.9 ± 0.5% | 0.222 ± 0.007 | 14,854 ± 3,052 | +71,380 (p=0.000) |
| NeuralBandit3 | 3 | 1,589,752 ± 1,398,018 | 1,764,752 ± 1,398,018 | 735,248 ± 1,398,018 | 29.5 ± 55.7% | 0.708 ± 0.555 | n/a | — |
| NeuralBandit3+clip10 | 3 | 1,597,705 ± 1,230,613 | 1,772,705 ± 1,230,613 | 727,295 ± 1,230,613 | 14.1 ± 20.9% | 0.865 ± 0.198 | 93,830 ± 726,801 | — |
| NeuralBandit3+clip10+full | 10 | 366,984 ± 8,312 | 541,984 ± 8,312 | 1,958,016 ± 8,312 | 81.0 ± 0.4% | 0.190 ± 0.005 | 13,396 ± 628 | — |
| Abl-BCE-FixedGamma | 10 | 412,477 ± 2,722 | 587,477 ± 2,722 | 1,912,523 ± 2,722 | 78.3 ± 0.1% | 0.217 ± 0.002 | 16,119 ± 2,941 | +45,493 (p=0.000) |
| Abl-BCE-NoDropout | 10 | 400,567 ± 2,454 | 575,567 ± 2,454 | 1,924,433 ± 2,454 | 78.7 ± 0.2% | 0.213 ± 0.004 | 15,175 ± 2,819 | +33,583 (p=0.000) |
| MCDropoutTS-Tuned | 10 | 366,816 ± 1,161 | 541,816 ± 1,161 | 1,958,184 ± 1,161 | 80.4 ± 0.1% | 0.197 ± 0.003 | 11,213 ± 500 | -168 (p=0.961) |
| MCDropoutTS-Tuned-BCE | 10 | 423,141 ± 1,376 | 598,141 ± 1,376 | 1,901,859 ± 1,376 | 77.8 ± 0.1% | 0.223 ± 0.002 | 15,880 ± 1,953 | +56,156 (p=0.000) |

## Nonstationary

![](figures/nonstationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against NeuralBandit3+clip10+full (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Recovery after drift 1 | Recovery after drift 2 | Recovery after drift 3 | Recovery after drift 4 | Δ regret vs NeuralBandit3+clip10+full (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random | 10 | 1,967,767 ± 321 | 2,142,767 ± 321 | 357,233 ± 321 | 14.3 ± 0.1% | 0.855 ± 0.002 | n/a | 10,000 ± 0 | 10,000 ± 0 | 10,000 ± 0 | 10,000 ± 0 | +1,400,156 (p=0.000) |
| Banditron | 10 | 997,929 ± 9,298 | 1,172,929 ± 9,298 | 1,327,071 ± 9,298 | 55.9 ± 1.2% | 0.438 ± 0.016 | n/a | 102,163 ± 26,766 | 144,757 ± 31,802 | 117,901 ± 43,566 | 119,821 ± 63,469 | +430,318 (p=0.000) |
| LinUCB | 10 | 1,289,106 ± 38,969 | 1,464,106 ± 38,969 | 1,035,894 ± 38,969 | 52.7 ± 5.1% | 0.445 ± 0.057 | 10,000 ± 0 | never | 301,788 ± 117,088 | 194,710 ± 137,737 | 209,182 ± 176,989 | +721,495 (p=0.000) |
| CTS | 10 | 1,292,987 ± 33,849 | 1,467,987 ± 33,849 | 1,032,013 ± 33,849 | 49.0 ± 5.3% | 0.490 ± 0.056 | 10,000 ± 0 | 413,895 | 368,961 ± 63,835 | 301,275 ± 80,126 | 400,386 ± 180,239 | +725,376 (p=0.000) |
| NeuralBandit2 | 10 | 772,908 ± 11,191 | 947,908 ± 11,191 | 1,552,092 ± 11,191 | 64.8 ± 1.2% | 0.345 ± 0.011 | 88,852 ± 31,612 | 241,470 ± 79,845 | 156,462 ± 63,376 | 177,238 ± 87,686 | 171,511 ± 52,231 | +205,297 (p=0.000) |
| NeuralBandit2+clip10 | 10 | 578,560 ± 10,555 | 753,560 ± 10,555 | 1,746,440 ± 10,555 | 68.3 ± 0.6% | 0.315 ± 0.006 | 14,854 ± 3,052 | 70,048 ± 23,107 | 83,602 ± 19,342 | 71,733 ± 8,191 | 363,959 ± 81,050 | +10,949 (p=0.288) |
| NeuralBandit3 | 3 | 1,943,667 ± 308,064 | 2,118,667 ± 308,064 | 381,333 ± 308,064 | 4.2 ± 7.2% | 0.958 ± 0.068 | n/a | never | 56,646 ± 429,476 | 10,000 | never | — |
| NeuralBandit3+clip10 | 3 | 1,650,767 ± 1,333,543 | 1,825,767 ± 1,333,543 | 674,233 ± 1,333,543 | 34.2 ± 61.3% | 0.658 ± 0.616 | 93,830 ± 726,801 | 205,722 | 145,950 | 10,000 | 10,000 ± 0 | — |
| NeuralBandit3+clip10+full | 10 | 567,611 ± 18,948 | 742,611 ± 18,948 | 1,757,389 ± 18,948 | 70.8 ± 0.8% | 0.288 ± 0.010 | 13,396 ± 628 | 117,253 ± 30,272 | 145,071 ± 18,087 | 137,945 ± 45,134 | 329,308 ± 70,229 | — |
| Abl-BCE-FixedGamma | 10 | 504,273 ± 2,175 | 679,272 ± 2,175 | 1,820,728 ± 2,175 | 74.5 ± 0.2% | 0.253 ± 0.003 | 16,119 ± 2,941 | 59,003 ± 8,913 | 68,765 ± 17,969 | 65,856 ± 7,648 | 69,008 ± 20,061 | -63,338 (p=0.000) |
| Abl-BCE-NoDropout | 10 | 495,215 ± 3,209 | 670,215 ± 3,209 | 1,829,785 ± 3,209 | 75.0 ± 0.3% | 0.247 ± 0.004 | 15,175 ± 2,819 | 55,991 ± 9,068 | 71,419 ± 17,888 | 73,349 ± 18,388 | 66,792 ± 11,378 | -72,396 (p=0.000) |
| MCDropoutTS-Tuned | 10 | 669,871 ± 83,522 | 844,871 ± 83,522 | 1,655,129 ± 83,522 | 68.0 ± 6.2% | 0.316 ± 0.064 | 11,213 ± 500 | 107,312 ± 21,561 | 214,296 ± 89,779 | 237,840 ± 118,962 | 255,003 ± 124,711 | +102,260 (p=0.012) |
| MCDropoutTS-Tuned-BCE | 10 | 516,773 ± 1,474 | 691,773 ± 1,474 | 1,808,227 ± 1,474 | 73.9 ± 0.2% | 0.259 ± 0.004 | 15,880 ± 1,953 | 55,958 ± 7,913 | 61,908 ± 10,250 | 68,304 ± 9,397 | 64,713 ± 5,465 | -50,838 (p=0.000) |

## Reproduction check (paper's Figure 1 claims)

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2 regret < LinUCB | **FAIL** | 611,813 vs 527,281 |
| S2 | NeuralBandit2 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **FAIL** | highest = NeuralBandit3 |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 71.9% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 58.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 71.9% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3 accuracy ≈ paper 73% | **FAIL** | ours 29.5% |
| S5 | NeuralBandit2 accuracy ≈ paper 76% | **FAIL** | ours 69.9% |
| S6 | Random regret ≈ Figure 1 (~2,000k) | **PASS** | ours 1,968k |
| S6 | Banditron regret ≈ Figure 1 (~945k) | **PASS** | ours 890k |
| S6 | LinUCB regret ≈ Figure 1 (~545k) | **PASS** | ours 527k |
| S6 | CTS regret ≈ Figure 1 (~545k) | **PASS** | ours 528k |
| S6 | NeuralBandit2 regret ≈ Figure 1 (~460k) | **FAIL** | ours 612k |
| S6 | NeuralBandit3 regret ≈ Figure 1 (~545k) | **FAIL** | ours 1,590k |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 940,053, LinUCB 1,322,588, CTS 1,326,290 |
| N2 | NeuralBandit2 and NeuralBandit3 < Banditron | **FAIL** | NeuralBandit2 772,908, NeuralBandit3 1,943,667, Banditron 997,929 |
| N3 | NeuralBandit3 < NeuralBandit2 | **FAIL** | 1,943,667 vs 772,908 |
| N4 | Random regret ≈ Figure 1 (~1,970k) | **PASS** | ours 1,968k |
| N4 | Banditron regret ≈ Figure 1 (~1,070k) | **PASS** | ours 998k |
| N4 | LinUCB regret ≈ Figure 1 (~1,490k) | **PASS** | ours 1,289k |
| N4 | CTS regret ≈ Figure 1 (~1,570k) | **FAIL** | ours 1,293k |
| N4 | NeuralBandit2 regret ≈ Figure 1 (~765k) | **PASS** | ours 773k |
| N4 | NeuralBandit3 regret ≈ Figure 1 (~665k) | **FAIL** | ours 1,944k |

### Same checks with the `+clip10` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+clip10 regret < LinUCB | **PASS** | 438,365 vs 527,281 |
| S2 | NeuralBandit2+clip10 lowest regret | **PASS** | lowest = NeuralBandit2+clip10 |
| S3 | Banditron highest regret | **FAIL** | highest = NeuralBandit3+clip10 |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 71.9% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 58.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 71.9% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3+clip10 accuracy ≈ paper 73% | **FAIL** | ours 14.1% |
| S5 | NeuralBandit2+clip10 accuracy ≈ paper 76% | **PASS** | ours 77.9% |
| S6 | Random regret ≈ Figure 1 (~2,000k) | **PASS** | ours 1,968k |
| S6 | Banditron regret ≈ Figure 1 (~945k) | **PASS** | ours 890k |
| S6 | LinUCB regret ≈ Figure 1 (~545k) | **PASS** | ours 527k |
| S6 | CTS regret ≈ Figure 1 (~545k) | **PASS** | ours 528k |
| S6 | NeuralBandit2+clip10 regret ≈ Figure 1 (~460k) | **PASS** | ours 438k |
| S6 | NeuralBandit3+clip10 regret ≈ Figure 1 (~545k) | **FAIL** | ours 1,598k |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 940,053, LinUCB 1,322,588, CTS 1,326,290 |
| N2 | NeuralBandit2+clip10 and NeuralBandit3+clip10 < Banditron | **FAIL** | NeuralBandit2+clip10 578,560, NeuralBandit3+clip10 1,650,767, Banditron 997,929 |
| N3 | NeuralBandit3+clip10 < NeuralBandit2+clip10 | **FAIL** | 1,650,767 vs 578,560 |
| N4 | Random regret ≈ Figure 1 (~1,970k) | **PASS** | ours 1,968k |
| N4 | Banditron regret ≈ Figure 1 (~1,070k) | **PASS** | ours 998k |
| N4 | LinUCB regret ≈ Figure 1 (~1,490k) | **PASS** | ours 1,289k |
| N4 | CTS regret ≈ Figure 1 (~1,570k) | **FAIL** | ours 1,293k |
| N4 | NeuralBandit2+clip10 regret ≈ Figure 1 (~765k) | **FAIL** | ours 579k |
| N4 | NeuralBandit3+clip10 regret ≈ Figure 1 (~665k) | **FAIL** | ours 1,651k |

### Same checks with NeuralBandit2`+clip10` and NeuralBandit3`+clip10+full`

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+clip10 regret < LinUCB | **PASS** | 438,365 vs 527,281 |
| S2 | NeuralBandit2+clip10 lowest regret | **FAIL** | lowest = NeuralBandit3+clip10+full |
| S3 | Banditron highest regret | **PASS** | highest = Banditron |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 71.9% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 58.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 71.9% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3+clip10+full accuracy ≈ paper 73% | **FAIL** | ours 81.0% |
| S5 | NeuralBandit2+clip10 accuracy ≈ paper 76% | **PASS** | ours 77.9% |
| S6 | Random regret ≈ Figure 1 (~2,000k) | **PASS** | ours 1,968k |
| S6 | Banditron regret ≈ Figure 1 (~945k) | **PASS** | ours 890k |
| S6 | LinUCB regret ≈ Figure 1 (~545k) | **PASS** | ours 527k |
| S6 | CTS regret ≈ Figure 1 (~545k) | **PASS** | ours 528k |
| S6 | NeuralBandit2+clip10 regret ≈ Figure 1 (~460k) | **PASS** | ours 438k |
| S6 | NeuralBandit3+clip10+full regret ≈ Figure 1 (~545k) | **FAIL** | ours 367k |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 940,053, LinUCB 1,322,588, CTS 1,326,290 |
| N2 | NeuralBandit2+clip10 and NeuralBandit3+clip10+full < Banditron | **PASS** | NeuralBandit2+clip10 578,560, NeuralBandit3+clip10+full 567,611, Banditron 997,929 |
| N3 | NeuralBandit3+clip10+full < NeuralBandit2+clip10 | **PASS** | 567,611 vs 578,560 |
| N4 | Random regret ≈ Figure 1 (~1,970k) | **PASS** | ours 1,968k |
| N4 | Banditron regret ≈ Figure 1 (~1,070k) | **PASS** | ours 998k |
| N4 | LinUCB regret ≈ Figure 1 (~1,490k) | **PASS** | ours 1,289k |
| N4 | CTS regret ≈ Figure 1 (~1,570k) | **FAIL** | ours 1,293k |
| N4 | NeuralBandit2+clip10 regret ≈ Figure 1 (~765k) | **FAIL** | ours 579k |
| N4 | NeuralBandit3+clip10+full regret ≈ Figure 1 (~665k) | **PASS** | ours 568k |

## Cost: inference, training, latency, memory

| Method | Inference µs/round | Training µs/round | Latency p50 µs | Latency p95 µs | Rounds/s | Parameters | Model memory KB | Peak alloc. KB |
|---|---|---|---|---|---|---|---|---|
| MCDropoutTS-Tuned | 189 | 72 | 254 | 281 | 3,741 | 33,250 | 260 | 146 |
| MCDropoutTS-Tuned-BCE | 183 | 68 | 247 | 269 | 3,896 | 33,250 | 260 | 146 |
| NeuralBandit3+clip10+full | 454 | 112 | 539 | 652 | 1,752 | 361,095 | 7,889 | 1,153 |
| Abl-BCE-FixedGamma | 173 | 66 | 236 | 255 | 4,086 | 33,250 | 260 | 146 |
| Abl-BCE-NoDropout | 178 | 64 | 240 | 253 | 4,035 | 33,250 | 260 | 146 |
| Random | 5 | 2 | 6 | 7 | 83,306 | 0 | 0 | 1 |
| Banditron | 32 | 13 | 43 | 52 | 19,921 | 658 | 5 | 4 |
| LinUCB | 28 | 46 | 73 | 77 | 12,641 | 63,168 | 494 | 199 |
| CTS | 32 | 46 | 78 | 82 | 12,051 | 63,168 | 494 | 199 |
| NeuralBandit2 | 287 | 105 | 386 | 444 | 2,515 | 361,095 | 7,888 | 1,152 |
| NeuralBandit3 | 456 | 103 | 550 | 637 | 1,773 | 361,095 | 7,889 | 1,153 |
