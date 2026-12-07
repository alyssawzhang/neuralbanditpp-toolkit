"""
evaluation/metrics.py - Every number used to judge the methods, in three parts.

PART 1 - PERFORMANCE METRICS, computed from saved rewards

Input everywhere: R, an array (runs x T) of 0/1 rewards, one row per run.
Saving raw rewards means any metric can be added later without rerunning.

  cumulative_reward    running total of rewards                (higher = better)
  cumulative_regret    running total of (reference - reward)   (lower = better)
                       reference = 0.93 reproduces the paper's Figure 1
                       (an offline classifier that is right 93% of the time)
  instantaneous_regret regret per round, smoothed over a moving window
                       = 1 - moving accuracy                    (lower = better)
  final_accuracy       accuracy over the last 100,000 rounds - the
                       "% of classification" the paper quotes
  adaptation_times     rounds after each drift until moving accuracy is back
                       to 95% of its predrift level             (lower = faster)
  rounds_to_target     sample efficiency: rounds until moving accuracy first
                       reaches a target                         (lower = better)
  regret_between       regret accumulated in a time slice, eg after a drift

PART 2 - STATISTICS: is a difference real, or just luck?

Each method is run several times (different random start position and
random seed).  Run i of every method uses the same start position, so runs
are naturally paired: run 3 of LinUCB and run 3 of NeuralBandit2 saw exactly
the same data in the same order.  A paired test removes the luck of which
part of the data did this run start in, so it detects real differences
with fewer runs.

  mean_ci(x)          mean and 95% confidence interval (t dist)
  paired_test(a, b)   paired t test on per run values; returns mean
                      difference, its 95% CI and the p value.
                      p < 0.05 -> conventionally significant.
                      With only 3 runs, treat p values as rough guidance.

PART 3 - COST: how expensive is each method to run?

Inference/training cost, memory and latency.
These are measured separately from the long experiments, on a short run,
so timing code never slows down or disturbs the main results.

For each algorithm we play steps rounds (after a warm-up) and time every
call with time.perf_counter_ns():

  select_us_mean    average time to choose an action  (inference cost)
  update_us_mean    average time to learn from a reward (training cost)
  latency_p50_us,   median and 95th percentile time of one decision
  latency_p95_us    (choose + learn): what a live system would feel
  rounds_per_sec    throughput
  n_params          number of learned numbers in the model
  state_kb          memory held by the model's arrays
  peak_kb           peak extra memory allocated during the timed run
                    (from Python's tracemalloc)

Timings depend on the computer; compare methods measured on the same
machine in the same session.
"""

import time
import tracemalloc

import numpy as np
from scipy import stats


# PART 1 - performance metrics

PAPER_REFERENCE = 0.93


def moving_avg(r, w):
    """Mean of r[i : i+w] for every i (fast, via cumulative sums)."""
    c = np.cumsum(np.insert(np.asarray(r, dtype=float), 0, 0.0))
    return (c[w:] - c[:-w]) / w


def cumulative_reward(R):
    return np.cumsum(R, axis=1, dtype=np.float64)


def cumulative_regret(R, reference=PAPER_REFERENCE):
    return np.cumsum(reference - R, axis=1, dtype=np.float64)   # float64, 1.5M-term sums


def instantaneous_regret(R, window=10_000):
    return np.stack([1.0 - moving_avg(r, window) for r in R])


def final_accuracy(R, last=100_000):
    return R[:, -last:].mean(axis=1)


def regret_between(R, start, end=None, reference=1.0):
    return (reference - R[:, start:end]).sum(axis=1)


def adaptation_times(r, drift_every, window=10_000, pre=50_000, frac=0.95):
    """For one run. Returns a list, one entry per drift (NaN = never recovered)."""
    ma = moving_avg(r, window)
    out = []
    for d in range(drift_every, len(r), drift_every):
        level = r[d - pre:d].mean()
        seg = ma[d:min(d + drift_every - window, len(ma))]
        hit = np.flatnonzero(seg >= frac * level)
        out.append(float(hit[0] + window) if len(hit) else np.nan)
    return out


def rounds_to_target(r, target, window=10_000, horizon=None):
    """For one run. First round at which the moving accuracy reaches target
    (searching only the first horizon rounds, eg before the first drift)."""
    ma = moving_avg(r[:horizon], window)
    hit = np.flatnonzero(ma >= target)
    return float(hit[0] + window) if len(hit) else np.nan


# PART 2 - statistics

def mean_ci(x, conf=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), np.nan
    half = stats.t.ppf((1 + conf) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(half)


def paired_test(a, b, conf=0.95):
    """Compare per run values a vs b (same length, same run order)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    mean, half = mean_ci(d, conf)
    p = float(stats.ttest_rel(a, b).pvalue) if len(d) > 1 and d.std() > 0 else np.nan
    return dict(mean_diff=mean, ci_half=half, p_value=p)


def fmt(mean, half, digits=0):
    if np.isnan(mean):
        return "n/a"
    if np.isnan(half):
        return f"{mean:,.{digits}f}"
    return f"{mean:,.{digits}f} ± {half:,.{digits}f}"

# PART 3 - cost (time, latency, memory)

def _state_bytes(obj, seen=None):
    """Total size of all numpy arrays reachable from an object."""
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    total = 0
    if isinstance(obj, (list, tuple)):
        for v in obj:
            total += _state_bytes(v, seen)
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            if k.startswith("_") or k == "rng": # skip caches and the RNG
                continue
            total += _state_bytes(v, seen)
    return total


def measure(algo, stream, steps=20_000, warmup=2_000):
    for t in range(warmup):
        x = stream.context(t)
        a = algo.select(x)
        algo.update(x, a, int(a == stream.correct_action(t)))
    sel = np.empty(steps)
    upd = np.empty(steps)
    tracemalloc.start()
    t0 = time.perf_counter()
    for i in range(steps):
        t = warmup + i
        x = stream.context(t)
        c0 = time.perf_counter_ns()
        a = algo.select(x)
        c1 = time.perf_counter_ns()
        algo.update(x, a, int(a == stream.correct_action(t)))
        c2 = time.perf_counter_ns()
        sel[i], upd[i] = c1 - c0, c2 - c1
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    lat = (sel + upd) / 1e3
    return dict(
        select_us_mean=sel.mean() / 1e3,
        update_us_mean=upd.mean() / 1e3,
        latency_p50_us=float(np.percentile(lat, 50)),
        latency_p95_us=float(np.percentile(lat, 95)),
        rounds_per_sec=steps / wall,
        n_params=int(algo.n_params()) if hasattr(algo, "n_params") else -1,
        state_kb=_state_bytes(algo) / 1024,
        peak_kb=peak / 1024,
    )
