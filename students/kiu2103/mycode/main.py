"""
main.py -- Three commands:

  python main.py run     plays methods on the data stream, saves every reward
  python main.py cost    measures speed, latency and memory of each method
  python main.py report  turns a results folder into figures + REPORT.md

Results are organised by part of the project, each folder self-contained:
  results/reproduction/   the paper-faithful reproduction (frozen: git tag reproduction-v1)
  results/diagnostics/    1.5M-round experiments explaining why NeuralBandit freezes
  results/improvement/    the MC-dropout improvement and its ablations
each with raw/ (rewards), cost.csv, figures/ and REPORT.md.

Examples
  # code check on fake data (about a minute; the numbers mean nothing)
  python main.py run --synthetic --steps 50000 --runs 2 --out results/test
  python main.py report --results results/test --prefix synthetic_

  # the reproduction (paper protocol: Figure 1's six methods, 2.5M rounds).
  # Without --data the dataset is downloaded from UCI (ucimlrepo, id=31).
  python main.py run --data covtype.data.gz --runs 10 --out results/reproduction
  python main.py run --data covtype.data.gz --runs 10 --out results/reproduction --nonstationary
  python main.py cost --data covtype.data.gz --out results/reproduction
  python main.py report --results results/reproduction

  # the improvement, compared against the reproduction's runs (same seeds)
  python main.py run --data covtype.data.gz --runs 10 --out results/improvement --algos IMPROVEMENT
  python main.py run --data covtype.data.gz --runs 10 --out results/improvement --algos IMPROVEMENT --nonstationary
  python main.py cost --data covtype.data.gz --out results/improvement --algos IMPROVEMENT
  python main.py report --results results/improvement results/reproduction --improvement

HOW A RUN WORKS
For each (method, run): a stream starts at a random row (seed = run number, so
run i of every method sees the same data in the same order -> paired runs);
then T rounds of  context -> select -> reward (1 if right) -> update.  The 0/1
reward of every round is saved as  <out>/raw/<setting>__<method>.npz
(a runs x T array).  Saving raw rewards means any metric can be computed later
without re-running.  Runs are spread over CPU cores.

ADDING A METHOD
Give it select(x_idx) and update(x_idx, arm, reward), then add it to REGISTRY
below (or, for a version of the MC-dropout method, to VARIANTS in
algorithms/mc_dropout_bandit.py).
"""

import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

from data.covertype import load_covertype, make_synthetic, N_FEATURES, N_ACTIONS
from nonstationary.stream import BanditStream
from algorithms.baselines import RandomPolicy, Banditron, LinUCB, CTS
from algorithms.neural_bandit import NeuralBandit1, NeuralBandit2, NeuralBandit3
from algorithms.mc_dropout_bandit import MCDropoutBandit, VARIANTS
from evaluation.metrics import measure
from evaluation.report import build_report

# the methods
REGISTRY = { # reproduction
    "Random": RandomPolicy,
    "Banditron": Banditron,
    "LinUCB": LinUCB,
    "CTS": CTS,
    "NeuralBandit1": NeuralBandit1,
    "NeuralBandit2": NeuralBandit2,
    "NeuralBandit3": NeuralBandit3,
}
PAPER_METHODS = ["Random", "Banditron", "LinUCB", "CTS", "NeuralBandit2", "NeuralBandit3"]  # Figure 1
IMPROVEMENT_METHODS = list(VARIANTS) # MCDropoutTS + its ablations


def build(name, rng, settings):
    if name in VARIANTS: # improvement
        return MCDropoutBandit(N_ACTIONS, N_FEATURES, rng, **VARIANTS[name])
    return REGISTRY[name](N_ACTIONS, N_FEATURES, rng, **algo_kwargs(name, settings))


def algo_kwargs(name, a):
    """Settings for the reproduction's methods. gamma and gamma_model are the
    paper's; LinUCB's alpha, CTS's v, Banditron's gamma and NB1's size are my arb estimations."""
    if name == "Banditron":
        return dict(gamma=a.gamma_banditron)
    if name == "LinUCB":
        return dict(alpha=a.alpha)
    if name == "CTS":
        return dict(v=a.v)
    nn = dict(gamma=a.gamma, clip_iw=a.clip_iw, update_rule=a.update_rule, use_bias=a.use_bias)
    if name == "NeuralBandit1":
        return dict(nn, hidden=a.nb1_hidden, lr=a.nb1_lr)
    if name == "NeuralBandit2":
        return dict(nn, gamma_model=a.gamma_model)
    if name == "NeuralBandit3":
        return dict(nn, gamma_model=a.gamma_model, exp3_reward=a.nb3_exp3_reward)
    return {}


def expand(algos):
    """Shortcuts: PAPER = Figure 1's six methods, IMPROVEMENT = MC dropout + ablations."""
    out = []
    for a in algos:
        out += {"PAPER": PAPER_METHODS, "IMPROVEMENT": IMPROVEMENT_METHODS}.get(a, [a])
    return out


def get_data(a):
    return make_synthetic() if a.synthetic else load_covertype(a.data)


# main.py run
_DATA = None


def _init_worker(a):
    global _DATA
    _DATA = get_data(a)


def _run_one(job):
    name, run, a = job
    X_idx, y = _DATA
    stream = BanditStream(X_idx, y, N_ACTIONS, a.nonstationary, a.drift_every, seed=run)
    algo = build(name, np.random.default_rng(1000 + run), a)
    rewards = np.zeros(a.steps, dtype=np.uint8)
    t0 = time.time()
    for t in range(a.steps):
        x = stream.context(t)
        arm = algo.select(x)
        r = 1 if arm == stream.correct_action(t) else 0
        algo.update(x, arm, r)
        rewards[t] = r
    print(f"  {name:17s} run {run}: acc={rewards.mean():.3f} "
          f"last-100k={rewards[-100_000:].mean():.3f} ({time.time()-t0:.0f}s)", flush=True)
    return name, run, rewards


def cmd_run(a):
    algos = expand(a.algos)
    setting = ("synthetic_" if a.synthetic else "") + ("nonstationary" if a.nonstationary else "stationary")
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)
    if not a.synthetic:
        load_covertype(a.data) # build the cache once, before forking
    jobs = [(n, r, a) for n in algos for r in range(a.runs)]
    print(f"{len(jobs)} jobs x {a.steps:,} rounds  [{setting}]")
    results = {n: [None] * a.runs for n in algos}
    with Pool(a.workers, initializer=_init_worker, initargs=(a,)) as pool:
        for name, run, rew in pool.imap_unordered(_run_one, jobs):
            results[name][run] = rew
    for name, runs in results.items():
        label = name + (f"+{a.tag}" if a.tag else "")
        path = os.path.join(raw, f"{setting}__{label}.npz")
        np.savez_compressed(path, rewards=np.stack(runs),
                            drift_every=a.drift_every if a.nonstationary else 0)
        print("saved", path)


# main.py cost
def cmd_cost(a):
    """Times each method alone on a short run; see PART 3 of evaluation/metrics.py."""
    X_idx, y = get_data(a)
    path = os.path.join(a.out, "cost.csv")
    rows = []
    if os.path.exists(path):# keep rows for other methods
        with open(path) as fh:
            rows = list(csv.DictReader(fh))
    for name in expand(a.algos):
        label = name + (f"+{a.tag}" if a.tag else "")
        algo = build(name, np.random.default_rng(0), a)
        res = measure(algo, BanditStream(X_idx, y, N_ACTIONS, seed=0), steps=a.cost_steps)
        print(f"{label:22s} " + "  ".join(f"{k}={v:,.1f}" for k, v in res.items()))
        rows = [r for r in rows if r["algorithm"] != label] + [dict(algorithm=label, **res)]
    os.makedirs(a.out, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


# main.py report
def cmd_report(a):
    if a.improvement: # preset for the improvement's report
        build_report(a.results, title="MC-dropout improvement vs. the reproduced NeuralBandit",
                     baseline="NeuralBandit2", checks=False, prefix=a.prefix, target=a.target,
                     plot=["Banditron", "LinUCB", "NeuralBandit2", "MCDropoutTS",
                           "Abl-FixedGamma", "Abl-AdaptiveGamma"])
    else:
        build_report(a.results, title=a.title, baseline=a.baseline, plot=a.plot,
                     checks=not a.no_checks, prefix=a.prefix, target=a.target)


#  arguments
def main():
    p = argparse.ArgumentParser(description="NeuralBandit++: reproduction and improvement")
    sub = p.add_subparsers(dest="command", required=True)

    # shared by `run` and `cost`
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", default=None, help="local covtype.data(.gz) or CSV copy; default: download from UCI with ucimlrepo")
    common.add_argument("--synthetic", action="store_true", help="fake data, for testing the code only")
    common.add_argument("--algos", nargs="+", default=["PAPER"],
                        help="method names, or PAPER (Figure 1's six) / IMPROVEMENT (MC dropout + ablations)")
    common.add_argument("--out", default="results/reproduction", help="results folder")
    common.add_argument("--tag", default="", help='label a variant, e.g. "clip10" -> NeuralBandit2+clip10')
    g = common.add_argument_group("paper settings")
    g.add_argument("--gamma", type=float, default=0.005)
    g.add_argument("--gamma_model", type=float, default=0.1)
    g = common.add_argument_group("baseline settings (not in the paper; our choices)")
    g.add_argument("--gamma_banditron", type=float, default=0.005)
    g.add_argument("--alpha", type=float, default=0.2, help="LinUCB")
    g.add_argument("--v", type=float, default=0.1, help="CTS")
    g.add_argument("--nb1_hidden", type=int, default=25)
    g.add_argument("--nb1_lr", type=float, default=0.1)
    g = common.add_argument_group("diagnostic switches (NOT in the paper)")
    g.add_argument("--clip_iw", type=float, default=None, help="cap the importance weight 1/P")
    g.add_argument("--use_bias", action="store_true", help="add bias terms to the networks")
    g.add_argument("--update_rule", default="played", choices=["played", "greedy_only"],
                   help="greedy_only = eq. (1)'s printed indicator taken literally")
    g.add_argument("--nb3_exp3_reward", default="reward", choices=["reward", "accuracy", "full"],
                   help="full = the NeuralBandit3 fix: score all 15 models of the played action")

    r = sub.add_parser("run", parents=[common], help="play methods and save rewards")
    r.add_argument("--steps", type=int, default=2_500_000, help="paper's Figure 1: 2.5M rounds")
    r.add_argument("--runs", type=int, default=10)
    r.add_argument("--nonstationary", action="store_true", help="classes rotate every --drift_every rounds")
    r.add_argument("--drift_every", type=int, default=500_000)
    r.add_argument("--workers", type=int, default=os.cpu_count())
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("cost", parents=[common], help="measure speed, latency and memory")
    c.add_argument("--cost_steps", type=int, default=20_000)
    c.set_defaults(func=cmd_cost)

    rep = sub.add_parser("report", help="figures + REPORT.md for a results folder")
    rep.add_argument("--results", nargs="+", default=["results/reproduction"],
                     help="one or more results folders; the report is written to the first")
    rep.add_argument("--improvement", action="store_true",
                     help="preset: compare the improvement against the reproduction")
    rep.add_argument("--baseline", default="LinUCB", help="method for the paired t-tests")
    rep.add_argument("--plot", nargs="+", default=None, help="methods to draw in the figures")
    rep.add_argument("--no_checks", action="store_true", help="skip the PASS/FAIL reproduction tables")
    rep.add_argument("--title", default="NeuralBandit++ — results report")
    rep.add_argument("--prefix", default="", help='"synthetic_" to report fake-data runs')
    rep.add_argument("--target", type=float, default=0.65, help="accuracy for the sample-efficiency metric")
    rep.set_defaults(func=cmd_report)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
