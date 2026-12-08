"""
probes/run_probe.py - the short single-run experiments behind the paper's
design, tuning and loss probes (Section 5) and the NB3+MC-dropout probe
(Section 7). The full 2.5M-round results come from main.py; these are quick
checks on ONE seed.

Tuning used seeds 10-13 only; every reported main.py run uses seeds 0-9.

Usage:
    python probes/run_probe.py --method mcd --variant MCDropoutTS-Tuned --seed 10
    python probes/run_probe.py --method mcd --variant MCDropoutTS --set p_drop=0.2 lr=1.0
    python probes/run_probe.py --method mcd --variant MCDropoutTS-Tuned --seed 11 --drift_every 200000
    python probes/run_probe.py --method nb3 --set clip_iw=10 exp3_reward=full --seed 10
    python probes/run_probe.py --method nb3mcd --set p_drop=0.1 --seed 10

--method
    mcd      MCDropoutBandit, starting from --variant in VARIANTS
             (algorithms/mc_dropout_bandit.py), with --set overriding settings
    nb3      the paper's NeuralBandit3 (algorithms/neural_bandit.py), --set
             passes its options (clip_iw, exp3_reward, ...)
    nb3mcd   NeuralBandit3MCD (probes/nb3_mcdropout.py)
--drift_every 0 (default) = stationary; otherwise classes rotate every N rounds
--block N      also print accuracy per N-round block (e.g. 30000)

Prints accuracy over the last 100k rounds, mean accuracy, and cumulative
regret = sum(0.93 - reward), the same definition as main.py.
"""

import argparse
import ast
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.covertype import load_covertype
from nonstationary.stream import BanditStream


def parse_set(items):
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value  # plain strings, e.g. exp3_reward=full
    return out


def build(args, rng):
    kw = parse_set(args.set)
    if args.method == "mcd":
        from algorithms.mc_dropout_bandit import MCDropoutBandit, VARIANTS
        return MCDropoutBandit(7, 94, rng, **{**VARIANTS[args.variant], **kw}), kw
    if args.method == "nb3":
        from algorithms.neural_bandit import NeuralBandit3
        return NeuralBandit3(7, 94, rng, **kw), kw
    if args.method == "nb3mcd":
        from probes.nb3_mcdropout import NeuralBandit3MCD
        return NeuralBandit3MCD(7, 94, rng, **kw), kw
    raise ValueError(args.method)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["mcd", "nb3", "nb3mcd"], required=True)
    p.add_argument("--variant", default="MCDropoutTS", help="starting settings for --method mcd")
    p.add_argument("--set", nargs="*", help="overrides, e.g. p_drop=0.1 lr=1.0 loss=bce")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--steps", type=int, default=600_000)
    p.add_argument("--drift_every", type=int, default=0)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--data", default=None, help="local CSV/UCI copy; default: download with ucimlrepo")
    args = p.parse_args()

    X, y = load_covertype(args.data)
    rng = np.random.default_rng(1000 + args.seed) # same seeding as main.py
    algo, kw = build(args, rng)
    ns = args.drift_every > 0
    env = BanditStream(X, y, 7, nonstationary=ns, drift_every=args.drift_every or 500_000, seed=args.seed)

    T = args.steps
    rw = np.zeros(T, dtype=np.uint8)
    t0 = time.time()
    for t in range(T):
        x = env.context(t)
        k = algo.select(x)
        r = int(k == env.correct_action(t))
        algo.update(x, k, r)
        rw[t] = r

    label = args.variant if args.method == "mcd" else args.method
    setting = f"drift every {args.drift_every:,}" if ns else "stationary"
    print(f"{label} {kw} seed {args.seed}, {T:,} rounds, {setting}: "
          f"last-100k acc {rw[-100_000:].mean():.3f}, mean acc {rw.mean():.3f}, "
          f"regret {(0.93 - rw).sum() / 1e3:.0f}k ({time.time() - t0:.0f}s)", flush=True)
    if args.block:
        accs = [f"{rw[i:i + args.block].mean():.2f}" for i in range(0, T, args.block)]
        print(f"  accuracy per {args.block:,}-round block: " + " ".join(accs))


if __name__ == "__main__":
    main()
