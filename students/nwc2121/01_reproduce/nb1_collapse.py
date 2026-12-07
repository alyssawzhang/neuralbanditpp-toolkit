# evidence for what the 1/P division does to NeuralBandit1 on forest cover
#
# run from the project folder, after run.py:
#   python 01_reproduce/nb1_collapse.py
#
# 1. reads the saved actions of the 2.5M-round runs and counts which class NB1 plays at the end
# 2. replays the first 30k rounds of seed 0 (same random numbers as run.py, so the actions match
#    the saved run exactly) and records each action network's output on 2,000 fixed rows
# writes 01_reproduce/results/nb1_collapse.md and images/step1_nb1_collapse.pdf

import os
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms import NeuralBandit1
from forest_cover_data import load_forest_cover

RESULTS_DIR = "01_reproduce/results"
TRACE_PATH = f"{RESULTS_DIR}/nb1_trace_seed0.npz"
K = 7
TRACE_T, TRACE_EVERY = 30_000, 250
# first four slots of the reference categorical palette, then gray for the rare classes
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#b5b5b5"]
CLASS_LABELS = ["class 1", "class 2", "class 3", "class 4", "classes 5-7"]


def action_shares(setting, name, seed, last=100_000):
    d = np.load(f"{RESULTS_DIR}/{setting}/{name}/seed{seed}.npz")
    shares = np.bincount(d["action"][-last:], minlength=K) / last
    return shares, d["reward"][-last:].mean()


def trace(active, y, seed=0):
    # replay run.py's loop for the first TRACE_T rounds and probe every network
    probe = np.random.default_rng(123).choice(len(y), 2000, replace=False)
    out = {}
    for name, iw in [("neuralbandit1", True), ("neuralbandit1_noiw", False)]:
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        policy = NeuralBandit1(K, rng, n_features=94, hidden=100, lr=1.0, gamma=0.005, importance_weighting=iw)
        start = int(np.random.default_rng(seed).integers(len(y)))
        actions, mean_out, explorations = np.zeros(TRACE_T, np.int8), [], []
        for t in range(TRACE_T):
            i = (start + t) % len(y)
            x = active[i]
            a, p = policy.select(x)
            r = float(a == int(y[i]))
            policy.update(x, a, r, p)
            actions[t] = a
            if p < 0.01:  # an exploration round: with 1/P the step is K/gamma = 1400 times bigger
                explorations.append((t, a, r, policy.net.forward(x)[a, 0]))
            if t % TRACE_EVERY == 0:
                mean_out.append(np.mean([policy.net.forward(active[j])[:, 0] for j in probe], axis=0))
        saved = np.load(f"{RESULTS_DIR}/stationary/{name}/seed{seed}.npz")["action"][:TRACE_T]
        assert (saved == actions).all(), "replay does not match the saved run"
        out[f"{name}_mean_out"] = np.array(mean_out)
        out[f"{name}_explorations"] = np.array(explorations)
    return out


def main():
    active, y = load_forest_cover()
    freq = np.bincount(y, minlength=K) / len(y)
    if not os.path.exists(TRACE_PATH):
        np.savez_compressed(TRACE_PATH, **trace(active, y))
    tr = np.load(TRACE_PATH)

    # --- table: which class each run plays over its last 100k rounds
    lines = ["# NeuralBandit1: what the 1/P division does (forest cover, stationary)", "",
             "Class shares in the data: " + ", ".join(f"class {k + 1} {100 * f:.1f}%" for k, f in enumerate(freq)), "",
             "| seed | with 1/P: class played | share of plays | accuracy | no 1/P: accuracy | no 1/P: most played class share |",
             "|---|---|---|---|---|---|"]
    shares = {}
    for name in ["neuralbandit1", "neuralbandit1_noiw"]:
        shares[name] = [action_shares("stationary", name, s) for s in range(10)]
    for s in range(10):
        sh, acc = shares["neuralbandit1"][s]
        sh2, acc2 = shares["neuralbandit1_noiw"][s]
        lines.append(f"| {s} | class {sh.argmax() + 1} | {100 * sh.max():.1f}% | {100 * acc:.1f}% | "
                     f"{100 * acc2:.1f}% | {100 * sh2.max():.1f}% |")
    for name in ["neuralbandit1", "neuralbandit1_noiw"]:
        m = tr[f"{name}_mean_out"][-1]
        lines += ["", f"Seed 0 after {TRACE_T // 1000}k rounds, {name}: mean output of each action's network "
                  "on 2,000 fixed rows = " + ", ".join(f"{v:.3f}" for v in m)]
    lines += ["", "With 1/P, the networks of actions 2 and 3 output 1.000 for every row (a 1400x step after a "
              "lucky exploration pushed them there, and the sigmoid gradient o(1-o) is 0 at 1), so the "
              "method believes both always pay. np.argmax breaks the exact tie toward the lower index, so it "
              "plays class 2. Which networks get stuck at 1 depends on the seed, which is why the class "
              "played differs between seeds."]
    with open(f"{RESULTS_DIR}/nb1_collapse.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # --- figure
    fig = plt.figure(figsize=(11, 3.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.55, wspace=0.18)
    ax = fig.add_subplot(grid[:, 0])

    def grouped(sh):  # classes 1-4 separately, 5-7 together
        return np.concatenate([sh[:4], [sh[4:].sum()]])

    bars = [grouped(shares["neuralbandit1"][s][0]) for s in range(10)] + [grouped(freq)] + \
           [grouped(shares["neuralbandit1_noiw"][s][0]) for s in range(10)]
    xs = np.r_[np.arange(10), 11, np.arange(13, 23)]
    bottom = np.zeros(len(bars))
    for c in range(5):
        h = np.array([b[c] for b in bars])
        ax.bar(xs, h, bottom=bottom, width=0.8, color=CLASS_COLORS[c], edgecolor="white", linewidth=1,
               label=CLASS_LABELS[c])
        bottom += h
    for s in range(10):
        acc = shares["neuralbandit1"][s][1]
        ax.text(xs[s], 1.02, f"{100 * acc:.0f}", ha="center", va="bottom", fontsize=7, color="#444444")
        acc2 = shares["neuralbandit1_noiw"][s][1]
        ax.text(xs[11 + s], 1.02, f"{100 * acc2:.0f}", ha="center", va="bottom", fontsize=7, color="#444444")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(s) for s in range(10)] + ["data"] + [str(s) for s in range(10)], fontsize=7)
    ax.text(4.5, -0.17, "with 1/P (paper), seed", ha="center", fontsize=8, transform=ax.get_xaxis_transform())
    ax.text(17.5, -0.17, "no 1/P, seed", ha="center", fontsize=8, transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylabel("share of plays, last 100k rounds", fontsize=8)
    ax.set_title("(a) which class NB1 plays (accuracy % above each bar)", fontsize=9, loc="left")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

    for row, (name, title) in enumerate([("neuralbandit1", "(b) seed 0, with 1/P"),
                                         ("neuralbandit1_noiw", "(c) seed 0, no 1/P")]):
        axh = fig.add_subplot(grid[row, 1])
        m = tr[f"{name}_mean_out"].T  # (K, time)
        im = axh.imshow(m, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest",
                        extent=[0, TRACE_T / 1000, K + 0.5, 0.5])
        axh.set_yticks(range(1, K + 1))
        axh.set_yticklabels([f"{k}" for k in range(1, K + 1)], fontsize=6)
        axh.set_ylabel("action net", fontsize=7)
        axh.tick_params(axis="x", labelsize=7)
        axh.set_title(title + ": mean output of each action's network", fontsize=8, loc="left")
        if row == 1:
            axh.set_xlabel("round (thousands)", fontsize=8)
    cbar = fig.colorbar(im, ax=fig.axes[1:], fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("predicted reward", fontsize=7)

    os.makedirs("images", exist_ok=True)
    fig.savefig("images/step1_nb1_collapse.pdf", bbox_inches="tight")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
