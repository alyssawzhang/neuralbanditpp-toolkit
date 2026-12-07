# make the step 1 results table and figures from the saved runs
#   python 01_reproduce/plots.py            (or --quick for the quick runs)
#
# writes 01_reproduce/results/summary.md and images/step1_*.pdf

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# numbers from the paper: accuracy on the last 100k rounds (text) and final regret (read off figure 1)
PAPER_ACC = {"banditron": 57, "linucb": 72, "cts": 73, "neuralbandit3": 73, "neuralbandit2": 76}
PAPER_REGRET = {
    "stationary": {"random": 2.0, "banditron": 0.93, "linucb": 0.53, "cts": 0.53, "neuralbandit3": 0.53, "neuralbandit2": 0.47},
    "drift": {"random": 2.0, "banditron": 1.08, "linucb": 1.48, "cts": 1.58, "neuralbandit3": 0.67, "neuralbandit2": 0.76},
}
OFFLINE_ACC = 0.93  # the paper measures regret against an offline classifier with 93% accuracy

NAMES = {"random": "Random", "banditron": "Banditron", "linucb": "LinUCB", "cts": "CTS",
         "neuralbandit1": "NB1", "neuralbandit2": "NB2", "neuralbandit3": "NB3"}


def label(name):
    base = name.replace("_noiw", "")
    text = NAMES[base]
    if base.startswith("neuralbandit"):
        text += " (no 1/P)" if name.endswith("_noiw") else " (paper)"
    return text


def load(results_dir):
    # runs[setting][method] = list of reward arrays, one per seed
    runs = {}
    for path in sorted(glob.glob(f"{results_dir}/*/*/seed*.npz")):
        setting, method = path.split(os.sep)[-3:-1]
        runs.setdefault(setting, {}).setdefault(method, []).append(np.load(path)["reward"])
    return runs


# error bar = 1.96 standard errors of the mean over seeds
def error_bar(values):
    values = np.asarray(values, dtype=float)
    return 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0


def make_table(runs, last_n):
    lines = []
    for setting in ["stationary", "drift"]:
        if setting not in runs:
            continue
        lines.append(f"\n### {setting}\n")
        lines.append("| method | last-100k accuracy | paper | regret vs 93% offline | paper (fig. 1, approx.) |")
        lines.append("|---|---|---|---|---|")
        rows = []
        for method, rewards in runs[setting].items():
            acc = [r[-last_n:].mean() for r in rewards]
            T = len(rewards[0])
            regret = [OFFLINE_ACC * T - r.sum() for r in rewards]
            paper_acc = PAPER_ACC.get(method) if setting == "stationary" else None
            paper_reg = PAPER_REGRET[setting].get(method)
            row = (f"| {label(method)} | {100 * np.mean(acc):.1f}% ± {100 * error_bar(acc):.1f} | "
                   f"{f'{paper_acc}%' if paper_acc else '–'} | {np.mean(regret) / 1e6:.2f}M ± {error_bar(regret) / 1e6:.2f} | "
                   f"{f'{paper_reg:.2f}M' if paper_reg else '–'} |")
            rows.append((np.mean(acc), row))
        lines += [row for _, row in sorted(rows, reverse=True)]
    lines.append("\n± = 1.96 standard errors over seeds.")
    return "\n".join(lines)


def plot_regret(runs, methods, drift_every, filename):
    # cumulative regret over time, averaged over seeds (left: stationary, right: drift)
    plt.figure(figsize=(11, 4))
    for i, setting in enumerate(["stationary", "drift"]):
        if setting not in runs:
            continue
        plt.subplot(1, 2, i + 1)
        for method in methods:
            if method not in runs[setting]:
                continue
            rewards = np.array(runs[setting][method])
            t = np.arange(1, rewards.shape[1] + 1)
            regret = OFFLINE_ACC * t - np.cumsum(rewards, axis=1)
            every = np.linspace(0, len(t) - 1, 200).astype(int)  # 200 points is plenty for a line
            plt.plot(t[every], regret.mean(axis=0)[every], label=label(method))
        if setting == "drift":
            for d in range(drift_every, rewards.shape[1], drift_every):
                plt.axvline(d, color="gray", linestyle=":")
            plt.title(f"drift (labels rotate every {drift_every:,} rounds)")
        else:
            plt.title("stationary")
        plt.xlabel("round")
        plt.ylabel("cumulative regret vs 93% offline classifier")
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs("images", exist_ok=True)
    plt.savefig(f"images/{filename}.pdf")
    plt.close()


def plot_exp3(results_dir, setting, method, filename):
    # how much EXP3 trusts each of the 15 models over time (mean over seeds)
    snaps = [np.load(p)["snap_model_probs"] for p in sorted(glob.glob(f"{results_dir}/{setting}/{method}/seed*.npz"))]
    snaps = [s for s in snaps if len(s)]
    if not snaps:
        return
    probs = np.mean(snaps, axis=0)  # (number of snapshots, 15)
    names = [f"C={h}, lr={lr}" for h in (1, 5, 25, 50, 100) for lr in (0.01, 0.1, 1.0)]
    plt.figure(figsize=(7, 4))
    plt.imshow(probs.T, aspect="auto", cmap="Blues", origin="lower")
    plt.colorbar(label="EXP3 probability")
    plt.yticks(range(15), names, fontsize=7)
    plt.xlabel("snapshot (every 50k rounds)")
    plt.title(f"which model EXP3 picks: {label(method)}, {setting}")
    plt.tight_layout()
    plt.savefig(f"images/{filename}.pdf")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    results_dir = "01_reproduce/results" + ("_quick" if args.quick else "")
    last_n = 10_000 if args.quick else 100_000
    drift_every = 25_000 if args.quick else 500_000
    tag = "_quick" if args.quick else ""

    runs = load(results_dir)
    table = make_table(runs, last_n)
    with open(f"{results_dir}/summary.md", "w") as f:
        f.write(table)
    print(table)

    plot_regret(runs, ["random", "banditron", "linucb", "cts", "neuralbandit2", "neuralbandit3"], drift_every,
                f"step1_regret_paper_update{tag}")
    plot_regret(runs, ["neuralbandit1", "neuralbandit1_noiw", "neuralbandit2", "neuralbandit2_noiw",
                       "neuralbandit3", "neuralbandit3_noiw"], drift_every, f"step1_regret_iw_effect{tag}")
    plot_exp3(results_dir, "drift", "neuralbandit2_noiw", f"step1_exp3_drift{tag}")
