# make the step 4 results table and figures from the saved runs
#   python 04_eval/plots.py          (or --quick)
#
# regret here is against always picking the right class: regret(t) = t - total reward so far

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# methods in the paper's main figure (figure 5) and ablation figure (figure 6)
MAIN = ["ours", "neuralbandit2", "neuralbandit1", "supervised"]
ABLATIONS = ["ours", "ours_5_heads", "ours_1_head", "per_arm_cnn"]
NAMES = {
    "ours": "NB CNN (10 heads)",
    "ours_5_heads": "NB CNN, 5 heads",
    "ours_1_head": "NB CNN, 1 head",
    "per_arm_cnn": "one CNN per action",
    "neuralbandit1": "NB1 (raw input)",
    "neuralbandit2": "NB2 (raw input)",
    "supervised": "standard CNN (true labels)",
}


def load(results_dir):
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
        lines.append(f"| method | seeds | final regret | accuracy, last {last_n // 1000}k rounds | accuracy, all rounds |")
        lines.append("|---|---|---|---|---|")
        rows = []
        for method, rewards in runs[setting].items():
            regret = [len(r) - r.sum() for r in rewards]
            last = [r[-last_n:].mean() for r in rewards]
            overall = [r.mean() for r in rewards]
            rows.append((np.mean(regret),
                         f"| {NAMES.get(method, method)} | {len(rewards)} | {np.mean(regret):,.0f} ± {error_bar(regret):,.0f} | "
                         f"{100 * np.mean(last):.1f}% ± {100 * error_bar(last):.1f} | "
                         f"{100 * np.mean(overall):.1f}% ± {100 * error_bar(overall):.1f} |"))
        lines += [row for _, row in sorted(rows)]
    lines.append("\n± = 1.96 standard errors over seeds.")
    return "\n".join(lines)


def plot_regret(runs, filename, drift_every):
    plt.figure(figsize=(14, 4))
    for i, setting in enumerate(["stationary", "drift"]):
        if setting not in runs:
            continue
        plt.subplot(1, 3, i + 1)
        for method in MAIN:
            if method not in runs[setting]:
                continue
            rewards = np.array(runs[setting][method])
            regret = np.cumsum(1 - rewards.astype(float), axis=1)
            t = np.arange(1, rewards.shape[1] + 1)
            mean = regret.mean(axis=0)
            ci = 1.96 * regret.std(axis=0, ddof=1) / np.sqrt(len(regret)) if len(regret) > 1 else 0 * mean
            # only plot every 100th round so the pdf stays small
            plt.plot(t[::100], mean[::100], label=NAMES[method])
            plt.fill_between(t[::100], (mean - ci)[::100], (mean + ci)[::100], alpha=0.2)
        if setting == "drift":
            for d in range(drift_every, rewards.shape[1], drift_every):
                plt.axvline(d, color="gray", linestyle=":")
            plt.title(f"(b) drift (labels rotate every {drift_every:,} rounds)")
        else:
            plt.title("(a) stationary")
        plt.xlabel("round")
        plt.ylabel("cumulative regret")
        plt.legend(fontsize=7)
        plt.grid(alpha=0.3)

    # (c) accuracy under drift, averaged over 500-round windows, so you can see each method
    # drop at a rotation and how fast it comes back
    if "drift" in runs:
        plt.subplot(1, 3, 3)
        w = 500
        for method in MAIN:
            if method not in runs["drift"]:
                continue
            rewards = np.array(runs["drift"][method]).astype(float)
            n = rewards.shape[1] // w
            acc = rewards[:, :n * w].reshape(len(rewards), n, w).mean(axis=(0, 2))
            plt.plot((np.arange(n) + 0.5) * w, acc, label=NAMES[method])
        for d in range(drift_every, rewards.shape[1], drift_every):
            plt.axvline(d, color="gray", linestyle=":")
        plt.title("(c) drift: accuracy per 500 rounds")
        plt.xlabel("round")
        plt.ylabel("accuracy")
        plt.ylim(0, 1)
        plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"images/{filename}.pdf")
    plt.savefig(f"images/{filename}.png", dpi=150)  # for the README (GitHub doesn't show PDFs inline)
    plt.close()


def plot_ablations(runs, filename):
    # final regret of each ablation as a bar chart with 1.96 standard error bars
    methods = [m for m in ABLATIONS if m in runs.get("stationary", {})]
    if not methods:
        return
    regrets = [[len(r) - r.sum() for r in runs["stationary"][m]] for m in methods]
    plt.figure(figsize=(7, 3))
    plt.barh(range(len(methods)), [np.mean(r) for r in regrets], xerr=[error_bar(r) for r in regrets], capsize=4)
    plt.yticks(range(len(methods)), [NAMES[m] for m in methods], fontsize=8)
    plt.gca().invert_yaxis()
    plt.xlabel("final cumulative regret (lower is better)")
    plt.title("ablations, fashion-MNIST, stationary")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"images/{filename}.pdf")
    plt.close()


def paper_tables(runs, drift_every):
    # the extra numbers in the paper's tables 3-5: accuracy after each label rotation, first/last
    # 10k accuracy, worst seed, and how the shared CNN compares to one CNN per action seed by seed
    lines = ["\n## Numbers for the paper's tables 3-5\n"]

    # table 3: accuracy in windows after each rotation (mean over the rotations and the seeds)
    windows = [(0, 2500), (2500, 5000), (5000, 10000), (10000, 12500)]
    lines.append("### accuracy after each label rotation (drift)\n")
    lines.append("| method | 0-2.5k | 2.5-5k | 5-10k | 10-12.5k |")
    lines.append("|---|---|---|---|---|")
    for method in ["neuralbandit1", "neuralbandit2", "ours", "supervised"]:
        if method not in runs.get("drift", {}):
            continue
        rewards = np.array(runs["drift"][method]).astype(float)
        rotations = range(drift_every, rewards.shape[1], drift_every)
        accs = [np.mean([rewards[:, d + a:d + b].mean() for d in rotations]) for a, b in windows]
        lines.append(f"| {NAMES[method]} | " + " | ".join(f"{v:.2f}" for v in accs) + " |")

    # tables 4 and 5: stationary ablations
    lines.append("\n### ablations (stationary)\n")
    lines.append("| method | first 10k | last 10k | all rounds | worst seed, last 10k | regret |")
    lines.append("|---|---|---|---|---|---|")
    for method in ABLATIONS:
        if method not in runs.get("stationary", {}):
            continue
        rewards = runs["stationary"][method]
        first = [r[:10_000].mean() for r in rewards]
        last = [r[-10_000:].mean() for r in rewards]
        overall = [r.mean() for r in rewards]
        regret = [len(r) - r.sum() for r in rewards]
        lines.append(f"| {NAMES[method]} | {100 * np.mean(first):.1f} | {100 * np.mean(last):.1f} ± {100 * error_bar(last):.1f} | "
                     f"{100 * np.mean(overall):.1f} | {100 * min(last):.1f} | {np.mean(regret):,.0f} ± {error_bar(regret):,.0f} |")

    # shared CNN vs one CNN per action, seed by seed (same seed = same image stream)
    if "per_arm_cnn" in runs.get("stationary", {}):
        ours = runs["stationary"]["ours"]
        per_arm = runs["stationary"]["per_arm_cnn"]
        # int() because the rewards are stored as unsigned bytes and a negative difference would wrap around
        diff = [int(len(b) - b.sum()) - int(len(a) - a.sum()) for a, b in zip(ours, per_arm)]
        lines.append("\nregret of one CNN per action minus ours, per seed: " + ", ".join(f"{d:,.0f}" for d in diff)
                     + f" (mean {np.mean(diff):,.0f} ± {error_bar(diff):,.0f})")
        lines.append("last-10k accuracy per seed, ours: " + ", ".join(f"{100 * r[-10_000:].mean():.1f}" for r in ours))
        lines.append("last-10k accuracy per seed, one CNN per action: " + ", ".join(f"{100 * r[-10_000:].mean():.1f}" for r in per_arm))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    results_dir = "04_eval/results" + ("_quick" if args.quick else "")
    tag = "_quick" if args.quick else ""
    last_n = 1_000 if args.quick else 10_000
    drift_every = 750 if args.quick else 12_500

    runs = load(results_dir)
    table = make_table(runs, last_n)
    if not args.quick:
        table += "\n" + paper_tables(runs, drift_every)
    with open(f"{results_dir}/summary.md", "w") as f:
        f.write(table)
    print(table)
    os.makedirs("images", exist_ok=True)
    plot_regret(runs, f"step4_regret{tag}", drift_every)
    plot_ablations(runs, f"step4_ablations{tag}")
