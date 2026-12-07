"""
evaluation/report.py -  Turns saved runs into figures, PASS/FAIL checks and REPORT.md.
 
A results folder looks like this (one per part of the project):
    results/<part>/raw/<setting>__<method>.npz   rewards of every run (from main.py run)
    results/<part>/cost.csv                       cost benchmark       (from main.py cost)
    results/<part>/figures/*.png                  written here         (by main.py report)
    results/<part>/REPORT.md                      written here         (by main.py report)
 
PART 1 - FIGURES
 
  cumulative_regret.png      the paper's Figure 1: running total of
                             (0.93 - reward), mean over runs, band =+-1 std
  instantaneous_regret.png   regret per round (= 1 - accuracy), smoothed over
                             a 10K round window: shows learning speed and
                             the jump + recovery at every drift
  drift_zoom.png             (non-stationary only) instantaneous regret in a
                             window around each drift, to compare adaptation
 
Each method keeps the same colour in every figure.
 
PART 2 - REPRODUCTION CHECK: did we reproduce the paper as PASS/FAIL
 
Compare CUMULATIVE REGRET as in Figure 1, and the
neural method has to do better than LinUCB.  This file turns each claim the
paper makes about Figure 1 into a test that can pass or fail:
 
Stationary data
  S1  NeuralBandit2 has lower cumulative regret than LinUCB   
  S2  NeuralBandit2 has the lowest cumulative regret of all methods
  S3  Banditron has the highest cumulative regret
  S4  LinUCB and CTS perform alike (last-100k accuracy within 2 points)
  S5  each method's last-100k accuracy is within 3 points of the paper's
      (Banditron 57%, LinUCB 72%, CTS 73%, NeuralBandit3 73%, NeuralBandit2 76%)
 
  S6  each method's final cumulative regret is within 15% of Figure 1
      (values read off the plot; only checked for 2.5M-round runs)
 
Non-stationary data (classes rotate every 500,000 rounds)
  N1  after the first drift, Banditron accumulates less regret than LinUCB and CTS
  N2  NeuralBandit2 and NeuralBandit3 both have lower total regret than Banditron
  N3  NeuralBandit3 is more robust than NeuralBandit2 (lower total regret)
  N4  as S6, for the non-stationary panel of Figure 1
 
S2 and S3 compare the methods that appear in Figure 1 (Banditron, LinUCB,
CTS, NeuralBandit2, NeuralBandit3); NeuralBandit1 and Random are not ranked.
 
variant lets you run the same checks with, eg, the capped versions
(+clip10 means NeuralBandit2+clip10 stands in for NeuralBandit2).
A claim whose methods were not run is reported as SKIP.
 
PART 3 - THE REPORT: build_report() writes the tables (every metric)
, with paired t-tests against a baseline), the checks and
the cost table into REPORT.md.
"""
 
import csv
import glob
import os
 
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
 
from evaluation import metrics as M
from evaluation.metrics import (cumulative_regret, moving_avg, PAPER_REFERENCE, final_accuracy,
                                regret_between, mean_ci, paired_test, fmt)
 
 
# PART 1 - figures

COLORS = {
    "Random": "#9a9890",
    "Banditron": "#2a78d6", "LinUCB": "#eb6834", "CTS": "#1baf7a",
    "NeuralBandit1": "#eda100", "NeuralBandit2": "#e87ba4", "NeuralBandit3": "#008300",
    "NeuralBandit1+clip10": "#6250d6", "NeuralBandit2+clip10": "#e34948",
    "NeuralBandit3+clip10": "#8c6d3a",
    # improvement (MC dropout) and its ablations
    "MCDropoutTS": "#0d366b", "Abl-FixedGamma": "#4a4a48", "Abl-AdaptiveGamma": "#8c6d3a",
    "Abl-WithIW": "#6250d6", "Abl-Dropout0.2": "#b4b2a7",
}
EXTRA = ["#4a4a48", "#0d366b", "#b4b2a7"]   # your new methods get these
 
 
def color_map(labels):
    cmap, i = {}, 0
    for n in labels:
        if n in COLORS:
            cmap[n] = COLORS[n]
        else:
            cmap[n] = EXTRA[i % len(EXTRA)]
            i += 1
    return cmap
 
 
def _style(ax):
    ax.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b4b2a7")
    ax.tick_params(colors="#55544f")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e3:,.0f}k"))
 
 
def _drifts(ax, drift, T):
    if drift:
        for d in range(drift, T, drift):
            ax.axvline(d, color="#8a8980", ls="--", lw=1)
 
 
def plot_cumulative_regret(data, title, path):
    cmap = color_map(data)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    T, drift = None, 0
    for n, (R, drift) in data.items():
        T = R.shape[1]
        step = max(1, T // 2000)
        cr = cumulative_regret(R)[:, ::step]
        t = np.arange(T)[::step] + 1
        ax.plot(t, cr.mean(0), color=cmap[n], lw=2, label=n)
        ax.fill_between(t, cr.mean(0) - cr.std(0), cr.mean(0) + cr.std(0),
                        color=cmap[n], alpha=0.15, lw=0)
    _drifts(ax, drift, T)
    _style(ax)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Round")
    ax.set_ylabel(f"Cumulative regret (vs. {PAPER_REFERENCE:.0%} offline reference)")
    ax.set_title(title, loc="left", color="#1a1a19")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def plot_instantaneous_regret(data, title, path, window=10_000):
    cmap = color_map(data)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    T, drift = None, 0
    for n, (R, drift) in data.items():
        T = R.shape[1]
        step = max(1, T // 2000)
        ir = np.stack([1 - moving_avg(r, window) for r in R]).mean(0)
        x = np.arange(len(ir)) + window
        ax.plot(x[::step], ir[::step], color=cmap[n], lw=2, label=n)
    _drifts(ax, drift, T)
    _style(ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Round")
    ax.set_ylabel(f"Instantaneous regret (moving {window:,}-round mean of 1 − reward)")
    ax.set_title(title, loc="left", color="#1a1a19")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def plot_drift_zoom(data, title, path, before=50_000, after=300_000, window=5_000):
    cmap = color_map(data)
    drift = next(iter(data.values()))[1]
    T = next(iter(data.values()))[0].shape[1]
    drifts = list(range(drift, T, drift))
    fig, axes = plt.subplots(1, len(drifts), figsize=(5 * len(drifts), 4.2), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], drifts):
        lo, hi = d - before, min(d + after, T)
        for n, (R, _) in data.items():
            ir = np.stack([1 - moving_avg(r[lo:hi], window) for r in R]).mean(0)
            x = np.arange(len(ir)) + window + lo - d
            ax.plot(x, ir, color=cmap[n], lw=2, label=n)
        ax.axvline(0, color="#8a8980", ls="--", lw=1)
        _style(ax)
        ax.set_title(f"Drift at round {d:,}", loc="left", color="#1a1a19", fontsize=10)
        ax.set_xlabel("Rounds since drift")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel(f"Instantaneous regret ({window:,}-round mean)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", color="#1a1a19")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
 

# PART 2 - reproduction check
 
PAPER_ACC = {"Banditron": 0.57, "LinUCB": 0.72, "CTS": 0.73,
             "NeuralBandit3": 0.73, "NeuralBandit2": 0.76}
 
# Cumulative regret at the end of Figure 1 (2.5M rounds), read off the plot by
# eye - approximate, hence the generous +/-15% tolerance in checks S6 / N4.
FIGURE1_T = 2_500_000
FIGURE1_REGRET = {
    "stationary":    {"Random": 2_000_000, "Banditron": 945_000, "LinUCB": 545_000,
                      "CTS": 545_000, "NeuralBandit2": 460_000, "NeuralBandit3": 545_000},
    "nonstationary": {"Random": 1_970_000, "Banditron": 1_070_000, "LinUCB": 1_490_000,
                      "CTS": 1_570_000, "NeuralBandit2": 765_000, "NeuralBandit3": 665_000},
}
FIG_TOL = 0.15
 
 
def _final_regret(R):
    return cumulative_regret(R)[:, -1].mean()
 
 
def check(stationary, nonstationary, variant="", nb3_variant=None):
    """stationary / nonstationary: dict label -> (R, drift_every).
    variant      tag for NeuralBandit2 (and NeuralBandit3 unless nb3_variant is given)
    nb3_variant  a separate tag for NeuralBandit3, e.g. +clip10+full checked
                 alongside NeuralBandit2 +clip10."""
    v3 = variant if nb3_variant is None else nb3_variant
    nb2, nb3 = "NeuralBandit2" + variant, "NeuralBandit3" + v3
    tags = {"NeuralBandit2": variant, "NeuralBandit3": v3}
    rows = []
 
    def add(cid, text, ok, detail):
        rows.append((cid, text, "SKIP" if ok is None else ("PASS" if ok else "FAIL"), detail))
 
    S = {k: v[0] for k, v in (stationary or {}).items()}
    N = {k: v[0] for k, v in (nonstationary or {}).items()}
 
    if S:
        # the methods ranked in the paper's Figure 1, neural ones in THIS variant
        pool = ["Banditron", "LinUCB", "CTS", nb2, nb3]
        reg = {k: _final_regret(S[k]) for k in pool if k in S}
        if nb2 in S and "LinUCB" in S:
            add("S1", f"{nb2} regret < LinUCB", reg[nb2] < reg["LinUCB"],
                f"{reg[nb2]:,.0f} vs {reg['LinUCB']:,.0f}")
        else:
            add("S1", f"{nb2} regret < LinUCB", None, "not run")
        if nb2 in reg:
            best = min(reg, key=reg.get)
            add("S2", f"{nb2} lowest regret", best == nb2, f"lowest = {best}")
        if "Banditron" in reg:
            worst = max(reg, key=reg.get)
            add("S3", "Banditron highest regret", worst == "Banditron", f"highest = {worst}")
        if "LinUCB" in S and "CTS" in S:
            a, b = final_accuracy(S["LinUCB"]).mean(), final_accuracy(S["CTS"]).mean()
            add("S4", "LinUCB ≈ CTS (±2 pts)", abs(a - b) <= 0.02, f"{a:.1%} vs {b:.1%}")
        for name, paper in PAPER_ACC.items():
            label = name + tags[name] if name in tags else name
            if label in S:
                acc = final_accuracy(S[label]).mean()
                add("S5", f"{label} accuracy ≈ paper {paper:.0%}", abs(acc - paper) <= 0.03,
                    f"ours {acc:.1%}")
 
        _figure_check(rows, add, "S6", S, "stationary", tags)
 
    if N:
        drift = next(iter(nonstationary.values()))[1]
        if all(k in N for k in ("Banditron", "LinUCB", "CTS")):
            after = {k: regret_between(N[k], drift).mean() for k in ("Banditron", "LinUCB", "CTS")}
            add("N1", "Banditron < LinUCB, CTS after drift 1",
                after["Banditron"] < min(after["LinUCB"], after["CTS"]),
                ", ".join(f"{k} {v:,.0f}" for k, v in after.items()))
        if all(k in N for k in (nb2, nb3, "Banditron")):
            r = {k: _final_regret(N[k]) for k in (nb2, nb3, "Banditron")}
            add("N2", f"{nb2} and {nb3} < Banditron",
                r[nb2] < r["Banditron"] and r[nb3] < r["Banditron"],
                ", ".join(f"{k} {v:,.0f}" for k, v in r.items()))
            add("N3", f"{nb3} < {nb2}", r[nb3] < r[nb2], f"{r[nb3]:,.0f} vs {r[nb2]:,.0f}")
        elif nb2 in N and "Banditron" in N:
            r2, rb = _final_regret(N[nb2]), _final_regret(N["Banditron"])
            add("N2", f"{nb2} < Banditron", r2 < rb, f"{r2:,.0f} vs {rb:,.0f}")
        _figure_check(rows, add, "N4", N, "nonstationary", tags)
    return rows
 
 
def _figure_check(rows, add, cid, D, panel, tags):
    for name, target in FIGURE1_REGRET[panel].items():
        label = name + tags[name] if name in tags else name
        if label not in D:
            continue
        R = D[label]
        if R.shape[1] != FIGURE1_T:
            add(cid, f"{label} regret ≈ Figure 1", None, f"needs {FIGURE1_T:,}-round runs")
            continue
        ours = _final_regret(R)
        add(cid, f"{label} regret ≈ Figure 1 (~{target/1e3:,.0f}k)",
            abs(ours - target) <= FIG_TOL * target, f"ours {ours/1e3:,.0f}k")
 
 
def to_markdown(rows):
    lines = ["| ID | Claim | Result | Detail |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | **{c}** | {d} |" for a, b, c, d in rows]
    return "\n".join(lines)
 
 
# PART 3 - the report
 
ORDER = ["Random", "Banditron", "LinUCB", "CTS", "NeuralBandit1", "NeuralBandit2", "NeuralBandit3"]
 
 
def load(results_dirs, setting):
    """Merge results from one or more folders."""
    if isinstance(results_dirs, str):
        results_dirs = [results_dirs]
    data = {}
    files = [f for d in results_dirs for f in sorted(glob.glob(os.path.join(d, "raw", f"{setting}__*.npz")))]
    for f in files:
        label = os.path.basename(f).split("__", 1)[1][:-4]
        if label in data:
            continue
        d = np.load(f)
        data[label] = (d["rewards"].astype(np.float32), int(d["drift_every"]))
    key = lambda n: (ORDER.index(n.split("+")[0]) if n.split("+")[0] in ORDER else 99, n)
    return {k: data[k] for k in sorted(data, key=key)}
 
 
def summary_table(data, target, baseline):
    head = ["Method", "Runs", "Cum. regret (vs 93%)", "Cum. regret (vs oracle)", "Cum. reward",
            "Accuracy, last 100k", "Inst. regret, last 10k", f"Rounds to {target:.0%} acc."]
    drift = next(iter(data.values()))[1]
    T = next(iter(data.values()))[0].shape[1]
    n_drifts = len(range(drift, T, drift)) if drift else 0
    head += [f"Recovery after drift {k+1}" for k in range(n_drifts)]
    head += [f"Δ regret vs {baseline} (p)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    base = M.cumulative_regret(data[baseline][0])[:, -1] if baseline in data else None
    for n, (R, _) in data.items():
        cr = M.cumulative_regret(R)[:, -1]
        row = [n, str(len(R)),
               fmt(*mean_ci(cr)),
               fmt(*mean_ci(M.cumulative_regret(R, 1.0)[:, -1])),
               fmt(*mean_ci(R.sum(axis=1))),
               fmt(*[100 * v for v in mean_ci(M.final_accuracy(R))], 1) + "%",
               fmt(*mean_ci(1 - R[:, -10_000:].mean(axis=1)), 3),
               fmt(*mean_ci([M.rounds_to_target(r, target, horizon=drift or None) for r in R]))]
        if n_drifts:
            ad = np.array([M.adaptation_times(r, drift) for r in R])
            row += [fmt(*mean_ci(ad[:, k])) if np.isfinite(ad[:, k]).any() else "never"
                    for k in range(n_drifts)]
        if base is not None and n != baseline and len(base) == len(cr):
            t = paired_test(cr, base)
            row.append(f"{t['mean_diff']:+,.0f} (p={t['p_value']:.3f})")
        else:
            row.append("—")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
 
 
def cost_table(paths):
    rows, seen = [], set()
    for path in ([paths] if isinstance(paths, str) else paths):
        if os.path.exists(path):
            with open(path) as fh:
                for r in csv.DictReader(fh):
                    if r["algorithm"] not in seen:
                        seen.add(r["algorithm"])
                        rows.append(r)
    if not rows:
        return "_No cost benchmark yet — run `python main.py cost`._"
    cols = [("algorithm", "Method", "{}"), ("select_us_mean", "Inference µs/round", "{:,.0f}"),
            ("update_us_mean", "Training µs/round", "{:,.0f}"),
            ("latency_p50_us", "Latency p50 µs", "{:,.0f}"), ("latency_p95_us", "Latency p95 µs", "{:,.0f}"),
            ("rounds_per_sec", "Rounds/s", "{:,.0f}"), ("n_params", "Parameters", "{:,.0f}"),
            ("state_kb", "Model memory KB", "{:,.0f}"), ("peak_kb", "Peak alloc. KB", "{:,.0f}")]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(
            f.format(r[k]) if k == "algorithm" else f.format(float(r[k])) for k, _, f in cols) + " |")
    return "\n".join(lines)
 
 
def build_report(results, title="NeuralBandit++ — results report", baseline="LinUCB",
                 plot=None, checks=True, prefix="", target=0.65):
    """Make figures + REPORT.md inside results[0].
 
    results  one or more results folders, e.g. [results/improvement,
             results/reproduction]: their raw/ runs are merged so new methods
             can be compared with the reproduction's runs without copying them.
    plot     methods to draw (default: main methods + their +clip10 versions)
    checks   add the PASS/FAIL reproduction tables
    """
    out_dir = results[0]
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    report = [f"# {title}", ""]
    loaded = {}
    for kind in ("stationary", "nonstationary"):
        setting = prefix + kind
        data = load(results, setting)
        if not data:
            continue
        loaded[kind] = data
        T = next(iter(data.values()))[0].shape[1]
        fig_title = f"Forest Cover Type, {kind} ({T:,} rounds)"
        if plot:
            main = {k: v for k, v in data.items() if k in plot}
        else:
            main = {k: v for k, v in data.items() if "+" not in k or k.endswith("+clip10")}
        plot_cumulative_regret(main, fig_title, os.path.join(fig_dir, f"{setting}_cumulative_regret.png"))
        plot_instantaneous_regret(main, fig_title, os.path.join(fig_dir, f"{setting}_instantaneous_regret.png"))
        if kind == "nonstationary":
            plot_drift_zoom(main, "Adaptation after each drift",
                            os.path.join(fig_dir, "nonstationary_drift_zoom.png"))
        report += [f"## {setting.capitalize()}", "",
                   f"![](figures/{setting}_cumulative_regret.png)", "",
                   "Values are mean ± 95% confidence interval over runs. "
                   f"Last column: paired t-test of final cumulative regret against {baseline} "
                   "(negative = lower regret = better).", "",
                   summary_table(data, target, baseline), ""]
    if checks:
        report += ["## Reproduction check (paper's Figure 1 claims)", "",
                   to_markdown(check(loaded.get("stationary"), loaded.get("nonstationary"))), ""]
        variants = sorted({"+" + k.split("+", 1)[1] for d in loaded.values() for k in d
                           if k.startswith("NeuralBandit2+")})
        for v in variants:
            report += [f"### Same checks with the `{v}` variant standing in for NeuralBandit2/3", "",
                       to_markdown(check(loaded.get("stationary"), loaded.get("nonstationary"), v)), ""]
        # NeuralBandit3-only variants (eg "+clip10+full"): pair each with the
        # NeuralBandit2 variant its tag starts with (e.g. "+clip10"), else plain NB2
        nb3_only = sorted({"+" + k.split("+", 1)[1] for d in loaded.values() for k in d
                           if k.startswith("NeuralBandit3+")} - set(variants))
        for v3 in nb3_only:
            v2 = max([v for v in variants if v3.startswith(v + "+")], key=len, default="")
            report += [f"### Same checks with NeuralBandit2`{v2}` and NeuralBandit3`{v3}`", "",
                       to_markdown(check(loaded.get("stationary"), loaded.get("nonstationary"), v2, v3)), ""]
    report += ["## Cost: inference, training, latency, memory", "",
               cost_table([os.path.join(d, "cost.csv") for d in results]), ""]
    path = os.path.join(out_dir, "REPORT.md")
    with open(path, "w") as fh:
        fh.write("\n".join(report))
    print("\n".join(report))
    print("\nwrote", path)