import glob
import json
import numpy as np
import matplotlib.pyplot as plt

DRIFT = 500_000
WIN = 10_000


def rolling(r):
    c = np.concatenate([[0], np.cumsum(r)])
    return (c[WIN:] - c[:-WIN]) / WIN


runs = {}
for f in glob.glob("results/raw/*.npz"):
    z = np.load(f)
    c = json.loads(str(z["config"]))
    if c["T"] != 1_000_000 or c.get("algo", "nb1") == "nb1":
        continue
    if c["algo"] in ("linucb", "cts", "banditron"):
        name = c["algo"]
    else:
        name = f"{c['algo']} {c.get('opt', 'sgd')} {c.get('loss', 'mse')} {c.get('act', 'sigmoid')} beta={c.get('beta', 1.0)}"
        if c["algo"] == "nb3":
            name += f" fb={c.get('nb3_feedback', 'played')}"   # keep the two NB3 readings apart
    if name not in runs:
        runs[name] = {}
    runs[name][c["seed"]] = z["rewards"].astype(float)

for name in sorted(runs):
    rows = []
    for r in runs[name].values():
        stat = r[DRIFT - 50_000 : DRIFT].mean()
        post = r[DRIFT : DRIFT + 50_000].mean()
        final = r[-100_000:].mean()
        regret = 0.93 * DRIFT - r[DRIFT:].sum()
        ok = rolling(r)[DRIFT:] >= 0.95 * stat
        rec = np.argmax(ok) + WIN if ok.any() else np.nan
        rows.append([stat, post, rec, final, regret])
    rows = np.array(rows)
    rec_str = "never" if np.isnan(rows[:, 2]).all() else f"{np.nanmean(rows[:, 2]):.0f}"
    print(f"{name:45s} n={len(rows)} stat={rows[:,0].mean():.3f} post={rows[:,1].mean():.3f} rec={rec_str} final={rows[:,3].mean():.3f} regret={rows[:,4].mean():.0f}")
LABELS = {
    "linucb": "LinUCB",
    "cts": "CTS",
    "banditron": "Banditron",
    "nb2 sgd mse sigmoid beta=1.0": "NB2 (paper)",
    "nb2 adam ce leaky beta=1.0": "NB2 (updated)",
    "nb3 sgd mse sigmoid beta=1.0 fb=all": "NB3 (paper)",
    "nb3 adam ce leaky beta=1.0 fb=all": "NB3 (updated)",
}

# drift plot
plt.figure(figsize=(3.4, 2.3))
x = np.arange(420_000, 800_000, 1000)
for name in ["nb2 sgd mse sigmoid beta=1.0", "nb2 adam ce leaky beta=1.0",
             "nb3 sgd mse sigmoid beta=1.0 fb=all", "nb3 adam ce leaky beta=1.0 fb=all"]:
    if name in runs:
        curves = [rolling(r)[x] for r in runs[name].values()]
        plt.plot((x + WIN) / 1000, np.mean(curves, axis=0), label=LABELS[name])
plt.axvline(DRIFT / 1000, color="gray", ls=":")
plt.xlabel("step (thousands)")
plt.ylabel("accuracy (10k window)")
plt.legend(fontsize=6)
plt.savefig("results/fig_drift.pdf", bbox_inches="tight")

# regret plot
plt.figure(figsize=(3.4, 2.3))
for name in ["linucb", "cts", "banditron", "nb2 sgd mse sigmoid beta=1.0", "nb2 adam ce leaky beta=1.0",
             "nb3 sgd mse sigmoid beta=1.0 fb=all", "nb3 adam ce leaky beta=1.0 fb=all"]:
    if name in runs:
        reg = np.mean([np.cumsum(0.93 - r) for r in runs[name].values()], axis=0)
        plt.plot(np.arange(0, len(reg), 2000) / 1000, reg[::2000] / 1000, label=LABELS[name],
                 ls=":" if name == "cts" else "-")
plt.axvline(DRIFT / 1000, color="gray", ls=":")
plt.xlabel("step (thousands)")
plt.ylabel("cumulative regret (thousands)")
plt.legend(fontsize=6)
plt.savefig("results/fig_regret.pdf", bbox_inches="tight")