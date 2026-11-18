"""Predicted (kernel statistics, no training) vs measured (sweeps) optimal Adam base lr; markdown tables to stdout,
everything to logs/summary.json."""
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

import qrisk

STEPS, BATCH, WARMUP, BETA1, SEQ = 1000, 16, 50, 0.9, 32
GRID = np.logspace(-5, -0.5, 136)


def predict(lam, mu, nu, steps=STEPS, warmup=WARMUP):
    risk = qrisk.exact_risk(GRID, lam, mu, nu, BATCH, steps, warmup, BETA1)
    c, edge = qrisk.argmin_c(GRID, risk)
    cf = qrisk.closed_form(lam, mu, nu, BATCH, steps, c)
    window = 1 / (c * steps)
    return dict(c=c, edge=edge, closed=cf["c"], alpha=cf["alpha"], lam_min=float(lam[lam > 0].min()),
                window=window, below_window=int((lam < window).sum()),
                mu_share_below_2window=float(mu[lam < 2 * window].sum() / mu.sum()))


def debiased(mu):
    """Data-only label-noise floor removal: subtract the median per-mode mass (flat floor assumption)."""
    return np.clip(mu - np.median(mu), 0, None)


def modes_from(k, cmat, e):
    n = len(e)
    lam, vec = np.linalg.eigh(k)
    lam = np.clip(lam, 0, None)
    mu = (vec.T @ e) ** 2 / (2 * n)
    proj = (vec.T @ cmat) / np.sqrt(n * np.maximum(lam, 1e-30))[:, None]
    nu = np.where(lam > 1e-12 * lam.max(), proj.var(1, ddof=1), 0)
    return lam, mu, nu


def kernel_predictions(path, steps=STEPS, warmup=WARMUP):
    d = np.load(path)
    out = {}
    lam, nu = d["all/lam"], d["all/nu"]
    out["oracle"] = predict(lam, d["all/mu_oracle"], nu, steps, warmup)
    out["observed"] = predict(lam, d["all/mu_observed"], nu, steps, warmup)
    out["observed_debiased"] = predict(lam, debiased(d["all/mu_observed"]), nu, steps, warmup)
    out["groups"] = {g: predict(d[f"{g}/lam"], d[f"{g}/mu_oracle"], d[f"{g}/nu"], steps, warmup)["c"]
                     for g in d["groups"]}
    out["trace"] = float(lam.sum())
    out["lam_max"] = float(lam.max())
    return out, d


def subsample_curve(d, sizes):
    k, cmat, eo = d["all/K"].astype(float), d["all/C"].astype(float), d["e_oracle"]
    res = {}
    for n in sizes:
        if n > len(eo):
            continue
        lam, mu, nu = modes_from(k[:n, :n] * len(eo) / n, cmat[:n], eo[:n])    # K is stored as Phi Phi^T / N
        res[n] = predict(lam, mu, nu)["c"]
    return res


def measured(path):
    runs = [json.loads(line) for line in open(path)]
    by = defaultdict(dict)
    for r in runs:
        by[r["seed"]][r["lr"]] = r["excess"]
    lrs = sorted({r["lr"] for r in runs})
    seeds = sorted(s for s in by if all(lr in by[s] for lr in lrs))
    table = np.array([[by[s][lr] for lr in lrs] for s in seeds])
    lrs = np.array(lrs)

    def opt(tab):
        mean = tab.mean(0)
        return qrisk.argmin_c(lrs, np.where(np.isfinite(mean), mean, np.inf))[0]

    rng = np.random.default_rng(0)
    boots = [opt(table[rng.integers(0, len(seeds), len(seeds))]) for _ in range(2000)]
    return dict(lrs=lrs.tolist(), seeds=seeds, mean=table.mean(0).tolist(),
                se=(table.std(0, ddof=1) / math.sqrt(len(seeds))).tolist() if len(seeds) > 1 else None,
                c=opt(table), per_seed=[opt(table[i : i + 1]) for i in range(len(seeds))],
                boot=np.log(boots).tolist())


def mlp_rows():
    rows = []
    for path in sorted(glob.glob("logs/mlp_*.json")):
        r = json.load(open(path))
        lrs = np.array(sorted({x["lr"] for x in r["sweep"]}))
        tab = np.array([[x["loss"] for x in r["sweep"] if x["lr"] == lr] for lr in lrs]).T
        rng = np.random.default_rng(0)
        boots = [qrisk.argmin_c(lrs, tab[rng.integers(0, 3, 3)].mean(0))[0] for _ in range(2000)]
        c_meas = qrisk.argmin_c(lrs, tab.mean(0))[0]
        grid = np.array([c for c, _ in r["full"]["curve"]])
        pred_curve = np.array([v for _, v in r["full"]["curve"]])
        at = np.interp(np.log(c_meas), np.log(grid), pred_curve)
        rows.append(dict(run=os.path.basename(path)[4:-5], pred=r["full"]["c"], closed=r["full"]["closed"],
                         meas=c_meas, boot68=np.exp(np.percentile(np.log(boots), [16, 84])).tolist(),
                         sub128=float(np.mean(r["subsample"]["128"])), loss_meas=float(tab.mean(0).min()),
                         loss_pred=float(r["full"]["risk"]), pred_risk_at_meas=float(at)))
    return rows


def feature_rows():
    """Prediction (remaining horizon) from the kernel at init, after k steps of the tuned run, and at the proxy."""
    rows = {}
    for path in sorted(glob.glob("data/f_*_*.npz")):
        arch, tag = re.match(r"data/f_(\w+?)_(\w+)\.npz", path).groups()
        k = int(tag[1:]) if tag.startswith("k") else 0
        pred, _ = kernel_predictions(path, STEPS - k, max(0, WARMUP - k))
        rows[f"{arch}/{tag}"] = dict(oracle=pred["oracle"]["c"], observed=pred["observed"]["c"], trace=pred["trace"],
                                     lam_max=pred["lam_max"], lam_min=pred["oracle"]["lam_min"])
    return rows


def main():
    summary = {"kernel": {}, "subsample": {}, "measured": {}, "mlp": mlp_rows(), "feature": feature_rows()}
    for path in sorted(glob.glob("data/k_*_s*_n*.npz")):
        arch, seed, n = re.match(r"data/k_(\w+?)_s(\d)_n(\d+)\.npz", path).groups()
        pred, d = kernel_predictions(path)
        summary["kernel"][f"{arch}/s{seed}/n{n}"] = pred
        if seed == "0":
            summary["subsample"][f"{arch}/n{n}"] = subsample_curve(d, (512, 1024, 2048, 4096, 8192))
    for path in sorted(glob.glob("logs/sweep_*.jsonl")):
        arch = re.match(r"logs/sweep_(\w+)\.jsonl", path).group(1)
        summary["measured"][arch] = measured(path)
    os.makedirs("logs", exist_ok=True)
    with open("logs/summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("| arch | seed | N | oracle c* | observed c* | debiased c* | closed form | alpha fit | lam_min | window 1/(cT) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key, p in summary["kernel"].items():
        a, s, n = key.split("/")
        o = p["oracle"]
        print(f"| {a} | {s[1:]} | {n[1:]} | {o['c']:.2e} | {p['observed']['c']:.2e} | "
              f"{p['observed_debiased']['c']:.2e} | {o['closed']:.2e} | {o['alpha']:.2f} | {o['lam_min']:.3f} | "
              f"{o['window']:.3f} |")
    print("\n| arch | measured c* | bootstrap 68% | per-seed |")
    print("|---|---|---|---|")
    for a, m in summary["measured"].items():
        lo, hi = np.exp(np.percentile(m["boot"], [16, 84]))
        print(f"| {a} | {m['c']:.2e} | [{lo:.2e}, {hi:.2e}] | {', '.join(f'{c:.2e}' for c in m['per_seed'])} |")
    print("\n| MLP control | predicted c* | closed form | N=128 subsample | measured c* | bootstrap 68% | "
          "min loss meas / pred |")
    print("|---|---|---|---|---|---|---|")
    for m in summary["mlp"]:
        print(f"| {m['run']} | {m['pred']:.2e} | {m['closed']:.2e} | {m['sub128']:.2e} | {m['meas']:.2e} | "
              f"[{m['boot68'][0]:.2e}, {m['boot68'][1]:.2e}] | {m['loss_meas']:.4f} / {m['loss_pred']:.4f} |")
    print("\n| feature check (N=2048) | oracle c* (remaining T) | observed c* | trace | lam_max | lam_min |")
    print("|---|---|---|---|---|---|")
    for key, f in summary["feature"].items():
        print(f"| {key} | {f['oracle']:.2e} | {f['observed']:.2e} | {f['trace']:.0f} | {f['lam_max']:.1f} | "
              f"{f['lam_min']:.3f} |")
    print("\nsubsample (oracle c* vs N):", json.dumps(summary["subsample"], default=lambda x: round(float(x), 6)))


if __name__ == "__main__":
    main()
