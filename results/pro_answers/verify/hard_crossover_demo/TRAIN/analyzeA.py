"""Tables for Part A from A_w*.json (all [numerical]; h columns evaluate T2's formulas on the measured inputs)."""
import json, math, sys
import numpy as np
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.train import _schedule

C2 = 0.979326          # REF_T2's two-time quadrature of Adam's long-run variance at (0.9, 0.95)
KINDS = ["wq", "wk", "wv", "wo", "w1", "w3", "w2"]
rng = np.random.default_rng(0)
Z = rng.standard_normal(400000)


def t_eff(steps, halflife, upto=None, ema=True):
    beta = 2 ** (-1 / halflife)
    T = steps if upto is None else upto
    w = []
    for t in range(1, T + 1):
        lr = _schedule(t - 1, steps, 0.02, 0.1)
        w.append(lr * ((1 - beta ** (T - t + 1)) if ema else 1))
    w = np.array(w)
    return w.sum() ** 2 / (w ** 2).sum()


def h_acc(T, rho2, PG, Px):
    """L4 closed law with the frozen-v readout F(r) = r/sqrt(1+r^2), r ~ N(0, rho2)."""
    r = Z * math.sqrt(max(rho2, 0))
    EF2 = np.mean(r * r / (1 + r * r))
    EFp = np.mean((1 + r * r) ** -1.5)
    Einv = np.mean(1 / (1 + r * r))
    D = T * EF2 + C2 * Einv
    C = EFp ** 2 * (T * max(rho2, 0) / PG + 1 / Px)
    return D / C - 1


def h_lin(T, rho2, PG, Px):
    return (1.00867 + T * rho2) / (T * rho2 / PG + 1 / Px) - 1


def h1(rho2, PG, Px):
    return math.pi / 2 * (1 + rho2) / (rho2 / PG + 1 / Px) - 1


def kind_rows(probe, which):
    rows = {}
    for k in KINDS:
        rows[f"b0.{k}"] = [probe[which][f"blocks.0.{'mixer' if k[0]=='w' and k[1] in 'qkvo' else 'mlp'}.{k}"]]
        rows[f"b1-3.{k}"] = [probe[which][f"blocks.{b}.{'mixer' if k[1] in 'qkvo' else 'mlp'}.{k}"] for b in (1, 2, 3)]
    rows["head"] = [probe[which]["out"]]
    return rows


def full(k):
    blk, kind = k.split(".")
    sub = "mixer" if kind[1] in "qkvo" else "mlp"
    return [f"blocks.0.{sub}.{kind}"] if blk == "b0" else [f"blocks.{b}.{sub}.{kind}" for b in (1, 2, 3)]


def gm(vals):
    vals = [v for v in vals if v is not None and math.isfinite(v) and v > 0]
    return math.exp(np.mean(np.log(vals))) if vals else float("inf")


def main(path):
    r = json.load(open(path))
    cfg = r["config"]
    steps, hl = cfg["steps"], cfg["ema_halflife"]
    Te_run = t_eff(steps, hl)
    print(f"# {path}: width {cfg['width']}, steps {steps}, stop {cfg['stop']}, log2 lr {cfg['log2_lr']}, B={cfg['batch']}x{cfg['seq']}")
    print(f"T_eff (schedule x EMA, full run) = {Te_run:.1f}; without EMA {t_eff(steps, hl, ema=False):.1f}")
    if "ema_val_loss" in r:
        print(f"final EMA val loss {r['ema_val_loss']:.4f} nats (unigram entropy 7.66)")
    ts = sorted(int(t) for t in r["probes"])
    keys = [f"b0.{k}" for k in KINDS] + [f"b1-3.{k}" for k in KINDS] + ["head"]
    names = {"b0": None}
    def get(t, which, k, field):
        p = r["probes"][str(t)][which]
        if k == "head":
            return [p["out"][field]]
        return [p[n][field] for n in full(k)]
    def rho_track(t, k):
        tr = r["rho2_track"][str(t)]
        return [tr["out"]] if k == "head" else [tr[n] for n in full(k)]
    for field, label in [("rho2", "rho^2 pooled, training batch B=8 (4-batch estimate)"),
                         ("rho2_row_median", "rho^2 row median, B=8 (2 batches)"),
                         ("rho2_big", "rho^2 pooled, B=32 probe"),
                         ("P_G", "P_Gbar pooled (1/(chi - 1/n)), B=8 pair"),
                         ("P_G_big", "P_Gbar pooled, B=32 pair"),
                         ("P_x_dweighted_pool", "P_x cross-batch, d^2-weighted pooled, B=8"),
                         ("P_x_unweighted", "P_x cross-batch, unweighted, B=8"),
                         ("P_x_big", "P_x cross-batch, d^2-weighted pooled, B=32"),
                         ("P_eff_in_row", "P300 in-batch P_eff (row mean, 1/n-corrected), B=8"),
                         ("P_eff_in_big", "P300 in-batch P_eff (row mean), B=32"),
                         ("eig_share_top1", "top-1 eigen-share of held-out input covariance"),
                         ]:
        print(f"\n## {label}  (b1-3: geometric mean over blocks 1-3; head: 2048 sampled rows for row stats)")
        print("| kind | " + " | ".join(f"t={t}" for t in ts) + " |")
        print("|---" * (len(ts) + 1) + "|")
        for k in keys:
            vals = []
            for t in ts:
                if field == "rho2":
                    v = rho_track(t, k)
                elif field.endswith("_big"):
                    base = {"rho2_big": "rho2_pool", "P_G_big": "P_G", "P_x_big": "P_x_dweighted_pool",
                            "P_eff_in_big": "P_eff_in_row"}[field]
                    v = get(t, "big", k, base)
                else:
                    v = get(t, "batch", k, field)
                vals.append(gm(v) if field != "rho2_row_median" else gm(v))
            print(f"| {k} | " + " | ".join(f"{v:.3g}" for v in vals) + " |")
    print("\n## softmax (probe batch B=8 / B=32)")
    print("| t | loss | sum_v pibar_v^2 | mean_p sum_v pi_v^2 | 1/sum pibar^2 | V_eff^H(pibar) |")
    print("|---|---|---|---|---|---|")
    for t in ts:
        s = r["probes"][str(t)]["softmax_big"]
        print(f"| {t} | {s['loss']:.3f} | {s['sum_pibar2']:.4g} | {s['mean_sum_pi2']:.4g} | {1/s['sum_pibar2']:.4g} | {s['Veff_H_pibar']:.4g} |")
    # M2
    print("\n## M2: corr(Gbar_t, Gbar_{t+D}) = <G_t,G'_{t+D}>/sqrt(<G_t,G'_t><G_{t+D},G'_{t+D}>), 4 batches B=8 per time")
    pairs = sorted(r["m2"], key=lambda s: tuple(int(x) for x in s.split("+")))
    print("| kind | " + " | ".join(pairs) + " |")
    print("|---" * (len(pairs) + 1) + "|")
    for k in keys:
        vals = []
        for pr in pairs:
            row = r["m2"][pr]
            ns = ["out"] if k == "head" else full(k)
            cross = sum(row[n]["cross"] for n in ns)
            a = sum(row[n]["self_t"] for n in ns)
            b = sum(row[n]["self_tD"] for n in ns)
            vals.append(cross / math.sqrt(a * b) if a > 0 and b > 0 else float("nan"))
        print(f"| {k} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    # rho2 fine track
    tt = sorted(int(t) for t in r["rho2_track"])
    print("\n## rho^2 pooled (B=8, 4 batches) at every M2 time")
    print("| kind | " + " | ".join(str(t) for t in tt) + " |")
    print("|---" * (len(tt) + 1) + "|")
    for k in keys:
        print(f"| {k} | " + " | ".join(f"{gm(rho_track(t, k)):.3g}" for t in tt) + " |")
    # fans
    print(f"\n## fans per kind: h_in (P300 step-1 in-batch), h1 (T2 step-1 fresh), h_acc at T_eff = 20, 100, run ({Te_run:.0f}), h_inf = L4 at T=1e6")
    print("inputs: rho^2 = 4-batch pooled B=8, P_Gbar = B=8 pooled, P_x = d^2-weighted pooled B=8; per matrix then geometric mean")
    hs = {}
    for t in ts:
        print(f"\n### t = {t}")
        print("| kind | rho^2 | P_x | P_Gbar | h_in | h1 | h_acc(20) | h_acc(100) | h_acc(run) | h_inf | T_mix=P_G/(rho^2 P_x) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for k in keys:
            ns = ["out"] if k == "head" else full(k)
            cols = {c: [] for c in ["rho", "px", "pg", "hin", "h1", "h20", "h100", "hrun", "hinf", "tmix"]}
            for n in ns:
                b = r["probes"][str(t)]["batch"][n]
                rho = r["rho2_track"][str(t)][n]
                PG, Px = b["P_G"], b["P_x_dweighted_pool"]
                cols["rho"].append(rho)
                cols["px"].append(Px)
                cols["pg"].append(PG)
                cols["hin"].append(b["h_in_step1"])
                if rho > 0 and math.isfinite(PG) and math.isfinite(Px):
                    cols["h1"].append(h1(rho, PG, Px))
                    cols["h20"].append(h_acc(20, rho, PG, Px))
                    cols["h100"].append(h_acc(100, rho, PG, Px))
                    cols["hrun"].append(h_acc(Te_run, rho, PG, Px))
                    cols["hinf"].append(h_acc(1e6, rho, PG, Px))
                    cols["tmix"].append(PG / (rho * Px))
            g = {c: gm(v) for c, v in cols.items()}
            hs[(t, k)] = g
            print(f"| {k} | {g['rho']:.3g} | {g['px']:.3g} | {g['pg']:.3g} | {g['hin']:.3g} | {g['h1']:.3g} | {g['h20']:.3g} | {g['h100']:.3g} | {g['hrun']:.3g} | {g['hinf']:.3g} | {g['tmix']:.3g} |")
    return r


if __name__ == "__main__":
    main(sys.argv[1])
