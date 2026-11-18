"""Tables for the report: implied condition-(1) spread, regrets vs free per-group tuning (held-out seeds), cross-arch
and cross-dataset transfer, proxy and kappa-drift comparisons. Prints markdown; writes results/analysis.json."""
import json, math, os
import numpy as np
import tiny
from sweep import movement

ARCHS, DATAS = ("dense", "gdn", "kda"), ("prose", "code")


def spread(v):
    x = np.log2(np.array(list(v.values())))
    return float(x.std()), float(x.max() - x.min())


def main():
    out = {}
    for a in ARCHS:
        for d in DATAS:
            f = f"results/{a}_{d}.summary.json"
            if not os.path.exists(f):
                continue
            S = json.load(open(f))
            if "free" not in S:
                continue
            data = tiny.corpus(d)
            m0 = tiny.build(a, 0)
            c = S["free"]["lrs"]
            rho = movement(m0, data, c)                      # first-step RMS logit movement at c*_g
            kc = {g: S["kappa_sec"][g] * c[g] for g in c}    # kappa_sec(1e-3) * c*_g
            r = {"lrs_free": c, "rho_star": rho, "kappa_c": kc,
                 "rho_spread_log2": spread(rho), "kappa_c_spread_log2": spread(kc),
                 "kappa_der_over_sec_log2": {g: math.log2(S["kappa_der"][g] / S["kappa_sec"][g]) for g in c},
                 "rays": {n: {"D": v["D"], "loss_seed0": v["loss"]} for n, v in S["rays"].items()},
                 "free_seed0": S["free"]["loss"]}
            if "eval" in S:
                ev = {n: np.array(v) for n, v in S["eval"].items()}
                fr = ev["free"]
                r["eval_mean"] = {n: float(v.mean()) for n, v in ev.items()}
                r["regret_vs_free"] = {n: [float((v - fr).mean()), float((v - fr).std(ddof=1) / math.sqrt(len(v)))]
                                       for n, v in ev.items() if n != "free"}
                r["transfer"] = S.get("transfer", {})
            if "kappa_end" in S:
                ke, k0 = S["kappa_end_sec"], S["kappa_sec"]
                lr = {g: math.log2(ke[g] / k0[g]) for g in k0}
                mu = np.mean(list(lr.values()))
                r["kappa_drift_log2_centered"] = {g: v - mu for g, v in lr.items()}
            p = f"results/{a}_{d}.proxy.json"
            if os.path.exists(p):
                P = json.load(open(p))
                gs = sorted(c)
                from scipy.stats import spearmanr
                r["proxy"] = P
                r["spearman_rho_vs_snr"] = float(spearmanr([rho[g] for g in gs],
                                                           [P[g]["snr_per_sample"] for g in gs]).correlation)
                r["spearman_rho_vs_signcoh"] = float(spearmanr([rho[g] for g in gs],
                                                               [P[g]["sign_coherence"] for g in gs]).correlation)
            out[f"{a}_{d}"] = r
    for a in ARCHS:
        if all(f"{a}_{d}" in out for d in DATAS):
            p, q = out[f"{a}_prose"]["lrs_free"], out[f"{a}_code"]["lrs_free"]
            x = np.array([math.log2(p[g] / q[g]) for g in sorted(p)])
            out[f"{a}_cross_dataset"] = {"log2_ratio_prose_over_code": dict(zip(sorted(p), x.tolist())),
                                         "std_log2": float(x.std()), "range_log2": float(x.max() - x.min())}
    json.dump(out, open("results/analysis.json", "w"), indent=1)
    for k, r in out.items():
        print("##", k)
        for kk, v in r.items():
            if kk in ("proxy", "lrs_free"):
                continue
            print(f"- {kk}: " + json.dumps(v, default=lambda o: o)[:900])


if __name__ == "__main__":
    main()
