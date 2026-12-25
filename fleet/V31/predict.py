"""Phase 1 (forward only): the final gain's finite-size term predicted per width, before any gain gradient is run.

Per width, seed and batch: from the init draw's normalised stream Y (ln_f's output, [P, n]) and the head's executed
matrix W (logits = Y W^T, checked), the noise part's ms and the linearised coherent part
M_j = (c/V) sum_p Y_pj (W^T C W Y_p)_j, split into its diagonal (Stein mean) and off-diagonal terms; the ratios
R = ms(diag)/ms(N), rho = ms(M)/ms(N), K = ms(offdiag)/ms(diag); the closed form R = P sigma^2 (1 - 1/V) at the head's
rule (std 1/sqrt(n0) at the base n0, n^-1 along width; `GraphModel.predicted_rms` took > 90 s per model here).

    python fleet/V31/predict.py fleet/V31/predictions.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from common import BATCHES, HIGH, LOW, O4, RATIOS, SEEDS, SEQ, BASE, crossover, derivation, draw, gain_params, slope


def terms(model, inputs) -> dict:
    with torch.no_grad():
        (logits,), rec = model(None, inputs=inputs, record=True)
    (y,) = rec["ln_f"]
    y, z = y.double().flatten(0, 1), logits.double().flatten(0, 1)        # [P, n], [P, V]
    (w,) = gain_params(model, "unembed")
    w = w.detach().double()                                             # executed head: z = y w^T (`identity_error`)
    P, n = y.shape
    V = z.shape[1]
    out = {"P": P, "n": n, "V": V, "logits_ms": z.pow(2).mean().item(), "stream_ms": y.pow(2).mean().item()}
    s2 = w.var(0, unbiased=False)                                       # Var_a W_aj
    noise = (y.pow(2) * s2).sum(0)                                      # ms_y(N_j) / c^2
    diag = noise                                                        # the Stein mean / c: sum_p Y_pj^2 s_j^2
    wc = w - w.mean(0)
    lin = (y * (y @ (wc.T @ wc))).sum(0) / V                            # M_j / c, linearised
    off = lin - diag
    S = y.T @ y if n <= 4096 else None
    out.update(R=(diag.pow(2).mean() / noise.mean()).item(), rho=(lin.pow(2).mean() / noise.mean()).item(),
               K=(off.pow(2).mean() / diag.pow(2).mean()).item(),
               r_eff=(S.trace() ** 2 / S.pow(2).sum()).item(), head_var=w.var().item(),
               identity_error=((y @ w.T - z).abs().max() / z.abs().max()).item())
    return out


def main(path: str):
    results = {}
    for batch in BATCHES:
        d, rules = derivation(batch)
        rows = []
        for ratio in RATIOS:
            per_seed = []
            for seed in SEEDS:
                model, shape, inputs, _ = draw(d, rules, ratio, seed, batch)
                t = terms(model, inputs)
                n0 = BASE["d_model"]
                t["R_engine"] = batch * SEQ * (n0 / t["n"] ** 2) * (1 - 1 / t["V"])
                per_seed.append(t)
            row = {k: float(np.exp(np.mean([np.log(s[k]) for s in per_seed]))) for k in per_seed[0] if k != "identity_error"}
            row["identity_error"] = max(s["identity_error"] for s in per_seed)
            rows.append(row)
            print(batch, row, flush=True)
        widths = [r["n"] for r in rows]
        summary = {"n_star": crossover(widths, [r["rho"] for r in rows]),
                   "n_star_diag": crossover(widths, [r["R"] for r in rows]),
                   "n_star_engine": crossover(widths, [r["R_engine"] for r in rows])}
        for label, keep in (("low", LOW), ("high", HIGH), ("o4", O4)):
            for key in ("rho", "R", "R_engine"):
                summary[f"bend_{key}_{label}"] = 0.5 * slope(widths, [1 + r[key] for r in rows], keep)
        results[str(batch)] = {"rows": rows, "summary": summary}
        print(batch, summary, flush=True)
    grad = {name: str(getattr(d.params[name], "eps_gradient", None)) for name in ("ln_f", "ln_attn0", "ln_mlp0")}
    json.dump({"results": results, "engine_gradient": grad}, open(path, "w"), indent=1)
    print(grad)


if __name__ == "__main__":
    main(sys.argv[1])
