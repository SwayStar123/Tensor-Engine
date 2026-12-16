"""Diagnosis: shipped measurement (validate.measure, GraphModel) of a mut_graphs mutant along width, per seed slopes
of selected quantities vs the engine's exponents; plus init softmax deviation from uniform.
Usage: diag_measure.py MUTANT [MUTANT...]"""
import sys
import numpy as np
import torch

sys.path.insert(0, "audit")
from mut_graphs import gptm, MUTANTS  # noqa: E402
from tensor_engine import ADAM, validate  # noqa: E402
from tensor_engine.torch_model import GraphModel, Shape  # noqa: E402
from tensor_engine.validate import _ratios_of  # noqa: E402

RATIOS, SEEDS = (1, 2, 4, 8), 3
BASE = {"vocab": 64, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32}
WANT = ("scores0", "scores1", "probs0", "q", "W_q0", "W_k0", "b_q0", "W_down0", "W_down1", "act0", "res_mlp0",
        "W_up0", "b_down0", "ln2_0", "ln_f")


def slope(vals):
    xs = np.log2(RATIOS)
    return float(np.polyfit(xs, np.log2(np.maximum(vals, 1e-300)), 1)[0])


def main(name, softmax_only=False):
    g = gptm(**MUTANTS[name])
    base = dict(BASE)
    if softmax_only:
        from tensor_engine import derive_for, parameterize
        d = derive_for(g, ADAM)
        rules = parameterize(d, ADAM)
        return softmax(g, d, rules, base)
    d, rules, found, ex = validate.measure(g, ADAM, "width", RATIOS, base, {}, batch=4, seq=8, seeds=SEEDS,
                                           gradient_scale="init")
    print(f"=== {name}  rules: " + ", ".join(f"{p}: sigma {d.scales[p].sigma} mu {d.scales[p].mu}"
                                             for p in ("W_q0", "W_k0", "b_q0", "W_down0") if p in d.scales))
    print("alpha:", {k: str(v) for k, v in getattr(d, "multipliers", {}).items()} if hasattr(d, "multipliers") else "")
    keys = sorted({k for r in found for k in found[r]}, key=str)
    for (q, n) in keys:
        if not any(w in n for w in WANT):
            continue
        per = np.array([found[r][(q, n)] for r in RATIOS], dtype=float)     # ratio x seed
        if per.ndim != 2:
            continue
        sl = [slope(per[:, s]) for s in range(per.shape[1])]
        eng = (d.forward.get(n) if q == "forward" else d.delta.get(n) if q == "delta" else None)
        if q in ("update", "param"):
            s = d.scales.get(n)
            eng = (s.mu if q == "update" else s.sigma) if s else None
        print(f"  {q:8s} {n:10s} seeds " + " ".join(f"{x:+.3f}" for x in sl) + f"  engine {eng}"
              f"  value@r1 {per[0].mean():.3g} @r8 {per[-1].mean():.3g}")
    softmax(g, d, rules, base)


def softmax(g, d, rules, base):
    """init softmax deviation from uniform, shipped GraphModel"""
    dev = {r: [] for r in RATIOS}
    scr = {r: [] for r in RATIOS}
    for r in RATIOS:
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            m = GraphModel(g, d, rules, Shape(base, _ratios_of({"width": float(r)}), {})).double()
            tokens = torch.randint(0, base["vocab"], (4, base["ctx"]))
            with torch.no_grad():
                _, rec = m(tokens, record=True)
            sc = rec["scores0"]
            sc = sc[0] if isinstance(sc, list) else sc
            scr[r].append(float(sc[torch.isfinite(sc)].pow(2).mean().sqrt()))
            p = rec["probs0"]
            p = p[0] if isinstance(p, list) else p
            live = (p > 0).double()
            u = live / live.sum(2, keepdim=True)        # [batch, query, key, heads]: softmax over keys
            dev[r].append(float(((p - u) / u.clamp_min(1e-300) * live).pow(2).sum() / live.sum()) ** 0.5)
    sper = np.array([scr[r] for r in RATIOS])
    print("  init scores0 RMS: seeds slopes " + " ".join(f"{slope(sper[:, s]):+.3f}" for s in range(SEEDS))
          + f"  @r1 {sper[0].mean():.3g} @r8 {sper[-1].mean():.3g}  engine forward {d.forward.get('scores0')}")
    per = np.array([dev[r] for r in RATIOS])
    print("  init softmax relative deviation from uniform-over-unmasked probs0: seeds slopes "
          + " ".join(f"{slope(per[:, s]):+.3f}" for s in range(SEEDS)) + f"  @r1 {per[0].mean():.3g} @r8 {per[-1].mean():.3g}")
    sys.stdout.flush()


if __name__ == "__main__":
    soft = "--softmax" in sys.argv
    for n in [a for a in sys.argv[1:] if a != "--softmax"]:
        main(n, soft)
