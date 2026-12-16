"""Diagnosis (b): dff_w2 under the shipped conformance (pooled 3 seeds), and a measurement with W_down's init raised
from the derived n^-3/2 to n^-1 (the stability bound), to see whether the derived bound binds."""
import sys
from dataclasses import replace
from fractions import Fraction
import numpy as np

sys.path.insert(0, "audit")
from mut_graphs import gptm, MUTANTS  # noqa: E402
from tensor_engine import ADAM, Mono, validate  # noqa: E402

RATIOS = (1, 2, 4, 8)
BASE = {"vocab": 64, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32}
KW = dict(ratios=RATIOS, base=BASE, base_depth={}, batch=4, seq=8, gradient_scale="init")
WANT = ("W_down0", "W_down1", "b_down0", "act0", "res_mlp0", "W_up0")

cs = validate.conformance(gptm(**MUTANTS["dff_w2"]), ADAM, "width", seeds=3, **KW)
fail, unres = validate.gate(cs, 0.25)
print(f"conformance dff_w2 pooled 3 seeds: {len(cs)} checks, failing {len(fail)}, unresolved {len(unres)}")
for s in fail:
    print("  FAIL", s)
for s in unres:
    if any(w in s for w in WANT):
        print("  UNRES", s[:300])
for c in cs:
    if c.name in WANT:
        print(f"  {c.quantity:8s} {c.name:9s} engine {c.engine:+.2f} measured {c.measured:+.3f} se {c.se:.3f}"
              f"{' UNDET ' + str(c.undetermined)[:120] if getattr(c, 'undetermined', None) else ''}")


def raise_down(rules):
    return {k: replace(r, init_std=r.init_std + Mono.of(width=Fraction(1, 2))) if k in ("W_down0", "W_down1") else r
            for k, r in rules.items()}


for label, edit in (("derived", None), ("W_down init n^-1", raise_down)):
    d, rules, found, ex = validate.measure(gptm(**MUTANTS["dff_w2"]), ADAM, "width", RATIOS, BASE, {}, batch=4, seq=8,
                                           seeds=3, gradient_scale="init", edit_rules=edit)
    print(f"--- {label}: W_down0 init_std {rules['W_down0'].init_std}")
    for key in (("forward", "W_down0"), ("delta", "W_down0"), ("delta", "act0"), ("forward", "res_mlp0"),
                ("delta", "res_mlp0"), ("delta", "ln_f")):
        per = np.array([found[r][key] for r in RATIOS], dtype=float)
        sl = [np.polyfit(np.log2(RATIOS), np.log2(per[:, s]), 1)[0] for s in range(per.shape[1])]
        print(f"  {key}: per-seed slopes " + " ".join(f"{x:+.3f}" for x in sl) + f"  @r1 {per[0].mean():.3g} @r8 {per[-1].mean():.3g}")
