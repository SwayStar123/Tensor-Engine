"""Probe: timm_vit_fixed_heads vs hf_vit_fixed_heads lint, and the score contraction's init coherence in each."""
from experiments.lint_demo import traced
from tensor_engine import ADAM, derive_for, lint, provenance

for name in ("hf_vit_fixed_heads", "timm_vit_fixed_heads"):
    t = traced(name)
    print("==", name, flush=True)
    for f in lint(t):
        print("  finding", f.kind, f.params, "|", f.reason[:300], "|", getattr(f, "scaling", ""), flush=True)
    g = t.graph
    d = derive_for(g, ADAM)
    for c in provenance.init_coherence(g):
        if c.kind == "contract":
            op = g.tensors[c.op].producer
            print("  contract", c.op, "inputs", [x.name for x in op.inputs], "over", [x.name for x in c.over],
                  "coherent", [x.name for x in c.coherent], "engine", [x.name for x in c.engine], "reason", c.reason[:200],
                  "fwd", d.forward[c.op], flush=True)
    for p in sorted(d.params):
        if "qkv" in p or "q_proj" in p or "k_proj" in p:
            r = d.params[p]
            print("  param", p, "sigma", r.sigma, "mu", r.mu, "mult", getattr(r, "multiplier", None), flush=True)
