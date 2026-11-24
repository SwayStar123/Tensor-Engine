"""The limit's explicit parameter inits (as `tp.kappa._stepped` builds the LimitModel) against the trained network's
`Traced.base_init` (what `arms.initialize` -> `Traced.init_` applies): stats of each explicit array of block 0, the
final norm, the head and the embedding."""
import argparse, sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
torch.set_num_threads(1)
from experiments.demos import architecture_part as ap
from experiments.release import arms
from tensor_engine import ADAM
from tensor_engine.tp import kappa
from tensor_engine.tp.program import LimitModel, GrownMatrix
from tensor_engine.torch_optim import DEFAULT_EPS
p = argparse.ArgumentParser()
p.add_argument("--variant", default="kda")
p.add_argument("--virtual", type=int, default=2)
p.add_argument("--vocab", type=int, default=512)
a = p.parse_args()
cfg = replace(ap.proxy(a.variant), vocab=a.vocab)
traced, derivation, rules = arms.derived(cfg)
model = ap.graph_model(cfg)
limit = LimitModel(model.graph, model.derivation, {n: replace(r, lr=None) for n, r in model.rules.items()}, ADAM,
                   dict(model.shape.base), dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0,
                   base_eps=DEFAULT_EPS, betas=tuple(cfg.betas), virtual=a.virtual, seed=0)
for key, prm in limit.params.items():
    name = key.rsplit("__", 1)[0]
    if not (name.startswith("blocks.0.") or name in ("norm.weight", "out.weight", "tok.weight")):
        continue
    base = traced.base_init.get(name)
    if isinstance(prm, GrownMatrix):
        print(f"{name}: GrownMatrix scale {prm.scale} (W x per unit input RMS; c_in {prm.c_in} c_out {prm.c_out}); "
              f"base_init {base}")
        continue
    c = prm.value.coef(0) if prm.value.coef(0) is not None else None
    terms = {str(e): tuple(t.coef.shape) for e, t in prm.value.terms.items()}
    if c is None:
        e = max(prm.value.terms) if prm.value.terms else None
        c = prm.value.terms[e].coef if e is not None else None
        lab = f"r^{e}"
    else:
        lab = "r^0"
    s = "zero" if c is None else (f"{lab} mean {c.mean():+.4g} std {c.std():.4g} min {c.min():+.4g} max {c.max():+.4g}")
    print(f"{name}: explicit {tuple(prm.shape)} terms {terms} {s}; base_init {base}; limit init {limit.init[name]}")
