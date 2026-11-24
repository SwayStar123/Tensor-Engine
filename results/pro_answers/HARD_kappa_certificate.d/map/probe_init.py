"""The init forward of the limit (as `tp.kappa._stepped` builds it, every group frozen) on one joint B=1 probe pair:
per op of block 0 and the head, the value's orders r^e and the r^0 coefficient's mean / RMS / min / max over its
entries. Usage: python probe_init.py --variant kda --virtual 2 [--vocab 512]"""
import argparse, sys, time
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
torch.set_num_threads(1)
from experiments.demos import architecture_part as ap
from tensor_engine import ADAM
from tensor_engine.tp import kappa
from tensor_engine.tp.program import LimitModel
from tensor_engine.torch_optim import DEFAULT_EPS

p = argparse.ArgumentParser()
p.add_argument("--variant", default="gdn")
p.add_argument("--virtual", type=int, default=2)
p.add_argument("--vocab", type=int, default=None)
p.add_argument("--blocks", default="blocks.0.,norm.weight,out.weight,tok.weight")
a = p.parse_args()
cfg = ap.proxy(a.variant)
if a.vocab:
    cfg = replace(cfg, vocab=a.vocab)
model = ap.graph_model(cfg)
data = ap.data_law(model)
gen = torch.Generator().manual_seed(0)
b = [kappa.probe(model.graph, model.shape.base, 1, 32, data, gen) for _ in range(2)]
tokens = torch.cat([b[0][0], b[1][0]])
rules = {n: replace(r, lr=None) for n, r in model.rules.items()}
limit = LimitModel(model.graph, model.derivation, rules, ADAM, dict(model.shape.base), dict(model.shape.base_depth),
                   dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS, betas=tuple(cfg.betas),
                   virtual=a.virtual, sample=kappa.SAMPLE * a.virtual, seed=0)
t = time.time()
values = limit.forward(tokens, step=0)
print(f"forward {time.time() - t:.0f}s; tokens {tuple(tokens.shape)}")
prefixes = a.blocks.split(",")
for op in limit.graph.ops:
    key = (op.output.name, 0)
    if key not in values:
        continue
    names = [op.output.name] + [i.name for i in op.inputs]
    if not any(n.startswith(pfx) for n in names for pfx in prefixes) and op.output.name not in ("normalize", "normalize_1", "silu", "silu_1", "silu_2", "sigmoid", "bounded_decay", "delta_rule", "rms_norm", "sigmoid_1", "mul", "view", "view_3", "reshape"):
        continue
    node = values[key]
    v = node.value
    orders = sorted(v.terms, reverse=True)
    c = v.coef(0)
    stats = "r^0: none" if c is None else (f"r^0 mean {c.mean():+.4g} rms {c.pow(2).mean().sqrt():.4g} "
                                          f"min {c.min():+.4g} max {c.max():+.4g}")
    print(f"{op.kind:11s} {op.output.name:38s} axes={[getattr(x, 'name', x) for x in node.axes]} shape={tuple(node.shape)} "
          f"orders={[str(e) for e in orders]} {stats} refused={sorted(node.refused)[:1]}")
