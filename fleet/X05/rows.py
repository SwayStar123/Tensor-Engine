"""F200-X05: every `tp.compare` row of one (graph, opt) for the named tensors / parameters.

    python fleet/X05/rows.py GRAPH OPT NAME...
"""
import sys
from dataclasses import replace

from tensor_engine import derive_for, parameterize
from tensor_engine.tp.compare import compare

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from diff_tp import GRAPHS, LR, OPTS, batch     # noqa: E402

name, opt_name, *names = sys.argv[1:]
build, base, base_depth = GRAPHS[name]
g, opt = build(), OPTS[opt_name]
base = {**{k: 1 if k == "one" else 16 for k in g.dims}, **base}
d = derive_for(g, opt, init_independent_of=("depth",))
at_init = derive_for(g, opt, replace(d.assumptions, gradient_scale="init"), init_independent_of=("depth",))
tokens, targets, inputs = batch(g, base)
rows = compare(g, d, parameterize(d, opt), opt, base, tokens, targets, 3, base_depth=base_depth,
               base_lr=LR[opt_name], virtual=64, sample=256, init_derivation=at_init, inputs=inputs)
for r in rows:
    if r.name.split("@")[0] in names:
        print(r.kind, "|", r)
for n in names:
    if n in d.params:
        p = d.params[n]
        print(n, "sigma", p.sigma, "mu", p.mu, "grad", p.grad, "init grad", at_init.params[n].grad)
    if n in d.delta:
        print(n, "delta", d.delta[n], "grad", d.grad.get(n), "init grad", at_init.grad.get(n))
for s in d.stated:
    print("stated:", str(s)[:200])
