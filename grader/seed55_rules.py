"""Seed 55: per-parameter rule refusals after parameterize, under every fuzzer optimizer and both gradient scales."""
import random
from experiments.fuzz.graphs import OPTIMIZERS, build, INIT_INDEPENDENT_OF
from experiments.fuzz.ops import random_ops_recipe
from tensor_engine import derive_for, parameterize
from tensor_engine.assumptions import Assumptions
g = build(random_ops_recipe(random.Random(55)))
for name, op in g.params.items(): print("param", name, [d.name for d in getattr(op, 'out_dims', ())], [d.name for d in getattr(op,'in_dims',())])
for oname, opt in OPTIMIZERS.items():
    for gs in ("training", "init"):
        try:
            d = derive_for(g, opt, Assumptions(gradient_scale=gs), init_independent_of=INIT_INDEPENDENT_OF)
            rules = parameterize(d, opt)
            ref = {n: r.refused for n, r in rules.items() if getattr(r, 'refused', None)}
            print(oname, gs, "derived; refused rules:", ref, "unstepped:", dict(d.unstepped))
        except Exception as e:
            print(oname, gs, "RAISED", type(e).__name__, str(e)[:300])
