"""F1: `earliest_layer` subtracts use names from parameter names, so depth-tied parameters are not left out."""
import sys
from tensor_engine import ADAM, SGD, derive_for, solve
from tensor_engine.model_zoo import models as M

builders = {
    "deep_transformer(tied)": lambda: M.deep_transformer(tied_depth=True),
}
for extra in sys.argv[1:]:
    builders[extra] = getattr(M, extra)
for label, build in builders.items():
    for opt in (ADAM, SGD):
        g = build()
        d = derive_for(g, opt, init_independent_of=("depth",))
        sites = set(solve._tied_gradient_gains(d.graph, d.assumptions))
        tied = {d.graph.tensors[s].producer.param.name for s in sites}
        own = set(d.graph.params) - sites            # the line at solve.py:8882
        print(label, opt.name if hasattr(opt, "name") else opt)
        print("  tied parameters:", sorted(tied))
        print("  got      tied parameters left in `own`:", sorted(tied & own))
        print("  expected tied parameters left in `own`: []")
        print("  tied parameters with layer readings:", {n: d.params[n].layer_grads for n in sorted(tied)
                                                         if d.params[n].layer_grads})
