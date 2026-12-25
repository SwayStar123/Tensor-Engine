"""F200-V17: the engine's derived coefficients for a QK-normed attention block (gains and q / k projections)."""
import sys

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.model_zoo.models import transformer

graph = transformer(n_layers=1, qk_norm=True)
for name, optimizer in (("ADAM", ADAM), ("SGD", SGD)):
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)
    print(f"== {name}")
    for rule in rules.values() if isinstance(rules, dict) else rules:
        print(f"{rule.param:12s} mult={rule.multiplier} init={rule.init_std} lr={rule.lr} eps={rule.eps} "
              f"status={rule.status}")
    if "-v" in sys.argv:
        print(derivation)
