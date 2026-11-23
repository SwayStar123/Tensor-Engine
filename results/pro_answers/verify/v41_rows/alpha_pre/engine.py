"""What the engine derives for the hyper-connection read gates of the V4.1 CPU release: both gradient readings, the
rule, the copy null and the statements."""
from dataclasses import replace
from common import *
from tensor_engine.assumptions import GradientScale
from tensor_engine.onset import block_null, onset
from tensor_engine.provenance import scoped, zero_set
from tensor_engine.solve import evaluate_resolved

r, base, fixed, roles_at = setup()
d = r.derivation
with scoped(zero_set(d)):
    init = evaluate_resolved(r.traced.graph, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                             d.evaluated_factors)
print("derivation gradient_scale:", d.assumptions.gradient_scale)
null = block_null(d.graph, zero_set(d))
print("block_null:", sorted(null))
for hc in ("enc.0.attn", "enc.0.moe", "dec.0.attn", "dec.0.moe"):
    for p in ("alpha_pre", "base_pre", "fn.weight"):
        name = f"{hc}.hc.{p}"
        rule = r.rules[name]
        print(f"{name}: grad training {d.params[name].grad} init {init.params[name].grad} eps_gradient "
              f"{d.params[name].eps_gradient} | rule init_std {rule.init_std} mult {rule.multiplier} lr {rule.lr} "
              f"eps {rule.eps} wd {rule.weight_decay} | block_null {name in null} | stated "
              f"{[s.name for s in rule.assumes]}")
