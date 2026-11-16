"""Target 4: rules built at one filter setting, executed at another.
(a) Rules on the traced MLP derived at the weak force with the filtered state noise-dominated at base betas
    DEFAULT_BETAS (filtered ratio 1/2 with Muon's Nesterov 0.95); groups rendered at other base betas: refused?
(b) The Muon filter reads no beta (its momentum is the transform's), so no dominance record is attached, but
    `EngineOptimizer(groups, momentum=mu)` (or a group's "momentum") re-sets the executed filter: the rule's
    noise-side read (factor at 0.95) silently stands at mu = 0.995, where the filtered ratio is above 1.
(c) Adam (slow/hybrid memory: filter reads beta1): rules at DEFAULT_BETAS rendered at (0.5, 0.99)."""
import dataclasses
import sys

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
from tests.test_mean_susceptibility import _MLP, _noise_side  # noqa: E402
from tests.derivation_grid import OPTIMIZERS  # noqa: E402
from tensor_engine import derive_for, parameterize  # noqa: E402
from tensor_engine.calculus import Orthogonal  # noqa: E402
from tensor_engine.frontend import trace  # noqa: E402
from tensor_engine.sde import FILTERED_DOMINANCE, _filter_constant  # noqa: E402
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer  # noqa: E402

import torch  # noqa: E402

traced = trace(_MLP, lambda m: (torch.randn(8, 16),), (16, 32), {"x": "BF"}, scale_bases={"batch": 8.0, "tokens": 8.0})
for name in ("muon", "adam"):
    optimizer = OPTIMIZERS[name]
    d = derive_for(traced.graph, optimizer)
    training = _noise_side(d, optimizer)
    rules = parameterize(d, optimizer, training=training, base_betas=DEFAULT_BETAS)
    records = {k: [o.reason for o in r.decided if o.name == FILTERED_DOMINANCE] for k, r in rules.items()
               if r.lr is not None}
    print(f"{name}: mean_noise_ratio {training.mean_noise_ratio:.4f}; dominance records {records}")
    print(f"  lr rules { {k: str(r.lr) for k, r in rules.items() if r.lr is not None} }")
    model = _MLP(16)
    scale = dict(traced.bases)
    for betas in (DEFAULT_BETAS, (0.5, 0.99), (0.95, 0.95)):
        try:
            groups = traced.param_groups(model, rules, scale, 1.0, 1e-8, optimizer=optimizer, base_betas=betas)
            print(f"  base_betas {betas}: accepted, rendered betas {[g['betas'] for g in groups][:1]}")
        except ValueError as error:
            print(f"  base_betas {betas}: refused ({str(error)[:150]})")
    if name == "muon":
        groups = traced.param_groups(model, rules, scale, 1.0, 1e-8, optimizer=optimizer, base_betas=DEFAULT_BETAS)
        for mu in (None, 0.995):
            opt = EngineOptimizer(groups, momentum=mu)
            transform = opt.param_groups[1]["transform"]
            factor = transform.momentum_filter(None).amplification
            print(f"  EngineOptimizer(momentum={mu}): accepted; executed momentum {transform.momentum}, filter "
                  f"amplification {factor:.3f}, filtered A/sigma {training.mean_noise_ratio * factor:.3f} (the rule "
                  "read it at 0.5: noise side)")
        print(f"  Orthogonal(momentum=0.995) filter factor {Orthogonal(momentum=0.995).momentum_filter(None).amplification:.3f}"
              f" vs 0.95 {Orthogonal(momentum=0.95).momentum_filter(None).amplification:.3f}")
