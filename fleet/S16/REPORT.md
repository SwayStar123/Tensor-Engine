# F200-S16: emission chain differential (master bbf02df)

**Result: NEGATIVE.** No disagreement between any public way of building the optimizer, and none against the
derivation's coefficient at the user's size, on the six completed cases. One low-severity observation (documented
behaviour). The unit-gauge case did not finish in the time box, so non-unit multipliers are **not covered**.

## What ran

`fleet/S16/emit_diff.py` (per-case JSON in `fleet/S16/out/`), `fleet/S16/probes.py`. Verified core built
(`tools/build_core.py`, elan 4.34.1); without it every `param_groups` call refuses (`core.sign_of_product`).

| case | model | optimizer | targets (reference) | groups | disagreements |
|---|---|---|---|---|---|
| mlp | 3-layer tanh MLP with biases | ADAM | width 32, 128 (16) | 5 | 0 |
| decoder | pre-norm decoder, width x depth | ADAM | 64x2, 128x4 (32x2) | 19, 35 | 0 |
| moe | top-k routed experts (bmm dispatch) | ADAM | 32, 64 (16) | 5 | 0 |
| tied | `model_zoo` GPT, `tied=True` | ADAM | 96, 128 (64) | 16 | 0 |
| hyperp | MLP, `PRESETS["hyperp"]` (Muon/Adam on `Sphere`) | HYPERP | 32, 128 (16) | 5 | 0 |
| ngpt | GPT, `PRESETS["ngpt"]` optimizer (row sphere, raw step) | NGPT | 96, 128 (64) | 17 | 0 |
| tied_unit | tied GPT, unit gauge | ADAM | 96, 128 (64) | - | **not finished** (> 6 min, killed by the time box) |

Ways diffed per parameter (lr, eps, weight decay, betas; exact to 1e-12 relative, `two_hop` 1e-9):

1. `Traced.param_groups(optimizer=)` -> `EngineOptimizer(...).param_groups`
2. `Traced.param_groups(stock=True)` -> the named `torch.optim` class, read back by tensor
3. the same with the descriptor given
4. `export_rules` -> `json` -> `load_rules` -> ways 1 and 2
5. `codegen.generate(...).load()["optimizer"](model)`, from the rules and from the loaded rules
6. `read_optimizer(torch.optim.AdamW(...))` -> `derive_for` / `parameterize` -> `param_groups(**reading.bases)`
7. every base value as a per-engine-name mapping
8. two hops (reference -> other target -> target, the first hop's groups as per-name bases) against one hop

Expected: `Rule.<coefficient>.value(scale / reference, base)` evaluated directly (betas through the complement).
Init: `init_plan` / `Generated.init` values against `Rule.init_std.value(scale / traced base, base std)`, and the
executed tensor's RMS within 6 standard errors, for the traced, loaded and generated legs. Multipliers: every
`mup`-gauge rule is 1 and no parametrization is installed, in all legs.

Side probes (MLP, both widths), all 0 disagreements: AdamW with two user groups (own lr / eps, no decay on biases)
read back and rendered through stock and `EngineOptimizer`; SGD stock (`momentum=0.9`) against `EngineOptimizer`;
a downscale (reference 128, target 32).

Refusals seen, all documented: stock groups and `codegen` for a sphere / Muon rule
(`torch_bridge._stock`, README "use `EngineOptimizer`").

## Observation O1 (low; documented, not a disagreement)

Each parameter's base init std is the sample std of one seed-0 draw of the base build
(`tensor_engine/frontend.py:1680`, "relative error about 1/sqrt(2 numel)"), and `init_` scales that number, so a
small tensor's draw noise is frozen into every width.

```python
traced = trace(MLP, lambda m: (X,), (8, 16), {"x": "BF"}, objective=MSE)   # nn.Linear, biases on
traced.base_init["fc2.bias"]   # got ("normal", 0.1552); nn.Linear's law at width 8 is 1/sqrt(24) = 0.2041 (-24%)
traced.base_init["fc1.bias"]   # 0.2003 (-1.9%);  head.weight 0.2116 (+3.7%)
```

Two biases with the same law and the same rule (`init_std = 1`) start 29% apart at every target width. It is an
O(1) constant, so exponents are untouched. General fix, if wanted: `init_law.base_law` already classifies the law
from two draws; read the std from the recognised law's closed form (the module's `reset_parameters` bound for a
uniform / normal draw) and keep the sample std only for an unrecognised law, stating its error.

## Not covered

- Unit gauge (non-unit multipliers, `apply_multipliers(derivation=, seq_len=)`): `tied_unit` did not finish.
- Beta clocks other than 1 (no `training=` schedule), `base_steps` / decay readings, `confirmed=` premised sites
  (the decoder here has no QK-norm), marker multipliers and free-module factors.
- Values only: no step was executed (`tests/test_setup_oracle.py` covers execution).
