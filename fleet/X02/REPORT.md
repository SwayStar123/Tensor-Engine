F200-X02 | NEGATIVE | abc-symmetry holds: 48/48 cases, 0 coefficient mismatches, execution equal to 8e-15; one anchoring caveat

# F200-X02: abc-symmetry of emitted coefficients and their execution

Master bbf02df, verified core built, torch 2.16, float64. Scripts: `abc_symmetry.py` (sweep), `extras.py`; raw output
`sweep.log`, `extras.log`, `results.json`.

## Method

A test gauge `Moved(theta)` puts `width^theta` on chosen parameters' multipliers (`Gauge.multiplier`); the default
`MultiplierFree` is the reference. Expected stored-coefficient shifts per unit theta:

| optimizer | init | lr | eps | lr·wd |
|---|---|---|---|---|
| SGD | -1 | -2 | n/a | 0 |
| Adam | -1 | -1 | +1 | 0 |
| Lion (sign) | -1 | -1 | n/a | 0 |
| Muon | -1 | -1 | +1 | 0 |

- Models (zoo): MLP, CNN (BatchNorm), GPT (LayerNorm, biases, SDPA), Llama (RMSNorm, RoPE, GQA, SwiGLU).
- Theta patterns: uniform +1/2 on every parameter (gains and biases included), -1 on matrices only, random per
  parameter from {-1, -1/2, 1/2, 1}.
- (1) Exponents compared exactly (`Mono` equality) for multiplier, init std, lr, eps and lr·wd, every parameter.
- (2) Both parameterizations built at 3x the trace base width (non-dyadic factors), `apply_multipliers`, `init_`
  (same seed), `EngineOptimizer` groups, 8 full-batch steps, with and without `base_weight_decay=0.1`. Outputs
  compared at init and after every step, relative to the init output norm.

## Result

- 48 cases (4 models x 4 optimizers x 3 thetas), each with and without decay: **0 coefficient mismatches**.
- Execution: init difference <= 4.6e-16, largest difference over the 8 steps 8.2e-15, while the outputs moved by
  0.11 to 4.3 (relative). No refusals, no errors.
- Tied-weight GPT (`tied=True`, uniform +1/2, decay 0.1): equal to 2.1e-15 for all four optimizers.

No engine defect found. Findings: 1 (a caveat, below).

## Finding 1 (caveat, not a derivation bug): gauge equivalence holds only when `reference` is the trace base build

Multipliers and inits are anchored at the trace's base build; lr / eps / wd at `param_groups(reference=...)`. With
`reference` away from the trace base, two gauge-equivalent rule sets given the same base constants train different
functions: at the reference build the moved gauge's multiplier is `(reference/base)^theta`, not 1.

```python
# extras.py (a): MLP, Adam, theta = 1/2 everywhere, target width 24, trace base 8
reference=8 : init 1.7e-16  step8 9.5e-16   (moved 3.3)
reference=16: init 1.7e-16  step8 1.4e+00   (moved 3.6)
```

- Where: `tensor_engine/frontend.py:1455` (multiplier moved by `ratios` to the trace base) against
  `tensor_engine/frontend.py:1288-1289` (groups get base x F(scale) / F(reference)).
- Consistent with the README's "each value has one anchor"; the consequence for gauges is not stated. Base constants
  tuned in one gauge carry to another only after a factor `(reference/base)^(k·theta)` per group (k from the table).
- General fix: anchor gauge multipliers (and the init that compensates them) at the same build as the optimizer
  values, or have `param_groups` state that base constants are gauge-specific unless `reference` is the trace base.

## Not covered

- Gradient-coupled L2 (`Chain(..., gradient_coupled_l2=True)`): renders only with `training=`; a default
  `TrainingScale()` gave undetermined lr and wd, and I did not configure a valid one. Its wd shift (+2 theta expected
  for any optimizer) is unchecked.
- `UnitInit` against `MultiplierFree` in execution: unit scaling also moves base gains and op constants, so it is not
  a pure abc move.
- Batch / duration schedules, depth and other axes, sphere manifolds, stock `torch.optim` groups.
- Width only, one target size per model, one data seed.
