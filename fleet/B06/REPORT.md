F200-B06 | NEGATIVE | no wrong coefficient reproduced on master bbf02df; two silent mis-readings found (bool `add` law, scheduler-scaled base lr)

# F200-B06: break-it of master's last five commits

Box: cloud session, torch + verified core built (`tools/build_core.py`, exit 0). About 45 min.

## Coverage (honest)

| commit | attacked | how |
|---|---|---|
| bbf02df ATen lowering | yes | 93 op variants lowered and executed by the term interpreter vs torch (`lowering_diff.py`); 17 lowered/reference pairs through `trace` + `derive_for` (`rules_diff.py`); 6 extent-literal / rare-disagreement probes (ad hoc, results below) |
| bbf02df torch.optim reading | yes | 13 class/flag configurations, 8 steps each, the read transform's `execute` vs the torch class's own step (`reader_exec.py`); scheduler and resumed-state probes |
| bbf02df softmax rows as products | no | not reached |
| 7217055 norm degrees / ray query | no | diff header read only |
| 2a00b92 one action ratio | no | not reached |
| 29da406 expert floor / two-scale router | read only | diff read, no input built |
| 06cdb37 leaf transfers / monomial law | no | not reached |

Three and a half of the five commits are untested here: this report says nothing about them.

## Findings

### 1. `bool + bool` is read as an arithmetic sum; torch computes OR  (defect, no coefficient change shown)

`tensor_engine/aten_lowering.py:163` (`"add": _scaled("add")`): the law ignores `a["booleans"]`. torch's `add` of two
bool tensors is bool (saturating: logical OR); the term is `1[a] + 1[b]`, which is 2 where both hold.

```
PYTHONPATH=. python fleet/B06/lowering_diff.py bool_add
WRONG   bool_add: max|got - torch| = 1          # ((x > 0) + (y > 0)).to(float): got 2, torch 1
```

End to end it is caught only by the sampled graph-equals-model check, with a message that does not name the op
(`a * ((a > 0) + (b > 0))`: `FrontendError: graph check output differs (max abs difference 0.545)`). Where the trace
sample holds no both-true entry the wrong term is accepted with no refusal and no stated premise:
`a * aten.add.Tensor(a > 4.0, b > 4.0)` traces, derives, `issues`/`unsound` empty. In that case the coefficients equal
the `logical_or` spelling's, so **no wrong coefficient was produced**; the defect is a wrong term that a sample-based
check, not the law, stands between.

Fix (general): in `_scaled`, where both operands are in `a["booleans"]`, `add` is `_or` (and `sub` is refused by torch
already); `mul` of bools is already AND. One line per law, keyed on the result dtype being bool, not on the op name.

### 2. A scheduler-scaled `group["lr"]` is read as the base lr  (wrong base value, no refusal)

`tensor_engine/stock_reading.py:18` (`BASES`, `"base_lr": "lr"`) and `_base` at `:130`. Once an lr scheduler is
attached the group's `lr` is the current schedule value and `initial_lr` the base.

```python
o = torch.optim.AdamW(m.parameters(), lr=3e-4)
torch.optim.lr_scheduler.LinearLR(o, start_factor=0.01, total_iters=100)
read_optimizer(o, TRACED, m).bases["base_lr"]     # got 2.9999999999999997e-06, expected 3e-4 (initial_lr)
```

Exponents are unaffected; the transferred base constant is 100x low. Fix: read `initial_lr` where the group holds one,
or refuse a group whose `lr != initial_lr` naming the scheduler (the reading is of the optimizer's settings, not a
point on its schedule). Same class, not reproduced as wrong: an optimizer with step > 0 in `state` is read as fresh
(first-step readings assume step one).

## What held (attempts that were refused or matched)

- Reader: SGD heavy ball / Nesterov / +L2, plain SGD + L2, Adam (eps 0.5, beta1 = 0, coupled L2 + amsgrad), AdamW
  decoupled, RMSprop (alpha, eps, L2), ASGD (t0, L2): all 13 match torch's step to 1e-7.
- Lowering values: 74 of 93 variants match torch to 1e-9, 18 refused, 1 wrong (finding 1). Matching includes
  clamp with min > max, negative fmod/remainder divisors, Scalar-self remainder, ties in round/sign/heaviside/eq,
  float logical ops, bool `&|^~`, `all`/`any` on floats, `var` corrections, `celu`, `threshold`, `hardshrink`,
  `hardtanh` with int/bool bounds.
- End to end: in-place `elu`/`hardtanh_`/`clamp_`/detached-alias `mul_` refused by name; batch- and position-extent
  Scalars (`aten.div.Scalar(a, a.shape[0])`) refused as baked extents; `amax`/`any`/`var(correction=1)` over a
  width count refused; `pow(x, 0)` and `2 ** x` refused for a missing certificate/range law.

## Repros

`PYTHONPATH=. python fleet/B06/lowering_diff.py [case ...]`, `PYTHONPATH=. python fleet/B06/reader_exec.py`,
`PYTHONPATH=. python fleet/B06/rules_diff.py [case ...]` (needs the built core).
