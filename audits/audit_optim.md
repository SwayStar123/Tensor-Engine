# Optimizer execution audit (`torch_optim.py` internals and the transforms' `execute`)

Read-only audit of `origin/master` at `b7a039b1a9`. Nothing was run: every "actual" is traced from the code, and each
reproducer still has to be executed in a sandbox. Line numbers are `origin/master`'s.

Counts: soundness 0, wrong-coefficient 0, over-refusal 0, quality 3.

No executed transform was found to differ in scaling from its calculus rule. The three findings are layout and
resume defects; the first overlaps a SUSPECTED note in `audits/audit_codegen.md` and extends it to a case with no
size-1 dims.

## 1. A vector parameter stored with more than one dim runs as an (n, 1) column, not the (1, n) row the rules read

Severity: quality (executed statistic and first-step constant differ from the declared ones; exponents unchanged under
`BLOCK_SECOND_MOMENT`). CONFIRMED-BY-READING for the executor; which traced modules reach it is SUSPECTED.

`audit_codegen.md` noted the `(1, d)` case as suspected under the size-1 heuristic. The cause is wider: it needs no
size-1 dim at all.

- `Transform.stored_rows` (`calculus.py:818-822`) returns `len(param.out_dims)`, and a vector's dims are all
  `out_dims` (`graph.py:245-246`). A vector over two dims, e.g. `g.gain(x, "temp", (heads, d))`, gets `out_ndim = 2`.
- `EngineOptimizer._members` (`torch_optim.py:366`) decides "vector" by `p.dim() > 1`, not by the engine parameter, so
  rows = `heads * d` and `_step_param` views the parameter as `(heads * d, 1)`.
- A flat `(n,)` vector is `(1, n)` ("Vectors run the same transform as a (1, n) row", `calculus.py:1447`), and
  `param_geometry._LAYOUTS` / `Dual.stored_rows` (`dual.py:179-182`, rows 0) keep that view. Only the default
  `stored_rows` breaks it.
- Same result from storage: `(1, n)` or `(1, 1, n)` (the guard at `torch_bridge.py:197-199` adds the extra dims to
  `out_ndim`), and `(n, 1, 1)` (guard does not fire, `out_ndim = 1`, rows = n). `(1, n, 1, 1)` happens to stay a row.

What changes: any row- or column-sided vector rule. `ADAM_MINI` resolves a vector to `SecondMoment.ROWS`
(`calculus.py:1339-1342`), declared as one block over the whole vector (`SecondMoment.statistics`, `calculus.py:1281-1297`:
rows `ONE`, cols `fan_out`, `mean=True`; `whole_vector`, `:1387`: first step `g / RMS(g)`). On the column view each
entry is its own block, so the executed step is Adam's `sign(g)`. A gradient supported on k of n entries then steps
by 1 where the declared rule steps by `sqrt(n / k)`.

Reproducer (group keys as `torch_bridge` emits them for each storage):

```python
import torch
from tensor_engine import ADAM_MINI, Elementwise, EngineOptimizer

rows = Elementwise(moment="rows")        # what ADAM_MINI resolves a vector to
g = torch.tensor([1., 2., 3., 4., 0., 0.])
for shape, out_ndim in (((6,), 1), ((2, 3), 2), ((1, 6), 2), ((6, 1, 1), 1)):
    p = torch.nn.Parameter(torch.zeros(shape))
    opt = EngineOptimizer([{"params": [p], "lr": 1.0, "betas": (0.9, 0.99), "eps": 1e-30, "optimizer": ADAM_MINI,
                            "transform": rows, "out_ndim": out_ndim}])
    p.grad = g.reshape(shape).clone()
    opt.step()
    print(shape, (-p.detach()).flatten())
```

Expected, every storage: `g / RMS(g)` = `g / 2.236` = `[0.447, 0.894, 1.342, 1.789, 0, 0]`.
Actual by reading: `(6,)` gives that; `(2, 3)`, `(1, 6)` and `(6, 1, 1)` give `[1, 1, 1, 1, 0, 0]`.

To confirm the bridge side, build a graph with `g.gain(x, "temp", (a, b))`, call `torch_bridge.param_groups(...,
optimizer=ADAM_MINI, graph=g)` and print the group's `out_ndim` (expected by reading: 2).

Suggested general fix: the bridge passes the stored row count explicitly, 0 for `not param.is_matrix` (as `Dual`
already does), and `_members` reads it instead of `p.dim()`. That also removes the size-1 inference
`audit_codegen.md` flagged.

## 2. `load_state_dict` casts working-precision state down to the parameter's dtype

Severity: quality (a crash on resume, not a silent change). SUSPECTED: rests on torch's
`Optimizer._process_value_according_to_param_policy`, which casts every floating state tensor to `param.dtype`; not run.

- Shampoo keeps `PL` / `PR` in `working_dtype(Formed.FLOAT32, g.dtype)` (`calculus.py:2814-2819`), float32 for a
  bfloat16 or float16 parameter. `EngineOptimizer.load_state_dict` (`torch_optim.py:335`) hands the state to torch's
  loader, which casts them to the parameter's dtype.
- The next step that reuses the roots (`(t - 1) % every != 0`) computes `state["PL"] @ m.to(working) @ state["PR"]`
  (`calculus.py:2823`): bfloat16 @ float32, a dtype error. A resume landing on a refresh step recovers.
- Same cast, lossy only: `Relative`'s `weight_rms` (`relative.py:152`, matters with a nonzero `floor` or finite
  `ceiling`) and a tangent group's warm start `tangent_u` (`tangent.py:131`).
- float32 and float64 parameters are not affected (their working dtype is their own).

Reproducer:

```python
import torch
from tensor_engine import SHAMPOO, EngineOptimizer

def build():
    p = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    return p, EngineOptimizer([{"params": [p], "lr": 1e-3, "betas": (0.9, 0.99), "eps": 1e-6, "optimizer": SHAMPOO,
                                "direction": "shampoo"}])
p, opt = build()
for _ in range(2):
    p.grad = torch.randn_like(p)
    opt.step()
q, resumed = build()
resumed.load_state_dict(opt.state_dict())
print(resumed.state[q]["PL"].dtype)          # expected float32; by reading bfloat16
q.grad = torch.randn_like(q)
resumed.step()                               # expected to step; by reading a dtype mismatch
```

(If bfloat16 `eigh` inputs fail before this point on the box's torch, use `dtype=torch.float16`.)

Suggested fix: after `super().load_state_dict`, restore each state tensor's saved dtype from `state_dict` (the saved
tensors still carry it), or have each transform re-form its working-precision state on first use after a load.

## 3. Hand-built groups resume another transform's state

Severity: quality (hand-built groups only; a derived group's contract pins its transform). CONFIRMED-BY-READING.

`load_state_dict` keeps the destination group's `transform` object (`torch_optim.py:332-333`, `ENGINE_OBJECT_KEYS`) and
takes every other key from the saved group. With no contract on either side nothing compares the saved `direction`
with the kept transform: `_validate` reads `group["transform"]` only, and `group_transform`'s direction-vs-transform
check (`calculus.py:3462-3466`) runs in `add_param_group`, not on load.

```python
import torch
from tensor_engine import ADAM, EngineOptimizer

def build(direction):
    p = torch.nn.Parameter(torch.randn(4, 4))
    return p, EngineOptimizer([{"params": [p], "lr": 0.1, "betas": (0.9, 0.99), "eps": 1e-8, "optimizer": ADAM,
                                "direction": direction}])
p, adam = build("adam")
p.grad = torch.randn_like(p)
adam.step()
q, muon = build("muon")
muon.load_state_dict(adam.state_dict())
print(muon.param_groups[0]["direction"], type(muon.param_groups[0]["transform"]).__name__)
```

Expected: a refusal (the docstring's "hand-built groups load only into each other" is about contracts, but the state
is one transform's). Actual by reading: prints `adam Orthogonal`; Muon's momentum buffer `state["m"]` is Adam's
bias-uncorrected EMA, and the group's `direction` label no longer names what runs.

Suggested fix: on load, compare the saved `direction` (and `transform_args`, `momentum`) with the kept transform's
`name`, as `group_transform` does when a group is added.

## Read without a finding

- Newton-Schulz (`newton_schulz.py:46-60`): coefficients (3.4445, -4.7750, 2.0315), 5 steps, `G / (||G||_F + eps)`,
  tall matrices transposed so the Gram is the small side; zero singular values stay zero. Matches `Orthogonal.eps`
  and `full_rank_rms` (1 / sqrt(max(rows, cols)) up to the band constant).
- Momentum forms (`calculus.py:1136-1162`) against their declared filters: Nesterov `(1 + mu, mu^2, ...)`, Nesterov
  EMA `1 - mu^2`, heavy ball, EMA; Lion's argument `b1 m + (1 - b1) g` then `m <- b2 m + (1 - b2) g` against
  `Filter.geometric(1 - b1, b1 (1 - b2) / b2, b2)`.
- Adam family (`calculus.py:1667-1689`, `1357-1376`): bias corrections, AMSGrad max before correction (torch's),
  eps on `sqrt(V_hat)` or on `g^2` inside the average, Adafactor's `R C^T / sum R` with eps1 on the squares,
  row / column block means; `transposed()` swaps rows and columns for stored `(in, out)` tables.
- Shampoo and SOAP (`calculus.py:2788-2823`, `3084-3112`): EMA Grams with one bias correction, `(L + eps I)^-e` with
  the eigenvalue floor, refresh on `(t - 1) % every`, left / right exponents swapped by `transposed()`.
- Grafted, `UnitRMS`, `Clipped`, `PostSecondMoment` (NorMuon, AdaMuon), `Balanced`, `Relative`, `AdEMAMix`, MARS,
  `Dual` and `UnitBall.of` radii for flipped storage: each executes the formula its docstring and entry rule state.
  Wrapper state is nested (`inner`, `norm`, `direction`), and no transform key collides with the executor's (`t`,
  `radius`, `members`, `tangent_*`).
- Sphere: radius per matrix, row or column from `_norms` with the stored side; the normalised step rescales by the
  same blocks; `_stored_update_config` flips the side and the transform together for transposed storage. Stiefel:
  `s = ||W0||_F / sqrt(min(shape))` times the polar factor; `_polar`'s scaling keeps singular values in (0, 1] and
  its step bound follows from the 11/8 growth. Tangent step: ascent direction subtracted, normal projections match
  the per-matrix, per-row, per-column and Stiefel cases.
- State is per parameter (per member for a stack); `lr`, `betas`, `eps`, `weight_decay` are per group and
  `torch_bridge.param_groups` builds one group per parameter, so no per-group value is shared across parameters.
  No foreach path exists.
- Aliasing: every `execute` returns a fresh tensor (SGD clones its momentum buffer), so `matrix.sub_` and `_onto`
  never write into optimizer state.
