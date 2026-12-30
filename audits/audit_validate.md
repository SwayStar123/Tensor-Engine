# Audit: `validate.py` module recorder and assumption checks (origin/master b7a039b1a9, 2026-12-31)

Read-only, nothing run. Every reproducer below is unexecuted: the code path is traced, the printed values are not.
Line numbers are origin/master's `tensor_engine/validate.py` unless another file is named.

Counts: soundness 1, wrong-coefficient 0, over-refusal 1, quality 2 (one CONFIRMED-BY-READING, one SUSPECTED), plus
2 leads. Most of the area held: the `Stated` statements of the checked assumptions say exactly what the checks read
(each with a `remainder`), so "weaker than the assumption names" mostly does not arise.

## 4. `first_step_alignment` refutes on a rounding-negative nu (quality, SUSPECTED)

`_row_overlap` (6331-6350) returns `(sum gram^2 - own - pairs * mean^2) / own`, a difference of three sums that is
exactly 0 in exact arithmetic when every pair of rows has the same overlap (identical rows; one shared direction).
In float64 it lands at a few ulps of either sign. `first_step_alignment` (6519) maps it by
`1.0 if nu >= 1 else 1 / nu if nu else math.inf`: a nu of -1e-15 gives margin -1e15, which `CheckReading.refuted`
reads as a refutation, with no entry in `failures` or `partial`. The true reading is nu = 0, margin inf (the premise
holds trivially: the rows' shared mean acts coherently, as the statement says).

```python
import torch
from tensor_engine.validate import _row_overlap
neg = [v for v in (0.1, 0.3, 0.7, 1.3, 2.9)
       if (nu := _row_overlap([torch.full((64, 3), v, dtype=torch.float64)], 1, 3)) < 0]
print(neg)      # expected []: nu >= 0 always (a sum of squares over the own terms)
```

Through the public check: a `UserModule` (declared data) whose aligned growing-fan-in matrix reads the same row at
every position, e.g. `tests/test_use_sum_noncancellation._module("repeated")` with a batch of 1.
Whether the sign goes negative at a given input is not traced (hence SUSPECTED); nothing clamps it.
Fix: `max(nu, 0.0)` in `_row_overlap` (the quantity is a sum of squares), not in the caller.

## 3. A module's in-place activation overwrites the recorded pre-activation (soundness of the readings, CONFIRMED-BY-READING for the misread; its effect on a verdict SUSPECTED)

The frontend accepts an in-place write no other node reads: `fx_ops.overwritten` (fx_ops.py:314-333) flags a holder
only when it has another user, and `inplace` is dropped from an activation's options (frontend.py:3577, 6835), so
`nn.ReLU(inplace=True)`, `nn.ReLU6(inplace=True)`, `nn.Hardtanh(inplace=True)`, `x.clamp_()` after a layer trace.
`out_of_place_augmented` rewrites only the augmented operators (`+=`), not these.

`_ModuleRecorder.run_node` (3183-3208) stores each node's tensor by reference. The in-place node returns the same
object, is recognised by `id(value) in self.recorded` and stored as `value.view_as(value)` (3198-3201); the earlier
node's entry in `self.values` is the same storage, now overwritten. So the engine tensor of the layer's output (the
pre-activation) is read as the activation's output, and its retained `.grad` is the gradient at the post-write
tensor (autograd moves a retained grad to the in-place result), not at the pre-activation.

```python
import torch
from torch import nn
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.validate import UserModule

class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up, self.act = nn.Linear(16, width, bias=False), nn.ReLU(inplace=True)
        self.down = nn.Linear(width, 8, bias=False)
    def forward(self, x):
        return self.down(self.act(self.up(x)))

example = lambda m: (torch.randn(8, 16),)
traced = trace(Net, example, (16, 32), {"x": "BF"})
d = derive_for(traced.graph, ADAM)
m = UserModule(Net, example, traced, d, parameterize(d, ADAM))
act = next(op for op in d.graph.ops if op.kind == "act")
((xs, _, _),) = m.executions([act], 0)[act]
print(bool((xs[0] < 0).any()))                       # expected True (W x has negative entries); actual False
up = next(op for op in d.graph.ops if op.param is not None and op.param.name == "up.weight")
found = m.gradients([up], ["up.weight"], 0)
total = sum(found.contribution("up.weight", use)[0] for use in found.uses[up])
torch.testing.assert_close(total, found.stored["up.weight"][0][1].grad)   # expected to pass (`contribution`'s docstring)
```

Expected: the activation's executed input is `up(x)`, and a use's contributions sum to the stored gradient. Actual
by reading: the input is `relu(up(x))`; `use.grad` is dL/d relu(z), so the contribution is `(dL/da) x^T` without the
gate `1[z > 0]`, and the sum differs from `up.weight.grad`.

What reads it: `module_conformance`'s forward and gradient rows of the pre-activation tensor, and every `Use` of the
layer (`use_sum_noncancellation`'s units, `dense_gradient_support`'s lookups, `bounded_radial_share`). With a
homogeneous activation the exponents survive (a constant factor). With a capped one (ReLU6, Hardtanh, `clamp_`) the
forward row of the pre-activation is bounded by the cap whatever its true scale: that row cannot fail.

Fix (general, in `run_node`): run a node that writes a held storage on clones of the written arguments. The
canonical graph already carries each node's `meta["writes"]` (`frontend._Recorder`); cloning the argument keeps the
earlier node's value and its own gradient, and no reader changes.

## 2. `GradientPass.contribution` raises on a module's lookup, so the gradient checks crash on any untied embedding (over-refusal, CONFIRMED-BY-READING)

`UserModule.gradients` gives each use `run = partial(_rerun, recorder, multipliers, names, layouts)` (5155).
`_rerun` (5319-5324) replaces only the dense inputs: `if layout is not None`, an id input "held". For an op whose
only input is ids (an embedding lookup: `_located` gives `(("ids", position), None)`, 5023-5027) `replaced` is empty.

`_ModuleRecorder.rerun` (3110-3139) then starts with `between = set(replaced) = {}`. The output node reads the ids
placeholder, so it is in `reads_data` and not in `between`, and line 3132
(`elif node.name in between or node.name not in reads_data`) sends it to the `else`: its recorded value, detached.
`contribution` (4781) calls `torch.autograd.grad` on that tensor, which has no `grad_fn`:
`RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`. Nothing catches it.

Callers: `_support` (5747) for every parameter with `gradient_support == "columns"` (one untied lookup,
`param_geometry._support`) stating `DENSE_GRADIENT_SUPPORT`, and `_use_grams` (6250) for a lookup stating
`USE_SUM_NONCANCELLATION`. No test covers it: `test_a_use_contributes_its_parameters_gradient` uses a dense MLP, and
GPT-2's token table is tied (support None).

```python
import torch
from torch import nn
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.validate import UserModule, dense_gradient_support

class Tok(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb, self.out = nn.Embedding(32, width), nn.Linear(width, 8, bias=False)
    def forward(self, idx):
        return self.out(self.emb(idx))

example = lambda m: (torch.randint(0, 32, (8, 4)),)
traced = trace(Tok, example, (16, 32), {"idx": "BT"})
d = derive_for(traced.graph, ADAM)
m = UserModule(Tok, example, traced, d, parameterize(d, ADAM), inputs_are_data=True)
op = next(o for o in d.graph.ops if o.param is not None and o.param.name == "emb.weight")
found = m.gradients([op], ["emb.weight"], 0)
got = found.contribution("emb.weight", found.uses[op][0])      # RuntimeError by reading
torch.testing.assert_close(got[0], found.stored["emb.weight"][0][1].grad)
print(dense_gradient_support(m))                               # the same error where emb.weight states it
```

Expected: the one use's contribution equals `emb.weight.grad` (the docstring's sum), and the check returns a
`CheckReading` with `emb.weight` measured on the rows its ids reach.
Fix: the output node always runs again (`between = set(replaced) | {output}`): its data inputs not replaced are
already held detached by the same loop, its parameter-only inputs rerun. Add the lookup module to
`test_a_use_contributes_its_parameters_gradient`.

## 1. `floor_branch` never sees a module's executed dtype (quality, CONFIRMED-BY-READING)

`_row_margins(branch=True)` (5414-5416) asks `other_eps(op, d, None if ctx is None else ctx.dtype)`. A module's
executions carry `ctx = None` (5131-5132), and `other_eps` returns None for a None dtype (primitives/base.py:2660):
"the traced one". So on a `UserModule` or `RunModule` a default epsilon (`default_eps`: a dtype's machine epsilon)
is always compared at the traced dtype's value. `_smallest_ratio(machine=True)` (5378) does it right:
`xs[0].dtype if ctx is None else ctx.dtype`.

A plain `UserModule` executes as built, the traced dtype, so nothing changes there. A `RunModule` reads the run's
own forwards (autocast, bf16: `torch.finfo(torch.bfloat16).eps` is 7.8e-3 against float32's 1.2e-7), where
`floor_branch(run)` would report an eps-free margin against the wrong epsilon in place of the unmeasured "this run
executes another default epsilon". Shipped callers pass a `RunModule` only to `build_readings`, whose checks use
`machine=True`, so today this needs a user calling `floor_branch` on a run.
Fix: pass `xs[0].dtype` when `ctx` is None, as `_smallest_ratio` does.

## Leads (not findings)

- **A module's cross-entropy targets ignore `DataLaw.targets`.** `_HeldObjective._draw` (961-965) draws
  `torch.randint` targets; `data` is read for a squared error only. `ShippedModel` draws them from `data`.
  `use_sum_noncancellation` on a module with `inputs_are_data=True` and a declared cross-entropy therefore reads
  uniform targets as "declared data". Tested and documented as such (`test_a_module_returning_its_logits_...`:
  "on uniform random targets ... not shown, never refuted"), so the outcome is partial, not a false confirmation;
  under that null the lower tail still refutes at the level's rate. A module with skewed targets cannot be confirmed.
- **`_on_build` and the gradient checks do not catch `UnsupportedMeasurementError` from `model.executions`**
  (5678, 5835, 5962), `_row_margins` and `spread_attention` do (5406-5409, 6159-6162). `UserModule._recorded`
  catches it around the trace only; `recorder.run` (5073) is outside the `try`. No raising module found that the
  frontend accepts.

## Checked and held (by reading)

- **Verdict plumbing.** `CheckReading.held` excludes refuted, unmeasured and partial sites; a NaN margin refutes; an
  empty margin tuple becomes unmeasured. `merged` / `transferable` keep a site unmeasured where either build is.
  `sinkhorn_logit_range` cannot hit a missing key (every source ends in `margins` or `unmeasured`).
- **Vacuity.** `_smallest_ratio` counts zero rows as partial, raises on a non-finite moment and on a missing
  `eps_statistic`. `dense_gradient_support` never passes a coordinate zero at every seed (partial or a liveness
  refutation). `use_sum_noncancellation` is partial unless the upper tail rejects. `spread_attention` confirms on
  non-rejection of a one-sided test; its statement says so and its power is documented.
- **Layouts.** `_executed` and `_rerun`'s `permute(layout)` are inverses; `executed_dims` matches `_executed`.
- **Premise builds.** `FLOOR_ROWS_CHECK` read at the target build alone suffices for the target's lower bound;
  base-value premises need both builds (`transferable`).
- **Modes and carriers.** `_checked_mode` lets only a `training` flag switch off; `_Carrier` reuses graphs only on
  equal traces, records, input signature and graph reads, and reloads parameters and buffers.

## Skipped as known

`audit_conformance.md` (conformance statistics), `audit_frontend.md` #1 (hooks at trace), `audit_assumptions.md`
(the `stated` contract).

## Not covered

`_module_measured` (3452-3780), `observed.py`'s forwards, `Primitive.eps_statistic` / `run` per primitive on a
module (`ctx = None`), `ShippedModel._taped`.

## Note

While snapshotting sources I overwrote seven files in the shared session scratchpad (`validate.py`,
`assumptions.py`, `frontend.py`, `fx_ops.py`, `parameterization.py`, `observed.py`, `checks.py`) with origin/master's
copies before noticing other agents' files there. Any agent that kept another revision under those names now reads
origin/master b7a039b1a9.
