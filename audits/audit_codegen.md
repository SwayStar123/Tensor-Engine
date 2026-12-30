# Audit: derived Rule -> what the user trains with (2026-12-30)

Scope: `codegen.py`, `setup_plan.py`, `setup_runtime.py`, `torch_bridge.py`, `torch_optim.py`, `rules_data.py`, and the
`Traced` setup methods in `frontend.py`, read at origin/master `b7a039b1a9`. Read-only: **no reproducer below was run**
(nothing runs on this PC); each is written for a sandbox. Line numbers are origin/master's.

Not re-reported (known): custom `Groups.moving`, the lr=0 checkpoint refusal, `padding_idx` redraw, stock SGD momentum.

Checked and found consistent with the Rule (no finding): AdamW/`Elementwise` eps placement (`m_hat / (sqrt(v_hat) +
eps)`, both), decoupled decay `theta (1 - lr wd)` (both), heavy-ball `M <- mu M + G` vs `torch.optim.SGD(dampening=0)`,
beta rendering `1 - (1 - beta0) r^e`, tied leaves stepped once (`unique`), per-use `Scale` parametrization on a tied
leaf (the `original` stays one Parameter), transposed embedding rows / sphere side swap, orthogonal init gain
`std sqrt(max(rows, cols))`, lr relative to `reference` vs init/multiplier relative to the traced base, the
`rules_data` round trip of every `Rule` field `param_groups` reads.

---

## 1. `multiplier(...)` markers read one process-global table: a second model's setup silently changes the first model's forward

Severity: **soundness** (executed multiplier differs from the Rule, no refusal). CONFIRMED-BY-READING.

Cause: `frontend.py:157-167`. `multiplier(x, name)` returns `x * float(_MULTIPLIERS.get(name, 1.0))`; `_MULTIPLIERS` is
a module-level dict keyed by marker name only; `set_multiplier_values` overwrites it. Nothing binds a value to a model.
`setup_plan._unset_markers` (`setup_plan.py:177-192`) checks staleness only inside `init_` / `param_groups`; the forward
itself never checks. An unset marker silently runs at 1.0 (e.g. a checkpoint reloaded for eval in a new process).
Generated files have the same table plus a module-global `_MARKERS_WRITTEN` (`codegen.py:53-62`).

Reproducer (fixture of `tests/test_module_conformance.py:2206`, whose factor `branch` carries a depth exponent):

```python
from functools import partial
import torch
from tensor_engine import derive_for, parameterize, ADAM, CROSS_ENTROPY
from tensor_engine.frontend import trace, _MULTIPLIERS
from tensor_engine.parameterization import factor_branches
from tests.test_module_conformance import ReluStack, MarkedReluBlock   # or wherever the test imports them from

example = lambda m: (torch.randn(2, 4, m.blocks[0].proj.in_features),)
marked = partial(ReluStack, block=MarkedReluBlock)
traced = trace(marked, example, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)}, objective=CROSS_ENTROPY)
d = derive_for(traced.graph, ADAM, init_independent_of=("depth",))
rules, branches = parameterize(d, ADAM), factor_branches(d)

def setup(depth):
    scale = {"width": 16, "depth": depth}
    model = marked(width=16, depth=depth)
    traced.set_multipliers(d.factors, scale, branches)
    traced.apply_multipliers(model, rules, scale, factors=d.factors, branches=branches)
    traced.init_(model, rules, scale)
    return model

shallow = setup(2)
x = example(shallow)
before = shallow(*x)
deep = setup(8)                       # a sweep that builds its models first, then trains them
after = shallow(*x)
print(torch.equal(before, after), _MULTIPLIERS["branch"], _MULTIPLIERS["branch"].ratios)
```

Expected: `shallow`'s forward keeps the depth-2 factor (`True`), or the second `set_multipliers` / the stale forward is
refused. Actual: `False`; `shallow` now runs with the depth-8 factor (off by `4^e`, e the factor's depth exponent) and
trains that way with no error. Same for two traces sharing a marker name.

Fix (general): the marker's value belongs to the model, like every other multiplier. E.g. `apply_multipliers` /
`set_multipliers(model, ...)` stores the table on the model (the `Applied` marker already exists) and
`multiplier` resolves it per module call (a marker module, or a forward-pre hook that scopes the table), and an unset
marker in a set-up model raises instead of reading 1.0.

---

## 2. Conv2d with one output channel: the optimizer steps the wrong matrix ((in, kh*kw) instead of (1, in*kh*kw))

Severity: **wrong-coefficient** for every non-entrywise update (Muon / orthogonal, per-row or per-matrix-normalised
spheres, Stiefel, spectral ball, Shampoo / Kronecker, Adam-mini row / column moments). Entrywise Adam / SGD unaffected.
CONFIRMED-BY-READING.

Cause: `torch_bridge.py:196-200`:

```python
extra = p.dim() - len(graph.params[name].shape)
if extra > 0 and all(size == 1 for size in p.shape[:extra]):
    group["group_ndim" if group["group_ndim"] else "out_ndim"] += extra
```

"Leading stored dims the engine shape lacks" is decided by the leading sizes being 1 at this build. A conv's engine
param is `(out,) + (in, kernel)` (`primitives/linear.py:404`: three dims, `kernel = kh*kw` one dim) and Conv2d stores
four, so `extra == 1` for every Conv2d; the surplus stored dim is the trailing kernel split, not a leading one. With
`out_channels == 1` the guard fires, `out_ndim` becomes 2, and `EngineOptimizer._members` (`torch_optim.py:357-367`)
gives rows = `1 * in`. `layout_item` is computed from the already-wrong group, so the contract check passes.
(Introduced by 66c82c4487 for a `(1, positions, d)` table.)

Reproducer:

```python
import torch, torch.nn as nn
from tensor_engine import derive_for, parameterize, MSE
from tensor_engine.calculus import MUON
from tensor_engine.frontend import trace
from tensor_engine.parameterization import factor_branches
from tensor_engine.torch_optim import EngineOptimizer

class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c1 = nn.Conv2d(3, width, 3, padding=1)
        self.out = nn.Conv2d(width, 1, 3, padding=1)        # one output channel
    def forward(self, x):
        return self.out(torch.relu(self.c1(x)))

traced = trace(Net, lambda m: (torch.randn(2, 3, 8, 8),), widths=(8, 16), layouts={"x": "BCHW"}, objective=MSE)
d = derive_for(traced.graph, MUON)
rules = parameterize(d, MUON)
model, scale = Net(32), {"width": 32}
traced.apply_multipliers(model, rules, scale, factors=d.factors, branches=factor_branches(d))
traced.init_(model, rules, scale)
groups = {g["name"]: g for g in traced.param_groups(model, rules, scale, base_lr=1e-3, base_eps=1e-8,
                                                    base_betas=(0.9, 0.99), optimizer=MUON, reference={"width": 8})}
g = groups["out.weight"]
print(g["out_ndim"], EngineOptimizer._members(g, g["params"][0]))
```

Expected: `1 (1, 1)`: the matrix is (out, fan_in) = (1, 32*9), as for `Net` with `nn.Conv2d(width, 2, 3)` (rows = 2)
and as `init_law.matrices` reads it. Actual: `2 (1, 32)`: a (32, 9) matrix. Under Muon the step is then orthogonal
with Frobenius norm `sqrt(min(in, k^2))` where the derived rule's step has norm 1 (a `(1, n)` row normalised): a factor
`sqrt(in)` that grows with width until `in >= kh*kw`, then a constant `sqrt(kh*kw)`; a per-row sphere pins `in`
separate row norms instead of one.

Same heuristic, SUSPECTED: a vector stored `(1, d)` (a broadcast bias) becomes a `(d, 1)` column where a flat
vector is the `(1, d)` row "vectors run as" (`_members`: `rows = 1` only for `p.dim() == 1`); it changes any
row/column-sided vector transform (Adam-mini rows: entrywise instead of whole-vector RMS).

Fix (general): read which stored dims carry no engine dim from the trace's own storage factoring
(`Traced._built_sizes` / `_storage_blocks` already match stored dims to engine dims and require an unmatched one to
stay 1), and pass the stored row count explicitly; never infer it from a size being 1. Decide "vector" from the engine
param (`not param.is_matrix`), not `p.dim()`.

---

## 3. A `free` (tied) module with a bias: the derived factor is executed on `W x + b`, the graph has it on `W x` only

Severity: **wrong-coefficient** (the bias's effective multiplier, hence its init and lr, off by the factor's width
power). CONFIRMED-BY-READING.

Cause: the graph fuses the free factor into the tied linear use and adds the bias after it
(`frontend.py:6650-6652` `linear_module`: `param_linear(...)` then `param_bias(...)`; `frontend.py:7314`
`g.linear(..., scale=None, free_axes=free)`), so the traced function is `f * (W x) + b`. Execution registers
`FactorHook` on the module's output (`setup_runtime.py:20-28, 176, 184`): `f * (W x + b)`. The trace-time
graph-equals-model check runs at `f = 1` (`frontend.py:2233`) and `check_forward` runs on a copy with setup removed
(`_isolated`), so nothing sees it. More generally the hook sits at the output of whichever enclosing module is named in
`free` (`frontend.py:7589` takes the first path of the node's module stack that is in `free`), so any op that module
runs after the tied linear (bias, activation, norm) is on the wrong side of the factor.

Reproducer (the PyTorch word-language-model tying: a tied decoder with its default bias):

```python
import torch, torch.nn as nn
from tensor_engine import derive_for, parameterize, ADAM, CROSS_ENTROPY
from tensor_engine.frontend import trace
from tensor_engine.parameterization import factor_branches

V = 32
class LM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(V, width)
        self.fc = nn.Linear(width, width)
        self.lm_head = nn.Linear(width, V)                  # bias=True
        self.lm_head.weight = self.embed.weight
    def forward(self, idx):
        return self.lm_head(torch.tanh(self.fc(self.embed(idx))))

traced = trace(LM, lambda m: (torch.randint(0, V, (4, 6)),), widths=(32, 64), layouts={"idx": "BT"},
               free={"lm_head": ("width",)}, objective=CROSS_ENTROPY)
d = derive_for(traced.graph, ADAM)
rules = parameterize(d, ADAM)
model, scale = LM(256), {"width": 256}
traced.apply_multipliers(model, rules, scale, factors=d.factors, branches=factor_branches(d))
traced.init_(model, rules, scale)
with torch.no_grad():
    model.lm_head.bias.fill_(1.0)
    h = torch.zeros(1, 256)
    print(model.lm_head(h))            # W h = 0: the output is the bias's contribution alone
```

Expected: all ones times the bias rule's own multiplier (the graph's `f * W h + b`). Actual: `f` times that, with
`f = moved(d.factors["lm_head"], {"width": 8})` (a negative width power for a tied head). The bias rule's init, lr and
eps were derived for coefficient 1, so under Adam the bias's function-space step is `f` times the derived one (SGD:
`f^2`) and vanishes with width.

Fix (general): execute a free factor where the graph has it, on the tied use: a `Scale` parametrization of the free
module's weight attribute (the mechanism `parameter_multipliers` already uses per use, composed with the use's gauge
multiplier), not a forward hook on a module output. Then no post-linear op can be on the wrong side.

### 3b. A nested `free` module cannot be set up (factor keyed by FX node name, hook looked up by module path)

Severity: **over-refusal**. SUSPECTED (depends on FX node naming; not run).

`Derivation.factors` is keyed by the free-scale op's output tensor, which `param_linear` names `node = n.name`, the FX
node name (`frontend.py:6650, 7314`); FX names a `call_module` node of target `decoder.head` `decoder_head`.
`Traced.free_modules` holds the module path (`frontend.py:7306`). `setup_plan._multipliers` (`setup_plan.py:200-205`)
then (a) does not count the path as missing, since `decoder.head` is not a reached tensor, and (b) refuses the factor:
`derived factors ['decoder_head'] name no module of the model`. A module called twice (`head`, `head_1`) likewise.
Every test uses a top-level, once-called `lm_head` / `head`, where the two names coincide. Reproducer: finding 3's `LM`
with `self.dec = nn.ModuleDict({"head": nn.Linear(width, V, bias=False)})`, tied, `free={"dec.head": ("width",)}`; expect
`apply_multipliers` to hook `dec.head`; predicted: the ValueError above (or, if `dec_head` were not in `factors`,
a silent missing factor). Fix: key free factors by the module path the trace recorded (one name, checked both ways).

---

## 4. `init_` / `param_groups` accept a model whose applied multipliers are another plan's

Severity: **soundness gap (missing refusal)**. CONFIRMED-BY-READING.

Cause: `setup_plan.py:111-114` only asks `is_applied(model)`. Nothing compares the registered `Scale.value` /
`FactorHook.value` with the plan computed from the `rules`, `factors`, `init_law`, `derivation`, `seq_len` given to
*this* call (`git grep is_setup|is_applied` shows no other reader). Markers are checked for staleness by ratios
(`_unset_markers`); parametrized multipliers and free factors are not checked at all. `check_forward` strips setup
before comparing, by design. `is_applied` is also true when any *submodule* carries the marker
(`setup_runtime.py:50-52`), so a model assembled around an already set-up part skips the guard for its own
multipliers, and `apply_multipliers` on it is refused ("only once"): a dead end.

Reproducer:

```python
# two renderings of one trace whose gauge multipliers differ (e.g. PRESETS gauges, or ADAM vs SGD derivations)
rules_a = parameterize(d, ADAM, gauge=gauge_a)
rules_b = parameterize(d, ADAM, gauge=gauge_b)          # any gauge with rules_b[p].multiplier != rules_a[p].multiplier
traced.apply_multipliers(model, rules_a, scale, factors=d.factors, branches=factor_branches(d))
traced.init_(model, rules_b, scale)                      # accepted
groups = traced.param_groups(model, rules_b, scale, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                             optimizer=ADAM, reference=traced.bases)    # accepted
```

Expected: refusal ("the model's applied multipliers are not this plan's"). Actual: effective init is
`m_a(width) * sigma_b(width)` and the step `m_a^k * lr_b`: off by the gauges' width-power difference, silently. The same
holds for the three calls disagreeing on `factors` or a unit gauge's `seq_len` / `init_law` (the docstring of
`Traced.apply_multipliers` says "not checked").

Fix (general): `init_` and `param_groups` always compute the multiplier section of the plan and compare it with what
is registered on the model (`Scale.value` per attribute, `FactorHook.value` per module, `Applied.writes`); record the
plan's values in `Applied` and read `is_applied` on the root only.

---

## 5. A generated file binds to parameter names only: applied to another width it runs silently

Severity: **soundness gap (missing refusal)**. CONFIRMED-BY-READING.

Cause: `setup_runtime._named` (`setup_runtime.py:96-101`) checks that the names exist; the generated `INIT`, `GROUPS`,
`PARAMETER_MULTIPLIERS`, `FACTORS` are one scale's numbers (`codegen.py:186-196`) and the file records no shape. The
engine path refuses this exact error (`_check_built_at`: "build the model at the scale you pass").

Reproducer: `code = generate(traced, MLP(64), rules, {"width": 64}, ...)` (README section 1's MLP);
`ns = code.load(); m = MLP(256); ns["apply_multipliers"](m); ns["init_"](m); ns["optimizer"](m)`. Expected: refusal.
Actual: width 256 trains with width 64's stds, multipliers, lrs and eps (only an orthogonal init whose numel does not
divide notices).

Fix: emit each parameter's stored shape (the plan has `built`) and have `_named` compare it; one tuple per name.

---

## 6. `export_rules` writes an undetermined beta clock that `load_rules` rejects

Severity: **over-refusal**. SUSPECTED (needs a box without the compiled core).

Cause: without the core `sde.schedule` returns `Undetermined` for every field including `one_minus_beta1/2`
(`sde.py:985-988`), which `parameterize` puts in the Rule (`parameterization.py:619`). `export_rules` writes
`status: "undetermined"` for any coefficient (`rules_data.py:613-617`); `load_rules` accepts that status only for
`lr`, `eps`, `weight_decay` (or a restricted, refused rule) (`rules_data.py:913-924`) and raises
`one_minus_beta1: invalid status 'undetermined'`. So the "conservative path that states the core was unavailable"
cannot round-trip its own export. Reproducer: on a box without `tools/build_core.py` run, README's MLP with
`training=TrainingScale(...)` (any batch / duration schedule): `load_rules(export_rules(d, rules, optimizer=ADAM,
base_sizes=traced.bases, training=training))`. Expected: loads, clocks `Undetermined`. Fix: one list of coefficients
that may be undetermined, shared by export and load (all of `COEFFICIENTS` whose Rule type admits it).

---

## 7. Spectral-ball radius divides by `1 - lr wd` even when the decay was gradient-coupled

Severity: **quality** (hand-built groups only; derived groups never pair a constraint with coupled L2,
`calculus.py:4031-4034`). CONFIRMED-BY-READING.

`torch_optim.py:449-451` recovers the init norm as `norm / (1 - lr wd)` because "`step` has already applied the decay
factor", but `step` applies it only when `gradient_coupled_l2` is false (`torch_optim.py:382-390`). A hand-built
`constraint="spectral_ball", weight_decay>0, gradient_coupled_l2=True` group gets a ball `1 / (1 - lr wd)` too large.
Fix: divide only on the decoupled branch (or read the radius before any decay).

---

## Not bugs, but worth one line each

- `EngineOptimizer.load_state_dict` matches saved groups to current ones by position and contract only; two groups
  with equal contracts in another order load each other's lr / eps / state. Each group has a unique `name`; comparing it
  is free.
- `EngineOptimizer`'s defaults expose `momentum` (None), so `OneCycleLR` / `CyclicLR` (`cycle_momentum=True`, the
  default) take it for an SGD-style optimizer and write `group["momentum"]` every step; the transform was fixed at
  `add_param_group`, so the writes are dead. Harmless to the Rule, silent to the user.
