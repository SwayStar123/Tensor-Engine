# ATen lowering / Dynamo-export branch / torch.optim reading audit

Read-only audit of `tensor_engine/aten_lowering.py`, the export branch and `lowered()` path of `frontend.py`, and
`tensor_engine/stock_reading.py` at origin/master `b7a039b1a9` (2026-12-30). Nothing was run (no torch on this PC):
every reproducer is for a sandbox. Line numbers are origin/master's.

Count: soundness 3 (1 confirmed by reading, 2 suspected), wrong-coefficient 2, over-refusal 1, quality 2.

Skipped as known: fx misses `no_grad` / custom `Function` (audit_frontend #5), the RMSprop descriptor.

## 8. The Dynamo-export branch records grad-mode changes and the builder drops them

Severity: soundness (same class as audit_frontend #5, but that audit assumed the Dynamo path handles it).
No code reads the node: CONFIRMED-BY-READING. End to end: SUSPECTED (not run).

Dynamo export (`_fx_trace`, frontend.py:3452, `aten_graph=False`) turns `with torch.no_grad():` into
`call_function` nodes `torch._C._set_grad_enabled(False)` ... `(True)` (the comment at :1779 says so). No arm,
rewrite or table in `tensor_engine/` names `_set_grad_enabled` (grep: only `validate.py:5072`, unrelated). In
`_Builder.call_function` the node has no operands and a non-tensor record, so it falls to

    if not isinstance(r1, torch.Tensor): ... return tuple(r[n1.name] for r in self.records)   # frontend.py ~:5967

("metadata reads ... not scale operations"). The region's ops are then lowered as ordinary differentiable ops.
`torch.amp.autocast_mode._enter_autocast/_exit_autocast` nodes take the same exit (harmless: dtype only).

```python
import torch, torch.nn as nn
from tensor_engine import trace

class M(nn.Module):
    def __init__(self, n, zero):
        super().__init__()
        self.inp, self.proj, self.out = nn.Linear(16, n), nn.Linear(n, n), nn.Linear(n, 4)
        if zero:
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
    def forward(self, x):
        h = torch.relu(self.inp(x))
        with torch.no_grad():
            t = torch.tanh(h)
        return self.out(h + self.proj(t))

for zero in (True, False):
    traced = trace(lambda n: M(n, zero), lambda m: (torch.randn(8, 16),), (32, 64), {"x": "BF"}, use_export=True)
    print(zero, [(op.kind, op.output.name) for op in traced.graph.ops])
```

- Expected (both): a `stop_gradient` on `tanh`'s output, as `.detach()` gives (frontend.py:7475).
- Actual by reading, `zero=True`: trace succeeds, no stop-gradient, `inp` reads a gradient path through `proj`.
- Actual by reading, `zero=False`: the gradient check raises "parameter gradient differs": an ordinary `no_grad`
  block is an over-refusal on the path that holds the information to read it.
- Fix (general): in the builder keep a grad-mode flag toggled by `_set_grad_enabled` nodes; every float value
  produced while it is off is wrapped in `g.stop_gradient` (one rule, no per-op code). Then make the fx tracer emit
  the same node (patch `torch._C._set_grad_enabled` during `ModuleTracer.trace`), which closes audit_frontend #5 too.

## 7. In-place clamp / hardtanh lower without the "lowered clamp ties" premise

Severity: soundness (a premise the derivation rests on is not stated). CONFIRMED-BY-READING.

`packet()` strips the trailing underscore (aten_lowering.py:216), so `aten.clamp_` / `aten.hardtanh_` read the
`SCALAR["clamp"]` / `["hardtanh"]` law, and `decompositions()` (:266-271) keeps them whole for the same reason. But
the premise is attached by overload identity (:414):

    TIED = {torch.ops.aten.clamp.default, torch.ops.aten.hardtanh.default}      # :198
    if name is None and node.target in TIED: stated.add(TIES)

`aten.clamp_.default` and `aten.hardtanh_.default` are other objects, so `x.clamp_(a, b)`,
`F.hardtanh(x, a, b, inplace=True)` and `nn.Hardtanh(inplace=True)` get the 1/2-at-a-tie law with no `TIES`.

```python
import torch
from tensor_engine import aten_lowering
from tensor_engine.defn import term
from tensor_engine import Graph
d = Graph().dim("d", base_size=6)
labels = (term.B, term.P, term.feature(d))
for fn in (lambda v: v.clamp(-1, 0.5), lambda v: v.clamp_(-1, 0.5),
           lambda v: torch.nn.functional.hardtanh(v, -1, 0.5, inplace=True)):
    gm = aten_lowering.lower(fn, [torch.randn(2, 3, 6)])
    print(aten_lowering.to_term([gm], [aten_lowering.Lowered(term.Input(labels, 0), list(labels))]).stated)
```

- Expected: `{TIES}` three times. Actual by reading: `{TIES}`, `frozenset()`, `frozenset()`.
- Model level: `nn.Sequential(nn.Linear(8, n), nn.Hardtanh(inplace=True), nn.Linear(n, 4))` vs `inplace=False`:
  `Derivation.stated` differs by "lowered clamp ties".
- Where it bites: an input exactly on the bound with positive probability and a nonzero own gradient (a
  straight-through quantiser followed by an in-place clamp).
- Fix: key the premise by packet and the bound's kind, e.g. `packet(node.target) in {"clamp", "hardtanh"}` and no
  tensor bound, not by a set of overload objects.

## 6. Dynamo export's guards on input extents are discarded (a Python branch on a shape is specialised silently)

Severity: soundness. SUSPECTED (rests on `torch._dynamo.export` specialising rather than raising when no
`dynamic_shapes` are given; the discard itself is CONFIRMED-BY-READING).

`exported = torch._dynamo.export(m, aten_graph=False)(*inputs)[0]` (frontend.py:3452) keeps the graph and drops
the guards. The fx path refuses a branch on a Proxy shape and falls back to exactly this call ("when symbolic shape
control flow prevents it", :3409), so the branch taken at the example's batch / position extents is baked in.
`extent_free` replays fx nodes at other extents, never the module, and `_data_dependent_branch` covers tensor
values only, so nothing sees it.

```python
class M(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.inp, self.out = nn.Linear(8, n), nn.Linear(n, 4)
    def forward(self, x):
        h = self.inp(x)
        if x.shape[1] > 4:                    # true at the traced T = 5, false at T <= 4
            h = h * h.shape[-1] ** -0.5
        return self.out(torch.relu(h))

traced = trace(M, lambda m: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"})
```

- Expected: a refusal naming the extent the forward branches on, or a stated premise (as the builder does for baked
  extents: "computed from the runtime position extent").
- Actual (suspected): the trace succeeds with the `n^-1/2` multiplier on every sequence length; at T <= 4 the
  module has none, so `inp`/`out` exponents are those of another network. Nothing is stated.
- Fix: read the export result's guards (or the ShapeEnv's) and refuse any guard relating an input extent to a
  constant other than the rank / non-emptiness guards every trace has; or re-export at the `extent_free` replay
  extents (2n+1, n-1, n//2) and require the same `trace_form`.

## 5. `read_optimizer` reads the scheduler's current lr as the base lr

Severity: wrong-coefficient (the base value in `Reading.bases`, not an exponent). CONFIRMED-BY-READING.

`BASES = {"base_lr": "lr", ...}` and `_base` return `float(group["lr"])` (stock_reading.py:17, :131-135). Every
torch scheduler, at construction, stores the tuned value in `group["initial_lr"]` and overwrites `group["lr"]`
with its step-0 value. `stock_reading.py` never reads `initial_lr` (grep: no hit in `tensor_engine/`).

```python
model = MLP(4)                                           # tests/test_stock_reading.py's
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=100)    # or LambdaLR warm-up from 0
print(read_optimizer(opt, TRACED(), model).bases["base_lr"])
```

- Expected: `3e-4` (`initial_lr`), or a refusal naming the scheduler. Actual by reading: `3e-5`; with a
  `LambdaLR(lambda s: s / 100)` warm-up, `0.0`. The groups rendered from it then run the whole schedule 10x low
  (or at lr 0) once the user rebuilds the scheduler on them.
- Fix: read `group.get("initial_lr", group["lr"])`, and state in `Reading` which one was read.

## 4. `SCALAR["add"]` on two bool operands sums where torch saturates

Severity: wrong-coefficient with `check=False`; otherwise a misleading graph-check refusal. Law CONFIRMED-BY-READING;
which frontend arm an fx-level `mask + mask` takes was not traced (SUSPECTED there).

torch's `add` of two bool tensors is a bool (logical or): `True + True == True`. `_scaled("add")`
(aten_lowering.py:62-65, :160) reads `co("add", p, q)`, which is 2 where both hold. `mul` (and), `maximum`,
`bitwise_or`, `logical_or` are right; only `add` (and `add_`) of two members of `a["booleans"]` is not.

```python
f = lambda x, y: x * ((x > 0) + (y > 0))          # tests/test_aten_lowering.py's _evaluate
xs = [torch.randn(2, 3, 6, dtype=torch.float64) for _ in range(2)]
print((_evaluate(f, *xs) - f(*xs)).abs().max())     # expected 0; by reading: max |x| over entries with both positive
```

- Fix: in `_scaled`, when `{"self", "other"} <= a["booleans"]`, `add` is `_or`; `sub` of two bools is torch's error
  (return None).

## 3. Cast spellings: `.half()`, `.double()`, `.bfloat16()` refuse where `.to(dtype)` / `.float()` / `.type()` trace

Severity: over-refusal. CONFIRMED-BY-READING (the arms between frontend.py:7500 and :7734 were grepped, not read).

`IDENTITY_METHODS = {"contiguous", "float", "to", "type", "type_as", "clone"}` (fx_ops.py:19) is the only cast arm
(frontend.py:7451-7455). `x.double()` / `x.half()` / `x.bfloat16()` on a float32 value fall to `lowered()`, lower to
`aten._to_copy`, whose law admits bool -> float only (aten_lowering.py:171-172): "no scalar law for these operands".
The same forward with `x.to(torch.float64)` traces as an identity. The other direction: an indicator's
`(x > 0).long()` / `.int()` / `.to(torch.uint8)` (exact on 0/1) is refused at :7453 as "casts a float tensor to
int64", although the value is the lowered bool.

```python
body = lambda a: a.double().tanh().float()          # tests/test_aten_lowering.py's _rules
_rules(body)                                         # expected == _rules(lambda a: a.to(torch.float64).tanh().float())
```

- Fix: one rule, "a cast between floating dtypes is the identity; a cast of a 0/1 value to any real dtype is the
  identity", in `_to_copy`'s law (read `node.meta["val"].dtype` of `self`), and delete the method-name list.

## 2. `read_optimizer` never checks that it matched the trace's trained parameters

Severity: quality (a wrong call returns a `Reading` instead of an error). Logic CONFIRMED-BY-READING; the
`torch.compile` case SUSPECTED (`OptimizedModule.named_parameters` prefixes `_orig_mod.`; no code in
`tensor_engine/` mentions `_orig_mod` or `OptimizedModule`).

The loop at stock_reading.py:165-178 visits `model.named_parameters()` and `continue`s on every name the trace does
not know (`param is None`). A model whose names all carry a wrapper prefix (`torch.compile(model)`:
`_orig_mod.fc1.weight`; `nn.DataParallel`: `module.fc1.weight`) therefore matches nothing: `held` is empty and the
function returns `Reading(descriptors[0], {})`. The "trained in the trace but not by this optimizer" check is
skipped for every parameter, and with groups of different descriptors the `Assignment` holds only the frozen rule.
Likewise a parameter the trace froze but the optimizer trains is skipped silently.

```python
model = MLP(4)
opt = torch.optim.AdamW([model.fc2.weight], lr=1e-3)           # fc1.*, fc2.bias in no group
print(read_optimizer(opt, TRACED(), torch.compile(model)))     # expected: the "in no group" ValueError
print(read_optimizer(opt, TRACED(), nn.DataParallel(model)))   # by reading: Reading(ADAM, {}) both times
```

- Fix: after the loop require `held.keys()` to equal the trace's trainable parameter names, naming the first missing
  one; unwrap `_orig_mod` in `Traced.engine_name` (and in `init_` / `apply_multipliers` / `param_groups`, which take
  the same model) or refuse a wrapper by name.

## 1. Dead and latent code in `aten_lowering`

Severity: quality. SUSPECTED (both rest on torch behaviour not run here).

- `signature` (aten_lowering.py:286-290) maps arguments with `tree_map` and tests `isinstance(a, (list, tuple))`
  for the `"shape"` replacement. `tree_map` descends into lists and tuples (fx's `immutable_list` is a registered
  pytree node), so the lambda only sees leaves and the replacement never fires: the docstring's "a size list equal
  to the call's own output shape as shape" is dead. Harmless today (every law with a list argument is refused at
  :399), but a width-sized `view`/`expand` inside a lowered call reports "lowers to different Core ATen graphs"
  instead of the missing law. Check: `signature(lower(lambda v: v.expand(2, 3, 6) + 0, [torch.randn(3, 6)]))`
  contains the ints 2, 3, 6, not `"shape"`.
- A fixed table read as a literal is `Lowered(literal, [])` (frontend.py:7803): its extents are gone. A reduction
  of it inside the same call reads `over = ()`: an all-axes `sum` returns the literal (torch: literal x count), and
  one with `dim` hits `d % len(x.labels)` with zero labels (aten_lowering.py:333), a `ZeroDivisionError` that
  `lowered()` does not catch (:7765 catches `FrontendError`, `DerivationError`). No single torch call was found that
  reaches it from the frontend, so this is latent. Direct check:
  `to_term([lower(lambda x, c: x * (c * c).sum(), [torch.randn(2, 3, 6), torch.ones(6)])], [Lowered(Input(labels, 0), list(labels)), Lowered(literal(1.0), [])])`
  reads `x * 1` where torch computes `x * 6`. Fix: refuse a reduction whose operand has no labels.

## Read and found covered (no finding)

- `stock_reading`: SGD heavy ball / Nesterov / no momentum, dampening refusal, coupled L2 before the transform
  (SGD, Adam, ASGD), Adam vs AdamW via `decoupled_weight_decay` (group value wins, class default for old AdamW),
  amsgrad, maximize refusal, subclass refusal, per-group bases, tied / stacked names read by two groups.
  `foreach` / `fused` / `capturable` / `differentiable` change no step these readers model.
- `aten_lowering` laws against torch semantics: `clamp` with min > max, `elu` with any `input_scale`, `fmod` /
  `remainder` and their gradients, `div` rounding modes, `heaviside`, `where` at finite branches, comparisons and
  truth values of non-bool operands, `any` / `amax` / `amin` count checks, `sum` of bools, reduction `dtype`.
- Registered activations: no registry activation lowers to an ATen call with a required non-tensor argument, so
  `options()` (defaults only) conflates nothing.
- `var` with a correction over a position axis: its centring broadcasts back along the position axis, which
  `_expand` refuses, so no `T / (T - 1)` literal is baked at the traced length.
- Width-dependent literals inside a lowered call: each build is lowered on its own record and `signature` compares
  them; batch / position-dependent ones go through `extent_free`.
- In-place fx nodes: operands are cloned for lowering, and `overwritten` refuses a write another node reads.
- Autocast inside `forward`: dtype casts are identities to the derivation; the recorder executes the export
  graph's autocast nodes, so records carry the autocast dtype.
- Not examined: what `fx.Tracer.trace` and `torch._dynamo.export` do when handed a `torch.compile`d module as a
  build (needs a run), custom `autograd.Function` under Dynamo export, `.data` on a computed value.
