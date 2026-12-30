# Audit: value / onset analysis and step readings

Read-only audit of `origin/master` at `b7a039b1a9` (Train 9), 2026-12-30. Nothing was run: every statement below is from
reading the code. No reproducer here has been executed; each says what to run on a sandbox.

Scope read: `tensor_engine/onset.py` (zero / value / liveness sweeps, `onset()`, `_blocks`, invariances),
`defn/scalar.py`, `defn/rows.py::flat_at`, `uniform_value.py`, `primitives/base.py` (structural-zero hooks and the
overrides in grouped, position_reduce, rope, scan, spatial_transform, softmax, hyper_residual, pool, shortconv,
pointwise), `formal/TensorEngine/Core/{ScalarJet,ScalarInit,Scalar,ScalarTerm,ScalarRows,ScalarParity,ScalarApi,Step}.lean`.

**Result: no new confirmed soundness bug.** One suspected class (F1, the known `scalar.powers` bug widened, with the
mechanism traced and a caution about the obvious fix), one suspected onset-level misreading (F2), one deliberate
over-refusal worth a todo line (F3). Counts: soundness 0 confirmed / 1 suspected (F1), wrong-coefficient 0,
over-refusal 1 (F3), quality 1 (F2).

---

## F1. `scalar.powers`: the count is keyed inconsistently across broadcasts (known bug, wider than u*v vs v*u)

Severity: soundness (a false `even` gives `lower` = "nonnegative" and `Mul.capture_law` = `MEAN`); the part I could
construct is the conservative direction (a missed repeat). SUSPECTED: mechanism traced by reading, not run.

Cause: `tensor_engine/defn/scalar.py::powers` (lines ~277-304) and `_port` / `_operands` (~255-275).

Three separate defects in the same ten lines:

1. **Relabel overwrites instead of adding.** For a broadcast port the inner counter is rebuilt with a dict
   comprehension: `Counter({(k[0] if isinstance(k, tuple) else k, labels): n for k, n in seen[...].items()})`. Two inner
   keys of one tensor (`x` and `(x, L1)`, or `(x, L1)` and `(x, L2)`) map to the same new key and the *last one wins*;
   the counts are not summed. Counter insertion order is operand order, which is the u*v / v*u asymmetry. It errs in
   both directions: `{x: 2, (x, L): 1}` becomes 1 (odd, conservative) or 2 (even: x^3 read nonnegative).
2. **The reading op's own broadcast is never applied.** The last line sums `seen[x.name]` over the op's inputs with no
   relabel, although `lower` passes `[op.inputs[i] for i, _ in slots]` and drops each slot's labels. So a tensor read
   through a broadcast by the top op is keyed `c`, while the same entries inside an operand are keyed `(c, L)`: they
   never merge.
3. **Keys depend on `Label` equality.** `L` is the op's output labels, which carry `count=_peer(op, k)`
   (`defn/pointwise.py::inputs`). Two ops broadcasting the same tensor against peers whose layouts record the axis
   differently (Mono vs Dim vs int) get different `L`, so again no merge.

Reproducer for defect 2 (two spellings of the same function u * c^2, c a singleton-position slice):

```python
from tensor_engine import Graph
from tensor_engine.defn.scalar import powers          # not public; the smallest call that shows it

g = Graph()
d = g.dim("d", width=1)
h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W")
u = g.linear(g.input("y", g.dim("in2"), encoding="dense"), d, "U")
c = g.slice(h, h.dims, "cls", position_index=(1, slice(0, 1)))    # [B, 1, d]: `pointwise._singleton` reads the unit slice
v = g.mul(u, c, "v")              # u * bc(c)
s = g.mul(v, c, "s")              # u * bc(c)^2, c broadcast twice
c2 = g.mul(c, c, "c2")            # c^2 in place
s_ref = g.mul(u, c2, "s_ref")     # u * bc(c^2): the same function
print(powers(s.producer.inputs), powers(s_ref.producer.inputs))
```

Expected: both `(True, False)` (c is a repeated factor, the product is not even). By reading, `s` gives
`(False, False)`: `seen[v] = {u: 1, (c, L): 1}`, `seen[c] = {c: 1}`, counts `[1, 1, 1]`. Consequence in
`Mul.capture_law` (`primitives/mul.py:61-70`): with `capture_joint_law = INDEPENDENT` and diffuse inputs, `s` is read
`DIFFUSE` (independent factors) where `s_ref` is read `UNKNOWN`. If `g.slice` rejects this call, any singleton-position
tensor (`_singleton`: a recorded extent 1 or a unit `position_index`) works.

What I could not construct: a false `even` from two shape levels. Defect 1 needs one counter holding two keys of the
same tensor, and `Mul` only broadcasts batch / position axes, so with one singleton level every `[B,T,d]` counter holds
a single `(c, L)` key. It needs three broadcast levels (a lower-rank layout, then a singleton position, then the full
shape) or defect 3's unequal labels. Whoever holds the known reproducer should check which of the two it uses.

Suggested general fix: **key by tensor name only**; delete the labels from the key and the relabel branch. Argument:
`_port` admits only `Bc` / `Drop` moves, which replicate; at any output coordinate a leaf tensor contributes exactly one
of its own entries, the one its shape projects to, whatever chain of broadcasts carried it. So the product at a
coordinate is a monomial in one entry per leaf tensor and its parity is the per-tensor count. That removes all three
defects and the comment's premise ("a broadcast factor is another coordinate's entry") is the wrong one for this
question: it is another coordinate of the *output*, the same entry of the *leaf*. Caution: fixing defect 1 alone by
summing keeps defects 2 and 3. The fixer should confirm no other primitive's term is a `Co("mul", ...)` of ports whose
broadcast is not a replicate (I found only `Mul`, via `pointwise.inputs`).

---

## F2. `onset()` reads a uniform nonzero constant into a centring norm as live and not eps-dominated

Severity: quality (onset-level misreport; I expect `derive` to refuse this graph elsewhere, not checked). SUSPECTED.

```python
from tensor_engine import Graph
from tensor_engine.onset import onset
g = Graph()
d = g.dim("hidden", width=1)
h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W1", zero_init=True)
n = g.norm(g.act(h, "sigmoid", "gate"), "ln", kind="layer", gain=False)
g.loss(g.linear(n, g.dim("out"), "W2"))
on = onset(g, strict=False)
print(on.update, on.nonzero["ln"], on.eps_dominated)
```

Theory: at init `h = 0`, `gate = 1/2` at every entry, so the LayerNorm centres it to exactly 0 and its output is
`0 / sqrt(eps)`: `ln` is zero at init and eps-dominated (Jacobian `(I - 11^T/n) / sqrt(eps)`), `W2`'s gradient
`g ln^T` is exactly zero at step 1, `W1`'s is not. So `update = {W1: 1, W2: 2}`, `nonzero[ln] = 1`,
`eps_dominated = ["ln"]`.

Expected engine output by reading: `update = {W1: 1, W2: 1}`, `nonzero[ln] = 0`, `eps_dominated = []`.

Cause: `defn/scalar.py::uniform` carries a known value only through `x + const` and through an activation's *flat*
pieces (`Core/Scalar.lean::flat`: relu, relu6, hardsigmoid, hardswish); `sigmoid(0)` returns None, so the constant is
lost. `Primitive.eps_dominated` (`primitives/base.py:1882`) and `onset.eps_dominated` read zero flags only. The
derivation has a separate guard for this (`defn/normalise.py::centred_share_failure`: "centring removes its nonzero
constant at init", and the exact-copy branch), so the coefficient path probably refuses; the two readers disagree, and
`Onset.eps_dominated` exists to flag exactly this 1/sqrt(eps) first step.

Suggested fix: let `uniform` return `Uniform(f(c))` for any registered activation at a known uniform point (it already
has the exact-and-executed machinery in `Uniform.through`), and have the jet's `sub` rule / `eps_dominated` read a
uniform operand of a centring as a zero slice. Same class as todo's "a cancellation neither sees"; listed because the
mechanism (a known constant dropped by the value reader, not a missing cancellation rule) is different.

---

## F3. A `Graph.define` region is refused downstream of any zero-init branch (deliberate, tested, not in todo)

Severity: over-refusal. CONFIRMED-BY-READING as behaviour; it is intended, so this is a target, not a bug.

`Pointwise.forward_value` (`primitives/pointwise.py:72-87`) refuses a region whose input is not a known uniform value
unless `uniform_paths()[source]` is False and `_copy_path(source)` is False. `uniform()` sets
`paths[out] = any(v is not None or paths.get(t, ...))` (`defn/scalar.py:483-485`), so one known-value operand (a
zero-init branch added to a live stream) taints every tensor downstream, and `_copy_path` blocks any producer with more
than one input or with a non-affine op one step up. Net: a region is accepted only on an affine single-input chain from
a graph input. `tests/test_defn_regions.py` pins the refusals ("Even distinct draws do not prove nondegenerate support
of a join").

```python
from tensor_engine import Graph
from tensor_engine.defn import term as t
from tensor_engine.onset import onset
g = Graph()
d = g.dim("hidden", width=1)
x = g.input("x", g.dim("in"), encoding="dense")
live, branch = g.linear(x, d, "A"), g.linear(x, d, "B", zero_init=True)
s = g.add(live, branch, "sum")                    # A x + 0: not uniform, value simply unknown
inp = t.Input((t.B, t.P, *t.features(s.dims)), 0)
y = g.define(t.Defn(t.co("sq", inp)), [s], "square")
g.loss(g.linear(y, g.dim("out"), "last"))
onset(g)       # expected by reading: DerivationError "need a uniform-input onset certificate ..."
```

Theory: `A x + 0` has A's law; a zero addend with a *known* value cannot make it uniform, so nothing hides a saddle.
A tighter taint that stays sound: an output is possibly-uniform when every input is known-or-tainted, or when an
input of unknown value is tainted; a known value beside an untainted unknown one does not taint. This matters once
pointwise FX subgraphs lower to regions (todo "Scalar regions"): zero-init residual branches and LoRA `B` would refuse
every later region.

---

## Checked and found consistent (no finding)

- `Core/ScalarJet.lean::propagate`, every rule against torch's forward value, autograd and exact finite difference:
  bilinear (mul, div, sq, ein), join (add, max, min, cat), `where`, `sub` with identical operands (also through a
  one-entry reduction: GroupNorm with groups = channels centres to exactly zero, read zero), clamp (a floor: zero kept
  iff q <= 0), `preservesZero` (only `leaky_relu` is a family; every listed function is 0 at 0), step leaves (no tangent,
  value read nonzero), reductions (empty sum only), moves (Bc, Gat, Mod, Aff with zero fill, Radix, Cat), `Stop`, `Fold`
  (step carries the stream; `stream_map` sends no gradient to its stream slot), table leaves (zero only when every
  entry is). `Program.valid` rejects a two-operand instruction with a third argument, so no operand is silently dropped.
- Hand-written overrides: grouped, shortconv, hyper_residual, pool `changes` are the exact product-rule splits;
  position_reduce, rope, scan, spatial_transform `forward_zero` hold (a cumprod's first entry keeps the gradient live at
  zero, so no saddle is missed there).
- `Core/Scalar.lean` sign algebra (add, mul, join, clamp, sqrt, rounding leaves, selected sums) and `flat` pieces.
- `rows.flat_at`: a softmax row is flat only on an axis of exact extent 1, or a depth stack's one-entry start not used
  as a fold state.
- `onset()` bookkeeping: `forward_sweep` fixed points start from the right end of each lattice (zero flags descend,
  change / tracked flags ascend); the step loop, `moved`, `change` and the appended fixed-point state index correctly.
- `copies.shared`: `_blocks` passes derive-time zeros; `exact_axes` omits them, which only loses copies (conservative).

Same known class as todo's "a cancellation neither sees", new spellings only, not counted: `x - x` written as a
two-slot op (the jet's `i == j` compares node ids, and two slots of one tensor are two nodes); a pool's `dw . v` when
`v` is uniform across the pooled positions (`Pool.changes` reads `not z1[0]`).
