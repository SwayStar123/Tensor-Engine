# Solver audit (solve.py, parameterization.py, exponents.py, abc-symmetry) — 2026-12-30

Read-only audit of origin/master `b7a039b1a9`. Nothing was run: every "actual" below is a prediction from the traced
code path, to be confirmed by running the reproducer in a sandbox. Line numbers are origin/master's.
None of the findings is listed in `docs/todo.md` or `results/HANDOFF.md`.

Counts: soundness 0, wrong-coefficient 3 (2 confirmed by reading, 1 suspected), over-refusal 0, quality 5.

## 1. Another stream's tensor read inside a block gets one block's gradient, not the sum over L blocks

- Severity: wrong-coefficient. CONFIRMED-BY-READING.
- Cause: `tensor_engine/solve.py:11516-11520` (`_block_reads`). The first test,
  `t.producer is not None and _in_stream(t.producer)`, is true for any stream tensor, including one of a *different*
  stream; it registers only the block's own history stack, and the `elif t not in inside` branch is never reached.
  `_repeated_reads` then has no entry and `_backward_sweep` (`solve.py:11166-11171`) adds the gradient once, with no
  depth gain. `_branch_reads` does not add it either (it requires `graph.stream_of(t) is block.stream`).
- The docstring's reason ("a stream op's output stands for the stream at one typical layer, read once per layer")
  holds only for the block's own stream. Another stream's output is computed once and read by every copy.
- Reproducer (Graph API as in `tests/test_depthmix.py::cross_kv_graph`):

```python
from tensor_engine import CROSS_ENTROPY, Graph, Mono, derive
L = lambda p: Mono.of(depth=p)
def enc_dec(norm_memory):
    g = Graph()
    vocab, d, d_ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("d_ff", width=1)
    tokens = g.input("tokens", vocab)
    e = g.stream(g.linear(tokens, d, "enc_embed"), "enc", depth=L(1))
    up = g.act(g.linear(g.norm(e, "enc_ln"), d_ff, "enc_up"), "gelu", name="enc_act")
    e = g.residual(e, g.linear(up, d, "enc_down"), "enc_res", scale=L(-1))
    memory = g.norm(e, "mem_ln") if norm_memory else e      # the only difference
    h = g.stream(g.linear(tokens, d, "dec_embed"), "dec", depth=L(1))
    r = g.act(g.linear(memory, d_ff, "W_read"), "gelu", name="read_act")   # each decoder block's own read
    h = g.residual(h, g.linear(r, d, "W_o"), "res_x", scale=L(-1))
    m = g.act(g.linear(g.norm(h, "ln_mlp"), d_ff, "W_up"), "gelu", name="act")
    h = g.residual(h, g.linear(m, d, "W_down"), "res_mlp", scale=L(-1))
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g
a = derive(enc_dec(True), init_independent_of=("depth",))
b = derive(enc_dec(False), init_independent_of=("depth",))
for n in ("enc_res", "enc_down", "enc_up", "enc_embed"):
    print(n, a.grad[n].get("depth"), b.grad[n].get("depth"))
```

- Expected: the same depth exponents in both graphs, `enc_res` at depth 0. The memory's gradient is the sum over L
  decoder blocks of L^-1 · W_read,l^T(...), coherent in training, exactly as
  `test_a_tensor_read_by_every_block_sums_their_gradients` asserts for a non-stream KV. A unit-scale norm changes no
  exponent.
- Predicted actual: `enc_dec(True)` gives 0; `enc_dec(False)` gives -1 for `enc_res` and every encoder parameter.
  SGD's lr (mu - 2 alpha - grad) is then L too large for the whole encoder (the unstable direction); Adam's eps is L
  too small.
- Where it arises: any per-block read of another stream's output with no op between (a post-norm encoder, or a
  normalised stream that needs no final norm).
- Fix: in `_block_reads`, register any operand not produced inside the block and not a view of `block.stream`; keep
  the history case for the block's own stack.

## 2. A repeated read with no per-block random parameter on its path is summed as sqrt(L) at init; it is coherent (L)

- Severity: wrong-coefficient. CONFIRMED-BY-READING for `gradient_scale="init"`; its reach into the default mode's
  eps is SUSPECTED (`eps_readings`, `solve.py:4219-4241`, takes `mono_min` over readings at both gradient scales).
- Cause: `solve.py:11475` (`_depth_sums`):
  `how = INDEPENDENT if built is not None and key not in built else grown`. Every read that is not a zero-gate read is
  taken as independent at init, on the grounds of "each block's own random weights". `_gate_reach`
  (`solve.py:11565-11584`) returns None when the path reaches the stream update through parameter-free ops, so no
  random weight is ever required.
- Why it is coherent: with no per-block random map, block l contributes factor · g_l, where g_l is the stream
  cotangent at layer l. All g_l share the part the identity path carries from the loss, so the sum is L · factor · g.
  With factor L^-1 that is L^0, not L^-1/2; with factor L^-1/2 it is L^1/2, not L^0.
- Reproducer:

```python
from tensor_engine import CROSS_ENTROPY, Assumptions, Graph, Mono, derive
L = lambda p: Mono.of(depth=p)
def cond_graph():
    g = Graph()
    vocab, d, d_ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("d_ff", width=1)
    tokens = g.input("tokens", vocab)
    c = g.linear(tokens, d, "cond")                    # computed once, before the stream
    h = g.stream(g.linear(tokens, d, "embed"), "dec", depth=L(1))
    m = g.act(g.linear(g.norm(h, "ln"), d_ff, "W_up"), "gelu", name="act")
    b = g.add(g.linear(m, d, "W_down"), c, "write")    # every block adds the same c
    h = g.residual(h, b, "res", scale=L(-1))
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g
train = derive(cond_graph(), init_independent_of=("depth",))
init = derive(cond_graph(), Assumptions(gradient_scale="init"), init_independent_of=("depth",))
print(train.grad["cond"].get("depth"), init.grad["cond"].get("depth"))
```

- Expected: 0 and 0. Predicted actual: 0 and -1/2. At INIT scale SGD's lr for `cond` is L^1/2 too large and eps
  L^1/2 too small; in the default mode the eps of `cond` under Adam is probably L^1/2 too small (check
  `parameterize(derive_for(cond_graph(), ADAM), ADAM)["cond"].eps`).
- Where it arises: a conditioning or positional vector added in every block without its own per-block projection.
- Fix: decide coherence from the path. Independent only where every path from the read to the block's writes passes a
  per-block parameter that differs at init (`primitives.differs_at_init`, which `_gate_reach` already tests);
  aligned where the path Jacobian is identical in every block; otherwise the aligned upper bound, stated.

## 3. `init=` values that are neither a `Mono` nor exactly `"zero"` are silently ignored

- Severity: wrong-coefficient (a user-stated init is dropped with no error). CONFIRMED-BY-READING.
- Cause: `solve.py:5753` (zero only if `init.get(name) == "zero"`), `solve.py:5789`
  (`fixed.update({... if is_mono(m)})`), `solve.py:6588` (`_given_pins`, the same filter). The only validation is
  unknown names (`:5751`) and fixed-constant parameters (`:5758`).
- Also: `_given_pins` reads `m.get(axis)` only for axes the rows mention (`solve.py:6610`), so a given `Mono`'s other
  axes vanish while `Derivation.given_inits` keeps the full monomial.
- Reproducer:

```python
from tensor_engine import ADAM, Mono, Envelope, derive, parameterize
from tensor_engine.model_zoo.models import mlp
n = lambda p: Mono.of(width=p)
ref = parameterize(derive(mlp()), ADAM)["W_h1"]
for bad in (Envelope(((n(-1), Mono.of(depth=-1)),)), -1, "zeros", "Zero"):
    r = parameterize(derive(mlp(), init={"W_h1": bad}), ADAM)["W_h1"]
    print(repr(bad), r.init_std, r.lr, r.init_std == ref.init_std)
d = derive(mlp(), init={"W_h1": Mono.of(width=-1, foo=-1)})
print(d.params["W_h1"].sigma, d.given_inits["W_h1"])
```

- Expected: a `DerivationError` for each (an `Envelope` either pinned on joint rays or refused by name; an axis the
  graph does not scale along refused). `tests/test_init.py` shows the `Mono` pin being honoured.
- Predicted actual: every bad value returns the unpinned default (last column True) with nothing stated;
  `derived_with` still records it. The `foo` axis is dropped from sigma but kept in `given_inits`.
- An `Envelope` is a natural input: `Derivation.params[name].sigma` is itself an `Envelope` on coupled rays.
- Fix: in `_derive_with`, beside the unknown-names check, refuse a value that is not `"zero"` or a `Mono`, and refuse
  `m.axes - graph.scaling_axes`.

## 4. Inits held after a failed atlas carry no statement where dims cross (head_dim = width / heads)

- Severity: quality (returned coefficients not maximal, unstated). CONFIRMED-BY-READING for the logic; the trigger
  (an uncertified atlas) is forced in the reproducer.
- Cause:
  - `solve.py:6624-6632`: `floating()` returns every non-fixed parameter when a dim grows on one axis and shrinks on
    another, not only crossed fans.
  - `solve.py:7350-7359`: when the component's atlas is not certified, every sigma is re-solved held, but the verdict
    is `Verdict(Checked.HELD, crossing, ...)` with `crossing` the crossed fans only, possibly `()`.
  - `solve.py:5637-5640` (`_held_stated`): an empty owners tuple notes nobody (only `None` means everyone), so the
    verdict is not stated at all.
  - `solve.py:6939-6942`: `held_inits` excludes `floating(all axes)`, which is every parameter, so it is `()`.
  - `solve.py:7299` / `6937`: `floated_inits` is computed before the fallback and still lists inits that were held.
- Reproducer:

```python
import tensor_engine.solve as solve
from tensor_engine import derive_for, ADAM
# a graph with head_dim = width/heads along width and heads, e.g. tests/propagation_cases.py's
# M.deep_transformer(scale_heads=False)
solve.PARAMETRIC_REGION_BUDGET = 1   # as tests/test_piecewise.py does
d = derive_for(graph, ADAM)
print(d.floated_inits, d.held_inits)
print([(n.kind, n.owners) for n in d.joint_optimality_unchecked if "held" in n.reason])
print({p: [s.name for s in st] for p, st in d.param_stated.items()})
```

- Expected: every sigma solved held on the (width, heads) rays carries `HELD_INITS` or a KEPT note in `param_stated`
  (so `Rule.qualified_by` and the table's `*` show it), and `floated_inits` excludes them.
- Predicted actual: `held_inits == ()`, the HELD verdict owned by crossed fans only, the other parameters unstated.
- The existing test covers only a graph whose floated inits are exactly the crossed fans. Todo's "Router inits held
  on a work budget" is the budget cause, not the missing statement.
- Fix: have `_couplings` return the inits actually held per component and derive `held_inits`, `floated_inits` and
  the verdict's owners from that.

## 5. `_held_outcome` drops a certified whole-cone atlas that disagrees with the returned rules

- Severity: quality. Silent drop CONFIRMED-BY-READING (by the slice's reader; not re-traced by me); reachability
  SUSPECTED.
- Cause: `solve.py:5608-5624`. `_float_held` (`7520-7547`) explores the whole cone floated, then held. A `NotMaximal`
  is issued only when the held atlas reproduces every returned rule. If the held atlas also differs, nothing is
  recorded, though with no desiderata enforced and no frozen reads that is a certified LP maximum contradicting a
  returned mu / alpha.
- Fix: when `check.held` differs, `not d.enforced` and `not check.reads`, emit a `NotMaximal` / `Checked.KEPT` naming
  the moved labels.

## 6. Coupling discovery tests only pair diagonals; a three-axis coupling is neither found nor stated

- Severity: wrong-coefficient (non-maximal, unstated). SUSPECTED: no concrete graph.
- Cause: `_components` (`solve.py:7647-7672`) groups axes only when the (1,1) diagonal of a pair leaves the per-axis
  product. A rule bounded by min(w_a, w_b, w_c) is 0 on every axis and every 2-face but positive in the interior, so
  all components stay singletons and the product is returned with no verdict.
- Stability is not at risk (the exact evaluation checks every ray) and laziness would surface; a non-maximal,
  non-lazy lr in the triple interior is silent. Candidate source: a rank-type row constant over three axes.
- Fix: also solve the all-ones ray of each axis subset the pairs leave independent and group on a mismatch.

## 7. Read-count order choices are probed for one alternative order only

- Severity: quality (a possibly missing `ORDER_SELECTION` statement). Code CONFIRMED-BY-READING by the slice's
  reader; no reproducer graph.
- Cause: `_order_choices`, `solve.py:2876-2879` with `fix(..., structural=True)` at `2807-2812`. For siblings at one
  depth with different read-count keys, only the order "`late[0]` first" is solved; orders putting `late[1:]` first
  never are, and an op already in `decided` is never cross-checked against other keys. The docstring's "kept where
  every other order is a rescaling of it" is checked for one order.
- Not an iteration-order bug: the key is structural, so isomorphic graphs get the same exponents.
- Fix: probe each member of `late` first (bounded by `MAX_ORDERS`), and include `decided` members.

## 8. `Derivation.exponent_at` mixes sources on face-read rays

- Severity: quality (read API). Code path CONFIRMED-BY-READING by the slice's reader.
- Cause: `solve.py:669-684`. Where `face_readings.needs_reading`, sigma / mu / alpha come from the face atlas or a
  point solve, but forward / delta / grad / param return the per-axis product's evaluation, against the docstring
  ("not an extrapolation from a face"). `unsound_along` likewise reads the product's violations.
- Fix: return `Undetermined` for tensor quantities on such rays, or evaluate at the joint point.

## 9. `nonpositive` assumes every bound variable is at most 1, but some are created uncapped

- Severity: quality (latent). SUSPECTED.
- Cause: `nonpositive` (`solve.py:1240`), used by `_LPContext.saturate`, `_proved` and `_pruned`, against
  `_bound_var(capped=False)` (`solve.py:2165-2167`, `2345-2377`) for free-multiplier interiors and gauged uses. A
  positive coefficient on such a variable would let `_pruned` drop a desideratum alternative that is not implied.
  `Graph.factor_interior` currently restricts readers to homogeneous, regime-free ops, so no rule was found that
  reaches it.
- Fix: have `nonpositive` take the set of capped variables.

## Checked and found correct

- LP exactness: HiGHS output is never trusted. Each stage value is an exact rational dual bound, an exact primal
  point must attain it, infeasibility needs an exact Farkas witness and unboundedness an exact recession ray.
- No undetermined exponent is filled with 0: unbounded variables raise `Unbounded`; the only zero pins are declared
  (`init_independent_of`, `free_axes`, `fixed_inits`); schedule gaps return `Undetermined` and
  `_schedule_factor` propagates it.
- Row construction: one F and one D variable per channel per tensor (a second binding is refused), reads recorded
  per consuming op, non-lazy rows per init term.
- Several consumers: a tensor's gradient is the max over all contributions, none dropped. Residual backward: the
  stream gets g and the branch g + factor, applied once.
- Pre-norm block by hand: alpha = 1/2 gives factor L^-1/2 and own change at most L^-1/2; alpha = 1 gives L^0.
- Order choices: exchange midpoints are re-checked as exact rescalings; symmetric points need a graph automorphism
  that also preserves the optimizer assumptions and given tables; everything else is stated.
- `exponents.py`: `Mono` and `Envelope` arithmetic, `Envelope.at` on joint rays (max(n^1/2, L) on n = L^2, L, L^3
  gives 1, 1, 3/2), negation, normal form, `mono_max` / `mono_min`.
- Per-axis solves against coupled rows: the product is re-evaluated exactly on every ray, so stability never rests
  on the per-axis split.
- Gauge and abc-symmetry (`parameterization.py`, `calculus.py`): SGD lr = mu - 2 alpha - grad, scale-invariant steps
  lr = mu - alpha, eps = alpha + eps gradient, wd = 2 ratio - lr with a gauge-free ratio, so wd moves with lr under
  a non-trivial gauge; gradient-coupled L2 is (alpha + grad) - (sigma - alpha).
- Optimizer calculus: Muon's polar entry 1/sqrt(max fan) at full rank for wide and tall, Shampoo's eps on
  lambda = s^2, Adafactor's doubled eps, Grafted and LAMB / LARS readings.
- Batch and duration: SGD linear batch scaling, Adam's square-root rule with eps B^-1/2, slow / hybrid / fixed
  clocks, MoE exposure with N in the denominator.

## Not covered

- The rule DSL (`defn/matrix`, `defn/fold`): the hand derivation of a 2/3-layer MLP was not traced through it, so
  the per-primitive rule semantics are unaudited here. The requested attention-with-heads and MoE hand derivations
  were not carried through the solver either.
- `onset.py` (peak gradients, the damped recurrence `size_eps` calls), `parts.py`, `filter_transforms.py`,
  `dual.py`, `parametric_explore` / `atlas_envelope` internals, `fixpoint._by_cells`, `solve.py` 9900-10580.
- Ops ordered at different depths that are not upstream of one another are never checked by `_order_choices`
  (it handles one depth level); whether an inserted parameter-free op can change exponents was not settled.
