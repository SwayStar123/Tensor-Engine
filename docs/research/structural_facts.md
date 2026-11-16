# Structural facts from executable definitions (O13 design memo)

Status: design, 2026-11-15; phase 2 implemented (`tensor_engine/structural.py`): every `demand` rule deleted.

## Problem

Per-primitive structural facts are declared by hand, one hook per fact per primitive (`primitives/base.py`: 137
method defs, 1876 lines; generality audit P-8). Implementations across the 43 primitive modules:

| family | hooks (implementations) | readers |
|---|---|---|
| gradient zero support | `demand` (36), `backward_zero` (39), `gradient_support` (7) | `liveness`, `onset`, `param_geometry`, `seeded`, `route` |
| forward constants | `constants` (34), `forward_zero` (39), `changes` (39), `eps_dominated` (1) | `liveness`, `onset`, `solve` |
| parity | `init_parity` (41), `odd_slots` (6), `flip_parity` (3), `flip_sum` (3) | `provenance`, `measurable` |
| layouts, copies | `position_map` (33), `axis_links` (43), `local_along` (17), `layout_map` (3), `equivariant` (16), `carries_copies` (11), `copy_flow` (5), `keeps_entries` (5) | `solve`, `copies`, `onset` |
| homogeneity | `rescaling` (29), `linear_inputs` (10), `multiplicative_inputs` (5), `affine` (20) | `rescaling`, `copies` |

A missing declaration reads as open. On the derivation golden (todo O13) *dense gradient support* and *non-lazy
tensors* are each stated in 165 lists and *nondegenerate reads* in 140; `tools/assumption_reach.py --golden-only` counts
1765 model × parameter pairs resting on dense gradient support, all `stated`. Four break-it rounds refuted hand-written
absorption (`solve._decide_desiderata`).

Each fact is a property of the function the executor runs for the op. The facts should be read off it.

## The interpreter

**Definition.** The executor's per-op closure: `Primitive.run` on the parameter as used (`liveness.Step.run`: the stored
parameter through its view map). A multiplier is a nonzero scalar; a detached use (`parameter_detached`) is cut by the
reader, as now. `torch_ops.select`'s step-held top-k reads, here, as indices that vary: an over-approximation.

**Mechanics.** The closure and its autograd backward run on float64 tensors at a generic point under a
`TorchDispatchMode` that interprets every ATen call in an abstract domain, with a `TorchFunctionMode` guard. No tracing
and no per-primitive code: the knowledge is one table of ATen op classes shared by every primitive. Under a dispatch
mode ATen takes its subclass-safe composite branches (`isTensorSubclassLike`), so the code interpreted can differ from
the code normally run: cumprod's backward divides by the input where the normal one branches on its zeros. A fact is
about the derivative both compute; a branch the interpreter cannot follow leaves entries open.

**Domain.** An abstract tensor is the concrete value plus a `varies` mask; an entry not marked is *fixed*: the executed
float at every point of the region (the leaves' fixed entries held, the rest free). Leaves: an input's structural
constants (`Step.constants`: exact zeros, masked `-inf`) are fixed and its other entries vary; the parameter varies; a
VJP cotangent varies on the demanded output entries and is fixed at 0 elsewhere. Value numbers: two inputs that are one
executed tensor (`Step.same`) share one, an exact copy (a view, a sum over one entry) keeps its operand's, so x − x is
fixed at 0 and x / x at 1 (a single routed member's normalised weight). Numbers come from the autograd layer: a result
with no autograd path back to an operand that requires grad (`detach`, `.data`, a view under `no_grad`) gets its own,
and a custom `autograd.Function`'s output is opaque (its backward need not be its derivative). Index ties: entries a
gather by a varying index reads stay tied to that index entry, with the members that make them exactly 0; views,
products, a quotient's numerator and sums along tied-constant dims keep the tie, and a scatter by the same index
(the gather's backward) sends nothing to such a member. A routed value is read only where its weight can be nonzero.

**Transfer**, in order (an unlisted op is opaque):

| class | output entry varies iff |
|---|---|
| seeded random (`Tag.nondeterministic_seeded`) | always (checked before the next row) |
| no operand varies | never: evaluated |
| transport: copies, sums of copies, inserted constants at fixed indices (views, `cat`, `gather`, `scatter_add`, `sum`, `tril`, pads, pools) | the op on the operands' `varies` indicators is nonzero |
| transport with a varying index (`gather`, `scatter_add`, `index_select`, `embedding`) | the union over every constant filling of the varying index entries, operands lifted as *not fixed at 0* |
| multilinear (`mul`, `mm`, `bmm`, `convolution`, `convolution_backward`) | some term has a varying factor and no factor fixed at 0 (the op on one operand's `varies` and the others' *not fixed at 0*) |
| `div` | the numerator varies, or is not fixed at 0 and the divisor varies |
| logical `and` / `or` | an operand varies and none is fixed at the absorbing value (false / true) |
| `where`, `masked_fill` | the condition varies, or the selected operand does |
| pointwise VJP (pointwise-tagged `*_backward` with first argument `grad_output`, plus a listed few ATen leaves untagged; a naming heuristic) | `grad_output` varies where its coefficient (evaluated where the other operands are fixed) is nonzero, or another operand varies |
| pointwise (`Tag.pointwise`) | an operand entry it reads varies |
| `_softmax` | the row varies, except at fixed `-inf` (exact 0) and on a row with one entry not a fixed `-inf` (the constant one-hot) |
| `_softmax_backward_data` | p is not fixed at 0, the row of p is not a fixed one-hot, and a term g_j p_j of the row varies |
| `cumprod` | an earlier entry varies and none is fixed at 0 (its backward: the same derivative in table ops, `structural.DERIVATIVES`, since ATen's branches on values) |
| reductions, selections (`amax`, `topk`) | an entry of the reduced row varies |
| opaque | always |

**Escapes.** A Python read of a varying value (`item`, `tolist`, `numpy`, `bool`, `torch.equal`, ...), an op with a
value-dependent output shape (`Tag.dynamic_output_shape`, `Tag.data_dependent_output`) or one returning a Python value
from a varying operand raises `ValueDependent`: one run would follow one branch. The reader then demands every entry.

**Bookkeeping.** `varies` is kept per storage cell (an element; a byte where a storage is read as two dtypes), so
views, autograd-saved copies and writes through a view (schema `alias_info.is_write`) stay exact; an in-place op's rule
reads the operand it overwrites. Every computed tensor and its storage is held for the run, so no storage is reused. A storage never seen existed before the leaves (a buffer, a table the closure
closes over); since every value read leaving the dispatcher is refused, it is a constant: fixed.

**Fixed results pass no gradient.** A result entry fixed on the region is constant in every varying leaf entry, so its
derivative there is 0: a pass where each Python-level result's fixed entries pass no gradient back gives the varying
leaf entries' gradients. A fixed leaf entry's gradient (a structural zero of an input is still read) comes from a plain
pass.

**Four values.** A queried entry is *zero* (fixed at 0: proved, given the table), *cancelled* (fixed at 0 only because
a result a cancellation fixed passes no gradient: the derivative's zero, whose executed value may be a rounding residue
that a scale-invariant step makes full-size, `EXACT_CANCELLATION`; an exact x − x stays *zero*), *nonzero* (fixed and
nonzero, or varying with |value| > 1e-8 × the largest magnitude the computation reached, at one of up to 16 generic
points: a witness that it is not identically zero) or *open*. Liveness reads *cancelled* and *open* as live.

## Which facts it derives

1. **Index-level gradient zero support** (phase 2). `demand` is the set of input / parameter entries whose VJP entry is
   not *zero*, with the cotangent fixed off the demanded output entries. `liveness` runs at one executed shape already,
   so this adds no shape dependence.
2. **Op-level facts** (`backward_zero`, `forward_zero`, `changes`, `constants`, `gradient_support`). Their readers
   (`onset`, `param_geometry`, `seeded`, `route`, `base._reached`) are symbolic: they see an `Op`, not an executed
   instance. They need an op-local probe: the op executed alone at sizes its own dims make consistent. That probe is
   phase 3's prerequisite and its shape dependence is new; a fact holds at the probe's sizes only (below).
   `changes` (f(x₁) − f(x₀)) needs value numbering of whole subexpressions so unchanged ones cancel exactly.
3. **Dense gradient support** (phase 2, the proof half of O11's check). `validate.dense_gradient_support` witnesses
   coordinates statistically; it refutes only where liveness (the derived demand, or its invariance pass) proves
   coordinates dead on the same build, and reads zeros at every seed that no proof backs as partial (an init's or the
   data's zero, an algebraic cancellation). The derivation states no dense support where liveness proves a coordinate
   dead at the graph's base build (`param_geometry.proved_dead`: a fused qkv bias's key slice); a graph the executor
   cannot rebuild from itself (a trace's batch-broadcast position ids) proves nothing there, and the check on the
   module does. Deciding *where* the dense entry law applies (per slice, a routed member) stays declared until phase 3.
4. **Absorption.** A change of operand k is absorbed exactly iff the JVP with only tangent k varying is *zero*. The
   refuted cases are equalities between entries upstream (lerp of equal operands; values equal at every key), so the
   leaves need relations: value numbers (`Step.same`) and copy labels per axis. Cancellation invariances (a softmax's
   key shift, a norm's scale) are not structural: they stay declared (`invariance`) and become refutable, by a witness
   search for a *nonzero* J·v.
5. **Parity**: a per-ATen table of odd / even / generic per operand under a sign flip.
6. **Layouts and copies**: transport applied to index labels (`dependence.copies`, generalised); an axis-copy domain.
7. **Homogeneity**: a degree table (mul adds degrees, add needs equal ones, a norm has degree 0).

## What it cannot derive

- **Cancellations** by algebra (an invariance): open, never zero.
- **Correlations through a varying selection** beyond index ties (two gathers by one index multiplied): open.
- **Laws and scales**: moments, tails, regimes, exponents, Θ(1) magnitudes, alignment. *Nondegenerate reads* stays
  stated: the interpreter can give its structural half only.
- **Facts at other shapes.** Patterns set by index arithmetic (masks, windows, kernels, pads, rope pairs, groups,
  `top` ∝ N^a) change with size; a fact is derived at the shape it ran at. Agreement at two shapes certifies nothing.
- **Ops without an executable definition** (`run` raises: a loaded table): open.
- **Non-generic points**: upstream invariants the leaves do not carry (probabilities summing to 1; positive router
  scores, under which a constant-zero member is never selected: its score entry reads live, though no parameter
  verdict changes, since a fixed entry passes no gradient upstream).

## Soundness

- A *zero* is a proof given the table. Each class names the algebraic property it uses; a test redraws the varying
  entries of operands holding fixed zeros and requires every entry a rule calls fixed to keep its value, one op per
  table entry (`tests/test_structural.py`, `TABLE`).
- A *nonzero* shows the function is not identically zero on the region. Approximations: the margin (calibrated: a
  cancellation's float64 residue stays below 10⁻¹⁵ of the largest magnitude at probe sizes, `tests/test_structural.py`)
  and the finite seeds (they only leave entries open).
- Agreement gate: a hand rule is deleted only after the derived fact equals or refines it on every executed instance of
  the grid, the corpus and the liveness, lint and Lipschitz tests (a derived *zero* the hand rule calls live is a
  refinement; a witnessed *nonzero* the hand rule calls zero is a hand-rule bug).

## Tie to the differential checks

The interpreter runs the code `tests/test_lean_differential*.py` checks against the Lean `Ops` where `run` calls
`torch_ops`; about half of the `run` methods are inline torch and have no differential check. The addition is a
pattern check: at the probe's generic point every derived *zero* must be an exact 0.0 in the Lean op and every witness
above the margin. It checks the derived pattern at one point; it proves nothing at others. Proving the table entries
in Lean needs an abstract scalar instance the `Ops` cannot take as written (they need decidable `<` and `max`), and
the Lean VJPs are separate definitions from ATen's: not planned.

## Migration

Each phase adds the derivation, passes the agreement gate, deletes the hooks it replaces (no fallbacks); a hand rule
survives only for an instance the interpreter leaves open, with a test naming it.

1. Memo.
2. Interpreter core; derived `demand` (hooks deleted); the dense-gradient-support check.
3. Op-local probe; `backward_zero`, `gradient_support`, `forward_zero`, `constants`, value numbering, `changes`.
4. Absorption from tangents, with copy labels; witness search over `invariance`; *non-lazy tensors* derived where
   every absorbing op is structural. Invariances derived, not declared: a tangent value *uniform along d* (one
   leaf's tangent, per dim) carried through linear maps (q·b makes a key bias uniform along keys), dropped by
   softmax over d, mean-subtracting norms and cross-entropy; the result is a *cancelled* zero (the executed residue
   is a full step under a scale-invariant update), replacing `Primitive.invariance` in liveness's invariance pass.
5. Parity. 6. Layouts and copies. 7. Homogeneity. 8. The Lean pattern check.
