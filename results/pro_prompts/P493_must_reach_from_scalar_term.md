# P493 — Deciding from a scalar term that a slot's gradient actually reaches the output (must-reach)

## Context
A tensor-graph engine derives per-parameter scaling rules. Each op carries a *scalar program*: a DAG of
scalar nodes standing for one output entry as a function of input entries (`input k`) and the op's own
parameter (`param k`, slot index = arity). A verified Lean core already decides **may-reach**: a slot is
`dead` if the output's directional derivative in that slot is provably zero (`liveSlots_dead`). Downstream
proofs, however, *consume* `live = true` as if it meant the gradient is nonzero (e.g. a certificate premise
"every parameter's op passes it a gradient — a parameter off the loss's path never moves"). Today that
`true` is a may-reach trusted as reach. We want a decider whose `true` is **proved**.

## Definitions (as in Lean, `formal/TensorEngine/Core/ScalarTerm.lean`, `ScalarJet.lean`)
```lean
inductive Op
  | input (slot : Nat) (r : Range) | param (slot : Nat) (fixed : Bool) | const (q : Rat) | mask | epsilon
  | leaf (sign : Sign) (fixed : Bool)   -- finite table; `fixed`: same in both executions
  | draw                                 -- a finite random sample held fixed like the batch
  | sel (axis : Nat) | partialSel (axis : Nat) | relation (op : String) (i j left right : Nat)
  | co (fn : String)                     -- pointwise: add sub mul div min max where sq sqrt rsqrt exp
                                         --   tanh relu gelu silu sigmoid neg abs ... (unary when 1 arg)
  | sharedMul | clamp (q : Rat)          -- clamp q x = max(x, q)
  | red (how : String) (axes : List Nat) (localOnly singleton : Bool) (groups : Nat) (nonempty : Bool)
                                         -- how ∈ sum, mean, max, min, ...
  | ein | patch | copy | cat | radix | stop | fold | alias | state | loop | unsupported
structure Node where op : Op; args : List Nat := []
structure Program where nodes : List Node; arity : Nat; labels : Array (List Nat)
```
`labels[i]` are the tensor axes node i ranges over; `sel a` reads one entry along axis `a`; `red` reduces
over `axes` (so a node stands for a family of scalars indexed by its labels). `stop` is stop-gradient
(value passes, derivative zero). `ein` is a product of its args summed over shared non-output labels.
The existing may-reach analysis is a forward "jet" per node:
```lean
structure Jet where now later same : Bool; live : List Nat   -- live: slots whose tangent may be nonzero
-- mul: live = (if y.now then [] else x.live) ++ (if x.now then [] else y.live)  (now = value is 0 at init)
-- stop: live := []; red/copy/...: live passes; co unary f: live passes
```
with soundness `slot ∉ j.live → dx = 0` over an *abstract* relational semantics (values in any additive
group, `Sample = ⟨x, y, d⟩`: value before, value after, directional change). That semantics cannot prove
anything nonzero; a must-reach statement needs a concrete one.

## The question (one)
Give (a) the right concrete statement and (b) a decidable syntactic class with a compositional decider
`mustReach : Program → Nat → Bool`, such that:

**(b-soundness)** `mustReach p k = true` implies that, for the program's real semantics with inputs and
parameter drawn from a law with a density on each entry (e.g. i.i.d. Gaussian init, nonzero variance),
the partial derivative of the output w.r.t. slot `k` (summed over the slot's entries in a fixed generic
direction, or for some entry — say which, and why the consumer "the parameter moves under one SGD step
of a loss with a generic upstream gradient" needs exactly that) is **nonzero almost surely** (or at least
with positive probability — say which the decider achieves and which the consumer needs).

Requirements:
1. State the concrete semantics you assume per op (which ops are real-analytic on which open set; how
   `relu`/`abs`/`max`/`clamp`/`where` are handled: piecewise-analytic with measure-zero kinks, or
   excluded). Ops outside the class make `mustReach` return `false` (sound by default).
2. The decider must be compositional over the DAG (one pass, like the jet), with a per-node rule. Expect
   cancellation hazards: `sub(x, x)`, `x·y − y·x`, `mean`-centring of a constant, `stop`, a product with a
   factor that is identically zero, a reduction whose terms cancel. Say exactly which syntactic facts rule
   them out (e.g. "analytic and not identically zero" via a nonzero-polynomial/analytic witness: an
   explicit point or a leading-term argument), and why the rule is sound despite shared subterms (the DAG
   is not a tree).
3. The key lemma will likely be: a real-analytic function on a connected open set that is not identically
   zero vanishes only on a null set. Say how the decider certifies "not identically zero" for the
   derivative node by node — e.g. by tracking for each node a *witness*: an explicit rational point (or
   a limit regime, e.g. one input → ∞, others fixed) where the tangent is provably nonzero, or by a
   degree/leading-monomial argument for polynomial fragments. Prefer a certificate Lean can check with
   `decide`/`norm_num` over exact rationals.
4. Cover at least these shapes, each with the verdict: `mul(input0, param)` (linear: true);
   `ein(input0, param)` (matmul row: true); `mul(param, stop(x))` (true); `stop(param)` (false);
   `sub(param, param)` (false); `mul(param, const 0)` (false); `div(u, sqrt(mean(sq u)) + ε)` with u
   depending on `param` (layer-norm-like: true for width ≥ 2? — and centred `u = x − mean x` with
   `x = param` broadcast constant across the reduced axis: false; say how the decider sees this);
   `relu(mul(input0, param))` (true a.s. under a symmetric input law); `gelu(param)`, `exp`, `tanh`.
5. Say what to do with `red max/min`, `sel`, `where(mask, a, b)`, `draw`, `leaf` (finite tables of a
   known sign), and `loop`/`state` (may return false).

## What has been tried
- Reusing the may-reach jet with `now = false` as "nonzero": unsound (cancellations in `add`/`sub`
  across shared subterms, centring of a broadcast parameter, a product of two live factors whose tangents
  cancel).
- Only "a single path from the slot to the output, every op on it with nonzero derivative" — sound for
  trees but too weak for the DAGs that occur (the numerator `u` of a normaliser appears in both the
  numerator and the statistic).

## What counts as an answer
- The precise semantic statement (with probability law assumptions) the decider proves, and an argument
  that it implies the consumer's premise.
- The per-node rule table, the witness/certificate it carries, and a soundness proof by induction over the
  DAG that a Lean formaliser can follow line by line (state each lemma; cite Mathlib-available facts such
  as `AnalyticOnNhd.eqOn_zero_of_preconnected_of_frequently_eq_zero` or the measure-zero zero set of a
  nonzero polynomial / analytic function).
- The verdicts for the shapes in item 4, with any counterexample showing a tempting rule unsound.
- If the right answer is that must-reach is undecidable or needs a different premise for the consumer
  (e.g. "nonzero in expectation over the init law" or "nonzero at one explicit point"), say so, prove it,
  and give the weakest consumer premise that is decidable this way.
