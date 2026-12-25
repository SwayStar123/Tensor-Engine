# Multi-state `Rec`: optimizer steps as term programs (design)

Input for lead 2bf2b201, who owns the implementation. Read from master bbf02df and the fleet reports
(`fleet/G52`, `fleet/C11`, `fleet/G01f`, each `REPORT.md` on its `origin/fleet/*` branch). Nothing was built or run:
the Lean beside this note (`multistate_rec.lean`) has never been compiled, and every derivation below is by hand.

## What blocks today

`defn.term.Rec` has one state, starting at zero, whose `memory` is "the positions the state sums". G52: 11 of 13
`torch.optim` steps are straight-line programs over ops the term language already has; they need several states,
declared inits, max states, and scalars that depend on the step count. G01f: `Core/Degree.transfer` has no `recur`
case and scales one slot at a time, so a one-step body over (g, m, v) cannot be checked; the tie from torch's
recurrence to the solved filter is differential only.

## Decision summary

| Need | Design | New syntax |
|---|---|---|
| several states | `Rec.carries: tuple[Carry, ...]`, each `(slot, init, next)` | yes: `Carry` |
| declared inits | `Carry.init`, a term reading no slot of its own recurrence | the `init` field |
| data inits (SGD's `b₁ = g₁`) | zero init and `where(first step, g, …)`: a step-count coefficient | none |
| max states | `next = max(ρ·slot, x)`; the kind is read off `next`, never declared | none |
| step-count scalars (`1-β^t`, `Π μ_i`, `ρ_t`) | `Pred(("coord", T))`, `pow`, `where`, and product states with init 1 | none |
| degree of a recurrence | `transfer` gets a `recur` case checking a proposed grading (a degree per state) | core |
| graded slots | `Weights` (a rational per input and for the parameter) in place of `Slot`'s indicator | core |

Only the first two rows add syntax. Everything else is a reading of terms the language can already write.

## 1. The term (`tensor_engine/defn/term.py`)

```python
@dataclass(frozen=True, eq=False)
class Carry:
    """One state of a `Rec`: its value before a step (`slot`), before the first step (`init`), after a step (`next`).
    ``memory``: the positions it sums (None: it sums none)."""
    slot: Slot
    init: Term
    next: Term
    memory: Mono | None = None
    name: str | None = None

@dataclass(frozen=True, eq=False)
class Rec(Term):
    args: tuple[Term, ...] = ()
    at: tuple[Slot, ...] = ()
    carries: tuple[Carry, ...] = ()
    out: Term = None
    along: Label = None
    reverse: bool = False
```

- `state`, `next`, `memory`, `name` move onto `Carry`. No single-state alias: `delta_rule._expression` and every reader
  (`run`, `reads`, `diff`, `counts`, `accumulate`, `bases`, `constants`, `copy`, `rules`, `scan`, `laws`, `premises`,
  `contract_premises`) move in the same change. `scan.rank_one` matches a one-carry recurrence and refuses others.
- `init` is always a term (`Const(value=0)` for zero). Its labels are among the slot's, it has no `along` label, and no
  slot of its own recurrence is below it. It may read settings and operands that are not streams.
- `along` replaces the lookup of the first `POSITION` label in `out`. A step program runs along a label of a new sort
  `STEP` whose count is the run's step count; its operands are the gradient history `Input(0)` over `(T, *weight
  labels)` and, where the step reads the weight, the weight history. `STEP` or a reused `POSITION` is the lead's call:
  the read analysis treats `position` specially (`keepLag`, `firstZeros`), which a step program does not want.
- `recurrence(args, states, out, step, inits=None, memories=None, names=None)`: `step(slots, *at) -> (nexts, out)`.
- `run._rec`: evaluate each `init` once outside the body, bind every slot, evaluate every `next` before rebinding any
  (the nexts read the states before the step, as now).
- `diff._pull`: one adjoint state per carry, run in reverse; an init's operands receive the adjoint state left after
  the reverse scan. Zero inits give today's adjoint.
- `counts.inventory`: one `ForwardSum` per carry with a `memory`; a carry with `memory=None` yields none.
- Wire: `rec <labels> <args> <k> (<slot> <init> <next>)*k <at> <out>`.

Not syntax, by design:

- **Data inits.** SGD's buffer starts as the first gradient. Written `b' = where(first, g, μ b + (1-τ) g)` with a zero
  init, `first = (coord(T) == 0)`. The step count is the parameter's own (the stream holds only the steps it had a
  gradient), which is what torch's "buffer is None" keys on (G52 D1).
- **Max states.** `runmax` is `co("max", slot, v)`; Adamax's is `co("max", co("mul", β2, slot), …)`. What changes is the
  reading: such a carry sums nothing (`memory=None`), and section 4 gives its kind and its bound.
- **Step-count scalars.** `t = coord(T) + 1` is an existing `Pred`; `bc(β,t) = 1 - pow(β, t)`; RAdam's branch is a
  `where` on a comparison of `ρ_t`; NAdam's `P_t` is a carry `P' = P·μ_t` with init 1; ASGD's stored `eta` is a carry
  whose `next` reads no stream. A node is a **schedule scalar** when no stream slot and no data state is below it.
- **`β^t` against the product of betas (G52 D4)** are two programs: `pow(β, t)` and a product carry. They are equal
  only at a constant β. The reader lowers torch to the first, `EngineOptimizer` to the second.

## 2. The core node (`Core/Term.lean`)

```lean
structure Carry where
  slot : Nat
  init : Nat
  next : Nat

| recur (ls : List Nat) (args : List Nat) (carries : List Carry) (at_ : List Nat) (out : Nat) (along : Nat)
```

Validity (`Recur.valid` in the Lean sketch): every slot is a `.slot` node and distinct; `args.length = at_.length`;
each stream precedes its slot and each init its slot (the scan needs the operand's fact when it reaches the slot);
no slot of the recurrence is below an init; init and next labels are among the slot's.

Read analysis (`Term.send`), the changes that are not mechanical:

- `settle` runs on the product of the carries' contexts: `grow` joins, into each slot's context, the hits on it from
  every carry's `next`. Fuel `3·Σ|labels| + 1`; the fixpoint check is unchanged.
- **Zero-state blocking is per carry and needs a literal-zero init.** `below t [next, out] (some state)` and
  `TimeEdges.free` say an operand that reaches the next state only as a factor of the state is not read at the first
  position. With declared inits this holds only for a slot whose init is the literal 0. `below` takes the list of
  such slots. This is the one place where a naive port is unsound.
- An init is a new operand of the recurrence: hit with the slot's fixpoint context, lag of the recurrence, and
  `realized := false` (no lower witness is claimed through an init).
- `TimeEdges.carries` and `reaches` range over all slots and all nexts.

## 3. Degree

### 3.1 Graded slots

`Slot := Option Nat` becomes `Weights`: a rational per input and one for the parameter. Input `j` is `known (w.input
j)`, a parameter leaf `known w.param`. Today's slots are the indicator weights, so the wire and the answers for
primitives do not change. Scaling several quantities at once is what a body over (g, m, v) needs, and it is also
grades.py's unverified statement ("each damping scaled by c to its quantity's grade"): with eps an input, the eps
site's degree is the unique weight that makes the step exactly homogeneous.

### 3.2 The recurrence case

A certificate, checked in the core. The proposal is a **grading**: a degree `γ` per state slot, one grading per
regime. `transfer` reads:

- a stream slot as its operand's fact (the operand precedes it);
- a state slot as `known (γ slot)`;
- the `recur` node as `{degree := (get out).degree}` when every carry passes: `(get next).degree = some (γ slot)` and
  the init is admitted. Otherwise `{}`.

An init of degree `x` is admitted at state degree `d` when it is the literal 0 (zero has every degree), or `x = d`,
or it is a constant, with **init shift** `x - d` recorded on the slot node. The adjusted program reads `c^(x-d)·init`
there, exactly as an addition's shifts rescale its operands.

Soundness is induction over the steps (`states_equivariant` in the sketch): if the init commutes with the action and
one step does, the whole run does. The grading is untrusted. A wrong one is rejected or proves a true statement about
a different factorisation; it can never prove a false one, because each shift is an identity for every pair of
degrees (as `plus`'s are today: `constant` only chooses which identity is useful).

Who proposes: Python, by solving the linear equations the body gives (mul adds, sqrt halves, add equates). That is a
search, not a twin of the checker. Moving it into the core (`Core/Gauss`) is optional and changes no statement.

Worked gradings (g at weight 1):

| step | grading (signal) | answer |
|---|---|---|
| Adam | m 1, v 2 | floor: signal 0, dominant 1; site `sqrt(v/bc2) + ε` at degree 1 |
| amsgrad | m 1, v 2, v̂max 2 | same (`max` of equal degrees) |
| Adamax | m 1, u 1 | floor 0 / 1; site `abs(g) + ε` at degree 1, under the max |
| Adagrad | S 2, init `S₀` constant | floor; two sites: `sqrt(S) + ε` (1) and the init (2): separate damping |
| RMSprop centred | v 2, ḡ 1 | `v - ḡ²` is `sub` of equal degrees; floor 0 / 1 |
| RMSprop momentum | v 2, b 0 | b filters `g/d` |
| NAdam | m 1, v 2, P 0 (init 1) | floor 0 / 1 |
| Adadelta | v 2, a 0 | signal 0 with one site (`v + ε`, 2); `a + ε` is degree 0 on both sides, not a site |
| Rprop | p 1, z 0 (init η) | exact 0; the clamps meet z at degree 0 |

Two things the table shows:

- **Centred RMSprop is homogeneous** under this reading (G01f lists it as not homogeneous by design). Its root's
  domain, `v ≥ ḡ²`, is `StepBound`'s `bounded c` with `c ≤ 1` on the pair (EMA, EMA): `ema_variance_nonneg` in the
  sketch. The lead should confirm before lifting that refusal.
- **Output feedback leaves the grading underdetermined.** Adadelta's `a` satisfies its equation at every degree, since
  `Δ` reads `a`. Each proposal is a true identity with a different set of shifted sites. Rule: the engine reports a
  degree only from the profile with no shift at a feedback state's own sites; if that is not unique the step stays
  refused, with the reason "its scale is set by a constant, not by lr" (G52: ε or an absolute bound is the step's
  scale).

### 3.3 Small cases

G01f's three, and a fourth the dampening and Rprop programs need:

1. **Sign leaves.** `positive`, `negative`, `nonnegative`, `nonpositive` (what `sign` lowers to) are invariant under a
   positive rescaling of their argument: `known 0` at any operand degree. `floor`, `round`, `trunc` are not.
2. **`max` / `min` with a constant.** `binary` sends `.max` and `.min` through `plus` in place of `equal`: a positive
   factor commutes with both, so the same two factorisations hold (`extremum_sound`). `clamp` is `min(max(·))`.
   `Proofs.Core.Degree.apply` gains the shifted `max` and `min`.
3. **Signal-only answer.** `read` returns `signal a` when the dominant profile fails (damped Newton-Schulz), in place
   of `none`. Its statement is `profile_sound` at `dominant = false`.
4. **`where`.** A three-operand `co` is degree 0 or nothing today. With the condition at degree 0 (its value does not
   move) the branches follow `equal`, a literal-zero branch taking the other's degree (`pick`).

### 3.4 Regimes per site

`dominant : Bool` becomes `Regime := Nat → Bool`, by site node. One constant gives today's two profiles; Adagrad's two
constants give four. Soundness never depended on the choice, so this is a signature change only.

## 4. Reading a step program

The program is a `Defn` whose root is a `Rec` along the step label. All four readings are functions of it.

### 4.1 Degree

`Degree.read` at weights g = 1: `exact d`, or `floor` whose signal degree is the step's degree (`entry`'s gradient
power, `Homogeneity`) and whose dominant degree is `below_damping_degree`. At parameter weight 1: `weight_relative`.
With lr read as an input at weight 1: exactly 1 iff lr multiplies the step. Rprop fails here (lr enters only as z's
init and meets the clamp constants). Adadelta passes; its refusal is 3.2's.

### 4.2 Eps sites

A **site** is a node with a nonzero shift in the signal profile: an `add`, `max` or `min` whose one operand is a
constant, or a state slot with an init shift. `Site = (node, constant operand, degree)`; the degree is minus the
constant's shift, and it is the degree of the quantity the constant meets, which is what ε tracks (recipe step 5).
This covers G52's five placements and Adagrad's `S₀`:

| placement | site | degree |
|---|---|---|
| Adam, NAdam | `add(sqrt(v/bc2), ε)` | 1 |
| RAdam, RMSprop, SparseAdam | `add(sqrt(v), ε)`, the root uncorrected | 1 |
| eps inside the root (Adadelta, `power=2`) | `add(v, ε)` | 2 |
| Adamax | `add(abs(g), ε)` under the running max | 1 |
| Adagrad | `add(sqrt(S), ε)` and the init of `S` | 1 and 2 |

`separate_damping` = more than one constant leaf among the sites. `damped_quantities` = the non-constant operand of
each site; it is itself a step program, so its filter and whether it is bias-corrected are read as in 4.3. That is
where RAdam's and SparseAdam's effective `ε/sqrt(bc2)` (G52 D3) appears: the site's operand is a truncated EMA whose
partial sums are `1 - β^t`, not 1.

### 4.3 Filters, and the recurrence tie

Each carry has a **kind**, decided from `next` (a core decider, `Kind` in the sketch):

- `affine ρ b x`: `next = ρ·slot + b·x`, with `ρ`, `b` schedule scalars and `x` reading no state of the carry's own
  component. Solved form: the filter `heads [b], tails [(b, ρ)]` on the sequence `x`, plus `ρ^t · init`
  (`solved_unroll`). This proves in the core the step from torch's recurrence to `linear_filter.Filter` that G01f
  found checked only differentially. `x` may be nonlinear in g (`g²`, RMSprop's `g/d`): it is the sequence filtered.
- `extremum ρ x`: `next = max(ρ·slot, x)`. No filter; the state is at least `ρ^k x_{t-1-k}` for every `k`
  (`extremum_ge`). amsgrad is `ρ = 1`.
- `schedule`: no stream below `next` (NAdam's `P`, ASGD's `eta`).
- `feedback`: anything else (Adadelta's `a`, Rprop's `z`). Degree may still answer; the filter reading refuses.

The step's own filters are sums and scalings of carry filters and direct taps (Nesterov's `g + μ b`), which `Gaps`
arithmetic already closes. Read off:

- `momentum_filter`: the filter of the output's degree-1 linear part on g.
- `second_moment_filter`: the filter of the normaliser state on the squares.
- `step_bounds`: each division whose numerator is a filter of a sequence and whose denominator is the root of a
  filter of its squares. An `extremum` denominator bounds through `extremum_ge`: amsgrad inherits v's bound; Adamax
  needs the ℓ¹/ℓ∞ form `Σ |a_k| / ρ^k < ∞` (`max_bound`), G01f's new checker 16, convergent iff `β1 < β2`.
- `bias_corrected`: a schedule scalar `σ` multiplying a truncated filter with `σ(t) · Σ_{k<t} h_k = 1` for every `t`
  (`ema_partial_sum` gives the EMA's partial sum; the identity is polynomial in β and `z = β^t`).
- `zero_state_term`: the stationary filter minus the truncated one, with the `ρ^t · init` term for a nonzero init.
  SGD's dampening is this with one head: `b_t = (1-τ)·HB_t + τ μ^(t-1) g₁` (G52 D1), which lifts that refusal.

**Schedule scalars** in normal form (`Sched`): explicit values for the first `L` steps, then a limit approached
geometrically. Bias corrections have limit 1 at rate β (`debias_holds`); a first-step `where` is one head. The time
calculus reads the program at the limits (the stationary program) and bounds the transient. Closed under sum and
product; a quotient needs its denominator bounded away from zero at every step. Out of this form, and still new
checkers (G01f 17): polynomial rates (Adagrad's `lr_decay` and undecayed sum, ASGD's average, Adafactor's `beta2_t`).
RAdam's `ρ_t` has a `t β^t` term, covered by any rate above β; its `where` gives heads whose number depends on β2, so
it is read at base gaps only.

### 4.4 Memory class

Declared by the group, as now (C11, G01f). The program gives the set it may be declared from (`admissible`):

- each `affine` or `extremum` carry has a ratio that is a gap symbol or a literal, and a **role**: numerator or
  normaliser, the sign of the output's degree in that state (a `Degree.read` with weight 1 on that slot alone,
  composed along the carry graph; a feedback cycle has no role and refuses). Numerator ratios run on the first
  clock, normaliser ratios on the second. Role, not degree, because Adamax's `u` has degree 1 and is the normaliser.
- `fixed`: always. `slow`: at least one carry and every ratio symbolic (a literal `μ` forces fixed, C11's Muon).
  `hybrid`: a normaliser with a symbolic ratio, and no symbol shared between the roles (centred RMSprop's `α` filters
  both `v` and `ḡ`, so it has no hybrid).

This replaces `checked_memory_class`'s `keeps_second_moment` argument and `_composed_memory_class`.

### 4.5 Beta domains

Each condition is generated by a node and named after it:

| condition | from | decided by |
|---|---|---|
| ratio in [0, 1) | an `affine` carry's `ρ` | `Filter.tail`, `Clocks.check` |
| ratio in (0, 1] | an `extremum` carry's `ρ` | sign on the gap box |
| no pole at any step | a division by a schedule scalar (`1 - β^t`; RAdam's `ρ∞ - 4`, `ρ_t`) | `Poly.signOnBox` on the denominator in the gaps and `z` |
| support | a `step_bounds` pair with `a_k ≠ 0 = b_k` | `stepBound = unsupported k` |
| bounded step | the same pair | `stepBound = bounded c` (`r² < ρ`), or `max_bound` (`r < ρ`) |
| real root | a root of a difference of filters | `stepBound` with `c ≤ 1` |

For Adam this yields β1, β2 in [0, 1), and β2 > 0 or β1 = 0, as C11 derived by hand. Hypotheses of claims a transform
reads (`Claim.betas`) stay with the claims (G01f).

## 5. What each class needs

| class | carries | beyond sections 1 to 3 |
|---|---|---|
| SGD, momentum, Nesterov, dampening | b affine (first-step head) | `where` case |
| Adam, AdamW | m, v affine | `Sched` debias |
| amsgrad | + v̂max extremum(1) | `extremum_ge` |
| RMSprop (plain, centred, momentum) | v, ḡ affine; b affine on `g/d` | root-domain bound |
| Adamax | m affine; u extremum(β2) | `max_bound` |
| NAdam | m, v affine; P schedule (init 1) | general `Sched` |
| RAdam | m, v affine | general `Sched`, base gaps only |
| Adagrad | S affine, ratio 1, constant init | polynomial rates (new checker) |
| ASGD | eta schedule; ax affine with a `1/t` gain; reads θ | polynomial rates |
| Adadelta | v affine; a feedback | stays refused, now with a derived reason |
| Rprop | p affine (a delay: ratio 0); z feedback | stays refused, same |
| SparseAdam | m, v under a row mask (`where(rows, next, slot)`) | row exposure against a global `bc` (G52 D6) |

## 6. Order of work

1. Syntax: `Carry`, inits, `along`, the wire, `Core/Term` node and read analysis. Behaviour-preserving for
   `delta_rule`: its derivation golden does not move.
2. Degree: `Weights`, `Regime`, the four small cases, the `recur` case with gradings and init shifts, and their proofs.
   `Proofs.Core.Degree.step` gains the `recur` value (unrolled by `states`).
3. Carry kinds, `solved_unroll`, roles, and the read-offs of section 4 for SGD, Adam, amsgrad, RMSprop. The per-class
   declarations they replace are deleted with their tests in the same change (G01f counts up to 495 of 641 lines).
4. `max_bound`, general `Sched`, then the polynomial-rate checker.

## 7. Open points

- **Poly has two gap variables.** Centred RMSprop with momentum, AdEMAMix and the `z = β^t` indeterminates need more.
  `Time.Poly`'s exponent pair becomes a list; `bernstein` generalises by the same product formula.
- **Uniqueness of a grading** under feedback (3.2) needs its rule stated in the core, not in the proposer.
- **Constant-flag heuristics.** `constant` decides which factorisation is reported. A state built on a constant init
  keeps the flag in the dominant regime (Adagrad's `S` stays the constant side there).
- **Hyperparameter schedules** (lr or β changing per step) are streams with no data. ASGD's lagging `eta` (G52 D2)
  needs lr as such a stream; with a constant lr it is a constant.
- **Width exponents** of norm-type and spectral steps still rest on counted rank (`Core/Rank`); `orthogonalise` stays a
  primitive with its own rule (C11).
