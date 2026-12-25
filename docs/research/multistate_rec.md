# Multi-state `Rec`: optimizer steps as term programs (design, revision 2)

Revised against the statement review (`results/fleet200/core_build/sv_c.md`), the interface review (`if_c.md`) and the
deletion measurements (`del_c.md`), on master bbf02df8f5. **Nothing here was compiled or run**: every statement was
checked by hand only.

`recur_sound`, `value_sound` and the exact / floor / signal statements verify nothing shipped until
`Core/TermEval.lean:363` gives `recur` a value.

| File | Content | State |
|---|---|---|
| `formal/TensorEngine/Core/Rec.lean` | `Rec.states`, `Rec.output` (Lean core only) | real definitions; increment 1 |
| `formal/TensorEngine/Proofs/Core/Rec.lean` | `states_related`, `states_equivariant`, `output_equivariant`, `states_graded`, `output_graded` | proofs written, never compiled; increment 1 |
| `docs/research/multistate_rec_core.lean` | compiled definitions for `Core/{Step,Term,Degree}` and a new `Core/TimeCarry` | design; written as edits of master |
| `docs/research/multistate_rec.lean` | the recurrence's value and every statement over ℝ | design; `sorry` but `recur_states_sound` |

The two files under `formal/` are not imported yet (the orphan test): increment 1 adds the import. The design files
stay outside `formal/` because they are written against a `Node.recur` master does not have.

## 1. The term (`tensor_engine/defn/term.py`)

```python
@dataclass(frozen=True, eq=False)
class Carry:
    slot: Slot
    init: Term          # Const(value=0) for zero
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

- `state`, `next`, `memory`, `name` move onto `Carry`; no single-state alias. Every reader moves in the same change
  (del_c: 87 lines in 25 files).
- `run._rec`: each `init` once outside the body, every `next` evaluated before any slot is rebound.
- Wire: `rec <labels> <args> <k> (<slot> <init> <next> <zero>)*k <at> <out> <along>`; `zero` is 1 for a literal-zero
  init.
- Not syntax: data inits (`where(first step, g, …)` on a zero init), max states (`co("max", …)`), step-count scalars
  (`Pred`, `pow`, product carries with init 1).

## 2. The core node (`multistate_rec_core.lean` part 2)

`Node.recur` gets `carries : List Carry` and `along` as constructor fields; there is no `Recur` structure.

- `Recur.refs` lists every node a recurrence names, so `Node.valid`'s existing `refs.all (· < i)` bounds them.
- `Recur.valid`: each slot is a slot node off `along` and belongs to this recurrence alone, in one role (`streamOf`,
  `carryOf` return the first recurrence naming it); a stream runs along `along` and precedes its slot; an init
  precedes its slot and reads no slot of the recurrence. `below` now enters a nested recurrence's body.
  Master's `!args.isEmpty` is dropped: the step count is `along`'s extent.
- Zero states: `Carry.zero` on the wire, `zerosOk` on the valued wire (a flagged init is a literal-0 leaf), and
  `first_state_zero`: every slot in `Recur.zeroSlots` holds zero before the first step. The blocking that uses it,
  `send`'s arm over several carries, is open (section 7).

## 3. The value and the central claim

On master a `recur` and a `slot` node evaluate to zero (`Core/TermEval.lean:363`), so a recurrence's degree is
vacuously sound. The design gives them a value and states the claim over it.

- `Rec.states init step x`, `Rec.output`: any state type, any input type. Forward only (the wire refuses a reversed
  recurrence).
- `Degree.valueAt`: node `n` under a `Binding` (values bound to slot nodes). A `recur` node is `Recur.value`:
  `Rec.output` over states `Nat → Tensor ℝ` by slot, the body re-evaluated at each step with the state slots bound to
  the states and each stream slot to its operand at that position of `along`. A slot's init enters through its init
  shift, `factor c (shifts slot).1`.
- `evaluate` is `valueAt` at the empty binding; `evaluate_build` says a term with no recurrence keeps master's value.

The claim, in the order it is proved:

1. `Rec.states_graded`: a run whose init (`h0`), step (`hs`) and streams (`hx`) scale by their degrees has states
   that do. States and streams with no degree are unconstrained.
2. `recur_init`, `recur_step`, `recur_streams` discharge `h0`, `hs`, `hx` from `graded` (every carry's `next` has its
   slot's proposed degree and its init is admitted), the scan's facts and the invariant below the node.
3. `recur_states_sound`: the scaled run's states are `c ^ γ slot` times the adjusted run's. `recur_sound`: the
   node's value has `recurFact`'s degree.
4. `value_sound`, then `exact_sound`, `floor_sound`, `signal_sound` as on master.

The reviewer's form of (3) took the invariant on fixed outer values; the body needs it for every related pair of
bindings (`Scanned.inner`), since it is re-evaluated at each step. Checked by hand on a one-carry EMA, a two-carry
Adam step with eps, a literal-zero init at a wrong-looking degree (a true identity with a shifted site), and
Adagrad's constant init (shift −2).

## 4. Degree (`multistate_rec_core.lean` part 3)

- **Weights.** `Slot`'s indicator becomes a rational per input, one for the parameter, one per buffer leaf. An eps
  leaf's degree is the weight at which `read` is `exact`: `exact_sound` is then the statement
  `grades.Homogeneity.damped` lacks. The nonzero shifts of the signal profile propose that weight; no site list is
  part of the core.
- **Grading.** A degree per state slot, proposed by Python (linear equations of the body), checked by `graded`. A
  wrong one is refused or proves a true identity about another factorisation.
- **Inits.** `admit`: the literal 0 has every degree; equal degrees need no shift; a constant is rescaled, the
  shift recorded on the slot node. `slotFact` copies only the degree of a stream's operand, and a literal-zero init
  never makes a state the constant side.
- **Dominance** by node (`profile`); `read` asks the two uniform regimes, each with its grading, and answers
  `signal` where the dominant profile fails. That is a new answer where master returns none: the goldens show it.
- **Small cases**, each with its value in `apply`: sign leaves (`Step.sign`, the one list of names, which
  `Step.leaf` now reads), `max` / `min` through `plus` with their shifts, `where` with a degree-0 condition
  (`pick`). The shifted `max` / `min` changes `read`'s answer for `max(v, eps)` to `floor` or `signal`: a behaviour
  change to check against the goldens.

| step | signal grading | answer |
|---|---|---|
| Adam | m 1, v 2 | floor 0 / 1; `sqrt(v̂) + ε` shifted by −1 |
| amsgrad | m 1, v 2, v̂max 2 | same |
| Adamax | m 1, u 1 | floor 0 / 1; `abs(g) + ε` under the max |
| Adagrad | S 2, constant init | floor; shifts at `sqrt(S) + ε` and at the init |
| Adadelta, Rprop | a `feedback` carry | `recurFact` passes at more than one grading; the reader reports none (section 7) |

Centred RMSprop stays refused: the shipped reason is that `g / std(g)` is unbounded (`stock_reading.py:64-68`), which
no statement here touches.

## 5. Time (`multistate_rec_core.lean` part 4)

- `carryKind` reads a carry's `next`: `affine ratio gain x`, `extremum ratio x` (ratio and gain read no slot, `x`
  no state that reads the carry), `schedule`, `feedback`. `kind_*_sound` tie each to the executed body.
- `affine_unroll` is the one recurrence-to-filter statement, with per-step ratio and gain (dampening's first-step
  gain included); `solved_sound` gives `solved`'s weights at rational gaps. Master's `mom1_eq`, `mom2_eq`,
  `mom1s_eq`, `mom2s_eq` become instances.
- `extremum_unroll` is exact. amsgrad keeps its shipped pair `(δ, ema β₂)`; `amsgrad_bound` proves the argument in
  its comment on a hand-written three-carry step, not on the traced program in `Filter` / `StepBound` form. `maxBound` with `maxBound_sound` is the two-sequence bound Adamax needs (`|y| ≤ x`, eps inside the
  max), convergent for tail ratios below `ρ`.
- `Sched`: first values, then a limit approached at a ratio in [0, 1) with a nonnegative bound; `debias`, `pad`,
  `mul`.
- **Memory class.** `admissible m normalised = (m ≠ hybrid) ∨ normalised`. It is `checked_memory_class`
  (`calculus.py:442`) exactly when `normalised` is the transform's declared `keeps_second_moment` (`:609`), which
  is what the engine passes: `slow` and `fixed` are never refused, so a stateless step (default `slow`, `:615`)
  and amsgrad keep their goldens. Reading the flag off the program is open (section 7). `_composed_memory_class` has no counterpart: one program has one carry set.
- **Who asks what.** `admissible` judges the program when a group declares its class; `Program.valid`
  (`Core/TimeProgram.lean:109`, asked at `TimeProgramApi.lean:57`) judges the declared clocks against the class.
  The engine asks both, in that order. `hybrid_clock` composes them.

## 6. The map onto `Program.Input`

A step program supplies nine fields of `Input` (`Core/TimeProgram.lean:53-93`); the rest are the model's and the
run's. The record that carries them is written with the reader (section 7).

| `Input` field | read from the program | designed here |
|---|---|---|
| `momentum` | `solved` of the affine carry the output is linear in | carry only; composition open |
| `step` | `solved` of the carry the step divides by, on the squares | carry only |
| `bounds` | (numerator filter, divisor filter) per division | open; a max divisor has no slot in `Input` |
| `corrected`, `secondCorrected`, `uncorrected` | a `Sched` with `debias_normalises` on the carry | constant betas only |
| `separateDamping` | more than one leaf with a nonzero weight at the exact read | the weights (`Weights.leaf`); the count is the reader's |
| `grade`, `damping` | the degree counted per moment (`Grade := Rat × Rat`) | open |
| `StepDesc.degree`, `.damped` (`Core/TimeStep.lean:15-21`) | `read`'s signal and dominant degrees | yes |

## 7. Open

- `send`'s recurrence arm over several carries (`settle` on the product of the carries' contexts) and the
  read-analysis theorems of `Proofs/Core/Term.lean:488,657` with declared inits. The arm blocks on
  `Recur.zeroSlots`, which needs `below` over several zero slots.
- The second-moment flag read off the program (a carry under a divisor of the output) and its tie to the declared
  `keeps_second_moment`. Known mismatches: `calculus.py:1191` and `:2389` pass False whatever the step executes; a
  divisor written `pow(v, -1/2)`; a division inside a carry's `next`.
- The reader's record of the nine `Input` fields (section 6).
- The feedback-grading uniqueness rule. Each passing grading is a true identity; until the rule is stated in the
  core, the reader reports no degree for a recurrence with a `feedback` carry (`carryKind`).
- `Input.grade` and `Input.damping` as moment pairs: two reads with the carries' `next` nodes bound, which needs
  `transfer` to take the degrees of bound nodes.
- The composition of carry filters into the output's filters (Nesterov's `g + μ b`), and a schedule scalar's node as
  `Gaps` or `Sched`.
- Refusing `slow` at a literal ratio (Muon's `μ`) or `hybrid` at a ratio shared between roles: both tighten shipped
  behaviour and wait for a golden run that shows what they refuse.
- `ema_variance_nonneg` (centred RMSprop's real root): dropped, it verifies nothing shipped.
- `maxBound`'s divergence direction; polynomial rates (Adagrad, ASGD); `Sched` sums and quotients; `Poly` with more
  than two gap variables.
- Width exponents of spectral steps stay on counted rank; `orthogonalise` stays a primitive.

## 8. Order of work and Python deleted (del_c, measured on master)

| Step | Content | Python deleted |
|---|---|---|
| increment 1 | `Core/Rec.lean`, `Proofs/Core/Rec.lean` | 0 |
| C1 | `Carry`, the node, validity, the wire | 0 (adds 50-70) |
| C2 | Degree: weights, small cases, the recurrence case | 0 (adds 40-80) |
| C3 | carry kinds, unrolls, `admissible`, the reader | 433 with every non-spectral class and the interface; 811 with `symbolic_betas.py` (243) and `damped.py` (88); 165 in SGD / Adam / amsgrad / RMSprop alone |
| C4 | `maxBound`, `Sched`, polynomial rates | 17 (reader refusals, `stock_reading.py:90-106`) |
