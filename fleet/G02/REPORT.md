F200-G02 | DONE | One `Proposal` schema: the proposer sends keys, indices and exact rationals only; the core computes every row, fact and premise set. One hole found by reading: a step can certify without its lex prefix.

Design only, from reading master bbf02df (`Core/{Cert,Lp,Chain,Verdict,CertData,Divisor,Pins}.lean`,
`certificate.py`, `lp.py`). Nothing was built or run (no lake, no core): every claim about current behaviour
is from the source, and the Lean below is unchecked sketch.

## 1. What changes

Today the emitter is the engine: it writes the bound lines, the rows (`row`), the calls (`call`, with the
engine's context snapshot) and a `why` per row, and `check` refuses a certified value other than the engine's
(`certificate.py:718`). An untrusted proposer has no engine value to compare against, so three things the
current design leans on must move into the core:

| today | with an untrusted proposer |
|---|---|
| rows are sent, then matched against a replay (`matching`, `sameRow`) | rows are not sent: the core computes them from a key |
| calls are sent, `recipeCall` recognises the recipe's among them | the core constructs the call from the key (`instantiate`) |
| a certified value is compared with the engine's | verdicts are prefix-closed in the bound order (section 4) |

## 2. The data structure

Two objects. `Problem` is the statement and never comes from the proposer; `Proposal` is everything else.

```lean
/-- Trusted: built by the binder from the traced graph, digest echoed. No decided value has a field here. -/
structure Problem where
  ops : List GOp                    -- structure and declared init only (`prog`, `law`, `mapped`, `xf`)
  streams : List Dependence.Carry
  axis : String
  weights : Exp
  desiderata : List String
  stated : List (String × Option String)   -- (premise, op scope)
  given : List (Nat × Rat)
  -- derived, not sent: `vars P`, `order P`, `pins P` (section 5)

/-- Where a generated rule runs. No fields: `instantiate P x site` builds xs, dxs, sigma, mu, channel. -/
structure Site where
  op : Nat
  fn : Fn                           -- forward | delta
  channel : Channel
  attained : Bool                   -- reads `A<c>` changes in place of `D<c>`
  exact : Option Nat                -- index into the core's `choices` of the inputs' exact forms
  lower : Bool                      -- replayed at share none (a lower-bound row)

/-- Which row of the recipe: an address in the core's own enumeration. -/
inductive Key
  | cap (var : Nat)                              -- `var ≤ 0`
  | term (var : Nat) (site : Site) (n : Nat)     -- term `n` of the replay, minus `var`
  | require (site : Site) (n : Nat)
  | desideratum (family : String) (op : Nat) (choice alt : Nat)
  | stepBound (param : Nat)                      -- a mapped parameter's `mu ≤ 0`

/-- A hint naming a core decider and its argument. It carries no verdict. -/
inductive FactRef
  | zero (op : Nat) | passes (op : Nat) | coherent (op : Nat) | overlap (op : Nat) | product (op : Nat)
  | average (op : Nat) | rank (param : Nat) | attained (param : Nat) (path : List Nat)
  | depthTied (stream : Nat) | earliest (op : Nat)

structure ProposedRow where
  key : Key
  facts : List FactRef              -- the deciders this row's replay may read
  premises : List Nat               -- indices into `Problem.stated`
  -- no form, no bound

structure Proposal where
  problem : Digest                  -- names the Problem, never restates it
  point : List Rat                  -- x*, one entry per `vars P`
  rows : List ProposedRow
  steps : List (List (Nat × Rat) ⊕ Solver.Proof)   -- one per `order P`, in order: duals or a case split
  ubs : List (Form × Solver.Proof)
```

The five parts the task names: **row** = `Key` (an address, the core computes `rowOf P x* key`); **rule
instance** = `Site` (the core constructs the call); **facts** = `FactRef` (which decider to run; the verdict is
the core's); **stated premises** = indices into the bound list; **exact dual** = `Solver.Step.dual` /
`Solver.Proof`, unchanged, indexing `rows`.

`premises` and `facts` are hints that bound the checker's work, not claims: the core computes what the replay
actually reads (`restsOn`, `Replayed.used`) and rejects the row if that is not inside the hinted lists.

## 3. What a float proposer cannot supply

- The statement: graph, variables and their kinds, lex order, pin set, given values, enabled desiderata.
- A row's form or bound. Today a wrong row is a mismatch rejection; here it is unrepresentable.
- A call's fields. This closes the listed gap "a shared delta call reading a parameter `mu` other than its
  variable" (`docs/todo.md` R0): there is no field to set.
- A fact's outcome, and any decided value (`tie`, `exact` point, `deviations`, `across_overlaps`,
  `depth_tied`): `decidedFields` and `Linear.decided` have nothing to refuse.
- A premise: it can only index one already stated.
- The disjunction alternatives (already core-built, `splitsOf`; the `disj` lines go).
- The row set's completeness (section 5) and the verdict.

## 4. Rounding

Floats never cross the boundary: every number in a `Proposal` is an exact rational. Rationalisation
(`lp.exact_dual`: round, else exact solve on the support, else a basic support; `rational_point`) is an
untrusted repair stage between the float solver and the proposal. The checker has no tolerance and no
denominator cap (`DENOMINATOR = 1000` stays proposer-side).

Why a wrong rounding cannot give a wrong coefficient. For step `k` the core checks, exactly over ℚ
(`stepOk`, `check`): x* meets every row; y ≥ 0; Σ y_r row_r − x_t vanishes off the fixed variables; the dual
bound is ≤ x*_t. With weak duality these pin x*_t to the maximum, so:

- x* rounded up: some row is violated (`infeasible`).
- x* rounded down: the dual bound exceeds x*_t (`LP`).
- y rounded: a coefficient off the fixed variables is nonzero, or a multiplier is negative (`LP`).

A point-dependent choice in the row rebuild (`entry` takes the smaller residual of a pair at x*,
`regimeAssessment` the largest form) is an evaluation of a piecewise-linear constraint at x*, so a mis-rounded
x* changes which piece is evaluated but not what is required of competitors (they get the disjunction).
That is an obligation to prove (`rowOf_pointwise` below), not yet a theorem.

**Hole found by reading (not executed).** `verdict` checks only step `k`'s `closure`: the steps its duals
read. A step whose dual reads no earlier target certifies alone. Rows `t + t' ≤ 1`, `t ≤ 1`, `t' ≤ 1`, order
`(t', t)`, true lexmax `(1, 0)`. Proposal x* = `(t' = 0, t = 1)`, step `t` with dual 1 on `t ≤ 1`: feasible,
stationary, tight, closure `{t}`, so `t` certifies at 1 while `t'` is uncertified. `certified_maximal` is true
as stated ("preserving its closure's earlier targets"), but 1 is not the lex coefficient. Today only the
Python comparison with the engine's value catches it. Fix in the schema: step `k` is certified only if every
earlier step of `order P` is (`verdict_prefix`). Uniqueness (`certified_unique`) then follows by induction.
Suggested failing test: this three-row LP as a `tests/plants/certificate.py` case with the engine-value
comparison off.

## 5. Row-set completeness

The dual side needs soundness only: a dual over fewer valid rows still bounds every recipe-feasible point, so
an omitted row can only lose a certification. The primal side needs completeness: x* must meet every row the
recipe imposes. So the proposer's `rows` are never trusted to be complete; the core enumerates.

Statement, checkable from the Problem alone:

- `vars P` is derived: `sigma`/`mu` per parameter (minus zero-init and frozen), `F` per op output, `D<c>` /
  `A<c>` per output and channel the op's kind has a delta rule in, `S`/`Sprop` per stream, `alpha` per free
  factor. This removes "the core trusts the `var` kinds".
- `keys P x*` is the finite list: `cap v` for each capped `v`; for each capped `v`, owning op `j` and channel
  in `callChannels`, every `term`/`require` of `instantiate P x* ⟨j, ..⟩`; one `desideratum` per enabled
  family, uncovered-free op and input-form choice; `stepBound` per mapped parameter. (`entries`, with the
  call lookup replaced by construction.)
- Obligation: `∀ key ∈ keys P x*, rowOf P x* key` holds at x*. The proposal's `rows` must be a sublist of
  `keys P x*` (membership is by address, so no row can be invented); rows the duals do not weigh may be left
  out.

An op the enumeration does not cover (unit tensor, split reads, copy axis, kind `T`) makes `keys` an error
and every coefficient uncertified, as `refusedOp` does today. That is a refusal, never a silent omission.

## 6. Blocker families

| family | by construction? | what is left |
|---|---|---|
| depth tying | yes, given one decider | `depthTied s` is structural: every parameter of the stream's block is depth-shared and there is one (`roles.depth_tied_streams`), readable from the `stream` and op lines. Needs that decider in the core. |
| depth (`earliest`) | yes, given one decider | same shape: a graph-order fact, no value to trust. I did not find its Python source (`vocabulary.py` is not at that path); unverified. |
| across overlap | half | The decided value (`Assumptions.across_overlaps`) has no slot, so the "decided by the engine" refusal goes. Where `Overlap.decide` has no answer the fact is undecided and the row uncertified; `untied` (tables' init scales differ at x*) stays a point guard. |
| unstated premise | as a certificate blocker | Report `certified under Π`, Π computed by the core (`restsOn`). `Π ⊆ stated` becomes a separate engine-conformance check. This moves the check, it does not remove it: owner's call. |
| desideratum coverage | no | A rule-model gap (regime reads off the spine, inherited-only change, no exact divisor inputs). The schema removes only the sub-cause "the right call or exact rerun was not sent". |

## 7. Lean sketches (unchecked)

```lean
namespace TensorEngine.Core.Proposal

/-- The call the recipe makes at a site: constructed, not recognised (`recipeCall` as a function). -/
def instantiate (P : Problem) (x : Nat → Rat) (s : Site) : Checked Call := sorry
def rowOf (P : Problem) (x : Nat → Rat) : Key → Checked Row := sorry
def keys (P : Problem) (x : Nat → Rat) : Checked (List Key) := sorry
def verdict (P : Problem) (p : Proposal) (k : Nat) : Option Rejection := sorry

/-- Every computed row holds at every point meeting the recipe, under the premises the core reports. -/
theorem rowOf_sound (P : Problem) (x : Nat → Rat) (key : Key) (r : Row) (h : rowOf P x key = .ok r)
    (s y : ℕ → ℝ) (hs : CappedScales P s) (hy : Holds P s y) : evalR r.form y ≤ r.bound := sorry

/-- A point-dependent choice evaluates one constraint at `x`: it does not change what competitors must meet. -/
theorem rowOf_pointwise (P : Problem) (x x' : Nat → Rat) (key : Key) (r r' : Row)
    (h : rowOf P x key = .ok r) (h' : rowOf P x' key = .ok r') (s y : ℕ → ℝ) (hy : Holds P s y) :
    evalR r.form y ≤ r.bound ∧ evalR r'.form y ≤ r'.bound := sorry

/-- Completeness: the enumeration is the recipe. Meeting every key's row at `x` is meeting the recipe. -/
theorem keys_complete (P : Problem) (x : Nat → Rat) (ks : List Key) (h : keys P x = .ok ks) :
    (∀ key ∈ ks, ∃ r, rowOf P x key = .ok r ∧ Solver.eval r.form x ≤ r.bound) ↔
      Holds P (exactPoint P x) (fun i => (x i : ℝ)) := sorry

/-- A certified step has a certified lex prefix. -/
theorem verdict_prefix (P : Problem) (p : Proposal) (k j : Nat) (hj : j < k) (h : verdict P p k = none) :
    verdict P p j = none := sorry

/-- The certified value is the lexicographic maximum over the recipe's points. -/
theorem certified_lexMax (P : Problem) (p : Proposal) (k : Nat) (t : Nat) (ht : (order P)[k]? = some t)
    (h : verdict P p k = none) :
    Holds P (exactPoint P p.at) (fun i => (p.at i : ℝ)) ∧
      ∀ s y, CappedScales P s → Holds P s y →
        (∀ i ∈ pins P ++ (order P).take k, y i = p.at i) → y t ≤ p.at t := sorry

/-- Wrong rounding is a rejection: two accepted proposals of one problem agree on the coefficient. -/
theorem certified_unique (P : Problem) (p q : Proposal) (k t : Nat) (ht : (order P)[k]? = some t)
    (hp : verdict P p k = none) (hq : verdict P q k = none) : p.at t = q.at t := sorry

/-- A hint cannot change a verdict's content: the premises reported are the core's, inside the hinted ones. -/
theorem premises_computed (P : Problem) (p : Proposal) (i : Nat) (row : ProposedRow) (h : p.rows[i]? = some row)
    (hok : (rowError P p i).isNone) : ∀ q ∈ rests P p.at row.key, q ∈ row.premises.filterMap (P.stated[·]?) := sorry

end TensorEngine.Core.Proposal
```

`certified_lexMax` is `Proofs/Core/Cert.lean`'s `certified_maximal` with `Holds` a function of the Problem
alone (today it depends on the certificate's calls through `replays c`) and the full prefix in place of the
closure. `certified_unique` needs `verdict_prefix`; without it the section 4 example is a counterexample.

## 8. Not covered

- `keys_complete` restates today's trust ("the rebuild is the checker's own replay, not proved equal to the
  engine's LP"); the schema makes it statable against the Problem, it does not prove it.
- The Problem binder (trace to `GOp` lines) stays Python plus differential tests.
- Joint-ray pins (`justify`'s product over earlier solves) and the backward route are unchanged and not
  re-examined.
- Whether `untied` and other point guards should be rows rather than guards is open (section 6).
