# Design A: proof-relevant premise certificates in the verified core (2026-12-11, read-only, master c2b094b52a)

Nothing was run. Labels: QUOTED (path:line), PROVED (argued in the text), CONJECTURE. "inf" = size or share estimate.
Read: BRIEF.md, CLAUDE.md, the precedent `primitive_calculus/RESULT.md`, `Core/Lp.lean`, `Core/Cert.lean`, `Core/Linear.lean`
(decided reads), `claims/core.py` (`Claim`, `lean()`), `claims/rests.py`, `Generated/Rests.lean`, `Generated/Readings.lean`,
`Generated/Elementwise.lean`, `Generated/Dropout.lean`, `Proofs/RuleCheck/{Scale,LinkDropout,PerOpDropout,BridgeHyp,Link3}.lean`,
`assumptions.py` (`Stated`, `Rung`), `tools/formalization_map.py`, todo O32, `docs/research/derivation_certificates.md`.

## 0. Verdict

1. **Under-statement can be made impossible for every premise that is a hypothesis of a Lean statement the core replays; it
   cannot be made impossible for premises that exist only as prose** (§1.4, §7). The first class is read off the statement by a
   Lean metaprogram, so the claim->premise table (`Generated/Rests.lean`, 130 lines, hand direction `Stated.consequence`, 72
   literal sites) is deleted, not regenerated. The second class (the `Claim.regime` adequacy premises, tag-only `Stated`s) is
   declared once, in the forward direction, on the claim or the vocabulary item, and the core still computes where each is
   carried; that single declaration stays human.
2. **Over-statement has three different causes and one calculus removes each differently**: (a) claim granularity (the table
   attaches a premise to a whole claim, though the claim is a conjunction and one conjunct needs it; §1.3 shows two shipped
   cases); (b) a premise outside the dual support of a coefficient (today's global `stated` list); (c) a premise that a
   decider can decide (structural facts). (a) is removed by reading the Prop's conjunct tree, (b) by the support/closure
   semantics of §2, (c) by §3.
3. **Most of the machinery already exists in the core and is half-applied.** `Cert.readsOf` (`Core/Cert.lean:1019`) already
   computes "claims and premises of the rows the coefficient's duals weigh" over `closure` (:969); `Linear.Var.decided`
   (`Core/Linear.lean:149`) already lists the vocabulary reads Python decided; `Upper`/`Lower` exist
   (`Proofs/RuleCheck/Scale.lean:24,27`). What is missing: the premise identity comes from a hand table, the feasibility
   (lower) side's premises are not reported, and the support is one dual not a minimal formula.
4. **Honest limit on value now**: it bites only on coefficients that certify. Findings 2026-12-09: "the recipe gate keeps 0 of
   355" (`docs/research/derivation_certificates.md`, last lines). Until R0 coverage grows, the ~81 `stated` attach sites in
   `solve.py` stay, and the calculus runs beside them as the checker of their completeness (the existing `unstated` check,
   `Core/Cert.lean:484`, made exact).

## 1. What is there today (QUOTED), and what is wrong with it

### 1.1 Four hand tables carry one relation
- `Stated.consequence` -> `claims/rests.py:44-52` (`pairs`, `by_family`) -> `Generated/Rests.lean` (`rests`, `restsAt`) ->
  `Cert.restsOn` (`Core/Cert.lean:476`). Direction inverted: premises name the claims that rest on them (BRIEF). A claim missing
  from a `consequence` tuple is silently unstated: the check `unstated` (:484) only looks up what the table has.
- `positivity.ATTAINS` -> `Generated/Readings.lean` (`Reading.premise`: "the premise it is attained on") -> `attainedAt`
  (`Core/Cert.lean:383`). A second premise table, per (kind, direction, claim, variant, term).
- `Claim.regime` / `identity_under` -> `Claim.premises` (`claims/core.py:520`): a third, forward-direction copy, used for
  logging (`read_under`, core.py:282) and the Lean doc comment only: "Conditional: {regime.statement}" (core.py:~620). **It is
  not in the Lean statement**: `X_scaling` is an unconditional arithmetic identity (`Generated/Dropout.lean:25-28`).
- Python attach sites: `Derivation.stated` appended at `solve.py:1515,1558,2339,2349,2709-2800` (`_premises_by_rule`),
  `BROAD_PREMISE_EXPORT` (`assumptions.py:887`, used `solve.py:2737`).
Todo O32 records the consequence: "Extra premises are sound, a missing one a bug. Known over-carries ... an op premise no rule
logs sits on all its op's rows ... 25 of the 27 grid golden shards state it" (`docs/todo.md:332-345`).

### 1.2 What the core already decides about dependence
- `Cert.reads` (:957): step j reads step i iff `Σ y_r row_r` has a nonzero coefficient on target i (other than its own).
  `closure` (:969) is the transitive set; `sub` (:990) is "the masked rows, step k and the steps it reads, no pins"; `pinRead`
  (:998) refuses a coefficient whose closure reads a pin. `verdict` (:1004) names the first rejected row the duals use.
- `readsOf` (:1019): rows = nonzero duals over `closure`; per row `rowCheck` returns (claims, premises, fragment).
- Docstring :18-19: "so a row the certificate leaves out is not trusted away: `x*` must satisfy every one (a rebuilt row's
  premises and fragment are not reported)". **The lower side is not premise-tracked.**
- `Cert.lean:476-492`: a premise is "missing" if not in `c.stated` or if decided by Python.

### 1.3 Two shipped over-statements the structure of the Lean statements exposes (PROVED by reading the files)
- **Hardsigmoid.** `Generated/Rests.lean:10` rests `act_hardsigmoid_forward` on "symmetric activation input". The Prop
  (`Generated/Elementwise.lean:88-92`) is `(∀ z, 0 ≤ hs z ∧ hs z ≤ 1) ∧ hs 0 = 1/2 ∧ ∀ μ, IsProb μ -> μ.map neg = μ -> 1/4 ≤ ∫ hs² ∧ ∫ hs² ≤ 1`.
  Only the third conjunct has the symmetry hypothesis. The link theorem `fwdHyp_act_hardsigmoid_of_claim`
  (`Proofs/RuleCheck/Link3.lean:394-401`) uses only `.1`, the unconditional bound: an upper-side read needs no premise, yet any
  row replaying the claim "rests" on it.
- **Dropout.** `Rests.lean:49-50` gives `dropout_forward` both "fresh masks" and "mask-independent gradient". The Lean claim has
  one hypothesis `IndepFun m x` (`Generated/Dropout.lean:15-23`). The forward link theorem instantiates `x` with the input
  (`forward_dropout_of_claim`, `LinkDropout.lean:34-48`), the backward one with the gradient `g` and carries `hind : IndepFun m gv`
  (`backward_dropout_of_claim`, :53-69). A certificate that reads only the forward row must still state "mask-independent
  gradient". The premise is (hypothesis, instantiation), not (claim).

### 1.4 Where the Lean statement has no hypothesis at all
`Claim.regime` premises (core.py:~440-446: "the condition under which the exponent reading describes the executed op") are
adequacy premises: they relate the real op to the reading. The claim's Lean text for them is empty, so a pure "read the premises
off the theorem signature" extraction would return the empty set for exactly the claims whose premises matter most (spread
attention, uncorrelated members): **silent under-statement by construction**. Any design must put the adequacy hypothesis into a
statement (§2.1, tier B).

## 2. The design

### 2.1 Premise identity from Lean

**Wrappers.** A generated `Generated/Prem.lean` (Mathlib-free? see below) defines
```
@[reducible] def Prem (key : String) (P : Prop) : Prop := P      -- a premise: a law-level fact about the instance
@[reducible] def Reg (P : Prop) : Prop := P                       -- well-formedness of the model sort (Measurable, 0 < q <= 1 as an op attribute)
```
and each claim template (`Claim.lean_identity`, `claims/core.py:467`, ~1421 `*_identity : Prop`) writes every hypothesis binder
as `Prem "<schema>" (...)` or `Reg (...)`. Because both are reducible, existing proofs (`dropout_forward_identity_holds`,
`Proofs/Dropout.lean:19`) typecheck unchanged (CONJECTURE: a handful of `simp`/instance steps may need `unfold`). A classification
rule that a linter enforces: a binder's type headed by `IndepFun`, `Indep`, `MemLp`, an `∫ ... = ...` or `μ.map _ = μ` fact is
`Prem`; `Measurable`, numeric range of an op attribute, `m ω = 0 ∨ m ω = 1` (the mask's definition) is `Reg`.

**Closed-world lint (answers "what prevents hiding").** A Lean elab command `check_premises X_identity` runs
`forallTelescope` over the Prop and over each conjunct. Build error if: (i) a Prop-typed binder is neither `Prem` nor `Reg`;
(ii) the conclusion contains a constant outside the allowlist (`Ops.*` executable ops, Mathlib analysis, `Upper`/`Lower`/`Scaled`)
or a `dite`/`ite`/`Classical.choice`-valued junk-value definition applied below a `Prem`-free path; (iii) a `Prem` binder is not
used by the proof term (`Expr.hasFVar` over the elaborated proof of `X_identity_holds`): over-statement. What it does **not**
prevent (CONJECTURE, and stays with the existing "adversarial statement review", CLAUDE.md): a conclusion weaker or stronger
than the engine's reading, and a `Reg` that is false for a real network (`MemLp x 2` must therefore be `Prem`, not `Reg`:
heavy-tailed activations break it). So the soundness of the extraction is exactly the soundness of the template review, done once
per template instead of once per `Stated` row.

**Extraction.** The metaprogram emits, per claim, `X_premises : List (Path × PremKey)` where `Path` is the conjunct path in the
Prop tree (`[]`, `[1]`, `[2,0]` ...). Hardsigmoid: `[([0],∅), ([2], {symmetric})]` -> the third conjunct only. A rule instance
reading a claim reads conjunct set `J` (its `Upper` reading = the upper conjunct, its `Lower`/attained reading = the lower one,
from `Claim.bounds` and `Readings.attained`), so its premises are `⋃_{j∈J} X_premises[j]` (conjunct-granular, polarity-aware).
The data is `Generated/Premises.lean`, a Mathlib-free table checked in (the core is Mathlib-free, `Core/Lp.lean:1-4`); the
equality "table = extraction from the compiled statements" is a `run_cmd` check in a Mathlib module of the normal `lake build`.
This is a Lean-side check against a data file (no Python twin, no generator in Python for the relation).

**Instantiation = key.** The premise key is `(schema, sort of the instantiated slots)`. The dropout schema `maskIndependent`
has a slot `x`; the forward rule fills it with an input (sort `value`), the backward rule with the gradient (sort `gradient`),
the delta rule with a change. The sort is the read's `direction` (already a column of `Readings`, Lean `Reading.direction`).
`Stated` becomes a label of `(schema, direction)`: "fresh masks" = `(maskIndependent, forward|delta-noise)`, "mask-independent
gradient" = `(maskIndependent, backward)`. A key with no label is reported under its raw key, so an unlabelled premise is a
visible open obligation, never an absent one (PROVED by construction of the report: the report prints `⋃ keys`).

**Tier B: adequacy.** For each `Claim.regime` the generated file adds
`def X_reads : Prop := ∀ q : ℝ → ℝ, Prem "<regime key>" (Adequate X q) → Upper q (reading) ∧ ...` where `Adequate` is the
statement that the real quantity `q` of the executed op is the claim's identity at every N: precisely the `hid` hypothesis the
`PerOp*`/`Forward*` soundness theorems already take (`PerOpDropout.lean:38-39,60`: `(hid : ∀ N, 1 ≤ N → qy N = (1 + rq N) * qx N)`).
Where a link theorem proves `hid` from the claim (the 94 `*_of_claim` theorems under `Proofs/RuleCheck`), tier B's `Prem` is
replaced by the link's own tier-A premises (hind, MemLp ...). Where none exists, the `Prem` is an opaque adequacy tag, marked
`@[adequacy]`, which the unused-hypothesis lint exempts (it is the one place a premise is unused by its proof by design: the
theorem is the arithmetic, the premise the bridge). This is the irreducible human residue of §7.1.

### 2.2 The judgement

Notation. A certificate has rows `R_i : a_i·x ≤ b_i`, pins `P`, ordered steps `s_0..s_{m-1}` with target `t_j` and dual `y^j ≥ 0`
(`Core/Lp.lean:18-24,76`). `Γ` is a set of premise keys, `⟦Γ⟧` their conjunction (opaque Props from §2.1).

- **Row judgement** `Γ ⊢↑ r` / `Γ ⊢↓ r`: replaying the rule instance that justifies row `r` (`Cert.rowCheck`, :802) reads
  claims at conjuncts `J` and vocabulary items `V`. `prem↑(r) = ⋃ X_premises[j∈J↑] ∪ ⋃ V.premise`, the upper-side readings;
  `prem↓(r)` the same over the lower/attained readings (`attainedAt`, :383, already per-reading). `Γ ⊢ r` iff
  `prem(r) ⊆ Γ ∪ Discharged`, `Discharged` from §3.
- **Vocabulary premises.** `Var.decided`/`Attr.decided`/`StrVar.decided`/`Flag.decided` (`Core/Linear.lean:149-195`) are a total
  function from the finite vocabulary to "decided by Python (label)" or none. Generalise to
  `V.premise : Var → Prem ⊕ Decider ⊕ Free`: a read of `share` carries the stated key "propagation share", a read of
  `hasParam` is `Free` (a graph IR field). The list that exists today is already the right object; it is made two-way (the
  decision obligation gets an identity, §3). This is the premise source for claim-free decisions: update structure, alignment,
  attainment (§7.2).
- **Rule instance = syntax.** A replay's reads are syntactic in the rule language (`Expr.claim`, `Expr.regime`, `Expr.var`,
  `Expr.updateGains`, ... `Rules/Lang.lean:61-90`; `Expr.claims` collects, `Expr.decided` collects decided vocabulary). So
  `prem(r)` is a fold over the already-checked rule `Expr`; no Python attribution (`regimes_read` contextvars, `core.py:156-264`)
  is needed on the certified path. PROVED by reading `Cert.replay` (:420-470): `claims := taken.flatMap Expr.claims ++ condClaims`
  and `reads := chosen ++ ... Expr.decided`.

### 2.3 Dependence of a coefficient on rows (exact, for the exact-rational lex LP)

Let `closure(k)` as in `Cert.lean:969`, `Sup(j) = {r : y^j_r ≠ 0}`.
**Upper side.** `U(k) = ⋃_{j∈closure(k)} Sup(j)`.
**Lower side.** The witness `x*` must be a point of the true feasible set, which is every row the recipe imposes, listed or
rebuilt (`required`, :952), not a support: `L = all rows`. (CONJECTURE that this is the intended semantics; it is what
"`x*` satisfies every row" means once rows carry two readings, and it matches `Claim.bounds` UPPER = sufficient for stability,
LOWER/attained = necessary.)
**Definition.** `stated(c_k) = ⋃_{r∈U(k)} prem↓(r) ∪ ⋃_{r∈L} prem↑(r) ∪ ⋃_{p∈pinsRead(k)} stated(src(p))`.

Notes that fix the corners:
- **Lex order.** Step j's bound uses earlier targets only through the nonzero coefficients of `Σ y_r a_r − e_{t_j}` on fixed
  variables (`stepOk`, `Lp.lean:76-81`: zero off `fixed`). That nonzero set is exactly `Cert.reads`, so `closure` is the right
  index set: a step not in `closure(k)` contributes neither rows nor premises (PROVED: `stepOk_sound` (`Proofs/Solver.lean:42`)
  uses `x j = q j` only for `j ∈ fixed`, and the dual combination only weights `Sup`; the proof of `stepOk_sound` needs
  `Feasible rows x` only on `Sup(s)`, so it strengthens to rows outside the support being unconstrained: a 1-line change).
- **Ties.** Several maximisers of earlier targets do not matter: `x*` is a point of the face and the later bound is proved for
  every `x` with the fixed coordinates at `x*`'s values, so the semantics is "lex-max in `closure(k)` order" (docs:
  "x* is then lexicographically maximal over the listed and the recipe's rows in the bound order"). Different duals ->
  different supports (below).
- **Pins.** A pin is a constant from an earlier solve. If `closure(k)` reads it (`pinRead`, :998), `c_k` depends on that solve's
  value, hence on its certificate's `stated`. Today this is refused ("no chained certificate"). The calculus turns the refusal
  into an edge `stated(c_k) ⊇ stated(src(p))`; needs the source certificate, which exists for the frozen/fixed-point objects
  (`Proofs/Solver.lean` header: `Solver.<Name>.fixed_point_greatest`). A pin not read adds nothing. (PROVED for the union form;
  the chained certificate itself is out of scope.)
- **Masked rows.** `masked` (:986) drops rejected rows to `0 ≤ 0`. Soundness today holds because dropping a row only enlarges
  the LP and `x*` still attains: upper bound unchanged. In the calculus a rejected row is exactly a row with an unstated
  premise: it cannot be in `U(k)`; the dual must avoid it. PROVED (the existing argument): `max_{masked} ≥ max_{full} ≥ x*_k`
  and the masked certificate gives `max_{masked} = x*_k`.

**Theorem A (upper soundness, PROVED).** Let `⟦prem↓(r)⟧` imply `Nec(r)`: every point of the true feasible set `T` satisfies
`r` (hypothesis RS-nec, discharged per rule by a `Lower`-style theorem, the attained readings). If `check` accepts step `j`
for all `j∈closure(k)` and `⟦⋃_{r∈U(k)} prem↓(r)⟧` holds, then every `x∈T` that agrees with `x*` on the closure's fixed
coordinates has `x_{t_k} ≤ x*_{t_k}`. Proof: `stepOk_sound` with `Feasible` restricted to `Sup(j)`, induction over
`closure(k)` in order.
**Theorem B (lower soundness, PROVED given RS-suf).** If `⟦⋃_{r∈L} prem↑(r)⟧` holds (every row's `Upper`-reading hypotheses;
RS-suf: `⟦prem↑(r)⟧ ∧ a_r·x ≤ b_r` implies the real quantity of `r` is `O(1)`, the shape of `Upper A r q e`,
`Scale.lean:24`) and `x*` satisfies every row, then `x* ∈ T`. Hence `x*_{t_k}` is attained.
**Corollary.** Under `⟦stated(c_k)⟧`, `c_k` is the lex-max of `T` in closure order.
RS-nec/RS-suf are not new: they are the `PerOp*`/`Link*` theorems (`PerOpDropout.lean`, `Link3.lean`) with their `Prem`s now
visible in the signature. For ops without such a theorem they are adequacy tags (§2.1 tier B).

**Minimality, formulas.** Let `R(Γ) = {r : prem(r) ⊆ Γ}` and `V_k(Γ)` the lex-max in closure order of the LP over `R(Γ)`;
`V_k` is antitone in `Γ`. The set `{Γ : V_k(Γ) = x*_k}` is up-closed; its minimal elements need not be unique. PROVED example:
variable `x`, rows `r1: x ≤ 0 [P]`, `r2: x − y ≤ 0 [Q]`, `r3: y ≤ 0 [S]`, maximise `x`. Duals `{r1}` (premise `P`) and
`{r2,r3}` (`Q,S`) both certify `0`; minimal sets `{P}` and `{Q,S}` are incomparable. So `stated(c_k)` is a monotone Boolean
formula in DNF over premise keys, and "the" stated set is whichever dual the certificate carries. A residual chain through ops
(output bounded either directly or through a residual stream) is the shape this takes in an engine LP (CONJECTURE that it
occurs in a shipped derivation; the existing `certificate._accepted_duals` re-solve over accepted rows,
`docs/research/derivation_certificates.md` last para, is a search for one such dual).
- Sufficiency is per dual (checked by `check`). Minimality has a checkable witness too: for premise `p`, a point `x'` feasible
  for `R(Γ∖{p})` with `x'_{t_k} > x*_k` (a primal certificate, the same row format). The core can certify `p` **essential**
  (`p ∈` every minimal set) by that witness; the antichain of minimal sets is reported as the formula (carried as several
  tagged duals per step). The dual-support union of one dual is sound but not minimal; "essential" is the minimal claim an
  `uncertified without p` report can make. Searching for the antichain is NP-hard in general (weighted set cover over
  premise sets, CONJECTURE), so Python proposes, the core checks, as for duals today.

### 2.4 Uniform discharge (over-statement of structural premises)

Obligation `Ob(P) = (key, d_P : BoundGraph → Bool, sound_P : d_P g = true → P g)`. Rule: `P ∈ stated(c)` iff `P ∈ prem` and
`d_P` is absent or returns false at this use. `Cert.decided` (premise, how) is the false-or-absent half; the "decided" blocker
families (`familyOf`, `Core/Cert.lean:105`) become exactly the premises lacking `d_P`. Existing deciders already in this shape:
`Lookup.selects` (`Core/Lookup.lean`, `selects_iff`), `Structure.decide` (`decide_sound`), `Ties`, `Reads`, `Vanish`.
Precedent for a premise replaced by a decided graph fact: `objectives.seed_attained` (`origin/cl-p448-interval-upper`,
`tensor_engine/objectives.py:49`).

**Classification rule (not a list).** Index each premise by what it quantifies over:
- **S0, weight-law-free:** true for every point of the parameter manifold given the graph's ops and declared init laws
  (signs, ranges, supports, index maps, zero patterns, finiteness of a count). Decidable by abstract interpretation (sign /
  range / support / read domains); a core decider with a soundness lemma is possible. Shipped Stateds of this kind per the
  dispositions text: "bounded input range at ..." ("structural at init, derived from the graph (`primitives.base.entry_tail`)"),
  "positive input floor" (`entry_floor`), "nonpositive input" ("structural at every step ... in Python, not Lean",
  `entry_ceiling`), "gradient-cut parameter", "symmetric activation input" where a law-preserving slice flip exists
  (`measurable.symmetric_input`), "fresh masks" (a definition of the op's sampling, true of every executed `dropout`),
  update structure (already decided, `Core/Structure.lean`). Plus the bounded-count gate: a regime premise `over` a count with
  non-growing exponent is vacuous (`Claim.over`, `core.py:~440`); the lemma `P_bounded : (∃C, n N ≤ C) → P` holds for any
  schema stated as a count -> infinity property (PROVED for sums, CONJECTURE for each schema; each needs one lemma).
- **S1, init-law structural:** depends on the declared init law only (independence of fresh draws, parity, coherence verdicts,
  "fixed id law"). Decidable from the declared laws by the Support / Reads domains (`Core/Support.lean`, the draw-independence
  decider named in BRIEF); sound only at init.
- **T, training-time:** quantifies over the trajectory or the data law (alignment after step 0, "mask-independent gradient",
  spread attention beyond the sample, gradient independence, noncancellation, attained step magnitude, "dense gradient
  support"). No graph decision exists; `Rung` CHECKABLE (a `validate` run on the user's model) or STATED.
- **R, residual of the engine's own decision:** `nondegenerate reads`, `non-lazy tensors` (`assumptions.py:2450-2475`): the
  Stated is built from the open/failed outcome of `solve._decide_desiderata`. They are `Ob(P)` whose decider is Python's;
  promoting that decision into the core removes them.
Test of membership, mechanical: P is S0/S1 iff the Lean proposition `P` is invariant under changing the trained weights and
data law (the schema's free variables are only graph objects and init laws). A schema whose `Prem` mentions `IndepFun` of a
*gradient* or an *update* is T. The classification is therefore a property of the Lean schema (its free variables), not of the
Stated name.
Discharge soundness (PROVED): replacing `P` in `Γ` by a sound `d_P` outcome keeps Theorem A/B: `d_P g = true → P g` is the
extra hypothesis that turns `⟦Γ⟧` into `⟦Γ ∖ {P}⟧ ∧ d_P`. `deduplicates`/`entails` (`assumptions.py:299-318`) is the special
case where the discharging fact is another premise: the entailment is a Lean theorem `Q → P` (claim `entails`), so `Q ⊢ P` is
a calculus rule, not a Python flag.

### 2.5 Dispositions computed

`disposition(P) = f(Lean status of its schema, deciders, rung)`:
| status | condition | disposition text |
|---|---|---|
| derived | `d_P` exists and `d_P g` holds at the use | "decided from the graph by the core" |
| conditional-proved | some claim has `P` as a `Prem` binder and its `X_identity_holds` is sorry-free (`tests/test_claims*`) | "consequences proved given it" + the claim list from the extraction |
| referenced | `Stated.references` (a claim discharges it), `Rung.REFERENCED` | "discharged by <claims>; setting not checked" -> upgraded to derived once the discharge is a calculus rule |
| checkable | `Stated.check` (`CHECKS`, `assumptions.py:174`), `Rung.CHECKABLE` | "checked by validate fn <name> on a given model" |
| irreducible | `supplied` | "a user input" |
| adequacy-tag | tier-B opaque `Prem`, no link theorem | "stated: the engine reading describes the op" |
| open | no Lean schema | "stated, no formal content" |
Residue that stays human: the one-line *why it is plausible* for tag-only and T premises; `Stated.statement` already is that
prose, so `ASSUMPTION_DISPOSITIONS` (`tools/formalization_map.py:233-1160`, ~930 lines of audited prose, test
`tests/test_formalization_map.py:419` requires coverage) is replaced by the table above plus the statement. CONJECTURE: ≥85% of
the prose repeats the statement or the claim's own doc; the rest are the "known miss" explanations, which belong in
`tests/references.py`/findings, not here. The flags grouping in `flags()` (`formalization_map.py:2187-2230`, groups a/b/c/d/e)
is the same function of `(consequence, special_cases, decided_only)` and becomes the status column.

## 3. Worked examples

1. **Dropout forward vs backward.** Today: both rows state both premises (`Rests.lean:49-50`). Calculus: the forward row's
   replay reads `dropout_forward` at conjunct `.2.1` with schema `maskIndependent` instantiated `value`, key
   `(maskIndependent, value)` = "fresh masks"; the backward row instantiates `gradient` -> "mask-independent gradient". A
   forward-only certificate states one premise. (Coefficient-level effect is real: the backward row is in `Sup` for any
   parameter upstream of a dropout; its premise carries only there.)
2. **Hardsigmoid.** `Prem "symmetric"` sits on the third conjunct (`Elementwise.lean:91`). The forward Θ-reading (upper,
   conjunct `.1`) has no premise; a lower (attained) read carries it. No certificate over a hardsigmoid network that only needs
   `≤1` states it.
3. **Two-route LP.** §2.3: the formula `P ∨ (Q ∧ S)`, with `P` or `{Q,S}` certifying; the report prints both and marks no
   premise essential.

## 4. What it replaces and deletes

| item | where | size |
|---|---|---|
| `Stated.consequence` (72 literal sites; `consequence` field) | `assumptions.py`, `primitives/*`, `sde.py`, `calculus.py` ... | −72 sites |
| `claims/rests.py`, `Generated/Rests.lean`, `rests.computed` gap test, `_unknown`, `test_every_premise_with_a_consequence_is_in_the_cores_table` | `tests/test_derivation_certificate.py:126-150` | −79, −130 lines, 3 tests |
| `Reading.premise` column / the premise strings in `positivity.ATTAINS` | `claims/attainment.py`, `Generated/Readings.lean` | premise column only (attained bit stays) |
| `ASSUMPTION_DISPOSITIONS` + its coverage tests | `tools/formalization_map.py:233-1160`, `tests/test_formalization_map.py:419-525` | ≈−800 lines (inf) |
| `solve._premises_by_rule` and `BROAD_PREMISE_EXPORT`, `OVER_CARRIES` | `solve.py:2709-2800`, `assumptions.py:887`, `tests/test_primitives.py` | only after certification covers the grid; until then they are the uncertified path |
| `Cert.stated` as a trusted bound line | `Core/Cert.lean:79`, `certificate.py:198-218` | the line becomes an output (`stated` is computed by the core), removing an item from the trusted boundary |
Added: `Prem`/`Reg` wrappers and the `check_premises` / `emit_premises` elab commands, ≈300 Lean lines (inf, not in the
core); wrapper edits in ≈1421 claim Props: Python templates, mechanical but classified per binder (≈2-3k edits, inf; the linter
turns a missed one into a build error); `Cert.lean`: `prem↑/prem↓` per row, per-coefficient `stated`, lower-side union,
formula report ≈400 lines (inf); the strengthened `stepOk_sound` and Theorems A/B ≈400-600 Lean proof lines (inf); each S0/S1
decider ≈150-400 lines with proof (inf; the ones in §2.4 as first targets: sign/range of `entry_ceiling/floor/tail` on the
bound graph via the existing dyadic `Elementary` enclosures, `Core/Elementary.lean`).
Net: the hand relation disappears; the new code is generic over schemas and rows (CLAUDE.md "no special cases").

## 5. Obstructions (candid)

1. **Tag-only premises and `Claim.regime` adequacy.** No Lean content, so identity = a declared key and necessity is not
   checkable. They are declared once (claim or vocabulary item); the calculus guarantees only that every read of that claim
   carries the key. A wrongly *omitted* declaration is still under-statement (the one residue). A cheap partial guard: the
   extractor can compare `Claim.regime` (forward direction, Python) against tier-B presence and fail a claim that has a regime
   in Python but no `Prem` adequacy binder.
2. **Decisions outside the LP.** Update structure (decided in-core when an `xf` line exists, `Core/Structure.lean`; else
   decided by Python: `StrVar.decided`, Linear.lean:173), alignment (`UPDATE_INPUT_ALIGNMENT`: its consequence claims are
   `aligned_update_action`, `aligned_readout_exponent`, but the *choice* aligned-vs-CLT is `rules.update_gains` fed by an
   `Assumptions` entry), attainment (`unattained_gradients`, `Cert.attainedUpdate`, :558). Fix: the vocabulary premise map of §2.2:
   an `updateGains ... how` read carries `prem(how)`, so the alignment premise is a function of the structure decision's outcome
   (`Structure.decide.str`), computed. The attainment decision needs a decider or stays a `decided` refusal.
3. **Python-decided `decided` lines** (`Var.decided` list, 8 vars, 3 attrs/flags groups): each is an `Ob(P)` with `d_P` absent.
   They stay uncertified and are the front of the decider roadmap; the calculus does not make them true.
4. **Claims whose engine reading is not a Lean hypothesis** ("value of a parameter the claim leaves free",
   `Stated` docstring): the premise is on the instantiation, expressed only if the template quantifies that parameter as a
   binder; otherwise tier B.
5. **Lower side is global.** `⋃_{r∈L} prem↑` does not shrink per coefficient: the feasibility premises of every row are in every
   coefficient's `stated`. If that is too coarse, a coefficient-local feasibility notion is needed (a sub-witness over the
   variables it depends on, valid only if the LP decomposes); CONJECTURE that most grid LPs do not.
6. **Coverage.** Until certificates cover the derivations (R0), `Derivation.stated` is still Python-built; the Lean-derived
   premise set is a checker of it (exactly `unstated`, made exact), not its source.
7. **Polarity bookkeeping.** `Claim.bounds` (`UPPER/LOWER/EXACT`) and `ATTAINS` give polarity only per claim/term; a conjunct path
   needs the template to place upper and lower parts in separate conjuncts (hardsigmoid does; an `∧`-free `∃ c, ... ≤ ... ≤ ...`
   template would force the lower premise onto the upper read, an over-statement the extraction cannot see).

## 6. Staged plan
0. `Prem`/`Reg` + `check_premises` lint on 5 claims (dropout, hardsigmoid, contract, norm, softmax); compare extraction with
   `Rests.lean` on them: differences are findings (1.3 predicts two).
1. Extraction table `Generated/Premises.lean` replaces `Rests.lean`; `restsOn` becomes the conjunct/instantiation fold;
   delete `rests.py`, `consequence`.
2. Report `stated(c_k)` per coefficient with the `↑/↓` split and the `required` rows' premises (closes §1.2 docstring gap).
3. Vocabulary premise map (`V.premise`); S0 deciders for the three `entry_*` structural families and `fresh masks`.
4. Formula/essential report; dispositions table.
Gate for 0: the extraction reproduces `Rests.lean` minus the over-statements on the 5 claims, with `checked` conjunct sets.
