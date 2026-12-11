# Design B: premises as a graded (two-sided, provenance-semiring) annotation of rule evaluation

Master c2b094b52a, read-only, nothing run. Labels: QUOTED (path:line), PROVED (argued in this text), CONJECTURE (unproved or estimated).
"Sc" = a graded scale, "D" = the premise lattice below. Interface to the sibling design (claim hypotheses from Lean signatures, LP-dual
support): section 7.

## 0. Verdict

1. **The right algebra is not a set-union writer.** It is a pair of premise formulas per scale, one for the upper bound and one for
   attainment: (v; U, L) with U, L in a finite bounded distributive lattice D = PosBool over atoms, quotiented by `Stated.entails`.
   `+` is conjunction on both sides, scalar `*k` swaps U and L for k<0, `max` is (conjunction of all U, disjunction of the witnesses' L),
   `min` is the dual. Derived below; the swap and the witness disjunction are exactly what a writer cannot express (PROVED, section 2.3).
2. **The shipped log is structurally fail-open; the semiring is fail-closed.** A writer's default (nothing logged) is its unit
   (no premises, unconditionally justified); a semiring's default for an unannotated source is its annihilator ⊥ (no justification).
   Forgetting then fails the certificate instead of passing it (section 3.4, PROVED).
3. **Discharge is one lattice homomorphism.** Structural deciders (`measurable.certificates`, `objectives.seed_attained`), refutations,
   claim discharge (`Stated.references`), `Stated.trained` and the count guard of `read_under(over=)` are all substitutions θ: X → D.
   Because every graded operation is a lattice term, θ commutes with evaluation (PROVED, section 4).
4. **The calculus belongs in the core as a graded evaluator of the AST the core already replays.** `Core/Cert.lean`'s `usedExpr`/`Used`
   is a hand-rolled, flag-ridden approximation of exactly this (section 1.3). No Python twin is needed: Python never computes premises.
   "Impossible to forget" is Lean's exhaustiveness check on `Rules.Expr` plus ⊥ for anything outside the rule language.
5. **What it does not remove:** the claim hypotheses themselves (the sibling design), solver-originated premises (about half of the ~50
   append sites in `solve.py`), the soundness of the underlying "scale" semantics (the `+` rule is free only in a typical-size semantics,
   section 2.5), and atoms whose identity is text (section 6).

## 1. What exists today (evidence)

### 1.1 Three premise channels, none a data flow
- (a) Dynamic-extent logs: `_USED`, `_REGIMES`, `_READS` contextvars (QUOTED `tensor_engine/claims/core.py:26-30`); `Claim.exponent` logs
  at call time (core.py:534-539) and `read_under` appends `(gradient index, regime)` (core.py:282-300).
- (b) Inverted static table: `Stated.consequence` lists the claims resting on a premise (assumptions.py:222, `consequence` field);
  `claims/rests.py` (79 lines) reads it by AST into `Generated/Rests.lean`; computed names are a gap (`rests.py:69-78`, `computed`).
- (c) Solver-side appends: ~50 sites assign `d.stated` / `d.param_stated` (QUOTED `solve.py:1515, 1558, 2339, 2799, 3852, 3859, 3886, 4011,
  4050, 4073, 4150-4155, 4229, 4274, 4308, 4369-4391, 4460, 4510, 4538, 4695-4714, 4764, 4804-4841, 5287, 5322, 5372, 6141-6154, 7039`), plus
  removals (`_tied_updates` 4283, `INPUT_PROPORTIONAL_UPDATE` 4424): premises are also taken *back* by decisions.

### 1.2 The log needs a patch per way a value can leave its extent
`held_readings` (core.py:193), `captured_regimes` (212), `effect_regimes` (223), `requiring` (240), `unlogged` (53), `log_claim_reads` (144,
"Log claim reads made elsewhere (a recorded rule call's, `rule_memo`)"), `gradient_of` (the log must be told which input's gradient a read
feeds, else `RuntimeError`, core.py:295). Each one re-creates by hand a fact a data-flow annotation has for free (section 3.2).
`solve.rests_on` (solve.py:9021) rebuilds the flow of premises across rows by hand and its docstring says "the other reads are read off the
code, not proved". `_premises_by_rule` (solve.py:2709) is a second hand-built flow over graph structure.

### 1.3 The core already contains a hand-rolled version of the calculus
QUOTED `formal/TensorEngine/Core/Cert.lean:285-307`: `usedExpr` returns `Used := {claims, absent, kept}` and says "a superset of those the
engine logs: an absent sum or difference logs none, a binding's only where a reference uses it (`lets`), a requirement's none; what is emitted
or read as a regime always counts". Its constructors `Used.dropped` / `Used.sent` (Cert.lean:~270-278) simulate "terms leave for another
channel, claims stay". `helperClaims` (244-254) is a table (helper, `how`) -> claim. `attainedAt` (383-389) is a conjunction over *all*
variants, rows and terms (the L side, over-conservative). `restsOn`/`unstated` (476-491) map claim -> premise through the inverted table.
So the engine already carries the shape: a structural recursion over `Rules.Expr` computing, per replayed call, what it rests on; the
defect is that the carrier is a claim list with flags instead of a semiring on terms.

### 1.4 Prior art for per-value attribution: `attainment.Symbolic`
QUOTED `claims/attainment.py:467-488`: under `claims.core.attributing` every claim-term output is tagged with a fresh exponent axis
(`out.append(v + Mono.of(**{axis: 1}))`) and the active witness read off the max's coefficients. That is tropical-semiring provenance
carried inside the value algebra: it finds *which claim term witnesses a max* (the L side) but not *which premises that term needs*. It also
shows the fragility of extent bookkeeping: `rec.depth`, "a fresh object (`max` caches ...)" (attainment.py:513), and the error "a read of
constants outside a helper is not attributed" (506). My L-witness set W below is what Symbolic computes; the Boolean/lattice layer is the
missing companion.

## 2. The annotation algebra

### 2.1 Carrier
- Atoms X: (name, scope index) = `Stated.name` plus per-op/per-set indices (`per_op`, assumptions.py:1279; `Generated.restsAt`). Preorder
  p ⇒ q from `Stated.entails` and `Claim.entails` (closure as `Claim.premises` core.py:520).
- D = monotone Boolean functions on the lattice Up(X) of ⇒-closed sets. ν_S(φ) = φ(S) for a stated set S. PosBool[X]/entailment; ∧, ∨ pointwise;
  ⊤ = no premise, ⊥ = unjustified. Finite, distributive, free over the poset (X, ⇒) (PROVED: it is the standard free distributive lattice on a finite
  poset). Why-provenance (sets of sets of atoms) is its minimal-DNF representation; the minterms are the *minimal premise sets*.
- Sc = (v; U, L), v ∈ Mono | Envelope (unchanged value algebra, `exponents.py:317, 494`).
- Meaning. In a model M, each Sc stands for a quantity x. Under a stated set S with M ⊨ S: ν_S(U) ⇒ x ⪯ v (upper bound) and ν_S(L) ⇒ x ⪰ v
  (attained). U∧L is the Θ statement (`Bounds.EXACT`, core.py: `Bounds` enum ~314).

### 2.2 Operations (the homomorphism table)
| engine op (source) | value | U | L |
|---|---|---|---|
| source: graph read (`Dim.size`, `Attr`, `Item`, `Input`), `Unit`, rational literal | as is | ⊤ | ⊤ |
| source: raw Mono with no constructor | as is | ⊥ | ⊥ |
| source: assumption-setting read (`Var`, `Str`) | as is | atom(setting) per side, section 2.6 | likewise |
| `a + b` (`Mono.__add__` exponents.py:355, Envelope 529) | v_a+v_b | U_a∧U_b | L_a∧L_b |
| `k * a`, k>0 (`__mul__` 372, 549) | k v | U_a | L_a |
| `k * a`, k<0, and `-a`, `a - b` (`__neg__` 369, 540; `Sub`) | k v | **L_a** | **U_a** |
| `k = 0` (`Envelope.__mul__` returns ONE) | 0 | ⊤ | ⊤ |
| `max_j a_j` (`mono_max` 608, `Cat`, `MaxOf`) | max v_j | ∧_j U_j | ∨_{j∈W} L_j, W = argmax set at the ray |
| `min_j a_j` (`mono_min` 628, Envelope group) | min v_j | ∨_{j∈argmin} U_j | ∧_j L_j |
| Envelope = max_i min_j (m_ij;U_ij,L_ij), read at a ray r (`at`, `value`) | v(r) | ∧_i ∨_{j∈argmin_i(r)} U_ij | ∨_{i∈argmax(r)} ∧_j L_ij |
| `Claim.exponent` term j (core.py:534, `_evaluate` 633) | `_evaluate` | ∧_{names in term j}(arg ann by sign) ∧ hypU(claim,j) | likewise ∧ hypL(claim,j); ⊥ on the side `Claim.bounds` does not give |
| `Prune` (`rules._prune` rules.py:301), `Claim.restricted` | drop term | dominated term's U conjoined into the dominator; its L dropped | dominator L kept (merge L by ∨ only at an exact tie) |
| `ite(c,a,b)`, `Case`, `Under` (guards) | branch value | U_branch ∧ pc-taint of the taken branch | L_branch ∧ pc-taint |
| `Emit(channel, e)`, `Do` | to the channel's row | per output channel, not merged | per output channel |
| `Under(P, e, over)` | e | U_e ∧ (growing(over) ? P : ⊤) | same, see 2.4 |

Proofs (each a one-line monotonicity statement; sound for the typical-size semantics, section 2.5):
- `+`: x ⪯ a, y ⪯ b ⇒ xy ⪯ ab; likewise ⪰. Both sides conjunctive. PROVED.
- `k<0`: x ⪯ n^a ⇒ x^k ⪰ n^{ka}; x ⪰ n^a ⇒ x^k ⪯ n^{ka}: sides swap. PROVED. This is the same duality as `Envelope.__neg__` ("-max min = min max -",
  exponents.py:540-542), now on premises. **CONJECTURE** that the shipped logs never need it because rules divide only by quantities whose
  only needed side is the one they happen to be stated for; with the swap the polarity is derived, not remembered.
- `max`, upper: max_j x_j ⪯ max_j v_j needs x_j ⪯ v_j for *every* j (a dominated term still bounds itself), so conjunction; PROVED.
  Hence `Prune` must move the dropped term's U into the survivor: `_prune` as list filtering silently drops a needed premise (an
  *under-statement*, CONJECTURE that this occurs on a shipped path; it is a defect of any per-claim log, not of the calculus).
- `max`, lower: max_j x_j ⪰ v_{j*} for any witness j* with v_{j*} = max v; one suffices, so disjunction over argmax. PROVED.
- `min` dual. PROVED.
- Exact identity (`terms_kind="identity"`, "the output's power-th power is a sum of the terms' nonnegative power-th powers", core.py:~447):
  value max_j T_j, U = ∧_j U_j (the sum is at most (#terms) times the largest, every term must be bounded), L = ∨_j L_j (a sum of nonnegatives is at least each term).
  This is the L-side justification for `restricted` and `Acting`'s dropped terms. PROVED.

### 2.3 Why a writer is wrong in three ways
1. No order of sides: a writer logs "premise P was read", so P is charged to both bounds. The same helper needs different atoms for different
   sides (worked example 2.7).
2. No disjunction: all witnesses are charged. `Cert.lean:383-389` (`attainedAt`) therefore demands *all* variants and rows.
3. Unit = fail-open (section 3.4).
A writer is the quotient D×D → P(X) identifying U = L, ∨ = ∧, and ⊥ = ⊤ = ∅. PROVED (it is the free-commutative-monoid shadow).

### 2.4 Conditional reads (`Claim.regime`, `over`)
A claim reading with `regime R` and `over=count` rests on R only if the count grows (`read_under`, core.py:282-287: "nothing is declared for a count
that does not grow"; `growing` core.py:303-306). Graded: ann = ann_claim ∧ (growing(v_count) ? R : ⊤), with the taint rule

**Drop-justification principle (PROVED):** a branch may remove a premise only if the branch condition is itself justified in the world;
a branch that adds premises needs no justification. So "not growing" (drops R) is charged U_count (an upper bound on the count; counts are
≥ 1 by integrality, a structural fact, so no L), and "growing" (keeps R) is charged ⊤. General pc-taint for `ite(c, a, b)`:
the taken branch is charged `ann_true(c)` or `ann_false(c)`, where for the value comparison x ≤ y of two Sc's
ann_true = U_x ∧ L_y and ann_false (strictly greater) = L_x ∧ U_y. Comparing two *values* (a `_prune` dominance test, a `mono_max`) needs no taint:
value arithmetic on rationals is a theorem, and the grade of the result is carried by the max rule. Only a comparison whose outcome is
read as a statement about the world (a guard) is tainted. Example: `rules._effective_count` raises if `not ONE.le(effective)`
(rules.py:272), "K_eff >= 1", which is a *hypothesis of the claim* (rules.py:271 comment); graded it charges L_effective on the path.

### 2.5 What "scale" means decides whether `+` is free
**CONJECTURE (needs the owner's statement):** the engine's exponents are typical sizes in probability (O_P / Ω_P), where products of bounds are
free by a union bound. If a claim's `scaling` is an L2/RMS statement, `+` (a product of two random quantities) needs independence or a
Hölder atom, and `+` would carry an atom from the claim's hypotheses, not ⊤. The calculus is unchanged (that atom enters through the
source row of the table); what changes is which atoms sit in the `+` row. The claims' Lean statements (`PROBABILITY ∀ {Ω}`, core.py:19)
are the place to read this off.

### 2.6 Choice atoms: premises about *values*, not reads
`rules._effective_count` (rules.py:263-274) turns the stated coherence `how` into K_eff. The premise "the terms really are this correlated" is
not a property of the claim read; it is a property of the *value* fed to the claim's argument `effective`. Graded: the argument Sc carries it:
- how = aligned: K_eff = size·aligned_fraction; U_eff = ALIGNED (K_eff ⪯ 1), L_eff = ⊤ (K_eff ⪰ 1 by the count lower bound).
- how = independent: K_eff = size·independent_fraction; U_eff = ⊤ (K_eff ⪯ K, structural), L_eff = INDEPENDENT.
- how = beta: both sides the assumed-correlation atom (rules.py:253 "the c of a beta is assumed").
The table lives with the rule language (per `Str`/`Var` value), not with the claim. This is what `Under(ACTIVATION_ALIGNMENT, SumGains(...))`
(rulelang/__init__.py:464) hand-writes today.

### 2.7 Worked example (hand-derived; the claim's own hypotheses taken as ⊤ for illustration)
`EQUICORRELATED_SUM.exponent(size=K, effective=E)` has terms T1 = K − E/2 and T2 = K/2 (the docstring `rules.py:247-249`: "max(K - K_eff/2, K/2)").
- T1: coefficient of `effective` is −1/2 < 0, so U_T1 = U_K ∧ **L_E**, L_T1 = L_K ∧ **U_E**. T2: ⊤/⊤.
- how = aligned (E = 0 in exponents): T1 = K, T2 = K/2, W = {T1}. U = L_E ∧ ⊤ = ⊤; L = U_E = ALIGNED. Reading: the upper bound K is free
  (triangle inequality), attaining it needs the alignment assumption. Matches recipe step 3 ("alignment is a stated assumption") and
  explains why alignment is an *attainment* premise.
- how = independent (E = K): T1 = K/2 = T2, W = {T1, T2}. U = L_E ∧ ⊤ = INDEPENDENT; L = (L_K ∧ U_E) ∨ ⊤ = ⊤. Reading: the CLT upper bound needs
  independence; the lower bound K/2 is witnessed by T2 with no premise. A set-union writer charges INDEPENDENT to both sides and cannot see that
  the tie releases L.
The exact exponent (U∧L) needs ALIGNED resp. INDEPENDENT either way; the *difference* is which bound (stability vs maximal update) rests on it,
information the shipped `Stated` for the same reading cannot carry.

## 3. Making forgetting impossible; extent versus data flow

### 3.1 The mechanism: closed constructors, ⊥ default, Lean exhaustiveness
- Python never builds a graded value. The graded evaluator is a structural recursion over `Rules.Expr` in Lean (`Rules/Lang.lean:53-89`, ~36
  constructors; Python's AST is `rulelang/__init__.py`, compiled by `rulelang/lean.py`). The sources of non-⊥ annotation are exactly: `Claim`/`Scale`
  nodes (claim hypotheses), graph reads, `Unit`/`Times(Str)`, `Var`/`Str` (setting table) and helper calls (helper table). A new `Expr` constructor
  without a grade case does not compile (exhaustiveness of structural recursion, PROVED by the Lean checker's own totality requirement).
- A rule written outside the language (hand-coded Python producing a Mono) is invisible to the replay: its rows are not replayed, the
  checker reports the coefficient uncertified at the first such row ("each coefficient certified or uncertified with its first rejected row", CLAUDE.md).
  That is the forcing function: the 13 `Mono.of(`/`Mono(` sites in `primitives/`, 8 in `calculus.py`, 2 in `solve.py` (counted by grep; `sde.py` 36 belong to
  the time calculus) become uncertified until ported.
- If graded values are ever wanted in Python (to branch on a premise at derivation time), `Sc` must come from the core (`tensor_engine/core.py` call),
  never a Python reimplementation. Not recommended: the derivation's only premise-dependent control flow found is `d.stated` membership tests
  (e.g. `AUXILIARY_SELECTOR_OBJECTIVE not in d.stated`, solve.py:4274), which become ann reads.
- If one did want a Python wrapper for the *type discipline* (documentation, not twin): `Sc` with `__bool__` raising, comparisons returning a `Dec`
  whose only eliminator is `Dec.then(a, b)` (pc-taint), `.forget()` the single explicit exit. Mono promoted to ⊥. It is a re-statement of section 2 and is
  *not* part of the proposal.

### 3.2 Context log ≠ data flow (PROVED lemma and four concrete divergences)
**Lemma (PROVED).** Let a computation create values v_1..v_n, each with an own annotation a_i, and a result r depending on a subset Dep(r) ⊆ {v_i}.
The extent log is ⊔_i a_i (all values created in the extent), the data-flow annotation is ⊔_{i∈Dep(r)} a_i. The log ⊇ the data-flow annotation iff every
dependency of r was created inside the extent (no escape); equality iff additionally no created value is dead. So the log over-states by dead reads
and under-states by escapes; the two defects are independent.

Concrete:
1. **Dead read (over-statement).** A requirement `require_le(t, bound)` evaluates claims whose terms reach no returned term; hence `requiring()`
   ("their claims are held out of `claims_used`", core.py:240-250) and `held_readings`. Under data flow the requirement's annotation goes to the requirement's *row*.
2. **Term-level dead read.** `Claim.exponent` logs the claim, not the terms (core.py:537). A rule that reads a 3-term claim and `Prune`s two terms
   is charged the claim's premises for the L side once, whichever term witnessed; and `Claim.restricted`/`Acting` intentionally keep a subset.
3. **Escape (under-statement).** A tensor's forward scale is computed in the forward pass's `regimes_read(None)` block and read as an input of the backward rule in a
   different `regimes_read(inputs)` block. The second log does not contain the first's regime. The engine patches this with `Derivation.row_regimes`
   (solve.py:415, 2767) and the hand-built closure `rests_on` (solve.py:9021). Per-value annotation carries it through the value.
4. **Memoised replay (escape).** `rule_memo` replays a recorded rule call; `log_claim_reads` (core.py:144) exists only so that a result computed in one extent re-enters the log
   in another. A cache hit with no replay hook is an under-statement; `_reading` (core.py:672, lru_cache keyed by value) would conflate two uses with
   equal values and different annotations if the annotation were stored in `Mono`. Hence: annotations never live inside `Mono`/`Envelope` (hash and `__eq__` are
   by powers, exponents.py:331, 297-311), graded values are a wrapper whose value part is the cached one.
Also `held_readings` etc. already show the writer is retrofitted with flow-sensitivity: `gradient_of(index)` exists because the log must be told which output a read
feeds.

### 3.3 Cycles
The engine reads LP solutions back into rules (`frozen_reads`, solve.py:5300-5324: premise `previous_solve_fixed_point` stated unless `frozen_reads.greatest` certifies).
In the annotation dependency graph this is a cycle: row r's rule reads variable s, defined by rows including r. The semiring answer: the annotation system is monotone on a *finite*
lattice, so Kleene iteration from ⊥ terminates; the least solution of a cycle with no external ground is ⊥ (well-founded semantics: cyclic support is no support). The only way
to ground a cycle is an explicit atom FIXED_POINT(scc), discharged by θ (section 4) when `frozen_reads.greatest` is checked in the core. PROVED for the lattice facts (monotone map on a finite
lattice has a least fixed point reached by iteration); CONJECTURE that this reproduces the shipped `fixed_point` placement exactly.

### 3.4 Fail-open versus fail-closed
Unit of the writer's monoid = ∅ = "no premises" = unconditional. An unannotated value contributes the unit. In D, ⊤ (unit of ∧, no premises) is a *different* element from the default for an
unannotated value (⊥, annihilator of ∧, "unjustified"). PROVED (they differ in any lattice with ⊥ ≠ ⊤). That one distinction is what turns "forgot to log" from silent success into a rejected row.

## 4. Uniform discharge (over-statement)

Substitution θ: X → D, extended to a bounded-lattice homomorphism θ*: D → D. Entries:
| θ(P) | when | soundness needed |
|---|---|---|
| ⊤ | a core-checked structural decider proves P for the graph (`measurable.certificates` → `Primitive.certificates`, primitives/base.py:566; `objectives.seed_attained`, origin/cl-p448-interval-upper objectives.py:49 `seed_attained(graph, t)`) | decider soundness: dec_P(G) ⇒ ∀M over G, M ⊨ P |
| ⊥ | a decider refutes P (the hypothesis of every theorem through it is false for this graph) | refutation sound: dec(G) ⇒ ∀M over G, M ⊨ ¬P; ⊥ means *no certificate* through this path, not "false" |
| P | open | none |
| Φ ∈ D | claim discharge (`Stated.references`: assumptions.py:222, evidence rung), `Stated.trained` (init → training-scale atom), `Stated.remainder` (P ↦ P ∧ remainder), count guard of 2.4 | the discharging theorem: M ⊨ Φ ⇒ M ⊨ P (a claim in `Claim.discharges`, core.py:520 forbids cycles; θ must be well-founded) |
| P' | `Stated.entails (child, claim)`: absorption | the claim's `entails` pair |

**Theorem (PROVED).** Let ann(C) ∈ D be the annotation of coefficient C computed by the graded evaluator. If θ is sound atom-wise (⊨_M θ(P) ⇒ ⊨_M P for the models M it ranges over) then
⊨_M θ*(ann(C)) ⇒ C holds in M. Proof: every graded operation is a lattice term in the arguments' annotations, so θ* ∘ ann = ann ∘ θ (θ* is a lattice hom; no operation is non-monotone). By soundness of ann
(2.2), ⊨_M ann(C) ⇒ C. By monotonicity of formulas in their atoms, ⊨_M θ(P) ⇒ ⊨_M P for each atom gives ⊨_M θ*(φ) ⇒ ⊨_M φ for each φ ∈ D. Hence ⊨_M θ*(ann) ⇒ ⊨_M ann ⇒ C. ∎
**Corollary (PROVED).** Discharge can be done once, after evaluation, not interleaved with it: no decider has to be threaded through the rules (today `measurable.stated` subtracts certificates, `_premises_by_rule` takes `decided`).
**Entailment as absorption.** Quotienting D by p ∧ q = p whenever p ⇒ q makes `Stated.deduplicates`/`reports` (assumptions.py:299-318) the *normal form* instead of a post-hoc filter.
The `reports` side condition (the entailing parent must itself be stated or discharge the child) is the statement that the parent's θ is not ⊥ and not circular. `Claim.premises` closure (core.py:520) is Up(X).
**Python-decided facts stay atoms.** A decider with no core checker (`Cert.lean:482-491` "decided by the engine: no core fact checker") must not enter θ as ⊤; it stays an open atom (conservative path, as today).
Non-monotone discharge (premises *taken back*, `solve.py:4283, 4424`) is the same substitution with θ(P) = ⊤ for `COPY_TIE_PAIRING`-like atoms decided BOUNDED; here the atom is replaced by a *decided* bound, not removed.

## 5. Over- and under-statement, both ends
- Under-statement of a coefficient: ν_S(ann) = 0 for the stated set S. The checker rejects; the missing atoms are the minterm differences.
- Over-statement: S ⊋ a minterm of ann. The checker can report the surplus; `Derivation.stated` is no longer an input but the chosen minimal set.
- Global vs per-parameter: per-row annotations (rows carry `RowSource`, solve.py ~2810); per-coefficient formula = ∧ over its rows' U (feasibility of the choice) ∧ the L witnesses
  its optimality needs (dual support, sibling design). Lex stages: stage-k formula = ∧_{j≤k} Opt_j (pins are equalities of earlier optima, "pinned", Cert.lean:80-82). Global `stated` = a
  hitting set choosing one minterm per coefficient: with disjunctions that is a set-cover instance (CONJECTURE that disjunctions are rare: only L-ties, `Case` branches and alternative
  discharges), so policy = lexicographic by evidence `Rung` cost (REFERENCED/CHECKABLE before STATED), computed in the core.
- Migration audit (not a test): run the grader on the goldens' `stated=[...]` (tests/golden/derivation/*.txt, e.g. transformer_heads_qk_glu.txt). Derived ⊋ shipped marks under-statements; derived ⊊ shipped over-statements. CONJECTURE that both are non-empty (the premise-export code has patch comments like `BROAD_PREMISE_EXPORT`, assumptions.py:887: "no rule logs it, so all its rows").

## 6. Obstructions
1. **Hand-coded exponent producers outside the rule language** (section 3.1): rules.py helpers' Python branches (`_effective_count`, `depth_coherence` rules.py:277), `calculus.py` (8 sites), primitives (13), `solve.py` (2). ⊥ by default; porting them to `rulelang` is the cost, and `rulelang` is already the direction (45 of 48 primitive modules have a `RuleSet`, grep).
2. **Solver-originated premises (about half the append sites)**: `attained_change_uncancelled` (1515), `fixed_point` (5322), crossovers (3859, 5372), `EPS_DAMPED_ONSET` (3886), buffers (6153). They are decisions about LP structure, not rule reads. They need a typed row API (`row.requires(atom)` where `row` is the `RowSource` object): forgetting is still possible, but localised to ~25 sites, each anchored to rows; `d.stated` stops being a source. Honest residual hand work.
3. **Premises about the scope/text of a hypothesis, not its presence.** An atom is (name, scope index). The calculus tracks identity and ⇒, never whether the `Stated.statement` text matches a theorem's hypothesis; that is the sibling design's job (hypotheses from Lean signatures). Computed names (`attained_change_uncancelled([...])` embeds tensor lists; `rests.computed`) need *structured* atoms: `Uncancelled(set)` with ⇒ by set inclusion. Today's string names cannot be ordered.
4. **Per-parameter versus per-derivation** (section 5): resolved only with the dual support or a conservative cone; disjunctions make "the" global set non-canonical.
5. **`Stated.trained`, `summed`, `remainder`, `rank_floor`** are relations *between* atoms; as substitutions (θ_train) they unify with section 4. `rank_floor`/`rise` (size-dependent validity) are value-dependent atoms; out of scope here.
6. **Soundness of the semantic instance** (2.5) and the two-sided `Bound` relation must be proved for the actual probabilistic semantics, and statement-reviewed: an unreviewed `Bound` axiom set would verify the calculus against itself.
7. **Cache and key discipline** (3.2 item 4).

## 7. Where Lean fits (single source, no Python twin)
**In Lean (new, executable + proved):**
1. `Form`/D: DNF over atom indices with entailment-aware normal form, `eval S`, `subst θ`, lattice laws, `eval_subst`, monotonicity. ~250-400 lines (CONJECTURE).
2. `Sc` and its operation table (section 2.2) as a Lean structure; the lemmas: `add_sound`, `neg_swap_sound`, `max_upper_sound`, `max_lower_sound`, `min_*`, `prune_sound`, `ite_sound`. Stated over an abstract
   `Bound : Quantity → Scale → Prop` with the axioms they use; an instance for the engine's semantics is a separate obligation (6.6). ~400-800 lines.
3. `gradeExpr : Env → Expr → Channel → List Sc` structurally recursive over the existing `Rules.Expr` (replaces `usedExpr`, `Used`, `helperClaims`, `Expr.claims`); `grade_val : (gradeExpr e).vals = eval e` (π is a homomorphism; mostly `rfl` per node, ~36 cases) and `grade_sound`. ~600-900 lines.
4. Cert integration: per replayed row the formula, per coefficient the check ν_S(formula) = 1 (replacing `restsOn`/`unstated`), minimal premise sets as an *output* the Python reads through `tensor_engine/core.py`. ~200-300 lines.
**Python bookkeeping the core re-checks:** serialising the AST/trace it already serialises (certificate.py, 331 lines), the setting values (`assume` line, Cert.lean:1049), the θ entries with the decider's id (a decider id must name a core checker). Python no longer decides premises.
Total Lean ≈ 1.5-2.5k lines (CONJECTURE) against ≈ 300 deleted (`usedExpr` family 100, `attainedAt`/`restsOn`/`unstated` ~40, `Expr.claims` ~35, generated `Rests.lean` 130).
**Interface to the sibling design:** I consume `hypU, hypL : Claim → TermIdx → D` (the atoms of a claim's Lean theorem hypotheses, per side and per term) and per-row LP-dual support; I produce per-row (U, L), the minimal premise sets and the surplus. If hyp-extraction yields only a per-claim set (not per side), my calculus degrades to ann(term) = same set on both sides, still sound, with the swap and witness rules unused (more premises, never fewer).

## 8. What it replaces and deletes (estimates are CONJECTURE, ±40%)
Python deletions:
- `claims/core.py` premise-log machinery (`_USED`, `_REGIMES`, `claims_used`, `regimes_read`, `held_readings`, `captured_regimes`, `effect_regimes`, `requiring`, `read_under`, `gradient_of`, `log_held`, `log_regimes`): ~250 of the 695 lines (core.py:26-310 minus `_SHIFT`, `_ATTRIBUTION`, `_COMPUTED`).
- `claims/rests.py` (79) and `Stated.consequence` (every `Stated(...)` call's hand list) and `Generated/Rests.lean` (130).
- `rulelang` `Under`, `OnTestedInput` and their evaluation (`semantics.py:427-445`, the premise half of `OnTestedInput`; `lean.py:141` special case): ~60-100 lines.
- `solve.py`: ~50 premise appends (~150 lines), `_premises_by_rule`/`_export_premises`/`_op_rows_logging`/`_count_gated` (solve.py:2709-2810, ~110), `rests_on` (9021-, ~80), `regimes.added_to/merged`; `provenance.ReadRegimes`/`backward_regimes_at` (provenance.py:1419-, ~150 est.); `measurable.stated/decided` (~25); `Primitive.stated`/`own_stated`/`certificates` hooks (~45 modules).
Total ≈ 900-1,100 Python lines. New Python: ≈ 100 (θ-table registration, core call). Lean net +1.2-2.2k.
Classes of hand work made redundant: the claim→premise inversion table, per-use `Primitive.stated` lists for rule-read premises, `trained`/`summed` bookkeeping, `deduplicates`/`reports`, premise-flow closures, and the per-review hunting for under/over-statement on rule-read premises.
Not removed: claim hypotheses, solver-originated premises, hand-coded exponent code until ported.

## 9. Risks, ranked
1. Hypothesis source (sibling design) decides ≥ half the value; without per-side, per-term hypotheses the swap/witness precision is unused.
2. 2.5: if the semantics is L2, `+` needs atoms and the "free" rows of the table change.
3. Bound-instance proof and statement review (6.6) are real Lean work, not bookkeeping.
4. Replay coverage: the core only grades what `Cert` replays; rows the certificate does not replay are not graded. Cert's "recipe rows rebuilt" (Cert.lean:18) must cover every row a coefficient depends on, or the cone is under-approximated. CONJECTURE that the dual support covers it.
5. Solver-side premises remain hand-attached (obstruction 2); the calculus shrinks, not eliminates, that residue.
