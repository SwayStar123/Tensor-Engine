# Premises by construction: an assumption calculus for the verified core (2026-12-11, read-only research)

Inputs here: `BRIEF.md`; census `census_stated.md` (Stated kinds, core attach sites), `census_primitives.md` (hooks, rulelang,
calculus, sde), `census_claims.md` (claim links, dispositions), `census_certificate.md` (what `Core/Cert.lean` checks),
`census_history.md` (54 incidents); two independent designs `design_A.md` (premises from Lean statements, dual support) and
`design_B.md` (two-sided graded evaluation); `worked_llama.md`, `worked_cases.md` (#670, #704, #696, #602); `findings_hypotheses.md`;
`adversary_A.md`, `adversary_B.md` (break each design, re-check every finding); `referee.md` (cold referee of the first draft).
Master c2b094b52a. Nothing was run. Every agent was a Sonnet subagent; the lead (Opus) adjudicated. Labels: QUOTED (path:line,
read in the code), PROVED (a complete paper argument given here or in the named file, which survived its adversary; **no statement in
this report is a Lean theorem**, and none is credited as one), CONJECTURE. Sizes are estimates (CONJECTURE, ±40%). Paths without a
directory are under `tensor_engine/` (primitives in `tensor_engine/primitives/`).

## 0. Verdict

1. **Worth building, as a narrower thing than "under-statement impossible": under-statement stays possible for the ≈78% of
   premise-bearing claims whose premise is a declared adequacy tag with no Lean hypothesis behind it.** What can be made impossible
   by construction is under-statement *relative to one forward declaration per claim and per rule-language node*: the core computes, from the rule
   calls it already replays, the premises of every row and of every certified coefficient, fail-closed (an unannotated source
   rejects the row). Today the core checks only rows' claims against a hand-inverted table, global and name-keyed, and three
   confirmed holes let a needed premise through (§6 E1-E3). The hand work that remains is one declaration per claim (the
   adequacy premise, the majority class: ~78% of premise-bearing claims have no Lean hypothesis to extract, adversary_A B6) and
   a typed `requires(atom)` on ~25 solver decisions.
2. **What it buys** (CONJECTURE: a sample-based judgement per incident): of the 54 sampled incidents (`census_history.md`), the
   calculus removes by construction the DISPOSITION class (11, once dispositions are computed), EXPORT (~5 of 6), the inversion half
   of LINK (~4 of 7), UNDER where the instance is recorded (~5 of 16) and OVER-by-name (~3 of 6): ≈28 of 54 (≈50%, CONJECTURE). Of
   these, stages 0, 1 and 4 alone (no Lean fold: link fixes, forward claim declarations, computed dispositions) take ≈15 (DISPOSITION
   11, LINK 4); the fold (stages 2-3, the risky part) buys the other ≈13 (EXPORT 5, UNDER 5, OVER 3). It deletes ≈2.3-2.9k Python
   lines (attach sites, `rests.py`, `consequence`, premise export, `ASSUMPTION_DISPOSITIONS`) and ≈1.3-1.8k test lines that police
   the class, against ≈2.6-5.2k new Lean lines plus ≈2-3k edited lines of claim templates (§7).
3. **What it does not buy**: TEXT errors (8 of 54: the sentence says more or less than the theorem), hypotheses too broad inside a
   theorem, adequacy declared wrongly or not at all, Python-decided facts (they stay atoms, as today), and per-coefficient
   *stability* premises: the feasibility side is global by nature (adversary_A B3), so per-coefficient shrinkage is only on the
   maximality side (worked Llama: 4 of 47 names, §4).
4. **The two designs merge**: design A supplies premise *identity* (Lean-extracted binders where they exist, declared tags where not,
   conjunct- and instantiation-granular) and the coefficient semantics (dual support over `closure`); design B supplies the
   *evaluator* (a fold over `Rules.Expr` in the core with a fail-closed bottom, discharge as one substitution, proved). B's two-sided
   PosBool witness algebra is deferred: the flagship claim bundles one hypothesis set for both sides (adversary_B F1), so it buys
   nothing until claim statements split hypotheses per bound.
5. **Stage 0 needs no calculus**: E1-E5 are small fixes (helper claims into `Expr.claims`, scoped premise keys, missing/wrong links).

## 1. Census

| item | count | source |
|---|---|---|
| `Stated(` constructions | ≈458 (≈355 constants, ≈103 computed); 173 constants + 26 factories in `assumptions.py`; 4 `per_op` families | census_stated |
| evidence on the 173 `assumptions.py` constants | 164 plain STATED (95%), 9 `check=`, 0 `references=` (REFERENCED never used), 0 irreducible constants (only `DataLaw`, `assumptions.py:2419`, supplies) | census_stated |
| relational metadata | `entails` 1, `trained` 1, `summed` 3, `remainder` 4, `rise` 2, `gradient_rank` ≈20 | census_stated |
| attach sites, core (solve.py 58 + 30 elsewhere) | 88 rows; classes overlap (hybrid rows): DERIVED ≈15, CONDITIONAL-HAND ≈63, REMOVAL ≈15, USER ≈4 (sum 97 > 88) | census_stated |
| attach sites, primitives / rulelang / calculus / sde / measurable | ≈159 + ≈9 removals: 37 hook overrides in 23 modules, 38 `assumes` entries, 20 `Under` nodes (12 premises), ≈25 calculus, ≈31 sde; tied to the read ≈63 (≈40%; ≈20% if only the rule-logged channel counts) | census_primitives |
| total attach sites | ≈247 (88 + 159) plus ≈9 slice removals; overlapping classes: tied to the read ≈78 (15 + 63), hand-conditional ≈152 (63 + 89), removals ≈24 (15 + 9), user ≈4 (CONJECTURE ±30%) | both |
| share of a golden's stated kinds arriving by a DERIVED path | ≈7% of kinds (≈10% of occurrences) (CONJECTURE, manual over 27 goldens) | census_stated |
| claim->premise links | `consequence=` 72 sites, `special_cases=` 20; `Rests.lean` 104 `rests` pairs (81 claims, 70 premises) + 12 `restsAt`; `Readings.lean` 644 rows, 82 with a premise; `regime=` 8, `identity_under=` 2, `conditional_on=` 54 (free strings) | census_claims, adversary_A |
| claims | ≈1,350 `Claim(`; 1,421 Lean claim Props | census_claims, design_A |
| dispositions | `ASSUMPTION_DISPOSITIONS` 453 (`tools/formalization_map.py:233-1160`); also OUTSIDE_THE_DERIVATION 15, RESEARCH_AREA_REASONS 80, INTENTIONAL_RULE_GAPS 16; heuristic split COMPUTABLE ≈45 / PARTLY ≈240 / JUDGEMENT ≈170 | census_claims |
| review findings of this class | 54 sampled (lower bound, ×1.5-3 plausible): UNDER 16, OVER 6, TEXT 8, DISPOSITION 11, LINK 7, EXPORT 6; 35 of 54 found only by a reviewer/audit (35 of the 43 non-DISPOSITION, 81%); 2026-10: 3, 2026-11: 30, 2026-12-01..11: 21; 5 DISPOSITION reds in the last 2 days (QUOTED HANDOFF:1880 "PATTERN: PRs keep landing w/o test_formalization_map") | census_history |
| tests policing the class | ≈1.3-1.8k lines: `tests/test_entailment.py` (286), ≈13 in `test_formalization_map.py` (e.g. :408, :516, :523), ≈5 in `test_assumptions.py`, most of `test_assumption_reach.py`, `OVER_CARRIES`/`assert_carriers` | census_history |
| certificate route today | 0 of 355 coefficients strictly certified, 153 with all 15 blocker families accepted (stale: predates #703, #711) | census_certificate |

Four channels carry one relation, none checked against another (QUOTED, findings_hypotheses §0): `Stated.consequence` -> `Rests.lean`;
`Claim.regime`/`identity_under` -> `Claim.premises` (claims/core.py:520; not in `Rests`); `positivity.READINGS` -> `Readings.lean`
(`attainedAt`, Cert.lean:383); `Claim.conditional_on` free strings (claims/core.py:333-335, read only by formalization_map.py:2068-2072).
`Proofs/Core/Cert.lean` proves only LexMax: no theorem mentions premises; the premise guarantee is executable checking (QUOTED, census_certificate).

## 2. The calculus

### 2.1 Atoms (identity)
An atom is `(schema, scope)`: `schema` a premise key, `scope` ∈ {op output, parameter, derivation} as the source fixes it. A name is
not an identity: today 9 ops' `floored divisor ...` premises share one name and differ only in statement text
(assumptions.py:1977-1996, PROVED, findings_hypotheses §3), and the core matches by name over the whole derivation
(Cert.lean:474-491; certificate.py:198 flattens `param_stated`) (PROVED). `restsAt` (`<family> at <op>`) is the existing scoped case.
Preorder `p ⇒ q` from a Lean theorem `Claim.entails` (absorption; replaces `Stated.deduplicates`/`reports`, assumptions.py:299-318).

### 2.2 Premise sources (exhaustive; anything else is bottom)
1. **Claim reads**, per conjunct and instantiation (design_A §2.1): `hyp(claim, conj, sort)` = the `Prem "<schema>"` binders of
   the conjunct of the generated Lean statement ∪ the claim's declared adequacy tag. Declared on the claim, forward direction
   (replaces `Stated.consequence`); a Lean elab check fails the build if a Prop binder of the statement is neither `Prem` nor `Reg`,
   or if a claim with a Python `regime` has no adequacy `Prem` (design_A §2.1, obstruction 1). Sort (value / gradient / change) comes
   from the read's direction (`Reading.direction`), an engine column (adversary_A B4: a Python fact, kept in the trusted boundary).
2. **Rule-language nodes**: `Under(P)`, `OnTestedInput`, gain helpers (`sumGains`/`updateGains`/`propagationGain`/`effectiveCount`
   with their `how`), setting reads (`Var`/`Str`): a total table `V.premise : Node -> Atom ⊕ Decider ⊕ Free` generalising
   `Linear.Var.decided` (Core/Linear.lean:149-195). This is where `tested-use noncancellation` and `declared P_eff` live: a claim-keyed
   calculus misses them (PROVED in worked_llama §3b: they are op-level, `rules.py:411`, `primitives/linear.py:282-294`, absent from `Rests.lean`).
3. **Solver decisions** (≈25 sites: `attained_change_uncancelled` solve.py:1515, crossovers 3859/5372, `EPS_DAMPED_ONSET` 3886,
   fixed point 5322, buffers 6153 ...): a typed `requires(atom)` on the `RowSource` they decide (design_B obstruction 2). Still hand,
   but anchored to a row, so the core sees it and a missing one is a missing row annotation, not a silent omission.
4. **Trusted op-line analyses** (`sum_rule` in 23 primitives, `reads/budget/unit/mapped/split/xf`, Cert.lean:5-8): each op line
   carries its declared atoms in the hashed bound lines (adversary_B M3). Explicitly trusted, not fail-open.
Default for any other source: bottom (the row is unjustified). PROVED (design_B §3.4): a writer's unit (no premises) and the
annihilator (unjustified) are different elements, so forgetting fails the certificate instead of passing it.

### 2.3 The judgement
Per replayed row r: `prem(r)` = fold of §2.2 over the row's `Rules.Expr` (design_B §7: one structural recursion replacing `usedExpr`,
`Used`, `helperClaims`, `Expr.claims`, `restsOn`, `unstated`; exhaustiveness of the recursion = a new constructor without a case does
not compile). Stage 2 uses a union (writer) per side; polarity split (upper = `Upper`/bound readings, lower = attained readings,
already per reading in `attainedAt`) where the claim's statement places them in separate conjuncts (hardsigmoid does,
Elementwise.lean:88-92; equicorrelated_sum does not, Sums.lean:31-45).

### 2.4 Coefficient semantics
For coefficient k (lex step), with `closure(k)` and dual supports `Sup(j)` as the core defines them (Cert.lean:957-1019):
- `Max(k) = ⋃_{j∈closure(k)} ⋃_{r∈Sup(j)} prem↓(r)`: what its maximality rests on (per coefficient).
- `Feas = ⋃_{r∈required} prem↑(r)`: what stability of the point rests on (global; `required` = the rows the recipe imposes,
  Cert.lean:952; today `callRows` carries no premises, adversary_A B3).
- `stated(k) = Feas ∪ Max(k)`, reported as the two parts; a pin read keeps today's refusal (chaining is future work).
**Soundness.** PROVED (paper argument, adversary_A "survives"): the polarity is right (dual rows need necessity = attained/lower readings, feasibility
needs sufficiency = upper readings; swapping it would let hardsigmoid's unconditional `≤ 1` claim maximality); `closure` is the exact
index set for the lex semantics; masking a row with an unstated premise only enlarges the LP. NOT PROVED: the end-to-end theorem
"under `Feas ∪ Max(k)` the coefficient is the true lex-max". The core has no "true feasible set" T (Proofs/Solver/Check.lean:23-30
are LP-only), and per-row necessity is false over upper-bound variables (adversary_A B1: a chain row is necessary only jointly with
upstream rows and over tight exponents). The statement must be per dual combination, over exact exponents: that T is the limit
calculus' object (sibling swarm), so this theorem is the interface obligation between the two, not something this calculus can close alone.
**Minimality.** Different duals give different supports; minimal sets can be incomparable (design_A §2.3 three-row example: `{P}` vs
`{Q,S}`, PROVED). The dual is Python's choice (`certificate.py:240`, `redual`), so `Max(k)` is one sound set, not the minimum;
"essential" premises can be certified by a primal witness (design_A). The PosBool formula (design_B) is the exact object; deferred.

### 2.5 Discharge (over-statement, uniform)
A substitution θ on atoms: ⊤ where a core decider with a soundness lemma proves the atom on the bound graph (precedent
`objectives.seed_attained`, origin/cl-p448-interval-upper `tensor_engine/objectives.py:49`; existing core deciders `Structure.decide`,
`Lookup.selects`, `Ties`, `Reads`, `Vanish`); the entailing parent where a Lean `entails` theorem applies; unchanged otherwise.
Python-decided facts stay atoms (Cert.lean:484-491 already rejects them). PROVED (design_B §4): every graded operation is monotone, so
θ commutes with evaluation and discharge can run once after evaluation. Classification rule for which premises can ever be discharged
(design_A §2.4): by the free variables of the premise's Lean schema: graph-and-init-law only (S0/S1: decidable in principle) vs
trajectory or data law (T: checkable on a model or stated) vs residue of the engine's own decision (R: promote the decision to the core).

### 2.6 Dispositions computed
`disposition(atom) = f(schema status, decider, rung)`: decided by a core decider / hypothesis of a proved claim (list from the
extraction) / checkable by a `validate` function / supplied / adequacy tag / no formal content (design_A §2.5). The ≈170 JUDGEMENT
clauses become one "what lies outside it" sentence in the `Stated` statement. `ASSUMPTION_DISPOSITIONS` and its coverage test go: a
computed function has no missing key (PROVED), which removes the DISPOSITION class (11 incidents, 5 in two days).

## 3. What the calculus would have done on this week's cases (worked_cases.md)
| case | class | dynamic log (today) | this calculus |
|---|---|---|---|
| #670 `EPS_DAMPED_ONSET` missing | MISSING-ATTACH + ORDERING | no | PARTLY: a solver decision with `requires` on its row is visible to the core; the trigger condition (seed side, second gradient scale) is still hand |
| #670 `NORMALISER_ATTAINED` through dropped boxes | BREADTH + STALE-PROPAGATION | no | YES for the stale propagation (data flow, not a shared `fell` dict); the comparison picking N1 over N3 needs implicit-flow taint (design_B §2.4) |
| #704 activation zeros "decay toward 0" | TEXT (domain gap: the Lean theorem restricts the domain in its conclusion, no hypothesis) | no | NO; extraction finds nothing to carry; a typed certified domain would |
| #696 shared-mean Gram too broad | SCOPE + duplicated decision | no | NO for the scope (per input lineage); PARTLY: scoped atoms make the granularity explicit |
| #602 REPEATED_SELECTION on its scatter row | SCOPE | yes | YES |
| #602 eps sized after export | ORDERING (`_decide_product_scales` reads `d.stated` mid-run) | partly | YES once `stated` is a core output, not a mutable list |
| #694 decided concat premises exported | STALE-PROPAGATION | partly | YES (θ after evaluation) |
| O32 broad over-carries | BREADTH | no | PARTLY: row-granular instead of op-granular; dual choice still a choice |

## 4. Worked derivation: Llama-like W_up0 (worked_llama.md; transformer_heads_qk_glu, Adam, muP gauge)
Shipped S: the derivation's `stated` list, 71 entries, 47 distinct names (QUOTED tests/golden/derivation/transformer_heads_qk_glu.txt:628).
No artifact holds the per-parameter set; its assembly (solve.py:4101-4155, local `by_param`; the class field is solve.py:2336) is reachability over stream members (≈40 of 47 names for W_up0, CONJECTURE).
- **init std σ_up**: binding row `forward(W_up0) = σ + fan_in/2 + x`, claim `linear_init_forward` (claims/linear.py:15, EXACT, no regime).
  Its Rests premises `random forward independence`, `vanishing Z-dot` are certified at W_up0 by the op's `certificates` hook
  (primitives/linear.py:296-297), which `measurable` turns into `decided` records; `unbuilt change independence` belongs to change
  rows and is an over-demand on this forward row (E6). **Max(σ_up) = ∅** (CONJECTURE: the norm's floor side was not traced).
- **lr_up (Adam)**: binding row `change(W_up0) = μ + gains(sign; P_eff) + x ≤ 0`, lr = μ (Adam degree 0, calculus.py:237-240).
  Reads `SIGN_UPDATE_COHERENCE` (rules.py:377-389; Rests.lean:101), `ADAM_STEP_BOUND` (Rests.lean:13), the transform's `assumes`
  (calculus.py:1477-1481, 257-258), and the op-level `tested_use_stated` (rules.py:411 via primitives/linear.py:282-294).
  **Max(lr_up) = {conditionally Gaussian update coherence, attained step magnitude, tested-use noncancellation, declared P_eff}**
  (PROVED from the read code) + {attained change not cancelled, change terms not anticorrelated} (CONJECTURE).
- **Comparison**: Max ⊆ S (no under-statement found, D\S = ∅); S \ Max = 43 names: ≈22 stability reach (Feas: attention, GLU, norm
  premises, 27 floored-divisor entries), ≈12 gradient-reading premises belonging to eps/wd/grad cells, 5 other parameters' only
  (`broadcast gradient mean at q_norm0..`, solve.py:4702-4720), 2 global. Under this calculus lr_up reports `Max` = 4 (6) names
  and the global `Feas` once, instead of one undifferentiated 47-name list. A claim-only calculus (Claim.premises + Rests) would
  report 2: it under-states, which is why §2.2 item 2 is required.

## 5. Prototype spec (for a cloud worker; Boat sandbox, Lean + Python)
**Goal**: the core computes each replayed row's premise set and each certified coefficient's `Max(k)`; Python's `stated` becomes a
proposal the core checks for containment, scoped.
**Types** (new; none exists today: `Prem` is not defined in Lean, `Reg` only locally in `Proofs/AdamNet/Defs.lean`):
```
inductive Scope | op (out : String) | param (name : String) | derivation          -- Core/Premise.lean, Mathlib-free
structure Atom where schema : String; scope : Scope
inductive Sort | value | gradient | change                                       -- = Reading.direction / the call's channel
structure PremRow where claim : String; conj : List Nat; sort : Sort; schema : String   -- Generated/Premises.lean: one row per (claim, conjunct path, sort, premise)
-- in claim templates (Mathlib side, generated prelude): reducible wrappers, proofs unchanged
@[reducible] def Prem (schema : String) (P : Prop) : Prop := P     -- a modelling premise
@[reducible] def Reg (P : Prop) : Prop := P                         -- a well-formedness side condition (Measurable, an attribute range)
-- vocabulary table, generalising Linear.Var.decided: what a non-claim node rests on
inductive Src | atom (schema : String) | decider (id : String) | free
def nodePremise : Rules.Expr → List Src   -- Under P ↦ [atom P]; sumGains b how ↦ the `how` row (aligned ↦ "update-input alignment", ...); Var v ↦ v's row; graph reads ↦ [free]
def premExpr (env : Env) (scope : String → Scope) : Rules.Expr → Option (List Atom)   -- none = bottom (unjustified)
```
One worked row: dropout's forward replay reads `dropout_forward` at its mask conjunct with sort `value`; `Generated/Premises.lean`
holds `⟨"dropout_forward", [1], .value, "fresh masks"⟩` and `⟨"dropout_forward", [1], .gradient, "mask-independent gradient"⟩`, so the
forward row yields `[⟨"fresh masks", .op "<mask op out>"⟩]` only (today it demands both, Rests.lean:49-50).
1. Lean, `formal/TensorEngine/Core/Premise.lean` (new, Mathlib-free): `Atom := (schema : String) × Scope` (`Scope := op String | param String | derivation`);
   `premExpr : Env → Expr → Option (List Atom)` structural over `Rules.Expr` (`none` = bottom); sources: claim reads through a table
   `Generated/Premises.lean` (claim, conjunct, sort) -> schemas, helper nodes through `how` tables, `Var`/`Str` through `V.premise`, `Under`.
   Replace `Expr.claims`/`usedExpr`/`Used`/`helperClaims`/`restsOn`/`unstated` (Core/Linear.lean:99-130, Cert.lean:244-345, 474-491).
2. `Cert.lean`: `readsOf` (:1019) returns per coefficient `Max(k)` as atoms; `required` rows (:952) report `prem↑`; the report line
   `premises <k> max <atoms> ; feas <atoms>` goes to `tensor_engine/core.py`; a stated-proposal line missing an atom of a used row
   rejects that row with "unstated <atom> (scope)".
3. Python: `tensor_engine/claims/core.py` `Claim.rests: tuple[(conjunct, sort, Stated)]` (forward); `claims/rests.py` replaced by a
   generator of `Generated/Premises.lean` from `Claim.rests`; `certificate.py:198-217` emits scoped atoms; remove `Stated.consequence`.
4. Lean check (normal `lake build`, Mathlib side): `check_premises` elab command over each generated claim Prop: every Prop binder is
   `Prem`/`Reg`; the `Prem` keys equal the declared ones; a Python `regime` has a `Prem` adequacy binder. Start with dropout,
   hardsigmoid, linear_init_forward, contract, softmax, propagation_split, act_backward_lower (the findings' claims).
5. **Gate** (both directions; Python's set is globally over-seeded (E4), so "core ⊆ Python" alone is vacuous): on the 27 derivation
   goldens' certificates, (a) core-computed row premises ⊆ Python's proposal except at E1-E3's rows, which are the point; (b) every
   premise in Python's per-parameter set (`param_stated`) that no row of that parameter's coefficients derives is listed as an
   over-statement candidate. Deliverable: the two diff lists are a findings list, adjudicated by a reviewer, not a test.
**Replaces** (at the end of stage 2-3): `Rests.lean` (130), `rests.py` (79), 72 `consequence` sites, `Readings.lean` premise column,
`test_derivation_certificate.py:126-150` (3 tests), `usedExpr` family (~100 Lean lines), `Expr.claims` (~35).

## 6. Engine findings (unexecuted; each confirmed by an adversary against the code unless marked)
| # | finding | evidence | effect |
|---|---|---|---|
| E1 | `Expr.claims` omits the gain-helper claims, so a rule reading `equicorrelated_sum`, `aligned_update_action`, `sign_update_coherence`, `propagation_split` only through `sumGains`/`updateGains`/`propagationGain` is not checked against their premises | Core/Linear.lean:102,110-111; Cert.lean:451 (`Replayed.claims`) -> `unstated` :840,854; `helperClaims` feeds only `attained` :452-457; Rests.lean:15,53-55,101 | core under-demand; masked today by E4 (CONFIRMED adversary_B G1) |
| E2 | premises matched by name over the whole derivation: a premise stated for op/parameter A satisfies B's rows; same-name distinct Stateds (`floored divisor ...` ×9) collapse | Cert.lean:75,474-491; certificate.py:198-217; assumptions.py:1977-1996 | core under-demand, latent; live candidate `COHERENT_AVERAGE` (provenance.py:863) UNCLEAR |
| E3 | regimes of `linear_backward_random`, `linear_backward_aligned`, `sparse_aligned_sum`, `propagation_split` never reach the core (no `consequence`, no Rests row; the `regimes` flag only serves desideratum coverage) | assumptions.py:743,816,966; trained_rules.py:179; Cert.lean:458,788-794 | Python-only premises on the backward/propagation path (CONFIRMED adversary_B G6) |
| E4 | `Derivation.stated` is seeded with every op's declared premises whether or not a rule read them | solve.py:8527-8532 (`_stated`) | global over-statement; hides E1-E3 (CONFIRMED adversary_B G2) |
| E5 | `propagation_split`'s Lean statement assumes Gaussian iid W (`HasLaw (Z i j) (gaussianReal 0 1)`); no linked premise carries W's law; uniform / orthogonal inits are supported and their Stateds have no `consequence` | claims/trained_rules.py:136-179; init_law.py:25-30,88-90 | coefficient path for non-Gaussian init (CONFIRMED adversary_A F3; exponent likely still right for sub-Gaussian, CONJECTURE) |
| E6 | over-links: `linear_init_forward` demands `unbuilt change independence` on a forward read (not in its statement); hardsigmoid's symmetry premise applies only to the third conjunct; dropout forward demands `mask-independent gradient` | Rests.lean:10,49-50,66-68; Generated/Elementwise.lean:88-92; Generated/Dropout.lean:15-23; Proofs/RuleCheck/LinkDropout.lean:34-69 | over-rejection in the core, over-statement in reports (CONFIRMED adversary_A F2) |
| E7 | `reshape_backward_scatter` (EXACT, `Function.Injective σ`) is linked to `repeated selection`, the negation of its hypothesis; the injectivity hypothesis has no premise | claims/elementwise.py:1293-1303; assumptions.py:779-786; Rests.lean:~80; claims/positivity.py:1468 | wrong link (CONFIRMED adversary_A F5) |
| E8 | `act_backward_lower` needs `IndepFun G X`; no linked premise (`SYMMETRIC_ACT_INPUT` is about X's law and links only hardsigmoid) | claims/act_lower.py:~142; assumptions.py:2175 | coefficient path, Python-side only (CONFIRMED adversary_A F15) |
| E9 | `independent_update_action` (iIndepFun D, IndepFun D X), `GRADIENT_INDEPENDENCE` on mlp_init_backward / transpose_reuse_action / sgd_step_correlation: hypotheses carried only as `conditional_on` prose, invisible to every derivation | claims/obligations.py:647; claims/core.py:333-335 | reporting; validator claims (**not adversary-checked**: findings F17/F18) |
| E10 | hook vs rule divergence: `hyper_residual` states `FIXED_MIXING` unconditionally while its `sum_rule` drops it when depth-tied; `primitives/linear.py:282` calls `tested_use_stated` without `tied` while rulelang passes it | primitives/hyper_residual.py:111,276-286; primitives/linear.py:282; rulelang/semantics.py:453-455; rules.py:407 | over-statement (CONFIRMED asymmetry, adversary_B G4; necessity elsewhere UNCLEAR) |
| E11 | TEXT strength mismatches: `decay equilibrium` (allows O(√(1-a)) coherence) vs Lean exact orthogonality; `own-frame gap` never places gradient rows in S; "conditionally Gaussian update coherence" names a Gaussian hypothesis `sign_response_sum` does not have; `depth cone geometry` adds unused hypotheses; `uncorrelated copy gradients` silent on x / w being fixed | assumptions.py:1445,801; capture.py:127; findings F4,F8,F9,F11,F12 | report text (**not adversary-checked**) |
| E12 | `BOUNDED_RADIAL_SHARE` has no `consequence` and `rms_norm_backward` no regime, so it reaches parameters only via `premises read broadly` | worked_llama §6 | over-carry (CONJECTURE, **not adversary-checked**) |
| — | refuted: `_prune` drops a needed premise | rules.py:301-319 prunes after the claim-level log | REFUTED (adversary_B) |
| — | refuted on the certified route: measurable.py:302 drops a needed premise | measurable.py:295-304 moves it to `decided`; Cert.lean:484-486 rejects decided | REFUTED (adversary_B G3) |

## 7. Staged build plan (Lean = executable + proof; deletions in the same change)
| stage | content | Lean | Python | deletes |
|---|---|---|---|---|
| 0 | Fix E1 (helper claims into `Expr.claims`), E2 (scoped `stated` lines, `(name, scope)`), E3/E5/E7/E8 links, E6 over-links, E10 | ≈50-150 | ≈100 | nothing; core starts rejecting the rows E1-E3 let through (reviewed golden changes) |
| 1 | Forward `Claim.rests` (conjunct, sort); `Generated/Premises.lean`; `check_premises` elab lint on the 7 claims of §5.4, then all | ≈300-600 (lint) + Prem/Reg wrapper edits in templates (≈2-3k binder edits, mechanical; MemLp 170, IndepFun 245, iIndepFun 168, HasLaw 118) | ≈+100 / −250 | `Stated.consequence` (72 sites), `rests.py`, `Rests.lean`, `test_derivation_certificate.py:126-150` |
| 2 | `Core/Premise.lean` fold (writer, fail-closed) over `Rules.Expr` incl. the nodes the replay proof excludes (`maxOf, prune, effectiveCount, saturate, updateGains, sumGains, propagationGain`, Core/Linear.lean:240-244); `V.premise`; per-coefficient `Max(k)`, `Feas` report | ≈2-4k (adversary_B: ×3 the designer's estimate; Proofs/Core/Replay.lean is 826 lines for the covered fragment) | ≈−300 | `usedExpr`/`Used`/`helperClaims`/`restsOn`/`unstated`, the `Readings.lean` premise column, `claims/core.py` log machinery once the uncertified path no longer needs it (≈250) |
| 3 | `requires(atom)` on solver-decision rows; `stated` becomes a core output; Python `d.stated`/`param_stated` appends retired per family as certification covers them | ≈200-400 | ≈−1-1.5k (≈150 append sites, `_premises_by_rule`, `BROAD_PREMISE_EXPORT`, `rests_on`, `OVER_CARRIES`) | premise-export tests, `assert_carriers`; gated on R0 coverage |
| 4 | Computed dispositions (a report formatter in `tools/formalization_map.py` reading the core's outputs and the rung: it decides nothing a coefficient reads, so it is not a core decision and has no twin); `Stated` keeps one "outside it" sentence | 0 | ≈−900 | `ASSUMPTION_DISPOSITIONS`, ≈13 tests in `test_formalization_map.py`, `test_entailment.py` (entailment = Lean theorem absorption) |
| 5 (research) | per-side hypotheses in claim statements and the PosBool witness algebra (design_B); end-to-end soundness over exact-exponent T with the limit calculus; essential-premise certificates; pin chaining | open | | |
Totals stages 0-4: new Lean ≈2.6-5.2k plus ≈2-3k edited template lines (Prem/Reg wrappers); Python net ≈−2.3 to −2.9k; tests ≈−1.3-1.8k (CONJECTURE).
**Gate**: stage 0, then stage 1 on the 7 claims (extraction reproduces Rests minus E6/E7 and adds E5/E8), before stage 2.
**Stop rule**: if stage 2's fold over the gain helpers cannot be replay-proved within ≈2× its estimate, keep the writer over the
covered fragment and treat the helpers' atoms as declared op-line atoms (§2.2 item 4).

## 8. Obstructions
1. **Adequacy premises dominate.** ≈78% of premise-bearing claims (73 of 93 in Rests) have no extractable Lean hypothesis
   (adversary_A B6, crude count): their premise is a declared tag. The calculus guarantees every read carries the tag; it cannot
   guarantee the tag exists or is right. Under-statement is localised, not abolished.
2. **TEXT and theorem-internal breadth** (8 + ≈1 of 54) are properties of sentences and statements: only the statement review catches them.
3. **Coverage.** 0 of 355 strictly certified (stale). Until R0 grows, Python's stated set is the source on the uncertified path and the
   calculus is its checker; stage 3's deletions follow coverage.
4. **Trusted analyses and hand tables that move, not vanish.** Op lines, `sum_rule` in 23 primitives and `xf` carry declared atoms;
   the instantiation sort comes from `Reading.direction` (a Python column); `nodePremise`'s `how`/`Var` rows and `Generated/Premises.lean`
   are hand tables, now Lean data the core reads (one source, no twin), not derived. The deletions in §7 are the Python-side tables.
5. **No semantic T in Lean.** The end-to-end coefficient theorem needs exact-exponent feasibility (limit calculus); the per-row
   necessity decomposition is false (adversary_A B1).
6. **Dual choice.** `Max(k)` depends on Python's dual; reports churn with vertex choice; the minimum is weighted set cover.
7. **Instance binders and bundled definitions** (`[IsProbabilityMeasure ℙ]` ×316, `Blocks.BlockPL`, `Rules.Trained.OpEv`) hide
   hypotheses from a binder lint; the lint must unfold or allowlist them (adversary_A B4).
8. **Products of random exponents** are not free under RMS semantics: a bare `Expr.sum` of two random sizes needs an atom
   (adversary_B M1); the fold must give it bottom unless a claim carries it.

## 9. Referee verdict
Cold referee (read only this report and the code; `referee.md`): **accept with fixes.** 21 citations checked: E1, E2, E3, E6, E7 and
the Cert.lean / Linear.lean / Rests.lean / solve.py:8527-8532 lines confirmed; slips found and fixed here: `by_param` location, the
`claims/positivity.py` and `primitives/` paths, the `linear.py:296-297` description (certificates, not decided). Its HANDOFF:1880
doubt is unfounded (the quoted "PATTERN: PRs keep landing w/o test_formalization_map" is on that line). MUST-FIX items applied: the
PROVED label is now defined as a paper argument and no statement is credited as a Lean theorem; the prototype spec carries its types
and a worked row; the attach-site counts are marked overlapping (CONJECTURE ±30%); the Lean / Python totals are recomputed; the gate
checks both directions (core ⊆ Python is vacuous under E4's global seeding); paths and lines fixed. SHOULD-FIX applied: the adequacy
caveat is in the verdict sentence; the hand tables that move into Lean data are named as such (§8.4); the disposition formatter's home is
stated; unchecked findings flagged; σ_up's label is CONJECTURE; the split of the ≈28 incidents between the cheap stages (≈15) and the
Lean fold (≈13) answers its "simpler alternative" question: stages 0, 1 and 4 give about half of the value without the fold's risk.
Referee's overall: the core finding is genuine; the semantics section is honest that the end-to-end coefficient theorem is not proved
and that per-row necessity is false.
