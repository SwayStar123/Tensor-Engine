# Census: claims' premise links and hand-written dispositions (master c2b094b52a, read-only)

Labels: QUOTED = file:line read; COUNT = text-grep/AST-literal count (method stated, approximate); PROVED/CONJECTURE only where marked.
Method: `git grep` of `Claim(`/keywords over `tensor_engine/claims/*.py`; the dispositions dict parsed with stdlib `ast` (no engine import).

## 1. Claims and their premise links

| item | count | label / method |
|---|---|---|
| `Claim(` lines in `tensor_engine/claims` | ~1347-1367 (`used_by=` lines 1366 in 120 files) | COUNT; every claim has `used_by` (required field, `core.py:~482`) |
| `regime=` (a `Stated`) | 8 claims in 5 files (attention.py:263,306; attention_scale.py:56; linear.py:249,276; route_flips.py:300; routing.py:254,361) | COUNT |
| `identity_under=` | 2 (routing.py:162; trained_rules.py:179) | COUNT |
| `conditional_on=` (free-text strings, no `Stated`) | 54 lines, 28 files | COUNT |
| `discharges=` | 3 (decay.py:25; update_actions.py:157,216), 2 files | COUNT |
| `entails=` | 1 (capture.py:52) | COUNT |
| `betas=` | 7 lines, 3 files | COUNT |
| `witness=` | 82 lines, 7 files | COUNT |
| claims in `credit.py` BRIDGES | 212 (rule 49, executor n/a in list, conditional 71, undeclared 44, one-sided 24) | COUNT, credit.py (only claims some engine reader computes from) |
| `Stated(` lines in `tensor_engine` | ~458 text matches (incl. factory/constants); 79 inline non-assignment | COUNT |
| `consequence=` in Stated calls | 72 lines (assumptions.py 40, route.py 7, sde.py 3, capture.py 3, calculus.py 3, ...) | COUNT |
| `special_cases=` | 20 lines | COUNT |
| Stated `entails=` | 1 line outside claims | COUNT |
| Rests.lean pairs | `rests` 104 pairs (81 distinct claims, 70 distinct premises); `restsAt` 12 pairs (act-op family: bounded input range, nonpositive input, sub-Gaussian input, positive input floor) | COUNT, Generated/Rests.lean:8-114, 115-127 |

Observations (QUOTED unless noted):
- Premise links on the claim side are rare: regime+identity_under = 10 of ~1360 claims. The dominant link is the inverse one, `Stated.consequence` (72 literal call sites -> 104 rests pairs over 81 claims, i.e. ~6% of claims). 71 credited claims are `conditional`; credit.py (212 claims) is therefore the only place a premise reaches a claim's credit.
- `conditional_on` (54, free text, "hypotheses no use discharges ... that no Stated's consequence links to it", core.py:~447) is a hand parallel to the Stated link: a premise stated as prose on the claim, outside the `Stated` graph, so `rests`, certificates and the reach tool never see it. COUNT; CONJECTURE that most could be lifted into `Stated`s.
- `used_by` is free text (strings, sometimes parenthesised, e.g. updates.py:21, adam_batch.py:305). It is checked only weakly: `_cites_live_code(used_by)` (formalization_map.py:1332) requires that the text START with a reference that resolves (`claim_readers.used_by_references/resolves`), and then the claim only gets category "cited" (a weaker bridge than rule/executor). Real reads come from `claim_readers.readers()` (static scan of rule code), not from `used_by`. No test requires `used_by` to be true; "No rule consumes it" appears in prose of ~150 claims (vardim 59, outer 43, programs_modes 9, no_rank 6, ...), COUNT.
- `rests.computed()` (rests.py:~67): gap = a `Stated` with computed name/consequence, or a `per_op` call whose family is not a literal in the table. `tests/test_derivation_certificate.py:149` asserts `rests.computed() == []`. Gap is closed by fiat on the test side; the only computed-name Stated allowed is `rules_data._load_stated` (tests/test_formalization_map.py:~457). COUNT.

## 2. Dispositions (tools/formalization_map.py)

| table | entries | line |
|---|---|---|
| `ASSUMPTION_DISPOSITIONS` | 453 (avg text 197 chars, max 1115) | 233-1160 |
| `OUTSIDE_THE_DERIVATION` | 15 names | 1163 |
| `RESEARCH_AREA_REASONS` | 80 areas | 1171 |
| `INTENTIONAL_RULE_GAPS` | 16 | 163 |
| `STATED_FACTORIES` | 1 (`assumptions.per_op`) | 225 |
| `COMPUTED_LINKS` | 4 (bounded_input_range, positive_input_floor, subgaussian_input, nonpositive_input; each reads the activation registry) | 228 |

Enforcement (QUOTED tests/test_formalization_map.py:405-423): `set(ASSUMPTION_DISPOSITIONS) == set(stated_sites())` (exact equality both ways, so a new `Stated` lacking a disposition, or a stale disposition, fails `test_every_intentionally_unconnected_flag_has_a_reason`; the generated flags rows must contain each text); `OUTSIDE_THE_DERIVATION <= sites`; `INTENTIONAL_RULE_GAPS == rule_gaps()`; each `RESEARCH_AREA_REASONS` area published, and a dead one (area that now has an engine bridge) fails at formalization_map.py:1740. `test_every_symbol_a_disposition_names_exists` (:525) requires every backticked symbol in a disposition to resolve. A new `Stated` thus forces a hand-written sentence; the text is not checked against anything but name resolution.

### Disposition head categories (COUNT, first clause before " — "/": ")
conditional modelling assumption 245 (+ ~8 variants with a suffix); conditional transfer regime 20; conditional modelling approximation 17; approximation 12; conditional numerical regime 10; decided 8; limit-calculator assumption 5; diagnostic convention 4; user declaration 4; optimistic reading 3, conditional statistical model 3, conditional measurement premise 3, conditional regime 3, solver choice 3, validation record 3, not derived 3; ~75 singleton heads ("checked at init ... (`validate.X`)" 9, "user input" 2, "user assertion" 2, "proved on paper" 3, "structural" 4, "open limitation" 2, ...).
Content features: body mentions proof/Lean/theorem 123; backticked symbol 149 (304 have none); claims.X reference 33; "checked/validate" 51; user/declared 40; todo/P-item 23; "not discharged/unproved/open" 9; "decided" 8. 342 of 453 heads assert "conditional/approximation/optimistic/..." (i.e. rung STATED or REFERENCED without discharge).

### Computability (heuristic classifier on text, CONJECTURE for exact boundary; counts approximate +-30)
Computable inputs already present: `Stated.rung` (STATED/REFERENCED/CHECKABLE/IRREDUCIBLE, assumptions.py:165), `Stated.check`, `Stated.references`, `consequence` and `special_cases` links (already rendered by `flags()` as "; consequence proved: ..." at formalization_map.py:2205), `decided_only()` (group e), per-claim Lean credit (credit.py BRIDGES).

| class | n | meaning | 5 examples (key : line) |
|---|---|---|---|
| COMPUTABLE | ~45 | head and body restate rung/check/decided/user-input; nothing beyond a paraphrase of `Stated.statement` | "first-step betas" (357: "user input, stated — the betas the first steps were rendered at"); "bounded radial share" (526: "checked at init ... (`validate.bounded_radial_share`)"); "crossed-fan inits held" (529: "decided, never stated (`Derivation.decided`)"); "expert contrast" (533: decided); "input law override" (1066: "user input — overridden input moments") |
| PARTLY | ~240 | head computable from rung (conditional = STATED with no discharge, or REFERENCED), plus a clause naming claims proved / special cases / Lean status that `flags()` already appends from links; remaining clause is a scope statement | "symmetric activation input" (1129: names `ACT_SILU_LOWER`, `ACT_HARDSIGMOID_FORWARD`, "proved for a symmetric input law"); "a shared input's Gram across positions" (233: "rank bound it rests on is proved (claims.DELTA_RULE_SHARED_PROJECTION)"); "uncorrelated inputs" (252: points at `effective_positions` mechanism); "gradient-cut parameter" (242: "exact-arithmetic fact" pointing at `onset.gradient_free`); "independent sign-symmetric innovations" ("the centring claims, proved in Lean ... skewed or step-correlated noise is not covered") |
| JUDGEMENT | ~170 | genuine human content: why the assumption fails or what is outside it, known counterexamples, paper defaults that violate it | "first return is the loss" (241: "of several returned tensors only the first is differentiated"); "run within its declared steps" (266: "not checkable from a schedule"); "degenerate eigenbasis" (297: "re-mixes a per-coordinate normalisation by O(1)"); "mixing independent of the writes" (697: "learned mixing can correlate with the values it combines"); "decay step stationarity" (378: "0 < lr wd < 1") |

Reading: nearly all of the 453 texts are two parts: (head) a category that is a function of rung + discharge status, which is COMPUTABLE; (body) a restatement of `Stated.statement` plus "what lies outside" (JUDGEMENT) plus proved-claim pointers (COMPUTABLE from links; test at :434 already pins that the claim list is appended by the generator). Only the "what lies outside it" clause is irreducible human content, and it is exactly the over-statement/scope information a hypothesis-carrying calculus would put in the theorem's own hypothesis (CONJECTURE). 304 of 453 dispositions cite no code symbol at all, so nothing checks them.

The other tables: RESEARCH_AREA_REASONS (80) are mostly computable ("the duration rule names the response claims but computes nothing from them" is what `claim_category` returns as "named"; "not a shipped rule" for Programs* areas is an area-level flag); INTENTIONAL_RULE_GAPS (16) are JUDGEMENT ("fixed-count reduction, rule = identity", "Wrapper forwards"); OUTSIDE_THE_DERIVATION (15) is a computable class (diagnostic/executor/validation, no consequence link, not stated by any rule) held as a hand list.

## 3. credit.py and tools/assumption_reach.py

- `tensor_engine/claims/credit.py` (219 lines, generated by `python -m tools.formalization_map --credit`, `tests/test_claim_credit.py` fails when stale): BRIDGES = claim -> {rule, executor, conditional, undeclared, one-sided, ...}; 212 entries: conditional 71, rule 49, undeclared 44, one-sided 24 (executor/others occur through `Rule.verification`). QUOTED credit.py:1-2.
- Demotion by premises: YES, but binary and by existence, not by rung. `_demoted` (formalization_map.py:1311-1319): undeclared bounds -> UNDECLARED; `conditions(claim)` non-empty -> CONDITIONAL; one-sided -> ONE_SIDED. `conditions` = `conditional_on` + a zero/draw-independent witness + `_stated_conditions` (every `Stated` whose `consequence` names the claim, plus the claim's own `regime`/`identity_under`) (:2046-2072). Docstring: "None is discharged: a Stated's evidence ... is at best claims it references, whose setting is not checked to cover the use; a check is empirical and an irreducible input a user's fact." So an IRREDUCIBLE or CHECKABLE premise demotes the same as STATED: rung never lifts credit. QUOTED. Also per-claim, not per-read ("a premise some use states makes the claim conditional, even where other uses decide it").
- Credit is thus a function of premise presence, not of premise status; the derivation-level certificate (Cert.lean `unstated`) is where premise-per-read matters.
- `tools/assumption_reach.py` (381 lines; needs engine import, not run): over the derivation grid and the corpus, per stated family: models/rules resting on it, ladder rung, status in STATUSES (stated/referenced/unmeasured/partial/refuted/checked/irreducible), decided obligations; headline "unchecked" = all but checked/irreducible; a check counts only where `run_check` confirmed on the model; capture-undetermined coefficients do not rest on that obligation's premises (`Capture.stated`); deduplicated reported apart. Computed, never hand-kept. It consumes `stated_sites()` (the same static scan as dispositions), so it is a reach/accounting tool, not a soundness check.

## Key observations
1. The premise structure exists three times in hand-kept form: `Stated.consequence` (72 call sites, scanned statically into Rests.lean, 104+12 pairs), `Claim.conditional_on` (54 free-text hypotheses outside the `Stated` graph) and the 453 prose dispositions. Only the first is machine-read by the certificate checker; `conditional_on` and the dispositions are invisible to it.
2. About 60% of disposition texts (head + link clauses, ~285 of 453) restate what rung, check, references and the consequence/special-case links already say; only ~170 carry real judgement, and only as a "what lies outside" clause. Completeness is test-enforced by name equality only, and 304 of 453 cite no symbol, so the content is unchecked.
3. Credit demotion is premise-existence only (binary CONDITIONAL, 71 of 212 credited claims); a premise's rung (checked, irreducible user input) never restores credit, and `used_by` plays no role beyond the weak "cited" category, so there is no mechanism yet in which a premise's discharge changes a claim's status.
