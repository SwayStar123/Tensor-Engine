# ANATOMY: premise -> coefficient in the shipped engine (for the per-coefficient narrowing)

Checkout `/home/user/Tensor-Engine` @ bce0aae (cl-train-v43 10bb50f + unrelated commits). All `file:line` are at this checkout.
Paths: `S` = `tensor_engine/solve.py`, `D` = `tensor_engine/desiderata.py`, `L` = `tensor_engine/lp.py`,
`P` = `tensor_engine/parameterization.py`, `V` = `tensor_engine/verification.py`, `SC` = `tensor_engine/claims/solver_certificates.py`.
Evidence tags: **[EXEC]** executed here (scripts and raw JSON beside this file), **[READ]** read at the cited line,
**[AUTO]** produced by a static script, not read line by line (= UNVERIFIED), **[GUESS]** inference, not checked.
Nothing in the checkout was modified; no pytest, no Lean.

Files here (`.../scratchpad/nar/anatomy/`): `measure.py` (instrumented derive) -> `raw_<model>.json`; `extra.py` (basis,
supports, per-rule premises) -> `extra_mlp.json`, `extra_llama_dense.json`; `lexonly.py` (fails, see end), `lexonly2.py` -> `lexonly2_*.json`;
`stated_inventory.py`, `classify.py` -> `stated_inventory.json`, `stated_classes.tsv/.json` (all 379 names);
`dtable.py` -> `dtable.json`; `numbers.json` (the table of section C).

## 0. Corrections to the givens at this checkout (read these first)

1. **Certificates ARE captured on every derivation** (P153 (e) / verdict 8 are stale). `_derive_stepped` wraps every
   derive in `_certifying()` (S:3845, 3896-3905), which sets `_solve_certificates = []`; the kept ones land in
   `Derivation.certificates` (S:4320, field S:450) and `Derivation.certification` (S:3883-3889). [READ][EXEC: Llama dense
   `solves=1, searches=1`; V4.1 `solves=10, searches=10`.] What is captured is a `SearchCertificate` per final axis / ray
   solve whose leaves hold the **selected-piece** stage duals (`Certificate.steps`); the union-valid `Uniqueness.lex`
   duals are not captured by `derive`; they can be had from `uniqueness.analyse` (A.2) or, cheaper and also on V4.1,
   from `uniqueness.Space` over the retained certificates (section F).
2. **The engine's own final solve does not contain the desiderata.** The order's solve passes only
   `stability + mandatory(axis)` (S:4957-4958); the desiderata are checked on the *evaluated* solution (`violated`,
   S:4918-4919 -> D:316-337) and only a violating axis is re-solved with them ("order" -> "enforced" -> "rejected",
   S:4926, 4999-5007). On all nine derivations run here no desideratum bound, was abandoned or conflicted
   (`Derivation.enforced == {}`, the record of where one moved a rule, S:435-438, 5342-5350; `coupled_unmet == 0`,
   `desiderata_conflicts == 0`) [EXEC]; on the three Llamas every solve carried the 5 stability groups only. So in the shipped path a desideratum is a **Python guard on
   an evaluated point**, not a row. The 63-row MLP-Adam problem of P153/P166 (54 common rows + 9 disjunctions) is the
   *certified union problem* that `solver_certificates.certify` builds afterwards (base rows + the final desiderata as
   plain rows / carriers, SC:262-296); the LP the engine solved is 52 rows x 30 variables x 9 stages with no disjunction
   [EXEC `raw_mlp.json`; `Solve0.lean`: `lp0.rows` = 52, `u0_lp` = 54, `u0_disj` = 9]. P153's row numbers (0..62) are the
   certificate's, and still valid for it [EXEC `extra_mlp.json`: rows 63, base 54].
3. **The LP has no gradient variable.** Variable kinds are sigma, mu, alpha, F, T, S, Sprop, V, M, D<channel>, A<channel>,
   N<channel> (`BOUND_KINDS` S:980; created at S:1447-1448, 843-858, 1482, 1550, 1629, 1649-1657, 1672-1678, 1835) [READ][EXEC: Llama `Dlocal 105, Dshared
   107, F 107, M 5, mu 39, sigma 39`]. `_build_rows` calls only `rule_forward` / `rule_delta` (S:689-702, 634-645);
   `_backward` runs only in evaluation (S:6724, 6739, 6865, 1199). Gradients (`ParamResult.grad`, `eps_gradient`) are
   computed after the solve from the solved scales and enter only `lr`, `eps` (calculus.py:3245-3261) and the
   gradient-coupled L2 decay (P:271-273). So every
   *backward* premise is LP-free. This is the largest sound field scope available without any LP argument (section D).
4. **Only three constructs read a `Stated` inside a rule**: `read_under` has four call sites: `Claim._read_regime`
   (claims/core.py:437-444; 16 of 1139 claims carry a `regime`), `_eval_Under` (rulelang/semantics.py:426-432) and the
   two `OnTestedInput` branches (semantics.py:451, 454). P166 (d)'s "most are read through `read_under` in Python rules"
   is not the case here. There are 20 `Under(` construction sites: 13 in `backward` rules (attend.py:161/166,
   mix.py:246/250, hyper_residual.py:94/131, route.py:370 (`backward=(D_SCORES, ...)`, :399), linear.py:73/80,
   shortconv.py:77/78, delta_rule.py:263/268), 1 in the copy-gradient helper `_independent` / `pick`
   (rulelang/__init__.py:423), 5 on the forward / change side (linear.py:60, delta_rule.py:185/234, shortconv.py:56,
   rulelang/__init__.py:465), and depth_read.py:123 (a query's gradient, by its docstring).
5. `steps_grow_with_gradient` (S:3810-3813) reads the optimizer descriptor and geometry only, not solved values. The
   guards that read solved values are the comparisons after it (S:3300-3329: `above_somewhere` at S:3319, 3321) and
   the eps sizing (A.1 step 10).
6. A row -> claim-term attribution already exists: `nondegeneracy.py` (`row_log` user, nondegeneracy.py:148-152; `_row_infos`
   :275, `RowInfo.cited` :80; a **min-penalty dual selection LP** `_preferred_dual` :299-342 with `PENALTY` by row class
   :48). It attributes claims (ATTAINS keys), not `Stated`; it is the template for occurrence binding and for "choose
   the cheapest dual".

## A. The pipeline as it is

### A.1 From graph to coefficient: the sequence of solves

1. `derive_for` (S:2951) -> `derive_uncertified` (S:3272) -> `_for` (S:3791: writes the optimizer's per-parameter
   `structures`, `update_ranks`, `fraction_steps`, `weight_reads`, `grown_starts` into `Assumptions`) ->
   `_derive_stepped` (S:3837) -> `_derive` (S:4023) -> `_derived_propagation` (S:6102: a fixed point on the built shares
   `Assumptions.propagation`; each step is a `_derive_with(..., couplings=False)`, the last one `couplings=True`; a
   failed certificate re-runs everything with the inits held, S:4055-4064) -> `_derive_with` (S:4203).
2. `_derive_with` is a fixed-point loop (`MAX_FIXED_POINT_ITERATIONS = 10`, S:4336) on `known` (the previous solve's
   exact forward scales that `Frozen` rows read, S:4263-4334), on `grown_starts` (S:4266-4268), on which streams are
   ordered (S:4270-4274) and on the trained stream reads under the coupled rules (S:4276-4303). Each iteration calls
   `_solve` (S:4832) -> `_solve_rows` (S:4849).
3. `_solve_rows`: `_built` -> `build` -> `_build_rows` (S:1773, 1401, 1416) makes the rows; `variables` = every Var in a
   row or stability alternative (S:4863-4864); `order` = `_objective_segments` flattened (S:4865-4866); `axes` = the
   axes of the row constants (S:4868). `settle()` (S:4981-4987) repeats `solved()` (S:4989-5019): one `attempt(axis)`
   per axis (S:4960-4977), then `evaluate_at` (S:4904-4916: an exact re-evaluation of the graph at the solution,
   `_evaluated`), then (a) the desiderata check per axis, (b) each stream's maximised change `S`/`Sprop` is lowered to
   the change the evaluation attains (`attained` becomes a **pin**, S:5013-5017) or removed from the **order**
   (S:5010-5012). Repeat until nothing moves.
4. One axis solve = `_solve_axis` (S:2386) -> `_solve_axis_unlogged` (S:2397; memoised per `derive`, S:2454-2483) ->
   with desiderata `desiderata.enforce` -> `split` (D:193-280), else `_lexicographic_max` -> `_lexicographic_solve`
   (S:2790, 2827-2937): one persistent **HiGHS (float) model**; for each ordered variable not pinned: maximise it
   (S:2880-2885), read HiGHS's row duals, rebuild an **exact rational dual** (`L.exact_dual`, L:230-276), set the stage
   value to that dual's exact bound (S:2903-2907), fix the column at it (`changeColBounds`, S:2911), continue.
5. Rows. Every row is `expr <= 0` with `expr` an `Affine` over the variables plus a `Mono`/`Envelope` constant
   (`_LPContext.le`, S:737-742). Along an axis (or ray `weights`) the exact row is `(form, bound = -const.at(weights))`
   (`_row_entries`, S:2521-2541). Sources: `_bound_var` (S:1067-1081): for each term of a tensor's rule, `term - v <= 0`
   (`RowSource("term", v)`), and `v <= 0` (`"bound"`); stream rows (S:1628-1636); exact-unit rows (S:1532-1548);
   requirements `require_le` (S:755-762); exact minimum `M` rows (S:843-858); `mu <= 0` of mapped parameters (S:1451).
   Shares on Llama dense: 480 term, 319 bound, 35 other of 834 [EXEC]. Rule terms come from `rules.forward` /
   `rules.delta` on symbolic `Affine` inputs; a claim reading returns exponent terms (`Claim.exponent`,
   claims/core.py:405-425); the rule language's `If` / `Case` pick a branch from structure flags and `Assumptions`
   choices (semantics.py:309-321) and record the arm taken (`_record`, semantics.py:64; `rule_memo.Logs.branches`,
   rule_memo.py:205-232). `Under(S, e, over)` evaluates `e` unchanged and calls `read_under(S, over=count)`
   (semantics.py:426-432), which logs `(gradient index, S)` only if a `regimes_read` block is open and the count grows
   (claims/core.py:241-266). **No `regimes_read` is open during an LP build** (only S:6649 in `_pass` and
   provenance.py:1276-1325): the build never records which premise a row rests on.
6. Where `Stated`s are collected instead: (i) `_pass` of the evaluation at the returned rules logs the forward/change
   regimes (S:6639-6653) -> derivation-wide; (ii) `provenance.backward_regimes` re-runs each op's backward at unit scales
   and gives its regimes to the trained parameters upstream along the gradient flow (provenance.py:1359-1370) ->
   `param_stated`; (iii) op-level lists `Primitive.stated(op)` = `own_stated` (primitives/base.py:497-505), read in
   `_stated` (S:7192) and `measurable.stated` (S:3366-3368); (iv) optimizer descriptors `optimizer.assumptions_for`
   (S:3342); (v) solver decisions (order, exchange, held, fixed point: S:5099-5126, 4097, 4339-4364); (vi) the renderer
   (P:284-306).
7. Lexicographic order: `_objective_segments` (S:1870-1906): `Graph.canonical_ops`, upstream first; at an op: `Sprop`,
   `S` of a stream it starts (if ordered), then `sigma[p]` (unless zero init) and `mu[p]` (if trainable) of its
   parameter at first use, then `alpha[op]`; deferred parameters after the op that writes (S:1881-1903). It is a
   policy, audited by `_order_choices` (S:1957): probes with a tie group's orders permuted (`probe`, S:5021-5052, using
   `requested + enforced()`); an exact exchange is fixed at the midpoint and a symmetric group at its symmetric point by
   **adding rows and re-solving** (`resolved`, S:5069-5088; S:5090-5107); otherwise `order selection` is stated.
8. Disjunctions. *Stability* disjunctions are in every solve: exact minimum `M = min(left, right)` (S:843-858, created
   only when `saturate` cannot prove `x <= cap`, S:799-815), exact-unit max (S:1543), and "a held variable attains
   one of its terms" (`_held_at_terms`, S:1748-1767; chosen by `_binding_reads`, S:1725-1732, through `_proved`,
   S:817-837, capped at `MAX_PROOF_FORMS = 64`, S:866). *Desiderata* (`non_lazy` S:1624, `nondegenerate`
   S:1581, 1599; `imposed_scale` S:1516, mandatory) are built only in the desiderata build (S:4933-4936),
   pruned by `_pruned` (S:1005-1064: duplicate / implied alternative / always true / implied desideratum; trace kept
   in `Pruning`, S:232-247) and completed by `_term_splits` (S:1735-1745). The case split (`D.split`, D:211-280) solves
   the relaxation, completes it inside the selected pieces if possible (`complete`, D:291-307), else splits on a
   `lp.merged` group (D:202-208; L:192) and keeps the lexicographically largest feasible child; budget
   `MAX_CASES = 10000` LPs (D:178). Promotion: a one-alternative desideratum is a plain row (D:215).
9. Pins (`pins`, S:4876-4902): per axis: `sigma = 0` under `init_independent_of`, given / pretrained inits, `alpha` off
   its free axes, pretrained factors, and the lowered stream changes; on a joint ray: every `S`, `Sprop`, every non-
   crossed-fan `sigma` and restricted `alpha` at the linear combination of its per-axis values (S:4877-4887).
10. After the solve (all Python on solved values): `_at_returned_rules` re-evaluation (S:4367), `_check_previous_solve`
    (S:4339-4364: `frozen_reads.greatest` certifies the `Frozen` reads or states `previous-solve fixed point` on
    `built.frozen_params`), `_decide_desiderata` (S:1293), then in `derive_uncertified`: the other gradient scale's
    evaluation (S:3293-3299), init/peak step sizing (S:3300-3329, `_peak_sized_steps` S:3239), **eps sizing = the
    minimum over every gradient reading of the run** (`eps_readings`, S:3066-3108: `mono_min(readings)` S:3104; both
    gradient scales, slices, each step of the onset recurrence `onset.orders`), `EPS_BELOW_TRAINED_GRADIENT` (S:3369-
    3372), onset attainment (S:3373-3375), capture certificates (S:3379-3383).
11. Several axes: per-axis solves, then `_couplings` (S:5392): diagonal ray solves per pair (`_components`, S:5752), an
    exact parametric atlas where the support is fixed (`_cone_family`, S:5660 -> `parametric_explore.explore`,
    `atlas_envelope`), else **sampled** rays at `PIECE_STEP = 1/8` (S:5249) fitted to an `Envelope` and stated
    (`coupled rules sampled`); `_float_held` (S:5625) floats the held inits over the cone; `_sampled_readers` (S:4424,
    at most `MAX_SAMPLED_PROBES = 64` joint points, S:4421); `_verify_sampled_rules` checks a sampled rule "on the
    samples, not on every ray" (S:3921-3932).
12. Closed-form layers. `parameterize` (P:190-224) -> `_rendered` (P:227): `alpha = gauge.multiplier(r)` (P:252;
    `MultiplierFree` -> `ONE` P:45-51, `UnitInit` -> sigma P:54-61); `init_std = sigma - alpha` (P:253);
    `lr = (mu - alpha) - transform.entry(alpha + step_gradient, fans)` (calculus.py:3245-3258); `eps` from
    `alpha + eps_gradient` (calculus.py:3260-3261); `weight_decay = WEIGHT_DECAY_EQUILIBRIUM(ratio, lr)` with
    `ratio = ONE` at the default radius (calculus.py:276-296); with `training`: `sde.parameter_schedules` (sde.py:73-104:
    reads `r.mu is None`, `r.sigma is None`, the exposure, the transform's rule data, `IN_BATCH_SCORES`/
    `BATCH_COUPLED_STATISTICS in d.stated`, and `parameter_scale` only for gradient-coupled L2) adds factors to lr,
    eps, wd and gives both clocks (P:261-273). `depth_law.depth_factors` (depth_law.py:136-150) is not closed form: it
    re-solves the derivation at three depth-coherence readings (`_solution`, depth_law.py:110).

### A.2 Provenance and certificates that exist today

| Object | Where | Granularity | Ties a premise to rows / variables / fields? |
|---|---|---|---|
| `Derivation.stated` | S:392; filled at S:3377, 3877, 5117-5126, 4327, 4362, 5988 | derivation | no |
| `Derivation.param_stated` | S:395; S:3336-3364, 3863-3880, 5119-5120, 4363-4364 | parameter | by graph reachability (gradient flow; frozen params; order group), not by row |
| `Derivation.claims_read` | S:397, 2980 (`claims_computed`, claims/core.py:87) | derivation | no |
| `Derivation.decided` / `issues` / `unresolved` | S:396, 351, 523-525 | derivation (text names a parameter) | no |
| `Rule.assumes` | P:306 = schedule + `param_stated[name]` + decay + unit base | rule (parameter) | per rule, not per field |
| `Rule.qualified_by` | P:142-149 (`QUALIFYING_KINDS`, S:5705) | rule | PRODUCT_COEFFICIENTS only |
| `Rule.verification` | P:222-223 <- `V.statuses` (V:64-71) | coefficient | **identical for every coefficient**: `charged` (V:44-48) unions `d.stated`, all `param_stated`, all `Rule.assumes` |
| `rules_data._provenance` | rules_data.py:364-403; `_ablations` :211-312 | (rule, coefficient) x knob | **single-toggle re-derive** of every `Assumptions` knob; "stated_items: global (not toggleable)" (:505) |
| `rules_data._links` | rules_data.py:521-527 | rule | asserts all coefficients share one link set (raises otherwise) |
| `RowLog` | S:2264-2319 | LP row -> (op, phase, `RowSource`), rule-call records | row -> op/phase/variable; **no premise**; live only under `row_log` (one user: nondegeneracy.py:150) |
| `SolveLog` / `SC.capture` | S:2333-2344; SC:42-78 | final solve's `_solve_axis` calls | rows, order, pins, solution, desiderata |
| `rule_memo.Logs` | rule_memo.py:205-232 | recorded rule computation | claims, readings, **branches taken**, regimes (only inside a change `regimes_read`) |
| `nondegeneracy` witness paths | nondegeneracy.py:275-342 | row -> claim term (ATTAINS key) | yes, for claims; re-derives |

Solver certificates:
- In `derive`: `SolveCertificate` per lexicographic solve (rows, exact `point`, `steps = [(stage, exact dual)]`, pins;
  S:2913-2936), verified by `L.verify`; with desiderata the split's nodes are checked and dropped (D:233-250) and
  `_certify_branches` (S:2554-2655) rebuilds a `SearchCertificate` (tree of splits, leaf certificates, Farkas
  witnesses of empty leaves, `result`) for each kept solve (`_certified_searches`, S:3909-3918). Cost inside the
  derivation [EXEC]: Llama dense 0.01 s (`_certify_branches`) + 0.01 s (verify) of 4.6 s; V4.1 1.25 s + 1.41 s
  (+0.62 s exact duals, 0.47 s rational points) of 139 s; Kimi K3 4.1 s + 0.8 s of 123 s. Retained: Llama 1 search
  (1 node, 78 stage duals of support 2-11); V4.1 10 searches (4 axes of 150 stages, 6 pair rays of 83; the width
  search has 5 nodes / 3 leaves, the rest 1); K3 10 searches (231 / 120 stages; one ray with 3 nodes).
- Not in `derive`: `SC.certify` (the union problem: base rows + final desiderata + carriers, selected-piece duals,
  SC:262-296), `uniqueness.analyse` (uniqueness.py:347-400): `lex` = per stage a `Bnd(form, extra = earlier
  objectives, proof)` whose `Proof` is a tree of `leaf` duals / `empty` Farkas / `split` over a disjunction
  (SC:330-342; `Space._prove`, uniqueness.py:218-252, budget `MAX_LPS = 50000`, uniqueness.py:68), plus `bounds`, `pivots`, `gauge`,
  `tradeoffs`, `face`. Pruning certificates: `Pruning` / `pruning_witnesses` (S:232-247; SC:94-121); fixed-point
  certificate `SC.fixed_point` (SC:793); envelope rules (SC:689-727).
  Cost [EXEC `extra_*.json`]: mlp capture 0.24 s, certify 0.01 s, analyse 0.04 s. **Llama dense: capture 4.6 s (= the
  derivation), certify 1.1 s, analyse 17.6 s** (`Derivation.uniqueness()` end to end 22.2 s; attnres 16.0 s, deep 4.2 s,
  moe 3.0 s). On Llama dense all 78 `lex` proofs are single leaves (no split: the union bounds use base rows only),
  supports 2-12 rows, 250 distinct rows of 835 in total; the cumulative support along the order grows linearly
  (3, 3, 5, 7, 9, 11, ... 250). V4.1: see C.4 and the last block.
- **Basis.** `lp.py` is not an exact simplex: HiGHS in floats + exact reconstruction (`exact_dual` L:230-276: rationalised
  dual, else exact solve on its support, else on a basic sub-support via `linprog`; `rational_point` / `vertex`
  L:279-300: the rows tight within `TOL = 1e-7` solved exactly by RREF `solve_exact` L:113). No basis or tableau is
  stored or exposed (no `getBasis` call in `tensor_engine/`); the persistent model is a local of
  `_lexicographic_solve` (S:2861) and is dropped. A basis is recoverable: `highspy.Highs.getBasis()` on the same LP
  returns a valid basis [EXEC: Llama stage 0: 402 basic columns, 432 basic rows, 402 nonbasic rows of 834; 2.6 ms].
  Two cautions for I1: (a) after stage k the earlier stages are **column bounds**, so HiGHS's final basis is a basis of
  the last stage's LP with fixed columns, not a lex-optimal basis of the unpinned LP; (b) the optimum is massively
  degenerate: at the certified point of the union problem **960 of 962 rows are tight with rank 402 = n** on Llama
  dense, 59 of 63 with rank 30 on MLP-Adam [EXEC], so the tight set fixes the point but hundreds of bases tie, and
  the stage duals are far from unique (P153 (b)2 at scale).

## B. The premises

### B.1 Inventory and classes

`tools.formalization_map.stated_sites()` finds **379 stated names** in `tensor_engine/` (162 `Stated(` calls in
assumptions.py, 312 module constants in all, 71 names built by functions, 1 computed-name site `rules_data._load_stated`,
9 decided-only names) [EXEC]. Each is classified in `stated_classes.tsv` by how it acts: 91 placed by hand from their
reference sites (`stated_table.txt`; fully read only where this file cites a line), **288 AUTO** (by defining module
and the functions that reference the constant). Treat every class membership not cited here as UNVERIFIED.

| Class | n | How it acts | Natural alternative family | Derivable from the rule? |
|---|---:|---|---|---|
| R1 | 10 | selects between branches the rule (or `rules.py`) writes: `If(selector, a, b)` under an `Under`, `pick` / `broadcast_pick` (rulelang/__init__.py:421-440), `Choice` inputs (`Coherence`, `Structure`, `Beta`: `sum_gains` rules.py:239, `depth_coherence` :273, `grown_operator` :408) | finite: the other arm(s); for `Beta` an interval of the row constant | yes: `rules_data._ablations` already enumerates every `Assumptions` knob (rules_data.py:211-312) |
| R2 | 3 | single-branch `Under(S, e, over=K)`: a CLT sum over a growing count (`backward alignment` linear.py:80, `per-block grown action` linear.py:73, `tap independence` shortconv.py:77) | RHS interval [CLT, LLN] of width <= K/2 on that term; premise-free on upper-bound uses (triangle inequality) | yes when the rule exposes `over`; **all three are backward rules** (so they bound a gradient, not an LP row) |
| R3 | 30 | reading without a written alternative: `Under` without `over` (attend.py:161/166, mix.py:246/250, route.py:370, hyper_residual.py:94/131, linear.py:60, delta_rule.py:263/268), `Claim.regime` (16 claims, e.g. `norm eps dominance` x8, `random backward independence`), `OnTestedInput` (`tested-use noncancellation`, `routed sign coherence`, `update-input alignment`: rules.py:392), Python `sum_rule` / `backward` | none in code; needs a declaration. For a claim: `Claim.bounds` (127 UPPER, 10 LOWER, 26 EXACT of 1139) and `terms_kind` give the direction | no |
| OP | 81 | op-level list (`Primitive.assumes` / `own_stated` / `upstream_stated` / `post_solve_premises`): stated for every op of the kind (or variant) present, whether or not a row reads it | none (validity of the op's claim readings); many are CHECKABLE (`Stated.check`: `norm eps dominance`, `spread attention`, `bounded radial share`) | no |
| OPT | 52 | optimizer-descriptor premise (`Transform.assumes`, `assumptions_for`, rank / spectrum readings, `support_premises`): per trained parameter (S:3342-3350) | finite: the other `Structure` / rank readings (`_ablations` "structures", "update_ranks", rules_data.py:238-256) | partly (the knob is enumerated; the premise text is not tied to it) |
| GS | 30 | graph / structure-derived reading (copy sums, copies, correlated operands, tied blocks, `uniform ids`, use sums) | structural facts: none; readings with a knob (`copy_common`, `init_coherent`, `depth_tied`, `across_overlaps`): the toggled member (`_ablations` structural_items, rules_data.py:219-224, 285-298) | yes for the knobbed ones |
| IN | 16 | user declaration or trace fact (`declared P_eff`, `traced power laws along <axis>`, data laws) | none (irreducible when supplied, assumptions.py:200-210) | n/a |
| SOL | 21 | solver policy: desiderata families, order / exchange / symmetric choice, previous-solve fixed point, built shares, held inits, sampled joint rules, unchecked slices | none; discharged by a certificate (`frozen_reads.greatest`, exact atlas) or a policy statement | n/a |
| GD | 25 | Python guard / post-solve reading of solved values (eps onset, peak / init sizing, onset recurrence, crossovers, grown maps, readout coherence) | none; exact only by re-running the guard | n/a |
| SDE | 36 | `sde.schedule` premise: row-free | none; field scope = lr, eps, weight_decay, both clocks of the rule that states it | n/a |
| REN | 9 | renderer premise: `decay equilibrium`, `decay step stationarity` (P:304) -> weight_decay; `uniform terminal-risk transfer` (P:284) -> lr; `onset eps under the batch law` (P:286-287, a guard `r.grad.le(r.eps_gradient)`) -> eps; `unit base ratios`, `per-token positions`, `exchange execution arithmetic`, `unreached parameter` | none; field scope is the named field | n/a |
| CAP | 11 | capture certificates (`capture.certificates` -> `Rule.capture`, S:3379-3383) | none; beside the coefficients | n/a |
| OUT | 50 | not read by `derive_for` / `parameterize` coefficients (precision lints, first-step constants, tp/kappa, compounding, init law, seeded, cross-arch, claims-only) | - | - |
| TXT | 5 | "... beyond the sample": the `remainder` of a checkable statement (`assumptions.beside`, assumptions.py:293-300) | - | - |

Direction (asked for R-classes). A term row is `term - v <= 0`: it bounds `v` from below by the term. A premise that
*shrinks* a term's constant (CLT in place of LLN, incoherent in place of coherent) makes the row **looser**; when it
fails the true row is tighter (P153 (a) stands). The only premises that *enlarge* a term are the coherent / aligned
arms (R1) and attainment-type readings. Desideratum rows are the opposite sign (lower bounds); no conservative form.

### B.2 Which names reach the LP at all [EXEC]

`extra.py` wraps `read_under` and records each call made while a build is running, with the op and phase of the rule
call (`RowLog.op`). MLP-Adam: 12 calls, **none inside a forward or delta rule call** (all from
`unattained_gradients`, S:1443, a backward at unit scales). Llama dense: 2080 calls; inside LP-build rule calls only
two names: `norm eps dominance` (a `Claim.regime`, 86 (op, phase) sites on `norm` / `linear` ops, all channels) and
`activation alignment` (32 sites on `attend` / `contract`, count not growing there, so not even declared). Every other
`Stated` of the 51 charged on Llama dense reaches the coefficients by another road:

| Road | Llama dense names (class) | Fields it can touch |
|---|---|---|
| read in forward / delta rule calls (rows) | `norm eps dominance` (+ its TXT remainder) | LP: every sigma / mu coupled to those rows |
| op-level lists, no row link | `bounded radial share`, `product change moments`, `contraction forward moments`, `spread attention`, `head-averaged scores` (+ 2 TXT) | unknown without a declaration: stays on everything |
| backward only (R2/R3 + copy sums) | `random backward independence`, `trained ...`, `summed backward noncancellation`, `backward alignment`, `tested-use noncancellation`, `product scale coefficient`, 8 x `common part of copy sum at ...`, `use-sum noncancellation` (+TXT), `operand coordinates uncorrelated` [GUESS for the last] | `grad` -> lr, eps (wd through lr) of the parameters upstream of the reading; the guards of A.1 step 10 |
| optimizer descriptor | `conditionally Gaussian update coherence`, `attained step magnitude`, `dense gradient support` (+TXT) | mu rows (update gains) -> LP; lr / eps entry |
| solver policy / guards | `non-lazy tensors`, `nondegenerate reads`, `canonical built part`, `unit crossover constant`, `readout coherence, generic constants` | all LP fields (policy); guards |
| inputs / structure | `traced power laws along width`, `declared P_eff`, `uniform ids` | all (trace); `uniform ids`: lookup rows + exposure |
| schedule (SDE, 10) | `iso-horizon training dynamics`, `two-moment dominance`, `optimizer memory class`, `beta clock kept`, `moving-beta step bound`, `slow-memory OU limit`, `iid Gaussian innovations, frozen parameter`, `filtered step RMS`, `linear step-diffusion response`, `asserted duration exponent` | lr, eps, wd, clocks |
| renderer (REN, 3) | `uniform terminal-risk transfer` (lr), `decay step stationarity`, `decay equilibrium` (wd) | named field |

By class, charged per coefficient on Llama dense: GS 11, SDE 10, OP 6, R3 5, TXT 5, OPT 3, SOL 3, REN 3, IN 2, GD 2,
R2 1 = 51. UNVERIFIED caveat for the backward road: backward readings can feed back into the LP only through
structure-level inputs that I did not trace exhaustively: `unattained_gradients` (S:1443: reads `Claim.unattained`,
not a `Stated`), `backward_scale.budgets` / `weight_reads`, and the propagation-share fixed point
(`provenance.derive_propagation`, provenance.py:1789).

### B.3 Claims

`Derivation.claims_read` is the set of claim names any reading computed from during the derive
(`claims_computed`, claims/core.py:87-98; `Claim.exponent` / `coef` / `value` / `evaluate`), plus `parameterize`'s own
(`weight_decay_equilibrium`, `sde_*`). `V.verified` (V:51-61) charges every coefficient with every claim not in
`CREDITED = ("rule", "executor")` (V:19, 40-41) and with "`<kind> rules`" for each op kind declaring no claim.
`claims.credit.BRIDGES`: 181 records: 28 `rule`, 39 `conditional`, 21 `one-sided`, 93 `undeclared`; 0 `executor`;
1139 claims registered [EXEC]. A claim without credit puts the coefficient at "derived" (only if no `Stated` and no
issue remain: never today). How claims attach to rows: per op, `claims_used()` holds the claims its rules read
(S:1478, 1561), used only for the `unattained` flag ("per op, not per term", S:1493) and then dropped; `RowLog`
keeps the rule-call record per (op, phase) but not the claims; `claim_reads()` (claims/core.py:111) can record
`(claim, inputs)` per reading; `attainment.Symbolic` (claims/attainment.py:358) tags each claim term with a fresh axis
so a row's term can be matched to `(claim, term index)` by value: this is what `nondegeneracy._cites` does
(nondegeneracy.py:212-257). So claim -> row binding is **implemented but off the derive path**; `Stated` -> row
binding is not implemented anywhere. Charged uncredited claims per coefficient [EXEC]: mlp 14, Llama dense 39,
GDN / KDA 45, V4.1 68, K3 60.

## C. Executed numbers

Machine: 4 shared cores, <= 2 threads per run. Wall times are single runs. **Peak RSS exceeded the 5 GB request on the
three Llama runs** (5.9 / 7.5 / 7.6 GB): it is the trace at `TRACE_SEQ = 32`, reached before the derivation starts
(`rss_after_trace_mb`); the derivation adds nothing measurable. V4.1 and K3 stay at 1.1 / 1.3 GB.

### C.1 Sizes and timings (`numbers.json`; the loader paths are those of `tools/formalization_map.release_rules`, :2021-2046)

| Model (Adam) | ops / params | trace s | derive s | peak RSS | `_solve` | `_solve_axis` (probes) | lex solves / stages | LP time s | final LP rows x vars | stages | disj groups / alts | max pins | axes + rays |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| mlp() (fixture) | 8 / 6 | 0.04 | 1.24* | 0.26 GB | 9 | 9 (0) | 2 / 18 | 1.07* | 52 x 30 | 9 | 0 / 0 | 0 | 1 + 0 |
| grid `deep` | 21 / 13 | 0.3 | 1.12 | 0.28 GB | 12 | 49 (12) | 17 / 321 | 0.25 | 284 x 132 | 29 / 28 / 15 | 14 / 28 | 14 | 2 + 1 |
| grid `moe` | 17 / 10 | 0.1 | 4.60 | 0.33 GB | 21 | 153 (54) | 65 / 620 | 0.45 | 191 x 82 | 20 / 10 | 3 / 6 | 10 | 3 + 29 |
| grid `attnres` | 43 / 28 | 0.1 | 2.43 | 0.29 GB | 12 | 61 (24) | 29 / 900 | 0.60 | 689 x 281 | 53 / 51 / 28 | 26 / 52 | 35 | 2 + 1 |
| Llama dense | 107 / 39 | 22.2 | 4.57 | 5.88 GB | 9 | 33 (24) | 14 / 180 | 0.21 | 834 x 402 | 78 | 5 / 10 | 68 | 1 + 0 |
| Llama GDN | 137 / 60 | 21.9 | 5.95 | 7.52 GB | 9 | 63 (54) | 29 / 294 | 0.50 | 1189 x 534 | 120 | 5 / 10 | 110 | 1 + 0 |
| Llama KDA | 143 / 63 | 20.1 | 5.95 | 7.58 GB | 9 | 69 (60) | 32 / 312 | 0.49 | 1234 x 558 | 126 | 5 / 10 | 116 | 1 + 0 |
| DeepSeek-V4.1 | 281 / 83 | 7.9 | **138.8** | 1.07 GB | 20 | 648 (432) | 276 / 8602 | 34.2 | 5748 x 2039 | 150 (axis), 83 (ray) | 22 / 44 | 165 | 4 + 6 |
| Kimi K3 | 289 / 120 | 7.3 | **122.9** | 1.34 GB | 16 | 1008 (912) | 265 / 7503 | 42.0 | 7282 x 2638 | 231 (axis), 120 (ray) | 107 / 214 | 216 | 4 + 6 |

\* includes the first HiGHS / scipy import (1.06 s). "disj groups / alts": the stability disjunctions passed to the
final solves (no desideratum was passed, section 0.2). The union problem that `certify` builds is larger: MLP 54 base
rows + 9 disjunctions (26 alternatives); Llama dense 835 base + 127 disjunctions (457 alternatives) [EXEC].
Per final-size lexicographic solve: Llama dense ~0.08 s (78 LPs), GDN / KDA ~0.15 s, V4.1 ~0.8 s mean (max 2.8 s),
K3 ~1.2 s. LP time is 5 % (Llama) to 25-34 % (V4.1, K3) of a derivation; the rest is rule evaluation, builds
(`_build_rows`: 8-23 per derive), exact evaluations (`_evaluated`: 10 on Llama, 51 on V4.1) and the onset / eps
recurrences. Max pins are the probes' (V4.1: the slice solves'); final axis solves have 0 pins, V4.1 / K3 pair rays
pin 67 / 111 sigmas. Pruning of the desiderata (before -> after
alternatives): mlp 28 -> 20, Llama dense 448 -> 437 (123 -> 122 desiderata), GDN 735 -> 660, KDA 756 -> 690,
V4.1 870 -> 716, K3 2014 -> 1682. V4.1 and K3: `previous-solve fixed point` is stated (in their charged lists);
V4.1 has 2 coupled rules "certified on the cone" (`mu[*.moe.body.w_down]`) and 4 unresolved issues; K3 17 issues and
4 envelopes; the three Llamas: fixed point certified (`SolveLog.fixed_point` set, name absent), no issue, no envelope.

### C.2 What is charged today, per coefficient

| Model | coefficients (by field) | `verification.counts` | `Stated` names / coeff | uncredited claims / coeff | issues / coeff | name-reads | `d.stated` | `param_stated` (distinct; per param) | sum of `Rule.assumes` |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| mlp | 39 (6 mult, 3 init, 6 lr, 6 eps, 6 wd, 6+6 clocks) | 39 stated | 17 | 14 | 0 | 663 | 15 | 11; 4-11 | 59 |
| `deep` / `moe` / `attnres` | 91 / 70 / 191 | all stated | 42 / 46 / 49 | 31 / 28 / 34 | 0 / 0 / 5 | 3822 / 3220 / 9359 | 40 / 44 / 47 | 25 / 30 / 31 | 228 / 177 / 539 |
| Llama dense | 273 (39 x 7) | 273 stated | 51 | 39 | 0 | 13 923 | 38 | 18; 8-17 | 1057 |
| Llama GDN | 420 (60 x 7) | 420 stated | 54 | 45 | 0 | 22 680 | 41 | 18; 8-17 | 1598 |
| Llama KDA | 441 (63 x 7) | 441 stated | 57 | 45 | 0 | 25 137 | 43 | 19; 8-17 | 1689 |
| DeepSeek-V4.1 | 565 (83 x 6 + 67 init) | 565 stated | 109 | 68 | 4 | 61 585 | 95 | 43; 11-30 | 3113 |
| Kimi K3 | 831 (120 x 6 + 111 init) | 831 stated | 91 | 60 | 17 | 75 621 | 77 | 38; 10-26 | 4216 |

Every level is "stated" on every model (0 proved, 0 derived, 0 conformance-failed, 0 undetermined before
`verification.failed`). All multipliers are the literal `1` under `MultiplierFree` (39 / 60 / 63 / 83 / 120).
What the existing per-rule lists would already give on Llama dense (`extra_llama_dense.json`; arithmetic on shipped
data, **not a soundness claim**): charging each coefficient with its own `Rule.assumes` only: 7399 name-reads
(lists of 21-30 names instead of 51); adding the 20 derivation-only names nobody's `param_stated` holds: 12 859;
with the class field scopes of B.2 on top (SDE / REN off multiplier and init; clocks keep SDE / GS / IN only): 9877.
(The 20 names are listed in `extra_llama_dense.json`: 8 copy-sum sites, 3 SOL, 5 OP/GS forward moments, 2 GD, 1 IN,
1 TXT.) Frequency in `Rule.assumes` over the 39 rules: 15 names on all 39 (10 SDE, 3 REN, 2 OPT), 8 on
38, `backward alignment` / `product scale coefficient` 36, `use-sum noncancellation` 34, `bounded radial share` 9,
`uniform ids` 1: the existing per-parameter lists barely discriminate, because the backward cone of the head covers
almost every parameter.

### C.3 Degeneracy and supports on the certified union problem [EXEC]

| | rows (base + carriers) | n | tight at x* | rank | selected-piece dual supports | rows used by selected duals (carrier rows) | union-valid `lex` supports | distinct rows in `lex` | determined / pivots (= gauge) |
|---|---|---:|---:|---:|---|---|---|---:|---|
| MLP-Adam | 63 (54 + 9) | 30 | 59 | 30 | 2,2,2,5,5,2,5,8,2 | 21 (3) | 3,2,2,5,4,2,4,7,2 | 24 | 5 / 2 |
| Llama dense | 962 (835 + 127) | 402 | 960 | 402 | 2-11 | 211 (16) | 2-12, all single leaves | 250 | 20 / 17 |

Consequences: (i) prefix replay (P153 fast path) charges stage k with the cumulative `lex` support: 26 rows by stage
11 and 250 by the last on Llama dense, so only the first handful of objectives get short lists; (ii) 16 selected-piece
dual rows are carriers: `Certificate.steps` is not union-valid on Llama either; (iii) 64 of the 835 base rows are `Frozen`.

### C.4 Certificates on a release derivation: cost

- Selected-piece certificates: free, in `Derivation.certificates` (0.1). Union-valid duals + uniqueness through
  `capture`: Llama dense 1.1 s + 17.6 s after a 4.6 s derivation; on V4.1 `SC.capture` **raises**. Union-valid stage
  duals from `Derivation.certificates`: 0.25 s (Llama dense), 20.7 s for the ten V4.1 solves (section F).
- Exact per-alternative re-derivation (P153 item 5 / `rules_data._provenance` style): one derivation per alternative:
  Llama 4.6-6.0 s each (51-57 names -> ~5 min if each name had one alternative), V4.1 139 s each (109 names -> ~4.2 h),
  K3 123 s each (91 names -> ~3.1 h). Re-solving **only the final LPs** with a changed RHS is 0.08-0.15 s (Llama) and
  ~0.8-1.2 s per axis / ray (V4.1: 10 solves, ~10 s per alternative) but skips the fixed points, guards and
  re-evaluation, so it is an oracle for the RHS-box model only (section E).

## D. R11D / P350-P361 crossed with the classes

Columns: verdict as refereed (REMOVABLE / DERIVABLE / CHECKABLE / BOUNDED / STAYS; "a / b" = split by sub-case);
"R11D reads" = the report's own name-read count (its convention: both optimizers); "here" = release derivations of
this checkout (Adam) that charge the name (D dense, G GDN, K KDA, V V4.1, Ki K3; xN = N instances) and the resulting
name-reads (instances x coefficients; evidence [EXEC]); class from B.1 (AUTO unless listed READ in the tsv).
"Could leave" is a **[GUESS]** unless marked: it is what the class's road (B.2) allows, not a proved support.

| Prompt | Name | Verdict | R11D reads | Here (name-reads) | Class | Fields it could leave under a sound per-coefficient narrowing |
|---|---|---|---|---|---|---|
| P353 | `common part of copy sum at <site>` | REMOVABLE at a fixed count; STAYS at a growing count | 3780 executed + 3486 predicted | D x8, G x2, K x2, V x9 (8991) | GS | all of them at fixed-count sites [EXEC by R11D: 0 fields move]; else backward road: multiplier, init, clocks |
| P353 | `bitwise copies` / `copy deviation` | DERIVABLE (views) / STAYS; STAYS | - | V (565 each) | GS | unknown (feeds `copies` deviations -> V variables in the LP, S:1819-1837) |
| P353 | `exact cancellation` / `exact zero products` | CHECKABLE / STAYS | 0 | V (565) / - | GD | init, multiplier, clocks [GUESS: onset guard on steps] |
| P352 | `previous-solve fixed point` | DERIVABLE per solve (certificate) / STAYS on V4.1 | - | V, Ki (1396) | SOL | nothing beyond today's per-parameter list (`built.frozen_params`, S:4363); sigma / mu of parameters outside every frozen row's cone need the LP argument |
| P352 | `per-block grown action` | BOUNDED (upper) / STAYS (two-sided) | - | V, Ki (1396) | R2 | backward road: multiplier, init, clocks; lr / eps of parameters not upstream |
| P352 | `one-sided gradient coefficients` | BOUNDED (relabel) | 1162 | V (565) | GD | init, multiplier, clocks (it qualifies gradients) |
| P352 | `multiplier scale bounds` | DERIVABLE (certified scalars) / STAYS (learned) | - | V, Ki (1396) | OP | none without a declaration |
| P352 | `grown update operator: sign` / `: decay` / `: retraction` | DERIVABLE at bounded positions / STAYS / STAYS | exporter miscount; 1330 for decay | V, Ki (1396 each) / - | R1 / GD | none (they size the grown map's rows) |
| P350 | `uncorrelated selected members`, `spread routing weights`, `aligned members` | DERIVABLE (init) or BOUNDED (upper) / CHECKABLE / STAYS trained | 0 | V, Ki (1396 each) | R3 | none shown; forward rows of the route |
| P350 | `uncorrelated members' own changes`, `selected-mean centering`, `aligned routed product` | STAYS; CHECKABLE / STAYS; BOUNDED (5 golden) | 0 | V, Ki (1396) / - | OP | none |
| P351 | `route margin`, `two-scale selection`, `resonant base constants` | STAYS | 0 of 1162 | V, Ki (1396 each) | OP | none; `route margin`'s exponent is normal-changing (E.1) |
| P351 | `selection fixed over a step`, `rare threshold straddles`, `unsplit routed update` | CHECKABLE / STAYS; STAYS; BOUNDED (upper) | 0 | V (565) / V / - | OP | "maximality only" names: off every field **iff** the status is split into stable vs maximal (I5); not otherwise |
| P354 | `positive sinkhorn epsilon transfer`, `finite Sinkhorn mixing with eps` | DERIVABLE (K >= 2, fixed n) | 1162 + 1162 conditional | V (565 each) | OP | whole name (a proof), not a field scope |
| P354 | `bounded sinkhorn logits`, `Sinkhorn leakage over depth`, `stream consensus`, `mixing independent of the writes` | CHECKABLE / STAYS (splits) | 0 | V (565 each) | OP / R3 | none |
| P355 | `slice maximality unchecked`, `row-block step unchecked` | DERIVABLE after a capability | <= 1162 each, conditional | V (565 each) | SOL | none (policy); candidates for the "maximal" half of I5 |
| P355 | `row-block spectra comparable`, `balanced_flat_spectrum`, `built shares bounded`, `coupled rules sampled` | splits (DERIVABLE NS5 / BOUNDED / STAYS) | <= 581 each, conditional | not charged here under Adam | OPT / SOL | `coupled rules sampled`: only the sampled rules' owners (`Verdict.owners`, assumptions.py:470-475; already per parameter) |
| P356 | `contraction forward product law`, `input-proportional consumer update`, `contracted concat axis` | DERIVABLE (one fresh side / unnecessary on V4.1) | 1162 each iff the V4.1 enumeration | V (565 each) | OP | whole name on success |
| P356 | `orthogonal mixed terms`, `spread pooling` | DERIVABLE (indexer, fixed block) / STAYS | 0 net | V (565 each) | R3 | none |
| P357 | capture names (`depth residual-support share`, `depth cone geometry`, `dictionary frame gap`), `uncertified input capture` | CHECKABLE / STAYS | 0 | not charged | CAP / OPT | already beside the coefficients (`Rule.capture`) |
| P357 | `traced power laws along <axis>` | CHECKABLE | 0 | D, G, K, V x3, Ki x3 (5322) | IN | none (every exponent is along a traced axis) |
| P358 | `score remainder`, `Gaussian score moment regime`, `a shared input's Gram across positions` (DERIVABLE, fixed vocab); `key-count score rate`, `aligned head change`, `coherent averages` (STAYS); `values-gradient independence` (CHECKABLE / STAYS) | as listed | 0 release (25 golden) | only `key-count score rate`: Ki (831) | OP / GS / R1 / R3 | `values-gradient independence` is a backward `Under`: backward road |
| P359 | `broadcast gradient mean at <site>` (7), `update-input alignment` (BOUNDED); `random forward independence`, `vanishing Z-dot`, `own-row readout` (DERIVABLE fresh / STAYS); `value-change coherence` (STAYS) | as listed | 0 release (73 golden) | not charged | GS / R3 / OP / R1 | the two BOUNDED ones: backward road |
| P360 | `sgd sized by its largest gradient`, `step sized at the init gradient` (STAYS); `use positions`, `fixed norm group entries`, `streams (not) read at their start's change` (DERIVABLE) | as listed | 0 release | not charged (Adam) | GD / GS / OP / SOL | the two step-sizing names: init, multiplier (they qualify lr) |
| P361 | `normalised-stream transport`, `pretrained weights as sources` (STAYS); `writes mean zero over depth` (DERIVABLE by flip / STAYS); `exchange execution arithmetic` (REMOVABLE to an execution scope) | as listed | 0 release (10 golden) | not charged | R3 / GS / REN | `exchange execution arithmetic`: every coefficient field (it is about fp execution) |

Observations.
- The removable copy-sum names are still listed at this checkout: Llama dense 8 fixed-count sites (2184 name-reads),
  GDN 2 (840), KDA 2 (882): 3906 under Adam alone [EXEC].
- 42 / 51 / 54 of the names charged on Llama dense / GDN / KDA, 65 on V4.1 and 74 on K3 are **not covered by any R11D
  verdict** (`dtable.py` output): chiefly the 10 SDE + 3 REN names, the optimizer-descriptor names, the backward
  regimes, `norm eps dominance`, `non-lazy tensors`, `nondegenerate reads`, `declared P_eff`, `uniform ids`. R11D
  cannot move a release coefficient even with a perfect narrowing; the uncovered names decide the levels.
- What is evidence: classes with READ sites; the road table of B.2 for Llama dense (instrumented); sde.py:73-104; the
  renderer lines. What is a guess: every "could leave" cell for a V4.1 / K3 name (their builds were not instrumented
  for `read_under`), and any field scope for an OP name (the code lists them per op kind with no link to a reading).
- Field order facts usable without an LP argument (all [READ]): multiplier under `MultiplierFree` reads nothing
  (P:45-51); init_std reads sigma and alpha only (P:253); clocks read no sigma / mu value (sde.py:73-104); wd at the
  default radius reads lr only (calculus.py:288-296); lr reads mu, alpha, the sizing gradient; eps reads alpha and
  `eps_gradient` (a min over the run). So a premise that acts only on gradients cannot reach init or clocks; a premise
  that acts only on the schedule cannot reach multiplier or init; nothing else follows from the renderer alone.
  A forward-row premise can be shed by a field only through the LP argument (earlier stages under weakening via the
  prefix of union-valid duals; later stages only with a certificate over the declared box), and by init / multiplier /
  clocks never through the gradient road (they do not read it).

## E. What breaks an RHS-box / fixed-normal model of alternatives

1. **Normal-changing parameters.** `SWAPPED = Saturate(Times(Sub(STEP, RANKING), Str("route_margin_exponent")), ONE_)`
   (primitives/route.py:361; `Times`, rulelang/__init__.py:75-77): beta multiplies an expression in LP variables.
   `rules_data._ablations` skips it for that reason (rules_data.py:234: "has no vocabulary"). On every graph with a
   `route` op (V4.1: 2, K3: 4). I found no other `Times(` on a variable expression in `primitives/` [grep]; UNVERIFIED
   for Python-side rules that scale an `Affine`.
2. **Row structure depends on row constants.** `nonpositive` reads `const.le(ONE)` (S:993-1002); it decides
   (a) whether `saturate` returns `x` or introduces an exact minimum `M` plus a stability disjunction (S:799-815,
   `_proof` S:676-686), (b) which held reads become case splits (`_binding_reads` -> `_proved`, S:1725-1732, 817-837),
   (c) what `_pruned` drops (S:1005-1064). A premise that moves a constant across such a comparison changes the set of
   rows, variables and disjunctions, not an RHS. `_proved` also has a budget (`MAX_PROOF_FORMS = 64`, S:866): past it
   the read is "held" (one more case split), recorded in `capped`.
3. **`Frozen` rows and the outer fixed points.** Rows built from the previous solve's scales (`sound` / `_known_reads`,
   S:764-784; `Frozen`, S:226; 64 of 835 base rows on Llama dense) change their constants when any earlier solve's
   forward scale moves; `_derive_with` iterates to a fixed point (S:4263-4334) that is certified only by
   `frozen_reads.greatest` (S:4339-4364; not on V4.1 / K3 here). Same for the built shares (`_derived_propagation`,
   S:6102), `grown_starts`, which streams are ordered, and the trained stream reads.
4. **The order and the pins are functions of an evaluated solution.** `solved()` removes a stream variable from the
   order (S:5010-5012) and pins `S` / `Sprop` at the attained change (S:5013-5017); `_order_choices` adds midpoint /
   symmetric rows and re-solves (S:5069-5107). A box that moves an attained stream change changes pins of later
   rounds: "affine pins" holds only within one round.
5. **All-or-nothing desiderata as a guard.** Mode per axis depends on `violated(evaluated solution)` (S:4999-5007); an
   enforced solve that fails with `CaseSplitLimitError`, `Infeasible` or `Unbounded` falls back to the order's solve
   (S:4960-4977), and one that still violates is "rejected" (S:5007). P166 (b)'s nesting counterexample applies to
   every axis that is not provably in one mode over the whole box. On today's release derivations no desideratum binds
   (0.2): they act as a pure check, and an alternative world in which the check fails enters a different LP.
6. **Unbounded-leaf policy.** `D.split` re-raises `Unbounded` from a child with no choices left (D:255-257), which
   escapes the whole split even when that leaf loses lexicographically (the search over children catches only
   `Infeasible`, D:273-274); `_certify_branches` has the same shape (S:2589-2591, 2611-2616: `certify` on a child
   raises through). P305 (c) stands at this checkout [READ]; not executed. On all nine runs no `_solve_axis` call
   raised (`axis_calls_by_out == {"ok": ...}`) [EXEC]; an `Unbounded` handled inside a split would not show there.
7. **Budgets that change the answer path.** `MAX_CASES` (D:178), `MAX_ORDERS = 24` (S:1910), `MAX_SAMPLED_PROBES = 64`
   (S:4421), `MAX_LPS` (uniqueness.py:68), `exponents.MAX_MONOMIALS = 32` (`ScaleTooComplex`: "not evaluated", S:5417).
8. **Sampled envelopes.** On several axes the returned rule can be an `Envelope` fitted to ray samples (`_couplings`,
   S:5392; `PIECE_STEP`, S:5249) and authenticated on the samples only (S:3921-3932); an `Envelope` row constant is
   read at the ray (`const.at(weights)`, S:2526-2528), so along a ray family the RHS is itself piecewise linear in the
   ray. V4.1: 2 envelopes, K3: 4, moe: 1 [EXEC].
9. **Guards on solved values after the LP.** eps = min over the run's gradient readings (S:3104), or `None` -> stated
   (S:3099-3102); init- vs training-scale gradient comparisons (`above_somewhere`, S:3319-3321); peak sizing
   (S:3239-3269); `ONSET_EPS_SCHEDULE` (P:286-287); `refusal` (P:165-187) turns an unsettled derivation into no rule at
   all. These are piecewise in the solved exponents (min / comparison), exact, and outside any RHS box of one LP.
10. **Degeneracy** (C.3): with 960 of 962 rows tight, a basis-stability region (I1) is a thin cone unless the basis is
    chosen for the box; and stage duals are not unique, so "support" depends on which dual is picked (the engine picks
    HiGHS's, repaired by `exact_dual`).
11. **HiGHS in the loop.** Stage values are exact bounds of an exact dual (S:2896-2907) and the point is exactly
    verified when certifying, but which dual / which split order is taken follows float pivoting and `TOL = 1e-7`
    comparisons (L:16; D:188-190 `_holds` at 1e-9): reproducible on one machine, not a function of the LP alone.
12. **`SolveLog` is not the final solve on graphs with sliced parameters** (V4.1: last block): anything that reads
    rows through `solve_log` / `SC.capture` must be checked against `Derivation.certificates`.
13. **Memoisation hides occurrences.** Builds and rule calls are memoised per `derive` (`_built`, S:1773-1792;
    `rule_memo`), a hit replays claims and branches but replays regimes only inside a change `regimes_read`
    (rule_memo.py:205-232); occurrence binding added to `RowLog` must survive `Logs.replay`.

## F. V4.1: capturing union-valid stage duals (C.4)

Two attempts [EXEC]; raw in `log_capture_fails_v41.txt`, `lexonly2_v41.json`, `lexonly2_llama_dense.json`.

1. **The shipped path fails on V4.1.** `solver_certificates.capture(lambda: derive_for(graph, ADAM))` ran the whole
   derivation (~2.5 min), then raised `ValueError: cannot capture final desiderata: variables absent from solver call:
   Dshared[dec.0.attn.hc.fn.weight], ...` (SC:66-73). So `SC.certify`, `uniqueness.analyse` and
   `Derivation.uniqueness()` (uniqueness.py:579-582) cannot run on V4.1 today. Cause [GUESS, consistent with the log]:
   `SolveLog.final` stays true after the final `_solve` (S:4838-4846), so later `_solve_axis` calls on the split graph
   (`maxima_alone`, S:5194: 5871 x 2097, one stage, 165 pins) are appended (S:2390-2393). Llama captures fine.
2. **Union-valid stage duals straight from `Derivation.certificates`** (`lexonly2.py`: for each retained
   `SearchCertificate`, a `uniqueness.Space` over its base rows and stability disjunctions at the returned point, then
   `Space.prove(e_t, earlier objectives)` per stage; exact duals, each checked by `_bound_problems`). This certifies
   the problem the engine solved (rows + stability disjunctions), not the desiderata-augmented one.

| | derive s | solves | LPs | proof time | proofs with a split | support min / median / max | distinct rows used | tight rows at x* | cumulative support at 0 / 25 / 50 / 75 / 100 % of the order |
|---|---:|---|---:|---:|---:|---|---|---|---|
| Llama dense | 3.5 | 1 x 78 stages | 78 | 0.25 s | 0 | 2 / 7 / 12 | 258 of 834 | 833 of 834 (n = 402) | 8 / 71 / 129 / 192 / 258 |
| V4.1, 4 axis solves | 119.5 | 4 x 150 stages | 150-152 each | 2.7-3.0 s each | 1 (width) | 1 / 4 / 23-40 | 492-560 of 5748 | 5581-5744 of 5748 (n = 2039) | 3 / 125-139 / 249-273 / 381-415 / 492-560 |
| V4.1, 6 pair rays | (same) | 6 x 83 stages, 67 sigma pins | 83 each | 1.5-1.7 s each | 0 | 1 / 4 / 23-24 | 314-344 of 5748 | 5468-5707 of 5748 | 4 / 85-97 / 164-174 / 251-258 / 314-344 |

Total on V4.1: **20.7 s for all ten solves (1163 LPs) after a 120-139 s derivation**, peak RSS 1.07 GB. A full set of
union-valid, RHS-independent stage duals for a release derivation therefore costs 7 % (Llama) to 15-17 % (V4.1) extra
and no new derivation, provided it is taken from `Derivation.certificates` and not from `capture`. The supports are
small (median 4-7 rows) but the prefix closure is not: half-way down the order a stage's prefix already uses ~130
(Llama) or ~250 (V4.1) rows.
