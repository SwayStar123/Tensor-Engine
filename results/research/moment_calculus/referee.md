# Referee: moment calculus RESULT.md (cold; did not read design_*/adversary_*)

## Verdict: ACCEPT WITH FIXES

The headline (two small calculi, not one moment calculus) is supported by the census and by both prototypes. The census counts, kind table, procedure counts, axiom audits and the engine-read constants reproduce. The Lean linkage is real, with caveats below. The staged plan's net-size claim is arithmetically inconsistent with its own table, and some counts do not agree internally.

## MUST-FIX

1. **Net Lean arithmetic contradicts itself.** §1.5 says "≈−300 to −500 Lean lines net". §7 says "+≈920 added against ≈600–800 deleted (CONJECTURE)", which is net +120 to +320 (growth). The itemised deletions in §7 sum to far less than 600–800: 20 roots 252→207 (≈45), `sum_lower` 13, the other 7 E2 helpers ≈110, E1 ≈185, ≈10 claim lines, i.e. ≈360 before S2. §1.4 rejects designs A and B for "net Lean growth with no consumer", yet the plan's own table is net growth with 4 consumers (§8.6). Fix: restate §1.5 from the §7 numbers, label the sign as CONJECTURE, and apply the same criterion to the recommendation as to the rejected designs. S3 has to be justified on soundness / single-source (E3), not on size.
2. **Prototype 1 counts disagree.** §1.3 says "10 theorems: 8 claim conjuncts across 6 claims (+1 out-of-claim)", which is 9, not 10. From `MomentInstances.lean` there are 10 theorems: relu, abs, leaky, shift (2 conjuncts in 1 theorem), backward_lower relu, gaussian_abs, step_atoms ×3, and one out-of-claim `gaussian_max_zero`. That is 7 claims (act_relu_forward, act_abs_forward, act_leaky_relu_forward, shift_gaussian_moments, act_backward_lower, act_homogeneous_mean, step_gaussian_atoms) and 10 claim conjuncts across 9 in-claim theorems. State the coverage per claim, since each is partial (act_backward_lower: 1 of 9 conjuncts; act_homogeneous_mean: 1 of 4).
3. **E1 overstates duplication.** Two of the cited "re-proofs" are one-line wrappers: `Rates/Gaussian.lean:62` is `:= gaussAvg_sq v`, and `Soundness/Rates.lean:25` is `by simpa using ActLower.integral_sq_gauss 1` (also not at the line cited in a Proofs path; it is `formal/TensorEngine/Soundness/Rates.lean`). Re-measure the "≈185 lines" excluding aliases, or say how it was spans-summed. I could not reproduce it.

## SHOULD-FIX

4. **Recurrence spans do not reproduce.** The four TSVs have different line-count columns (`proof_lines`, `identity_thm_lines`, `proof_lines_all_parts`, `identity_proof_lines`). Summing the one per file gives YES 1713 / PART 2075 / NO 9283, against RESULT's 1661 / 1990 / 9081. Say which column is used and fix the numbers or the method.
5. **Linkage examples are weaker than "typed as the claim" suggests.** For act_backward_lower, act_homogeneous_mean and step_gaussian_atoms the check is `example (h : claim) : stmt := h.2.1` (`MomentInstances.lean:119,~150,~176`). It shows the proved statement is defeq to a conjunct, which is sufficient for text identity, but the claims are not re-proved in full. Only the shift claim is a full `theorem … : shift_gaussian_moments_identity`. §5 should say "conjunct-typed", not "instances are the Generated text" without qualification. No hidden weakening found: the v ≠ 0 hypotheses are in the Generated statements (`StepConstants.lean:15,17`, `ActLower.lean:57`, `ShiftExp.lean:25`). `gaussian_abs` proves the stronger no-v≠0 form.
6. **Use counts are off by one in places.** `grep -rnw` gives `gaussian_relu_sq` 22 (20 is plausible after removing the def and a comment), `weighted_mean_plus_noise_uncorr` 14 (RESULT 13), `integral_sq_sum` 11, `second_moment_random_weights` 8 (RESULT 7), `sum_lower` 4 (RESULT 3), `linear_init_forward_pairwise` 6 (RESULT 5), `indepFun_pair_products` 7 (RESULT 6). `integral_sq_gaussianReal_zero` is 56 including its definition. State "uses excluding the definition" consistently.
7. **E3 citation.** `constants.py:138` is the `claim.value("second_moment")` line inside `claimed_second_moment` (defined at :130). Cite :130–138. `test_claims_gaussian.py` has 7 `def test` and 8 parametrised cases, 1 s per measure.md:85. RESULT's "8 tests" is the parametrised count; say so.
8. **Prototype 2 build was not re-run by the lead.** §5 says "PROVED" for prototype 2 on the agent's log plus grep. I confirmed 30 lines, all `[propext, Classical.choice, Quot.sound]`, with no sorry or native_decide in either prototype's sources or logs. Still, the log's 30 axiom lines are only the 9 Gram theorems plus the 20 instances plus 1 (the listed 20 names are all `theorem X : X_identity` in `Instances.lean`). Say "agent-built, lead grep-audited".
9. **Plan consumer gap.** S3 says the 4 claims' constants "regenerate from the core value", but the engine reads Python `Fraction` constants through `claim.value`. The plan does not say what data the activation supplies (a Term spec, new per-activation data) or which tests cover the new Python binding (+≈40 lines). Under "proofs replace tests" a boundary differential test is still due. Add it.
10. **Census scope is partly circular.** The "mostly not moments" finding rests on classifying A1/R1/S1 (≈823 claims) as NO because they belong to sibling swarms. That is legitimate, but §1.1 should say 248/1421 is "within the moment swarm's scope", not an absolute property of the corpus.

## Checks that passed (commands)

- Census totals: 1421 rows over the 4 TSVs, 1421 unique names. Kind × decidability table matches exactly (A1 561 [0,0,561] … G3 7 [4,3,0]); totals 114 YES / 134 PART / 1173 NO; Gaussian-by-kind 19+35+7+14+42 = 117 ✓.
- Procedure counts DISTFREE-SOS 111 / WICK 41 / POINTWISE-RCF 36 / QUAD 18 / HALFLINE 14 / STEIN 9 / PAIRKERNEL 8 / other 11 (10 none + 1 GAUSSLAW) ✓.
- `wc -l`: Moment.lean 113, Proofs/Moment.lean 415, MomentInstances 186, MomentAxioms 18; Gram 196, Instances 250, Axioms 33 ✓.
- Prototype 1 log: "Build completed successfully (3216 jobs)", 14 axiom lines all the three standard axioms ✓. `sound`'s statement at `Proofs/Moment.lean:399` equals §3.1 (`v ≠ 0 ∨ t.norm.mid = true`). The v = 0 case goes through `gaussianReal_zero_var` + `integral_dirac`, a sound use of the guard.
- Prototype 2 instances are `theorem X : X_identity` for the 20 listed names (`Instances.lean:23–242`) ✓.
- E1/E2 file:line citations resolve to the named lemmas except those in MUST-FIX 3. The 4 engine-read constants match `measure.md` §1 and `constants.py`.
- `softmax_moments.py` has no core call (the only "core" hits are docstring/comment text) ✓.

## CLAUDE.md principles

- Theory-only and no special cases: respected. The decider is per-primitive data (a Term), and Gram is a generic library.
- Verified core single source: S3 respects it (no Python twin). Gram is a Lean library, not core, and is honestly labelled so.
- Proofs replace tests: S3 deletes only the 4 constants' cross-checks, labelled CONJECTURE. Acceptable, but see item 9.
- Lean-lean docs: RESULT.md is long; §2 and §6 could be shortened.
- Nothing claimed PROVED that is only CONJECTURE, except the unlabelled net-size claim in §1.5 (MUST-FIX 1).

## Sample of 15 rows (random.seed(7), the 4 TSVs concatenated in order)

I read the claims' Lean text only for the 3 non-trivial rows (marked *). The other 12 are A1/S1/R1/P1 whose names and areas make NO plain from the TSV reason.

| # | file | claim | KIND / DECIDABLE | judgment |
|---|---|---|---|---|
| 1 | 2 | obl_gain_step | S1 NO | agree |
| 2 | 1 | damping_floor_limit | A1 NO | agree |
| 3 | 3 | residual_init_limit | A1 NO | agree |
| 4 | 4 | gaussian_empirical_complete | A1 NO | agree |
| 5 | 1 | trained_in_probability | A1 NO | agree |
| 6 | 1 | netsor_bplike_plus_master_as | A1 NO | agree |
| 7 | 4 | act_lipschitz | P1 PART POINTWISE-RCF * | agree (piecewise-linear conjuncts decidable, tanh/gelu not) |
| 8 | 1 | network_layer_clt | A1 NO | agree |
| 9 | 3 | rotated_damping | P1 NO | agree (rank-one algebra, no expectation) |
| 10 | 4 | attention_step2_general_closed_form | P1 PART POINTWISE-RCF * | borderline: PART credit rests on symbolic sums over S; "pointwise RCF" is not a decider for symbolic index sets |
| 11 | 1 | pooled_base_lower | P1 NO | agree |
| 12 | 3 | tp4b_fixes_before_active | A1 NO | agree |
| 13 | 2 | mlp_pair_rate | A1 NO | agree |
| 14 | 1 | training_adam_relu_limit_horizon | A1 NO | agree |
| 15 | 1 | transformer_own_executed | R1 NO | agree |

Agreement 14/15 (one borderline). The sample is dominated by easy A1 NO rows (about 8 of 15), so it does not stress the YES/PART boundary. A targeted sample of the 248 YES/PART rows would be the better audit; I did not do one.
