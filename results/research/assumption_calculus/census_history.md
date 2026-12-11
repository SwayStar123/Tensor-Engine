# Census: history of premise mis-statement findings (master c2b094b52a, read-only)

Method. QUOTED = from a commit subject/body or a repo line I read; PROVED = argued in this text; CONJECTURE = inference.
Sources: `git log --grep` (subject and body, -i) on 2,010 commits (897 in Oct, 938 in Nov, 118 in Dec 2026),
results/HANDOFF.md (1,886 lines), docs/findings_log.md headings. The sample is NOT exhaustive: it is what the grep terms
and the 2026-11-13 retro-review batch (HANDOFF.md:165-198) surface. Many premise fixes ride inside train/merge commits with
unrelated subjects and are invisible here (CONJECTURE: true total is 1.5-3x). The Nov count is inflated by the
retro-review batch (14 rows). "Found by": T = test/golden/CI red, F = standing fuzzer or measurement, R = reviewer, audit,
referee or formalization pass (no failing test existed). Dates for HANDOFF-only rows are the enclosing section header.
Under-statement in the fuzzer sense (derived exponent too small) is counted only where the cause was a silent premise;
rule/exponent bugs (e.g. #311 read_out, `copies.py` sqrt(d), `copies` init deviation) are excluded.

## 1. Incident table (54 rows)

| # | commit / PR | date | class | found by | root cause (one line) |
|---|---|---|---|---|---|
| 1 | findings_log.md:11611 (Lean round 3) | 2026-10-02 | UNDER | R (formalization) | softmax-derivative rule silently assumes spread attention; update rule assumes flat spectrum (QUOTED "assumptions the rules make silently") |
| 2 | findings_log.md:8035 | 2026-10-14 | UNDER | R (audit) | capture-law sum kept a shared mean though a co-leading term can cancel it: no non-cancellation premise |
| 3 | findings_log.md:6184 (task 58 Lean audit) | 2026-11-01 | UNDER | R (statement audit) | 7 readings "resting on unstated premises" (attained undamped steps, delta-rule ties, centred pool, uniform head scores...); HDEPTH assumed incoherent grown maps |
| 4 | 4061dab780 | 2026-10-12 | OVER | R (external finding) | iso-horizon assumption stated as necessary; only a sufficient convergence condition ("narrowed") |
| 5 | findings_log.md:4330 (task 110) | 2026-11-09 | OVER | R (theory review) | `vanishing Z-dot` stated for every W x; exact where W independent of x, so stated only where x may depend on W |
| 6 | findings_log.md:3781 (task 123) | 2026-11-11 | UNDER | R (break-it pass) | copy sums read CLT, fixed-fan-out readout W^T g, Gaussian gradient laws: rested on no Stated (RBI upstream had hidden them) |
| 7 | 5da723ed55 (task 124) | 2026-11-11 | UNDER | R | LayerNorm backward attainment ignored centring: "bounded centred share stated" added |
| 8 | e6fe6f759e (#239) | 2026-11-14 | UNDER | R (audit) | three copy-axis sums read as CLT sums with no premise (bias broadcast, fixed-head norm, contract of copies) |
| 9 | HANDOFF:172 (#158) | 2026-11-13 | OVER | R (retro review) | NORMALIZED_STREAM_TRANSPORT declares a scope (bounded-derivative activations, loss of output) that residual.py never enforces: statement claims more than the code checks |
| 10 | HANDOFF:174-ish (#207) | 2026-11-13 | UNDER | R | `_unattained_gradients_of` ignores the >=3-entries gate: LayerNorm over 2 entries "reads attained" (QUOTED "silently optimistic") |
| 11 | HANDOFF (#174) | 2026-11-13 | EXPORT | R | capped-share pin is an untyped `d.issues` string; never reaches `coefficient_premises`, absent from Rule.assumes / exported premises |
| 12 | HANDOFF (#160) | 2026-11-13 | EXPORT | R | `_use_sum_stated` reads only op attrs; bias/gain/norm/lerp/residual sum over positions but miss USE_SUM_NONCANCELLATION |
| 13 | HANDOFF (#163) | 2026-11-13 | TEXT | R | TWO_SCALE_SELECTION omits the hypotheses of the (unverified) theorem used to drop BOUNDARY_AVOIDANCE |
| 14 | HANDOFF:180 (#183) | 2026-11-13 | TEXT | R | TESTED_USE_NONCANCELLATION uses covariance P_eff beside co-stated `declared P_eff` = mu^-2: self-contradictory |
| 15 | HANDOFF:181 (#192/#185) | 2026-11-13 | LINK | R | SPREAD_ATTENTION.special_cases lists a theorem that is aggregate-only and one that takes the assumption as hypothesis: map overstates "special case proved" |
| 16 | HANDOFF:167 (#177) | 2026-11-13 | TEXT | R | assumption text drops its provenance ("measured on the engine's own router"), cites unverified p25 as fact |
| 17 | HANDOFF (#162) | 2026-11-13 | LINK | R | decay-horizon text cites a claim proved for erase=false only |
| 18 | f247fa6620 (retro A/B/C) | 2026-11-15 | UNDER | R (retro) | undeclared fixed norm group attained with no premise; premises reached upstream parameters only through ad-hoc hooks -> `Primitive.upstream_stated` |
| 19 | 6f2e2b3e65 (p29) | 2026-11-15 | UNDER | R (referee) | "position sums can cancel under every optimizer" had to be stated; delta-rule score scope corrected |
| 20 | 823aa6dd1b (#279), findings_log.md:2796 | 2026-11-16 | UNDER | F (O1 fuzzer, 149 confirmed quantities, 5 root causes) | copies read as independent positions; expand-backward sum CLT; zero-init bias mean; fan-in copies sign gain; softmax without keys: independence assumed silently |
| 21 | HANDOFF:363 (review-lean-engine) | 2026-11-16 | LINK | R | `used_by` overstated: a claim named as consumer is not consumed |
| 22 | HANDOFF:298 (review-249) | 2026-11-16 | TEXT | R | `mean_susceptibility` confirms a false premise above 256 entries; "proved isotropic" overstated; Lean used_by stale |
| 23 | HANDOFF:529 (#326 O6 audit) | ~2026-11-18 | UNDER | R (audit) | solver read "upper bound only" terms as attained in lower-bound requirements + 4 unstated premises (sde_steps B<=D, round_nearest_stall, rope_rotation); credit 64 -> 42/184 |
| 24 | 8153e112b3 | 2026-11-20 | OVER | R | flat grown map at the Frobenius ceiling stated a rank premise it does not rest on |
| 25 | b8011f6bb4 (refereed P142) | 2026-11-20 | TEXT | R (referee) | depth-law "makeup" premise must name its counterexample class; run premise reworded depth-free |
| 26 | f1ce156e66 | 2026-11-21 | LINK | CONJECTURE: R/T | Keymask cites CONVEX_COMBINATION_DIAMETER without holding it |
| 27 | 72b5e39d2c, 3e44c256d0 (#339) | 2026-11-21 | DISP | T | #339 introduced unstated FAILED records; test_assumption_reach and test_desiderata counts red |
| 28 | cfa76d2997 | 2026-11-21 | DISP | T | disposition named bare `selected_rms`, resolves to nothing (must be claims.SELECTED_RMS) |
| 29 | 5976b0cbda (#354) | 2026-11-22 | DISP | T | kappa assumptions had no formalization-map disposition |
| 30 | b54ff442b5 (#362) | 2026-11-22 | DISP | T | "tests and dispositions follow the merged PRs (#362 stateds ...)" |
| 31 | 4e85045f16 (#354/#369) | 2026-11-22 | DISP | T | dispositions for kappa limit readout / sampling normal / unit base |
| 32 | cacd3a237e + dda9bd2245 (#433) | 2026-11-24 | DISP | T | "decay horizon" disposition (committed twice) |
| 33 | 5995a6b8e6 (task 118) | 2026-11-10 | LINK | R (Fable analysis) | entailment between stateds needed redesign (by claim, `Stated.entails`, e7b5c3cd59) |
| 34 | #557 (HANDOFF:1296) | 2026-12-02 | UNDER | F/T (10x gap, measurement) | MSE gradient independence unstated: SGD understated by 1+(B+1)y^2/(...); now SQUARED_ERROR_INDEPENDENCE + 8 known misses |
| 35 | HANDOFF:1289 (#539 R3) | 2026-12-02 | LINK | R (Codex) | square causal contract credit understates |
| 36 | HANDOFF:1421 (#571 r3) | 2026-12-04 | EXPORT | R | spread premise exported upstream and own; overlap needs growing outputs |
| 37 | HANDOFF:1557 (#556) | 2026-12-05 | UNDER | R | residual/score-bias means' cross term unstated ("derive or state") |
| 38 | HANDOFF:1593 (#597) | 2026-12-06 | TEXT | R (phase-2 lead) | "statement bugs" fixed before crediting 8 claims |
| 39 | c191abba6e, 3c0624e569 (#535, #574) | 2026-12-06 | DISP | T (v56 full tier, 20 new fails) | mixture P_eff assumptions and "divisor rows above eps at the build" lacked dispositions |
| 40 | e7b5c3cd59 / findings_log.md:272 (#318, #321 ports) | 2026-12-07/09 | UNDER | T (test_shared_mean red on master) | `provenance.grows` counted width only: sums over fx/depth/heads/experts read CLT; shared means unstated; q.k over F derives -1/2, executes ~0 |
| 41 | 42685ecdd7 (#643, port of #301) | 2026-12-09 | UNDER | T (test_measurable_controls red on master) | zero-init bias "decides its premises" past a grown input; executed statistic grows ~n/8 |
| 42 | 13fdf4ff1c (#602) | 2026-12-09 | EXPORT | T/R | `_export_premises` puts each op's premises on every row that reads them; conservative BROAD_PREMISE_EXPORT (over-carry by design) |
| 43 | 10a89409bd/204d3e7916 (#663, #668) + HANDOFF:1807 | 2026-12-10 | TEXT | R (statement review FAIL) | M1 row-set completeness (dropping 2 rows certifies sigma[W_out]=-1/2 vs engine -1), M6 "prose overstates", per-op Stated names not in Rests table (strict xfail) |
| 44 | 9e5741f8f2 (#676) | 2026-12-10 | DISP | T (5 KeyErrors in test_formalization_map) | #602's BLOCKS_FIT and BROAD_PREMISE_EXPORT had no disposition |
| 45 | 7bd948d655 (#678), 285d7a8875 (#680) | 2026-12-10 | OVER | R (review fixes) | theorem hypotheses too narrow: adam_step_bound needed b2>0 (true for b2>=0), SOAP/AdEMAMix/Shampoo beta domains widened: premise stated stronger than the proof needs |
| 46 | #670 (HANDOFF:1848, 1882) | 2026-12-10 | UNDER | R (onset referee B) | falling-step reading unsound (no matched-memory test; every=10 or b2=0<b1 under-reads) -- mechanism out of scope |
| 47 | b18dbcb715 (#697) | 2026-12-11 | DISP | T (5 formalization_map fails) | stable_eigenbases (from #678) had no disposition |
| 48 | 49615994a9 | 2026-12-11 | DISP | T (KeyError in map and claim-reader tests) | decided record "tied update read whole" had no disposition |
| 49 | 44cca30c5f (#694) | 2026-12-11 | EXPORT | T (test_rule_findings 7 fails, bisected to 13fdf4f) | #602 re-exported a decided concat reading via param_stated after `d.stated` dropped it |
| 50 | c8f2e71453 (#696/#698), HANDOFF:1883 | 2026-12-11 | OVER | T (reds) | #696 shared-mean cover too wide: now "covered only for ids/position inputs" -- mechanism out of scope |
| 51 | e2619fd78c (#701 -> #704) | 2026-12-11 | DISP (+TEXT) | T | ACT_ZEROS_IN_RANGE new Stated without disposition; text corrected to "zero or decay beyond 8" |
| 52 | fc4637fda0 (#706) | 2026-12-11 | LINK | CONJECTURE: R | #668's new `Stated.family` was outside the "entailment field guard"; guard extended |
| 53 | 9dc7107d08 | 2026-12-11 | TEXT | R (referee) | UPDATE_INPUT_ALIGNMENT must name its population pairing |
| 54 | 0f9947053f (#712), HANDOFF (#602 reds) | 2026-12-11 | EXPORT | T (#602 premise-export reds) | REPEATED_SELECTION exported broadly instead of on its scatter row; eps sized after export gave a different Rule.assumes order; exact carriers asserted, broad over-carries "recorded (O32)" |

Row 33 is dated 2026-11-10 (placed out of order). #602 (row 42) and #670/#696 (rows 46, 50) are included as rows only.

## 2. Counts

By class (rows):

| class | n | found by test/fuzzer | found only by reviewer/audit/referee |
|---|---|---|---|
| UNDER | 16 (rows 1,2,3,6,7,8,10,18,19,20,23,34,37,40,41,46) | 4 (20 F, 34, 40, 41) | 12 |
| OVER | 6 (4,5,9,24,45,50) | 1 (50) | 5 |
| TEXT | 8 (13,14,16,22,25,38,43,53) | 0 | 8 |
| DISPOSITION | 10 (27,28,29,30,31,32,39,44,47,48) + 51 = 11 | 11 | 0 |
| LINK | 7 (15,17,21,26,33,35,52) | 0 (26, 52 CONJECTURE) | 7 |
| EXPORT | 6 (11,12,36,42,49,54) | 3 (49, 54, 42 partly) | 3 |
| total | 54 | 19 | 35 |

Row 43 is classed TEXT with an UNDER component (checker row-set completeness); it is counted once. Excluding DISPOSITION
(which is always test-found by construction), 35 of 43 incidents (81%) were found only by a reviewer/audit/referee;
8 by a test or the fuzzer (QUOTED rows 20, 34, 40, 41, 42, 49, 50, 54).

By month (rows; Sep: 0 hits, the repo has 57 commits then):

| month | UNDER | OVER | TEXT | DISP | LINK | EXPORT | total |
|---|---|---|---|---|---|---|---|
| 2026-10 | 2 | 1 | 0 | 0 | 0 | 0 | 3 |
| 2026-11 | 9 | 3 | 5 | 6 | 5 | 2 | 30 |
| 2026-12 (to 12-11) | 5 | 2 | 3 | 5 | 2 | 4 | 21 |

Observations on trend (CONJECTURE, sample bias noted): DISPOSITION and EXPORT incidents are new features of the system
they police: DISPOSITION appears once the hand-audited table exists (first 2026-11-21, 11 events in 3 weeks of Nov and
5 in the 2 days 12-10..12-11, QUOTED HANDOFF:1880 "PATTERN: PRs keep landing w/o test_formalization_map/...").
EXPORT incidents are concentrated 12-09..12-11 (5 of 6 after #602). UNDER incidents were found by audit passes
(task 58, task 123, #326, referees) at a rate that fell once the fuzzer (#279) and certificates exist, but reviewers still
find most.

## 3. Would "stated = union of hypotheses of every theorem instance used along the derivation" have prevented each class?

- UNDER: PARTLY. YES where the rule is an instance of a claim with declared hypotheses and the instance is recorded
  (rows 3, 7, 10, 18, 23-"unattained read as attained": the omission is a missing edge from the row to the claim; the union
  is exactly the computation that makes the edge). NO where the rule reads a fact with no theorem behind it (rows 1, 2, 6, 8,
  20, 34, 37, 40: "copies independent", "x independent of W", "MSE gradient independence" are readings inside the rule, not
  hypotheses of an instance); there the calculus can only force the rule to be written as a claim instance, shifting the
  gap to "rule without a theorem" (which `rests.computed` and the certificate's `unstated` already approximate). Row 41
  (a premise wrongly DECIDED by a derived fact) is NO: union adds hypotheses, it cannot detect that a discharge is invalid.
  PROVED (by definition): union is monotone, so it cannot under-state relative to the instances it sees; it cannot see
  instances that are not recorded.
- OVER: PARTLY. YES for "stated where no used instance needs it" (rows 5, 24: premise attached by name, not by use;
  derived stated = the used instances only). NO for hypotheses too broad inside the theorem (row 45: b2>0 hypothesis is in
  the Lean statement, and union copies it faithfully), for a premise stated for a wider scope than the rows that use it
  unless per-row instances are tracked (row 50), and for text claiming more than the code enforces (row 9: the union of
  a rule's declared hypotheses still names the declared scope).
- TEXT: NO. Wording, self-contradiction (row 14), missing provenance (16), "prose overstates" (43, 53) are properties of
  the sentence, not of the set. Only partial help: if the sentence is generated from the hypothesis (Lean statement) it
  cannot contradict it (CONJECTURE).
- DISPOSITION: NO as stated; YES only as a corollary. The disposition table is a second, hand-written index keyed by
  Stated name. A union changes nothing about it. If each Stated's rung/disposition is computed from the instances it came
  from (discharge by theorem, by check, irreducible) then the table and its 11 incident-fixes disappear. PROVED: a computed
  function has no missing keys. CONJECTURE: whether every current disposition is computable (some are prose audits).
- LINK: PARTLY. Direction inversion (`Stated.consequence`, `used_by`) is YES: the union is the inverse map, so
  consequence/used_by derive and rows 15 (the used_by half), 21, 26, 35 vanish. `special_cases` (15), `entails` (33, 52) are
  mathematical claims about theorems: NO (a theorem is or is not a special case).
- EXPORT: YES, mostly. Premise export is a hand-written propagation of "which op's hypotheses reach which parameters' rows"
  (rows 11, 12, 36, 42, 49, 54 are propagation bugs: untyped issue, missing op kinds, double-state vs decided, ordering of
  eps sizing). Union over recorded instances per row is the same computation done once. Residual: the over-carry
  (BROAD_PREMISE_EXPORT, OVER_CARRIES) remains unless instances are recorded at row, not op, granularity.

## 4. Tests that police this class (candidates for deletion if the calculus lands)

Sizes are file line counts and `def test_` counts (QUOTED from grep); the relevant subset is by test name, purpose not
re-verified by reading bodies (CONJECTURE for the "police" attribution where noted).

Disposition / map coverage (class DISPOSITION, LINK):
- tests/test_formalization_map.py (753 lines, 39 tests; whole file is Lean-credit + disposition tests): police subset
  `test_every_intentionally_unconnected_flag_has_a_reason` (:408, asserts every rule gap and every `Stated` has a disposition
  and the generator publishes it, :419-422), `test_every_symbol_a_disposition_names_exists` (:523),
  `test_stated_links_name_claims` (:516), `test_only_the_serialised_assumption_loader_builds_a_computed_name` (:459),
  `test_a_computed_entailment_is_refused_by_the_static_scan` (:502), `test_an_entailment_claim_is_read_by_the_deduplication`
  (:509), `test_the_static_scan_reads_inline_conditional_constant_and_prefixed_names` (:474),
  `test_published_retraction_disposition_includes_raw_spheres` (:450), `test_exchange_execution_arithmetic_has_its_published_disposition`
  (:464), `test_feature_reduction_init_mean_has_an_audited_generated_flag` (:425), `test_names_only_a_decision_records_are_decided_only...`
  (:705), `test_a_name_stated_anywhere_is_never_decided_only` (:720), `test_a_claim_resting_on_a_stated_is_conditional` (:292),
  `test_attainment_premises_block_exact_engine_credit` (:183). About 13 tests, ~250 lines.
- tests/test_entailment.py (286 lines, 13 tests): entailment as claim, dedup beside parent, no chains/cycles, field guard
  (`test_every_entailment_is_a_claim_declaring_the_pair_and_back`, `..._refused_when_read`, `test_the_rule_drops_a_child_only_beside_its_parent`,
  `test_a_chain_or_cycle_of_entailments_is_refused`); five more are specific-pair non-implication tests
  (`test_input_capture_does_not_imply_attainment` etc.). Whole file is a LINK police.
- tests/test_assumptions.py (286 lines, 20 tests): rung/evidence consistency, subset ~5 tests:
  `test_every_inventory_assumption_reads_the_rung_its_evidence_earns` (:180), `test_the_check_registry_is_validate_s_checks` (:201),
  `test_every_stated_rung_reads_without_torch` (:212), `test_no_held_assumption_carries_an_irreducible_mark` (:253),
  `test_an_irreducible_assumption_is_neither_referenced_nor_checked` (:260).
- tests/test_assumption_reach.py (743 lines, 50 tests): the reach tool's report must equal the derivation
  (`test_tool_output_is_consistent_with_the_derivation` :37), evidence/discharge rules (:142-:330), family inventory
  (`test_every_inventory_family_has_a_row...` :452, `test_an_instance_matching_no_family_raises` :379). A rung/discharge
  reporter; roughly 40 of 50 tests would be redundant if rung and discharge are computed (CONJECTURE).
- tests/test_stated_hypotheses.py (137 lines, 6 tests): stated text vs Lean hypotheses (TEXT class police), e.g.
  `test_sign_response_sum_needs_its_hypotheses`, `test_kernel_bounds_bind_both_directions`.

Export / carrier tests (class EXPORT, OVER):
- tests/test_primitives.py `OVER_CARRIES` table (:348, ~22 lines) + `assert_carriers` (:373): asserts exact carriers found and
  the recorded over-carry set; used in tests/test_op_order.py (574 lines; 2 call sites ~:243), tests/test_lookup_growth.py
  (222 lines; :87), tests/test_batch_norm_statistics.py (2 call sites), test_primitives.py (11 call sites). Entirely a
  per-row premise-carrier police added in #712; a row-level instance record would make "exact carriers" true by construction.
- tests/test_rule_findings.py (1675 lines, 49 tests): `test_concat_training_backward_states_the_input_proportional_update_only_where_undecided`
  (:1248, checks `d.stated` and `param_stated` and BROAD_PREMISE_EXPORT) and `test_a_reader_passing_the_joined_axis_states_it_at_every_gradient_scale`
  (:1627); ~2-5 tests of this file.
- tests/test_derivation_certificate.py (244 lines): `test_the_report_echoes_the_premises_and_what_each_certified_exponent_read`
  (:~52) compares certificate `report.stated` against derivation.stated + param_stated; strict-xfail per-op Stated names missing
  from the Rests table (HANDOFF:1822). These are the checker-vs-Python consistency tests.
- tests/test_stream_map_premises.py (136 lines, 8 tests), tests/test_id_law_premises.py (141, 12), tests/test_soap_premises.py
  (173, 7), tests/test_use_count_reach.py (229, 5): per-feature "this op states this premise at these parameters" tests
  (CONJECTURE: policing export per feature; each is also a regression of specific rules, partial deletion only).
- tests/test_soundness.py (851 lines, 26 tests): extents list, stale since #602 (QUOTED HANDOFF:1874); not premise class itself.

Under-statement fuzzer (class UNDER, exponent-level):
- tests/test_fuzz_understate.py (556 lines, 33 tests), tests/test_fuzz_gate.py (404, 28), plus test_fuzz_understate_calibration/
  _held_out/_pipeline/_planted_controls/_copy_axis_clt/_long_hunt (11-55 lines, 1 test each), tests/fuzz_understate_helpers.py,
  experiments/fuzz/understate.py (609 lines), controls, calibration and the understate/over bands. This polices derived
  exponents against execution, not the stated set; a union calculus does not remove it (it finds rule bugs too). Not a deletion
  candidate (rows 20, 34, 40, 41 are rule/premise mixes).

Summary of deletion candidates if the calculus (computed rung, disposition, consequence, per-row carriers) exists:
test_entailment.py whole (286), ~13 tests in test_formalization_map.py (~250 lines), ~5 in test_assumptions.py, most of
test_assumption_reach.py (~500 lines), OVER_CARRIES + assert_carriers + its ~17 call sites, plus the HANDOFF "mandatory run
list" (test_formalization_map, test_code_check, test_release_tree, test_plants, QUOTED HANDOFF:1880). Roughly 1,300-1,800
lines of tests (CONJECTURE: counts by test name only).

## Key observations

1. 35 of 43 non-DISPOSITION incidents (81%) were caught by human or agent review, not a test: a stated set that is too small
   (UNDER 12/16) is invisible to the tests that only compare the stated set with itself.
2. DISPOSITION (11) and EXPORT (6) incidents are bookkeeping bugs of two hand-maintained indexes (the disposition table and
   the premise export), almost all after 2026-11-21 and 5 of 11 DISPOSITION in the last two days: a union calculus removes
   the class only if disposition/rung are computed from it, not merely if the stated set is.
3. TEXT (8), theorem-internal OVER (row 45) and the "rule is an unstated reading, not an instance" half of UNDER (rows 1,
   2, 6, 8, 20, 34, 37, 40) are not prevented by union; they need a rule-as-claim discipline and statement review.
