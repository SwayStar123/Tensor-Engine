# WN5b (branch cl-necessity-b, N5 slice part b)

`nec/N5.md` holds verdicts for only one of my files, `tests/test_derivation_certificate.py` (its four sections are
lineage, module_conformance, lint_demo, derivation_certificate). The other 31 listed files have **no verdict** in it
(no per-test sections), so they are unchanged. N6 and N7 mention some only as surviving checks.

## tests/test_derivation_certificate.py
P = `tests/plants/certificate.py` (key `tensor_engine.certificate:check` / `:_report`, run by `tests/test_plants.py`).
No fault was planted by me: core decisions cannot be monkeypatched, so each applied cut rests on a plant that feeds the
same forged certificate, or a named Lean theorem (I read the plant / theorem).

| test | verdict | applied / rejected / gone | surviving check | reason |
|---|---|---|---|---|
| transformer_certifies_strictly_with_norms_exact_minimum | SHRINK | gone (already cached via `_emit_zoo`) | - | nothing left to do; see failure below |
| nothing_reads_an_exact_minimum_and_a_relabelled_variable | DELETE | rejected | none | no plant forges an exact-minimum read or an `M` relabel |
| loss_input_scale_is_bounded_by_chain_of_draws | DELETE | rejected | - | `test_clean_certifies` never reads bounds; the chain and its premises are asserted only here |
| a_loss_input_with_a_drawn_bias_has_no_bound | DELETE | rejected | none | Python emission of the `ub` line, not planted |
| ray_step_pins_follow_the_update_action | SHRINK | gone (already SGD + Adam) | - | - |
| a_given_pin_is_justified_only_at_a_feasible_point (2) | DELETE | applied | Lean `Cert.justify_ok` (`Proofs/Core/Pins.lean`, `Given` needs `Feasible`); acceptance by `test_ray_step_pins...` | proved core check |
| a_pin_listed_twice_or_also_a_step_target (2) | DELETE | applied | Lean `Cert.justify_fault` (same file); pin-line parsing by the `pin 1 uncertified` stand-in plant in P | proved core check |
| a_premise_refuted_at_its_op_is_not_stated | DELETE | rejected | none | Python `_premise_lines`, not Lean, not planted |
| only_an_undecided_record_leaves_its_premise | DELETE | rejected | none | Python `_decisions`, not planted |
| accepting_a_blockers_family_moves_it_on | DELETE | rejected | none | `test_cert_whatif.py` tests the tool's set search only (report is wrong); no plant or theorem for `refusedFamilies` |
| a_strict_step_reading_no_decided_fact_certifies | DELETE | applied | P: `_strict_clean` is the clean arm (`silent=_certified(CLEAN)`) of many plants | duplicate |
| rows_of_the_derivation_left_out_move_an_exponent | DELETE | applied | P: `_missing(missing())` plant | control on a test helper; the plant cannot fire unless x* moves |
| a_certificate_missing_rows_is_not_certified | DELETE | applied | P: `_missing(missing())` / `_missing(set())`; Lean `Cert.certified` (imposed rows rebuilt) | duplicate |
| emission_leaves_the_exponents_unchanged | SHRINK | gone (already transformer only) | - | - |
| regime_needs_its_own_premise_only_without_witness | DELETE | rejected | none | member-premise gating not planted; `CertAxioms.lean` is only `#print axioms` |
| exact_inputs_need_their_direct_route_or_sum (2) | DELETE | rejected | - | P's `_divisor` / `_cropped_change` plants check other premises |
| an_inherited_only_norm_needs_its_non_lazy_member | DELETE | rejected | none | not planted |
| a_covered_ops_non_lazy_row_needs_no_member_premise | DELETE | rejected | none | not planted |
| a_failed_non_lazy_member_cannot_pass_as_constant | DELETE | rejected | none | scope parsing of a failed decision not planted |
| an_attained_update_reports_the_selected_gradient_path | SHRINK | gone (already 2 cases) | - | - |
| a_norms_backward_passes_a_gradient_on_growing_group (2) | DELETE | rejected | none | radial-share gating not planted or proved |
| scores_updates_pass_softmax_only_where_spread_stated | DELETE | rejected | none | premise gating not planted |
| a_regroup_passes_a_gradient_where_read_once | DELETE | rejected | none | `mv` gating not planted |
| a_padding_that_rereads_entries_is_not_a_crop (4) | DELETE | rejected | none | Python `defn.structure._position_move`, not Lean `AxisImage` |
| a_direct_gradient_needs_a_passthrough_witness (4) | DELETE | rejected | - | `_cropped_change` plant covers change replay, not the gradient path |
| core_decides_contraction_product_law | DELETE | rejected | - | `Product.decide_sound` covers refusal only; no other check that attention's law is shown (emitted `draw` fields) |
| known_value_side_parameter_is_no_draw | DELETE | rejected | - | completeness of `unk` skipping, not covered by `decide_sound` |
| core_compiles_a_norm_states_limit_class_undecided (4) | SHRINK | applied (2: rms, layer with gain=False) | `test_the_core_compiles_past_a_norm[rms,layer]` (gain on) and `test_a_norms_gain_compiles...` | gain-on compile still exercised for both kinds |
| core_compiles_past_a_norm (2) | SHRINK | rejected | - | sole layer-with-gain compile after the cut above |
| core_refuses_any_backward_row_until_lift_proved | DELETE | rejected | none | an unproved-lift gate has no theorem and no plant |
| core_refuses_a_loss_law_without_proved_gradient | DELETE | applied | P: `_callable_loss(True/False)` plant; premise retention off the limit route by `_forward_dropped(_tanh_emitted)` | duplicate (dropped extra: reason prose) |
| core_decides_lookup_input_whatever_op_line_says | DELETE | applied | P: `_lookup_checked(enc=dense/one_hot)`; the dense op line still says `selects=1` (checked), so trusting it fails the plant | planted |
| lower_change_replay_keeps_terms_only_on_noncancellation | DELETE | applied | P: `_premises(drop="change terms not anticorrelated")`; strict clean by `test_clean_certifies...` | duplicate |
| bias_change_read_in_lower_row_credited | DELETE | rejected | none | `add_bound` lower credit not planted |
| attained_change_rereads_no_role | DELETE | rejected | none | Python engine's attained re-run, not a core proof |
| sign_update_on_unchanged_or_changed_input (2) | DELETE | rejected | none | premise set on attained updates not planted |
| core_decides_update_structure_whatever_st_says | DELETE | applied | P: `_xf(_flat)` and `_xf(_no_xf, COHERENT)`; missing `xf` emission fails `test_clean_certifies...` | planted |
| flat_steps_rank_premises (MUON, SHAMPOO) | SHRINK | rejected | - | report keeps MUON, which is rank-free (asserts no premise); each case checks something different |
| coverage_and_forward_independence_within_engines (7) | SHRINK | rejected | none | per-model Python-vs-core differential, distinct structures; measured 40 s total, not 400 s |

Applied: 10 tests (13 cases removed). Rejected: 25. Already applied/gone: 4.
The 16 `_b.py` verdicts (tests moved to `tests/test_derivation_certificate_b.py`) are not acted on: not in my file list.

## Pre-existing failure (not mine)
`test_a_transformer_certifies_strictly_with_a_norms_exact_minimum_and_a_trained_witness` fails on the unedited HEAD
(06d9d30) copy too: `assert not refused.reads and ...` (the zero=1 plant inside the test leaves reads certified).

## Raw pytest lines
- `python -m pytest tests/test_derivation_certificate.py -q -p no:cacheprovider --basetemp=... --durations=15` (after edits):
  `1 failed, 77 passed in 140.79s (0:02:20)`
- HEAD copy, `-k "certifies_strictly_with_a_norms or derivations_exponents"`: `1 failed, 1 passed, 89 deselected in 15.39s`
- before edits, `tests/test_derivation_certificate.py -k coverage_and_forward_independence --durations=0`:
  `7 passed, 84 deselected in 44.17s`
- `python -m pytest tests/test_plants.py -k certificate -q ...`: `29 passed, 1579 deselected, 2 warnings in 169.32s (0:02:49)`

## Changed files
- /home/user/Tensor-Engine/tests/test_derivation_certificate.py (pyflakes clean, with `_b.py`)

---

## tests/test_derivation_certificate_b.py (scope added by the coordinator; supersedes "not acted on" above)

| test | verdict | applied / rejected | surviving check | reason |
|---|---|---|---|---|
| accepting_coverage_does_not_waive_replay_error | DELETE | rejected | none | `test_cert_whatif.py` tests the tool's set search; no theorem says what a what-if still rejects |
| split_rotated_scores_read_clt_by_slices | DELETE | rejected | none | `sliceParity_sound` is soundness only; nothing else shows the CLT read is found |
| a_sum_of_uncorrelated_addends_has_an_exact_scale (2) | DELETE | applied | P: `_sum("add")` (certified) / `_sum("lerp")`; `_declared()` clean arm (x + x all uncertified); Lean `exactScale_attained` | planted |
| a_sum_of_independent_lookups_sliced_by_joint_flip (2) | DELETE | rejected | none | joint-carry completeness not planted |
| a_coherent_average_rests_on_its_stated_premise | DELETE | rejected | - | stated-premise clean arm for attention_block has no other witness (`_coherent_emitted` is a feature sum) |
| a_choice_between_agreeing_branches_reads_nothing | DELETE | rejected | none | `branchesAgree` completeness |
| planted_attention_over_claims_are_the_engines_no_more (2) | SHRINK | rejected | - | each case is the clean case of a plant a different test uses |
| an_attends_overlap_is_decided_from_carries_and_draws | DELETE | rejected | - | contraction-scores overlap and certificate-level refusal have no other witness |
| normed_sum_of_lookups_has_colliding_lookups_overlap | DELETE | rejected | none | sum branch completeness and `untied` not planted |
| average_of_softmax_rows_over_width_free_keys | DELETE | rejected | none | completeness over growing keys / head_dim |
| an_average_decided_from_both_sides_exact_scale (2) | DELETE | applied | Lean `Overlap.averageAt_sound` (both sides = lookup-built, so dense is upper only); acceptance by `test_an_average_over_a_normed_sum...[None]`; dense "over blocks" by `test_an_average_of_softmax_rows...` | proved decision + surviving clean case |
| an_average_over_a_normed_sum_of_lookups_and_fresh_maps (3) | DELETE | rejected | - | `untied` refusal has no other check; `[None]` is now the witness for the row above |
| attends_lowered_change_keeps_second_order_term | DELETE | rejected | none | not planted |
| an_added_zero_init_parameter_passes_exact_scale (4) | DELETE | rejected | none | `passes_spec` is soundness only (and `[None]` currently fails) |
| a_divisor_is_read_attained_where_core_decides (4) | DELETE | rejected | none | divisor attainment through `GOp.passes` not planted |
| compile_refuses_a_readout_bias_it_cannot_train (3) | SHRINK | rejected | none | three distinct refusals |

`_b.py`: 2 tests (4 cases) applied, 14 rejected. The now-unused `_embeddings` helper was removed from
`test_derivation_certificate.py`.
Totals over both files: 12 tests (17 cases) applied, 39 verdicts rejected, 4 already applied upstream.

### Second pre-existing failure
`test_an_added_zero_init_parameter_passes_its_input_exact_scale[None]` failed before any edit to `_b.py` or its
imports' behaviour (the run before the cuts): `1 failed, 38 passed in 85.32s (0:01:25)`.

### Raw pytest lines
- before, `python -m pytest tests/test_derivation_certificate_b.py -q ... --durations=0`: `1 failed, 38 passed in 85.32s (0:01:25)`
- after, same file: `1 failed, 34 passed in 80.87s (0:01:20)`
- after, `tests/test_derivation_certificate.py` (helper removed): `1 failed, 77 passed in 153.75s (0:02:33)`
- plants: the `29 passed` run above covers `_sum` and `_declared` (plant files unchanged).

### Changed files
- /home/user/Tensor-Engine/tests/test_derivation_certificate.py
- /home/user/Tensor-Engine/tests/test_derivation_certificate_b.py
