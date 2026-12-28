# cl-necessity-c: slices N8, N9, N10 under the last-effective-check rule

Base: origin/cl-bundle-fixes + merges of cl-smart-tests-b, -d1, -d2 (efa8102; conflicts resolved, bundle-fixes'
edits ported into the files smart-tests-b split). No file changed on cl-codex-tests or cl-longtail-profile was edited.
Each cut names its surviving check; three Sonnet reviews (one round) checked every cut, a fourth checked the fixes.
Review must-fixes applied: two deleted files dropped from `tools/release_files.txt`; claim `training_noatom_sgd` no
longer says "also checked numerically" (Generated file regenerated, statements unchanged); three cuts reverted as last
checks (routing equal-count longer-run refusal, conformance-result pickling, Lion's undamped rows).

## Timing (same 4-core box, base and head side by side, `-n 2 --dist loadfile`, junit per-test seconds summed per file)

Head introduces no failure absent on the base (head failures are a subset of the base's; all pre-existing, below).
Negative savings are noise or deliberate (test_uniqueness gets its 30-draw budget back; test_damped regains Lion).

| file | before s | after s | saved s | tests before→after |
|---|---:|---:|---:|---|
| tests/test_train.py | 1851.0 | 1198.2 | 652.8 | 47→33 |
| tests/test_routing.py | 821.5 | 618.1 | 203.4 | 273→215 |
| tests/test_feature_softmax.py | 123.7 | 29.7 | 94.0 | 44→44 |
| tests/test_conformance_coverage.py | 857.3 | 771.6 | 85.6 | 68→66 |
| tests/test_claims_soundness.py | 67.6 | 22.7 | 44.9 | 64→24 |
| tests/test_community_model_corpus.py | 536.9 | 498.9 | 38.0 | 26→25 |
| tests/test_demos_dryrun.py | 39.4 | 2.5 | 36.9 | 3→1 |
| tests/test_desiderata.py | 281.3 | 252.5 | 28.9 | 93→87 |
| tests/test_closed_forms.py | 114.6 | 86.1 | 28.5 | 111→111 |
| tests/test_claims.py | 72.8 | 48.8 | 24.0 | 424→420 |
| tests/test_claims_attention_heads.py | 25.1 | 8.3 | 16.9 | 13→6 |
| tests/test_calculus.py | 121.7 | 109.0 | 12.7 | 67→66 |
| tests/test_precision_accumulation.py | 238.3 | 225.7 | 12.6 | 39→39 |
| tests/test_eps_sizes_breakit.py | 28.3 | 22.5 | 5.8 | 8→8 |
| tests/test_lag_count.py | 15.7 | 11.4 | 4.3 | 8→6 |
| tests/test_sphere_step_rank.py | 5.1 | 1.8 | 3.3 | 3→1 |
| tests/test_library_api.py | 50.9 | 48.1 | 2.8 | 24→9 |
| tests/test_tp_finite_slopes.py | 2.7 | 0.0 | 2.7 | 4→0 |
| tests/test_adam_batch_feature_counterexample.py | 2.0 | 0.0 | 2.0 | 3→0 |
| tests/test_batch_repeated.py | 3.0 | 2.0 | 1.0 | 18→3 |
| tests/test_claims_rulecheck.py | 3.2 | 2.2 | 0.9 | 7→1 |
| tests/test_claims_training_noatom.py | 4.4 | 3.6 | 0.8 | 11→5 |
| tests/test_claims_attention_ball.py | 2.1 | 1.8 | 0.3 | 7→3 |
| tests/test_claims_batch_limit.py | 5.3 | 5.1 | 0.2 | 9→7 |
| tests/test_claims_trained_attention.py | 15.2 | 15.3 | -0.0 | 19→13 |
| tests/test_tp_reference.py | 59.4 | 59.6 | -0.2 | 25→25 |
| tests/test_claims_rates_pair.py | 4.1 | 4.5 | -0.4 | 6→5 |
| tests/test_claims_tp4_class.py | 2.7 | 3.3 | -0.6 | 3→2 |
| tests/test_order_one_cert.py | 5.7 | 6.9 | -1.2 | 3→2 |
| tests/test_tied_head_gauge.py | 243.0 | 244.3 | -1.3 | 19→18 |
| tests/test_lean_cache_c.py | 12.0 | 13.4 | -1.5 | 54→53 |
| tests/test_frontend_refusals.py | 9.6 | 11.3 | -1.7 | 47→47 |
| tests/test_lean_cache.py | 11.1 | 12.9 | -1.8 | 91→91 |
| tests/test_op_order.py | 188.8 | 191.0 | -2.2 | 51→51 |
| tests/test_exact_arithmetic.py | 98.6 | 101.6 | -3.0 | 54→51 |
| tests/test_lean_differential_elementwise.py | 4.7 | 8.5 | -3.7 | 25→19 |
| tests/test_claims_block_depth_two.py | 6.5 | 10.8 | -4.3 | 29→8 |
| tests/test_core.py | 26.9 | 32.0 | -5.1 | 196→195 |
| tests/test_lean_cache_b.py | 27.9 | 35.0 | -7.1 | 46→43 |
| tests/test_uniqueness.py | 148.4 | 157.5 | -9.1 | 93→91 |
| tests/test_bounds_rank.py | 277.8 | 287.7 | -9.9 | 89→88 |
| tests/test_formalization_map.py | 23.3 | 33.8 | -10.5 | 52→48 |
| tests/test_tp_exact_zeros.py | 166.3 | 189.3 | -23.0 | 46→45 |
| tests/test_fused_slices.py | 442.6 | 470.0 | -27.4 | 98→96 |
| tests/test_frontend_cases.py | 490.0 | 527.3 | -37.3 | 12→12 |
| tests/test_damped.py | 1012.6 | 1079.7 | -67.0 | 133→127 |
| **total** | **8551** | **7466** | **1085** | 2565→2310 |

Base run: `24 failed, 2530 passed, 1 skipped, 2 xfailed, 571 warnings, 8 errors in 4333.71s (1:12:13)`
Head run: `18 failed, 2281 passed, 1 skipped, 2 xfailed, 555 warnings, 8 errors in 3788.68s (1:03:08)`
test_plants (head): `1608 passed, 223 warnings in 663.36s (0:11:03)`
Release manifest test (head): `1 passed in 3.78s`

## Cuts applied, with surviving checks (per file; full per-test verdict tables in the review notes summarised here)

| file | applied | surviving check |
|---|---|---|
| test_train | 14 clean-case items; review/statement-review/carry cases to `--until build`, stale-alone to `--until preflight` | green train test, matching fault cases, `master_moved[apart]` (review: ran) |
| test_routing | ~55 items: golden-held stated names/coefficients, Monte Carlo of proved routing laws, refusals held by plants, illustrations | goldens `moe`, `moe_unnormalized`, `moe_fixed_top`; plants refusals_6/8/9, `Route.limit`, `parameterize`; Lean Routing proofs; `test_lean_differential_route` (review: Muon onset planted, 3 goldens fail) |
| test_feature_softmax | softplus -> relu in eager-correlation read | same eager-rho assert (review: ran) |
| test_conformance_coverage | SOAP wrong-rank sweep; held-depth meeting end-to-end | goldens calculus/preconditioners/rank_auto (planted: all fail); `_held_located` unit tests |
| test_damped | b2 sweeps to 0.99 | the stronger b2 = 0.99 case |
| test_claims_soundness | depths 1, 2, 8 kept (64 -> 24) | same test |
| test_community_model_corpus | `hf_qwen3_moe` case; slice test reuses cached derivation | `corpus[hf_mixtral]` (same GROUPED_MM refusal), `hf_qwen3_moe_batched_mm` |
| test_demos_dryrun | experiments audits (variant smoke, predictions currency) | `experiments/demos/vast/run.py` refuses stale predictions; golden; `test_norm_eps_dominance`, `test_release_stage1` |
| test_desiderata | one half-depth graph, one alpha, 3 certificate tests, norm-minimum count pin | `engine_rest` plants, `_certify_branches` plant (refusals_3), engine assertion (planted) |
| test_closed_forms, test_calculus, test_claims, test_formalization_map, test_order_one_cert, test_frontend_refusals | repeated parameters, prose/report pins, line-width pin | same tests; generated-file currency tests |
| test_claims_attention_heads, _batch_limit, _training_noatom, _block_depth_two, _tp4_class, _trained_attention, _attention_ball, _rates_pair, _rulecheck | numerical illustrations of proved claims, registration duplicates | the Lean claims; `test_claims::test_generated_lean_is_current`, `test_no_stale_generated_files`; engine-path tests (`test_lean_batch_step_is_torch_batch_mean_sgd`, `test_programs_training`) |
| test_eps_sizes_breakit, test_precision_accumulation, test_tp_reference, test_bounds_rank | fixture-validation sweep, Sinkhorn simulation, memo-layout pin, unknown-use-count | stated premise for all 5 ops; "precision unchecked" lint; `is ahead` asserts; plant "uses unknown" (refusals_9, planted) |
| test_library_api | quickstart training 16 seeds -> 1 | same test (fixed threshold, no null; review ran all 16 seeds: ratios 0.45-0.62) |
| test_lag_count | Shampoo arm | `test_executed_shampoo_on_commuting_gradients_is_the_power_step` (review: two bias-correction plants caught) |
| test_lean_differential_elementwise | 4 activation tests, leaky slopes to 0.2 / 0.999 | `test_every_registry_backward_map`, `test_leaky_relu_family` |
| test_fused_slices, test_op_order, test_core, test_batch_repeated, test_sphere_step_rank, test_tied_head_gauge | duplicate spellings/listings/C2 case, repeat matrix, experiments audits, unscaled-score test | derivation golden; same tests; `test_claims_adam_batch` (unequal multiplicities) |
| test_lean_cache(+_b,_c) | three prose pins relaxed, guarded=False tree case, duplicate retry/pair checks, second-checkout merged into proxy test | 4 content-check tests (planted `lean_artifact.defect`: all fail) and the named siblings |
| test_uniqueness, test_exact_arithmetic | order-free inventory compare, regime-read rejection on one kind, duplicate lint, dtype/copy repeats | `forward_inventory_mutation_fails_linkage` (3 kinds), `exact_arithmetic_is_stated_exactly_where...` |
| test_tp_exact_zeros | gate-before-norm [sgd] | same test under Adam |
| test_tp_finite_slopes, test_adam_batch_feature_counterexample (deleted) | experiment-only code, no engine import, no claim citation | none needed (CLAUDE.md: audits of experiments/ are not tests) |

## Rejected (one line each)

- RoPE correlation (test_attend_init_moments): 33 s alone (1218 s was contention); no power argument for a shorter band.
- Claims citing a test as numerical evidence (trained_attention exponents/concentration/repeated tokens/base point/lower
  event; transformer_adam gauge table; rates_pair relu_pair/three_input/training_step_rate/torch_relu_autograd;
  representable_second_moment; heads/batch_limit/training_noatom `used_by` numerics): cited by the claim.
- uniqueness off-cone counterexample: cited in docs/formalization.md; pair_kernel: listed in tools/code_check_allow.py.
- paper_references, claims_rulecheck (last test): only check of references.py vs TeX / listed in release manifest.
- stream_sweeps real-graph divergence and swept-operand product; score_row / step_bound sampling: only check, or needs recalibration.
- damped null rows (calibrated null), routing flip_term/attained_change/input_moved (failing on base), primitive_locality,
  param-group/omitted-router checks, plants that miss the branch (support_declared, values_two_routes, hash tables, invalid_k).
- conformance_coverage power simulation (survivors test `Mean.power`, not `Check.power`); seed/size cuts below calibrated band.
- lean_cache banner/summary/printed-once pins (the line is the behaviour), real-archive shrink, encoding check, GC-vanished branch.
- fused-qkv bias rescaling (only traced fused-bias check); claim-statement literal asserts (only pin of theorem scope).
- test_activations, last tests of sphere_step_rank/demos_dryrun as whole-file deletions: need file_times.json rows removed (not editable here).

## Pre-existing failures (fail identically on efa8102, not caused here)

- test_stream_sweeps::test_the_engine_tells_mono_from_envelope_only_through_the_guarded_test (engine `type(a) is type(b)` reads).
- test_routing (7: undeclared op, held reading, flip-term x3, input_moved[1,4]); test_damped sizing-reading row.
- test_fused_slices packed in_proj [adam, muon]; test_dual pool conformance; test_entailment claimed-entailment child.
- test_community_model_corpus (mixtral/qwen3 batched_mm, sd3 mmdit, unet); test_precision_accumulation forward sum.
- test_formalization_map ('mean-state covariance bound' disposition missing; untagged hypotheses); test_calculus
  transforms-state-assumptions; test_code_check repository violations; test_demos predictions stale (that test now deleted).
- test_uniqueness [DeepTransformerAdam] failed on base (d2 cut to 10 draws); fixed here by restoring the 30-draw budget.
- 8 test_formalization_map lean_dump errors on this box (TensorEngine.olean missing in the shared build), both runs.

## For the train

- Drop rows of the deleted files (test_tp_finite_slopes, test_adam_batch_feature_counterexample) from
  tests/file_times.json and tests/file_memory.json (not edited here, per instructions).
- `sharpness_deviation` (feature_softmax) has no caller in tensor_engine/, tools/ or experiments/: delete code and tests together.
