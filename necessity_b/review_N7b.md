# review_N7b (paths under /home/user/Tensor-Engine)

| file | cut | verdict | reason |
|---|---|---|---|
| tests/test_first_step_mhc.py | delete test_a_profiled_gradient_reaching_a_read_of_copies_is_refused | MUST-FIX (revert) | Survivors call `step_constants._profiled` directly, never its two call sites (step_constants.py:2206, 2338). Planted: both call sites changed to plain `rule.backward(g)` (copy of the tree). Removed test FAILED (raw ValueError in linear.py:463 instead of UnsupportedFirstStepError); test_first_step_concat_slice.py + rest of mhc passed (50 passed); the plant also calls `_profiled` directly. Test takes 1.4 s. |
| tests/test_gradient_peak.py | premised-peak controls: no-offset measurement dropped | MUST-FIX (revert) | The claim "no-offset graph is identical to normalised_projection" is false: offset_projection(False, "layer") has ln_r norm_kind 'layer', normalised_projection has 'rms' (printed the ops). No survivor measures the no-offset LayerNorm first step. Docstring states the false identity. |
| tests/test_orthogonaliser.py | delete the quintic exact-derivative test and the cubic Newton-Schulz test | MUST-FIX (revert) | tensor_engine/newton_schulz.py:9-13 says both are checked "in the tests"; the shipped Stated "newton-schulz quintic not monotone" prints p'(1/160) < 0, which only the deleted test verified (the witness test does not check the derivative; no Lean). Both about 0 s. |
| tests/test_private_docs.py | 11 doc-prose tests / cases deleted | OK, with MUST-FIX (dead code) | Private-doc prose only; shipped statements kept. But `removed_vocabulary_in(root, skip)` in tests/test_claims.py:39 loses its only `skip` caller: the parameter is dead. |
| tests/test_nondegeneracy.py | delete test_preferred_duals_are_no_harder_than_highs | OK, with MUST-FIX (dead code) | `nd.witnesses` has no caller outside tests, so no user-observable change. `Witness.highs` (nondegeneracy.py:89, 401) is now read nowhere. |
| tests/test_nondegeneracy.py | delete test_preferred_supports_are_short (red at base) | OK | Row counts are representation. Attained names / witness sizes are of the test-only witness report; grown-row attainment kept by test_adams_grown_rows_rest_on_their_stated_premise. |
| tests/test_nondegeneracy.py | delete test_unknown_zero_parameter | OK | onset.onset calls zero_params first; plant onset:zero_params (refusals_3) covers the refusal. |
| tests/test_claims_act_lower.py | fewer v / q / box points (5 tests) | OK | No branch on the dropped points; kept v <= 1 and large v; constant pins are point-independent. |
| tests/test_claims_act_lower.py | 0.01/1 dropped from every-scale brackets | OK | Both in VARIANCES, run by test_quadrature_constants_lie_in_the_brackets. |
| tests/test_claims_act_lower.py | delete 6 numeric illustrations | OK | Proved claims / test-local formulas; constants.py stays held by the bracket tests, derivatives by autograd test. |
| tests/test_claims_adam_positions.py | local-arithmetic tests (3) and local moment laws | OK | No engine code; ADAM_DAMPING assertion kept. |
| tests/test_claims_adam_positions.py | tested-use cancel / zero gradient / invalid positions | OK | test_sign_response rademacher asserts ratio 0 on cancellation; plant (refusals_5) has zero update and 0.5. |
| tests/test_claims_depthmix.py | 3 tests | OK | No engine code, Lean proofs; generated currency by test_claims. |
| tests/test_claims_limits.py | composed reading deleted; 30 cases to 3 | OK | Claim terms pinned and drive the rule; each activation and several depths kept. |
| tests/test_claims_norm_limit.py | test_init_scale deleted; init_eps0 one width | OK | Monte Carlo of a Lean claim no rule reads; exact identities kept. |
| tests/test_claims_trained_gain.py | prose asserts; gain absorption test | OK | Representation pin; Lean gains_absorb. |
| tests/test_claims_transpose_limit.py | out-of-hypothesis control | OK | Runs only the claim transcription (claims/vardim_recursion), no rule reads it. |
| tests/test_coefficient_certificates.py | tiny set == to <= | OK | A new tiny coefficient still fails. |
| tests/test_coefficient_certificates.py | fixed-norm 48 to 8 cases | OK | Endpoints kept, incl. vacuous bound; formula at 1e-14. |
| tests/test_coefficient_certificates.py | norm backward autograd deleted | OK | test_lean_differential_norm rmsnorm vjp against torch_ops.norm; Lean bound. |
| tests/test_coefficient_certificates.py | stream executed-model part; head_dim 16 | OK | Removed part compared nothing to the bound; head_dim 1 and 4 keep both regimes. |
| tests/test_constraints.py | MUON fit cases | OK | test_ball_rules / test_stiefel_rules run parameterize with MUON (a binding constraint raises). |
| tests/test_damping.py | report asserted on 7 of 11 | OK | Degree assert kept for all 11; skipped ones expect False, same as kept classes. |
| tests/test_damping.py | 2 local-arithmetic tests; shared derivation via copied | OK | No engine code; derivation built before monkeypatch, deepcopy per use. |
| tests/test_grades.py | degenerate SOAP basis | OK | Illustration of a stated assumption; basis dependence kept by test_soap_is_not_covariant_when_executed. |
| tests/test_gradient_peak.py | SGD only for loss-over-scaled-dim | OK | UNIT_LOSS_GRADIENT added from seed_read_params, optimizer-independent. |
| tests/test_gradient_peak.py | adam/muon with/without peak | OK | Tautological given grad_peak None (survivor). |
| tests/test_gradient_peak.py | 12th-step slope | OK | Derived delta and gap still asserted exactly; first step measured. |
| tests/test_gradient_peak.py | measurements split out of parametrized tests | OK | Run once; execution does not depend on the gradient scale. |
| tests/test_keymask_diagonal.py | T=12 | OK | T=1, 5 cover every mask branch. |
| tests/test_lint_precision.py | shared derivations; blocks=2 | OK | lint derives with the same default assumptions; training goes to parameterize either way. |
| tests/test_refused_rules.py | test_engine_optimizer | OK | Raised in _groups before EngineOptimizer. |
| tests/test_release_stage1.py | 3 coord tests | OK | Audits of experiments/ code (CLAUDE.md). |
| tests/test_share_bound_properties.py | ADAM only | OK | Owner sets are graph-only; SGD propagation is the same code. |
| tests/test_storage_covariance.py | scale 0.4; rotation control | OK | Both sign branches kept; elementwise action pinned directly. |

Outside this review's files: tests/test_backward_scale.py (another batch) now imports numpy unused, a new ruff-F401 that fails tests/test_code_check.py::test_repository_has_no_violation_beyond_the_allowlist_and_no_stale_entry. That test also reports other violations and stale entries not from these files.
