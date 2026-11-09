# Audit group 3 - task 108

## Findings

- O-1a: `state_moments` declares executed moment categories on leaves; wrappers forward or union them. Range and compounding read state even beneath Sphere and Relative normalisation. `second_moment_sized` separately declares which running denominator sets the final size. The old flag has no alias.
- O-1b/O-1c: raw constraints retain the inner step-size declaration, moving-beta assumption and hybrid clocks. Normalised/tangent spheres and trust ratios set their size externally. Grafted state unions both parts, but sizing and second-moment bias correction come from the norm part. This uses existing transform/constraint composition rather than optimizer names.
- O-3: lag responses accept optional executed betas. Orthogonal uses `momentum_filter`, including emitted beta1 under slow memory; without betas it returns None. Dual, UnitRMS, lag_count and lag_bounds forward betas; rank-auto's existing undetermined-lift record handles the refusal. Controls compare against a fixed-memory transform executing the same beta1.
- A2-2: removed the assumption flag. Signed rank-one lifts compare total gain using existing optimizer lr and structure/rank rules, plus update_gains. **Necessary refinement to the task wording:** comparing unit-entry action alone gives polar Muon a false lower bound and Shampoo2 the wrong bound direction. Polar entry scaling cancels its action difference; Shampoo2's inverse singular map gives a negative total difference (upper bound); AdaMuon retains its positive difference (lower bound), and Adam at one use has zero. Tests derive expected gains from separate rank-one control derivations. Missing optimizer/undetermined gains and opposing upstream directions refuse with reasons.
- O-7: deleted identical SignOrthogonal.execute; removed torch_precond's newton_schulz re-exports, KINDS and chain_direction; removed Chain.normalises_gradient. Searched tensor_engine/, tests/, tools/, experiments/ before deletion and repointed all callers to actual transform/entry/registry APIs. Historical findings-log references are historical records, not callers. No compatibility aliases.

## Goldens and generated files

`python tools/behaviour_dump.py derivation --update` completed successfully. The derivation golden has **zero changed lines**, so there is no line-by-line diff to explain. Its coefficient tables and fixed-memory rank examples are unchanged; the corrected state inventory, assumptions, hybrid raw-sphere acceptance and signed first-step bounds are covered by targeted tests.

Execution golden: **none expected**. Transform execution, fixed-memory coefficients and inputs are unchanged; SignOrthogonal inherits the byte-equivalent parent method. Range/state/schedule/bound metadata is outside the execution dump. Neither tests/golden/execution.txt nor tests/golden/execution_rules.json was regenerated.

`python -m tensor_engine.claims --write` updated only documentation comments in:
- formal/TensorEngine/Generated/Calculus.lean: removed chain_direction reference in favour of Rotated.execute.
- formal/TensorEngine/Generated/Pairing.lean: orthogonalise now points to its real newton_schulz module.

No Lean build was run. Other generators have no changed inputs.

## Pytest summaries

All commands use C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe, PYTHONUTF8=1, `-q -p no:cacheprovider`, and at most `-n 2`. Default basetemp is .pytest-tmp.

- Audit + calculus initial check: `58 passed, 1 xfailed in 21.00s`.
- Initial new bounds tests had an incorrect output name in the test itself; corrected to the model's h1 without changing graph inputs or tolerances: `4 failed, 13 passed, 1 xfailed in 3.63s`.
- Signed-gain controls + audit check (isolated .pytest-tmp-rank while the main run owned .pytest-tmp): `18 passed, 1 xfailed in 7.03s`.

- Required optimizer/state/precision/SDE batch: `1034 passed, 17 xfailed in 839.01s (0:13:59)`.
  Command files: tests/test_generality_audit_calculus.py tests/test_calculus.py tests/test_sde_post_filter.py tests/test_bounds_rank.py tests/test_precision_stagnation.py tests/test_precision_rounding.py tests/test_precision_range.py tests/test_precision_lint_executed.py tests/test_precision_accumulation.py tests/test_update_norms.py tests/test_optimizer_state.py tests/test_compounding_bias.py tests/test_batch_duration.py tests/test_beta_clocks.py tests/test_constraints.py tests/test_relative.py tests/test_lag_count.py tests/test_rank_reading.py tests/test_orthogonaliser.py (`-n 2`). Bounds and audit controls are rerun below after the signed-total-gain refinement.

- Importer, signed-bound and golden batch: `798 passed, 1 xfailed in 302.02s (0:05:02)`.
  Command files: tests/test_generality_audit_calculus.py tests/test_bounds_rank.py tests/test_claims_calculus.py tests/test_claims_muon_limit.py tests/test_claims_net_law.py tests/test_claims_pairing.py tests/test_claims_position_pairing.py tests/test_claims_updates.py tests/test_exact_arithmetic.py tests/test_rank_regime_measured.py tests/test_behaviour_dump.py (`-n 2 --dist loadfile`). This includes the final signed-gain and emitted-beta controls and the derivation-golden test.

Remaining final verification summaries will be appended below.

## Open

O-4 remains strict xfail, unchanged, owned by task 79. Slow-memory lag validity remains explicitly undetermined until emitted betas are supplied; no fixed-beta substitute is used. No group-3 finding is being hidden behind an xfail or opt-out.
