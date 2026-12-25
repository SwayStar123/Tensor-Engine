F200-L02 | DONE | 9 deletable groups in tests/test_[g-o]*.py: ~1,760 lines, up to ~2,300 recorded seconds; test_lint_demo (884 s) and a duplicate witness audit (641 s) dominate

Scope: 77 files at master bbf02df (`test_frontend*`, `test_lean_*`, `test_lineage*` skipped). All were triaged from
test names, docstrings and imports; 16 were opened. Files not listed got no finding, which for the unopened ones means
"not examined in depth", not "clean". Nothing was run.

Seconds: `tests/file_times.json` records per file, except `test_generality_audit_lean.py` (per test). A `~` value is
the file's seconds split by item count, an estimate. `test_land.py` and `test_init_moment.py` have no row (new in bbf02df).

## Ledger

| file::id | lines | seconds | class | guarantee line | confidence |
|---|---|---|---|---|---|
| test_lint_demo.py::* (7 functions, 34 items) | 405 | 884 | e | audits `experiments/lint_demo.py` on pinned HF/timm/diffusers builds; `lint`'s kinds stay under test_lint.py and test_lint_gauge.py::test_rules_hold_on_the_executed_ops. README:455 cites this file and must drop the clause | medium (protectors read by docstring only) |
| test_generality_audit_lean.py::test_every_witness_row_reads_an_attains_role[0..65] | 5 | 641 | g | same `_assert_every_row_cited` as test_every_configuration_with_a_downstream_divisor_derives (143 configurations, same file); an uncited row is reported by the engine itself (`nondegeneracy.ParamReport.flags`) | medium (both opened; the graph sets differ) |
| test_gauss_quad.py::test_enclosures_contain_the_reference_and_are_tight (containment assert), test_hermite_coefficients_contain_their_references, test_mehler_enclosure_contains_the_reference, test_derivative_mehler_enclosure_contains_the_reference, test_nested_laplace_integral_over_a_box, test_log1p_and_expm1_expectations, test_an_rms_range_holds_its_input | ~75 | ≤723 (file; split unknown) | d | containment is `expectRat_sound` (Proofs/Core/Gauss.lean:932), `Mehler.sound` / `correlation_mem_enclosure`, `Nest.integrate_sound`; keep the tightness asserts and the program-vs-torch boundary test | medium (theorem names opened, statements not read) |
| test_liveness.py::test_demand_matches_autograd[seed 1, 2] | 0 (one decorator) | ~≤180 | c | seed 0 of the same test; liveness reads structure, not the draw (read analysis is in the verified core) | medium (`check` not opened) |
| test_library_api.py::test_readme_quickstart_training_learns[1..15] | 0 (one decorator) | ~38 | c / f | seed 0 of the same test; its docstring records the 16-seed spread (0.45-0.62), a finding | high |
| test_liveness_heldout.py::*[seed 1] (7 functions, 8 items) | 0 | ~28 | c | seed 0 of each | medium |
| test_head_score_tails.py::test_head_mean_square_converges_while_the_max_follows_the_product_law, test_smallest_weight_over_heads_is_a_power_of_heads, test_changes_only_head_shares_grow_with_heads, test_stable_query_hypothesis_is_not_automatic (6 items) | ~130 | ~19 | f | finding kept in docs/findings.md:68 (head-averaged scores); the stated assumption stays under test_growing_heads_state_the_head_average_reading | medium (one body opened) |
| test_learning_rate_transfer_instance.py::test_engine_step_is_genx_step and _two_steps, seed and eta axes; test_learning_rate_transfer_sp_tanh.py::test_engine_sp_steps_are_genx_steps, seed and kappa axes; test_learning_rate_transfer_zero_readout.py::test_executed_loss_ignores_hidden_lr_exponent, seed axis | 0 | ~18 | c | one seed and one base constant per test: the step identity is exact (rtol 1e-11) at any draw | low (one body opened) |
| test_hdepth_adversary.py::* (3 items) | 67 | 8 | e | tests private helpers of `experiments/hdepth_adversary.py`; the Adam transform has its conformance case | high for class; protector not opened |
| test_muon_susceptibility.py::* (2 items) | 31 | 8 | e / d | tests `experiments/muon_susceptibility.py`; its claim's `used_by` reads "not yet consumed by the engine" (claims/post_filter.py:129) | high |
| test_order_one_cert.py::test_certificate_lines_fit_the_width | 5 | ~3 | a | line width of generated Lean; currency is test_certificate_files_are_current | high |
| test_land.py::* (26 functions) | 409 | none recorded | e | tests `tools/land.py`, which ships nothing; the tests rule exempts only the scheduler and caches | medium: CLAUDE.md makes land.py the only way to land, so this is a judgement call for the owner |

## Totals per class

| class | groups | lines | seconds |
|---|---|---|---|
| a | 1 | 5 | ~3 |
| b | 0 | 0 | 0 |
| c | 4 | 0 (axes) | ~264 |
| d | 1 | ~75 | ≤723 |
| e | 4 | 912 | 900 + test_land (unrecorded) |
| f | 1 | ~130 | ~19 |
| g | 1 | 5 | 641 |
| h | 0 | 0 | 0 |

No class h: the three `xfail`s are `strict=True`, `require_pinned` asserts, and the two `skipif`s (CUDA, fork) name
their reason. No class b found; the 12 files mentioning mutants or plants were not opened for it.

## Three strongest finds

1. `test_lint_demo.py`, 884 s: a whole file auditing an `experiments/` demo on third-party models.
2. `test_every_witness_row_reads_an_attains_role`, 641 s for 5 lines: the assertion already runs inside the
   143-configuration test beside it.
3. `test_gauss_quad.py` reference-containment tests: mpmath re-checks of enclosures the core proves sound; the file
   costs 723 s and its per-test split should be measured before cutting.

## Not checked

- `test_module_conformance.py` (1,098 s), `test_hdit.py` (1,028 s), `test_null_blocks.py` (466 s),
  `test_measurable.py` (392 s), `test_norm_eps_dominance.py` (344 s): names and docstrings only.
- The 1,555 s of `test_every_configuration_with_a_downstream_divisor_derives` (four configurations take 66-107 s each)
  was not examined for redundancy.
