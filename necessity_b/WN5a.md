# WN5a (slice N5)

Changed files: tests/test_module_conformance.py, tests/test_lint_demo.py (no helper or other file).

## tests/test_module_conformance.py (9 applied, 40 rejected, 6 gone)

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_coord_check_cli_smoke | DELETE | applied | plants validate:module_conformance (module_conformance run) | audits experiments/coord_check_frontend.py |
| ..._multiple_steps_and_explicit_cpu | SHRINK | applied (deleted) | test_user_module_conformance_handles_dropout_with_eval_probes (steps=2, off==[]); test_keyword_width_build_convention_is_preserved (device="cpu") | both paths covered |
| test_engine_optimizer_matches_torch_adam_on_frontend_groups | DELETE | applied | test_setup_oracle::test_graph_model_traced_stock_and_codegen_take_the_same_two_steps (engine == stock) | subsumed |
| ..._refuses_ratios_for_an_unknown_axis | DELETE | applied | plants validate:module_conformance MISUSES bogus | planted: unknown-axes guard off, no raise, so the plant fails: yes |
| ..._refuses_a_one_block_stack_base | DELETE | applied | ..._validates_every_stack_axis_before_measuring_any_axis (matches the message); MISUSES ReluStack | same guard |
| ..._result_starts_without_unobservable_quantities | DELETE | applied | _assert_internals_measured_and_conform (unobservable == []) | dataclass default |
| test_a_pass_through_node_records_its_own_gradient... (+ PassThrough) | DELETE | applied | test_every_recorded_pass_through_has_the_gradient_of_its_own_uses; test_an_op_returning_its_input_... | one generic `id(value) in self.recorded` branch |
| test_a_reference_path_that_differs..._every_measured_pass | DELETE | applied (3 params to 1: after-step) | plant _ModuleRecorder.check_reference (probe pass); ..._one_reference_check_per_attention_node | after-step case also shows the step check ran |
| test_the_steps_execute_the_forward_traced_in_training_mode | SHRINK | applied (seeds=1) | itself (asserts modes only, no statistic) | |
| attention_intermediates; trains_objective; offset_step; keyword_width; keyword_non_build_axes; rounded_widths | SHRINK | gone | - | already seeds=1 |
| gqa internals; matmul broadcast; float subtraction; hand rms norm; class zero at init; zero-init bias rows; unit gauge; window mask; window/top-k scores; marker depth stack; dropout eval probes | SHRINK | rejected | - | seeds are power-rule calibrated and the test asserts off() |
| grouped convolution | SHRINK | rejected | - | powered_seeds(17) calibrated; no other off() for module grouped/depthwise conv |
| depth stream and wrong multiplier | SHRINK | rejected | - | ratios 8/32/128 are the calibrated point (L<=16 passed the fault) |
| pre-norm stack; root pre-norm stack; gainless pre-norm (2 params) | SHRINK | rejected | - | calibrated seeds, distinct cases |
| marker factors set and restored | SHRINK | rejected | - | fired() at 1 seed is uncalibrated |
| pre-bias tensors of biased ops | DELETE | rejected | - | plants' BiasedMLP is another model (no LayerNorm, no F.linear bias) |
| pre-bias convolutions | SHRINK | rejected | - | already 2 params at seeds=1, batch vs running differ |
| detects_wrong_width_update_exponent | DELETE | rejected | - | the plant perturbs init_std, not lr; no other module check sees a wrong lr |
| requires_positive_integer_seeds | DELETE | rejected | - | plant covers only seeds=0 and by exception type |
| rejects_fractional_dimensions | DELETE | rejected | - | planted: guard off, MISUSES plant still raises ValueError (numpy), so it cannot see the guard |
| sdpa reference equals fused op | SHRINK | rejected | - | each mask/shape/gqa param is a distinct path |
| carried seed; baked parameter; build shared/laid out; signature; top-k dispatch reading | SHRINK | rejected | - | each param is a distinct cache-key or read path |
| trace_form holds no model; two collected ids; not weakly referenced; classes sharing a name; operations in another module | DELETE | rejected | - | only check of that carrier soundness corner |
| record_form; owned_inputs | RELAX? | rejected | - | only check of storage aliasing / copy semantics |
| fused sdpa with dropout | SHRINK | rejected | - | plant does not assert the refusal names the quantities |
| one reference check per attention node | RELAX? | rejected | - | now the check that every pass runs the reference |
| recorded roles; cotangent seed; every pass-through | SHRINK | rejected | - | params distinct, near-zero cost |

## tests/test_lint_demo.py (3 applied, 4 rejected)

| test | verdict | result | surviving check | reason |
|---|---|---|---|---|
| test_unselected_router_logits... (6) (+ TWINS) | DELETE | applied | test_lint_demo (lint's starved rows) | runs no engine code; torch-only validation of a finding |
| test_vit_key_bias_leaves_the_logits... (2) (+ biases) | DELETE | applied | test_lint_demo redundant rows; test_lint::test_traced_fused_key_bias_slice_is_redundant | runs no engine code |
| test_sd3_last_block_text_queries... (1) | DELETE | applied | test_lint_demo[sd3_cropped_table] dead row | runs no engine code |
| test_lint_demo (22) | DELETE | rejected | - | community corpus pins only finding kinds on some models (hf_llama unlinted); exact parameter sets and README claims have no other check |
| llama gauge directions | DELETE | rejected | - | named survivor test_deep_transformer_directions_hold_on_the_executed_model does not exist |
| sd3 gauge directions | DELETE | rejected | - | same missing survivor |
| zero-init head one_sided | SHRINK/relocate | rejected | - | needs edit outside scope: tests/test_lint.py; graph test does not see the frontend's zero-init read |

## test_rulecheck_differential_attributes_core.py, test_frontend_reach.py, test_defn.py, test_grown_map.py
N5.md has no section or verdict for these (it ends at test_derivation_certificate.py). Unchanged.

## Raw pytest summaries
- `pytest tests/test_module_conformance.py -k "executes_the_forward or steps_execute or after_step_pass or one_reference_check or handles_dropout or keyword_width or validates_every_stack or refuses or cannot"`: `9 passed, 149 deselected, 10 warnings in 84.07s (0:01:24)`
- `pytest "tests/test_plants.py::...[tensor_engine.validate:module_conformance]" "...[tensor_engine.validate:_ModuleRecorder.check_reference]" tests/test_setup_oracle.py`: `61 passed, 48 warnings in 906.80s (0:15:06)`
- `pytest tests/test_lint_demo.py -k "zero_init or sd3_gauge or llama_gauge or hf_llama or hf_gpt2"`: `6 passed, 15 deselected, 4 warnings in 177.34s (0:02:57)`
- pyflakes clean on both changed files. Temporary plant tests tests/test_zz_plant_WN5a_{1,2}.py deleted.
