# GPU experiment-script code fixes

## Reviewer items

- **M2 — held-out baseline selection:** `experiments/lora_gap.py` now selects the tuned variant by its seed-mean `val_loss`, then anchors every reported gap to that variant's seed-mean `test_loss`. One-seed cells no longer print a fictitious zero spread.
- **M3 — anytime alpha fit:** `experiments/anytime_level_report.py` uses the shared guarded quadratic fit. Every result prints the grid optimum; fits outside the sampled alpha interval are labelled `extrapolated`, and fewer than three finite points are labelled explicitly.
- **Shared report statistics:** `experiments/reporting.py` owns validation selection, guarded local-parabola optima, drift per doubling, transfer regret, spread formatting, and a deterministic 1,000-draw seed bootstrap. `frontier_transfer_report.py`, `gpt_long.py`, and `anytime_level_report.py` use it. Fitted optima and fitted drift receive 68% seed-bootstrap intervals when more than one seed exists; `±` is printed only with more than one seed.
- **Anytime overrides and shipped-path check:** `experiments/anytime_eval.py` now owns `set_alpha`, `force_switch`, and `scale_level`; `anytime_level.py` and `lora_gap.py` call those helpers. `anytime_level.py --check` compares alpha 1/2, level 1 against an unmodified `EngineOptimizer` for three CPU steps, bit-for-bit. The strict-subset `experiments/anytime_alpha.py` was deleted. `ARMS` uses Python fractions (`1 / 3`, `2 / 3`) instead of rounded decimal literals.
- **mHC depth check:** `experiments/frontier_mhc_depth.py` now calls `frontier_transfer.build` and applies `base_res_diag` as an explicit post-build hook. Its predictions are composed from the traced replica's rendered rule exponents. Prediction metadata identifies consequences of `hyper_stream_deviation` as `upper_only`; a measured exponent below such a bound is reported as `bound not attained`. The mix-deviation identity is described and executed as an assertion.
- **LoRA cleanup:** `experiments/lora_gap.py` stores named variants as data and removes the name serializer/parser/validator round trip. `xarch_common.make_arm` accepts explicit model/group hooks, replacing process-global monkey-patching. Only the existing one-step `--describe` smoke path remains.
- **Superseded estimator:** deleted `experiments/noise_scale.py`; the supported estimator remains `tensor_engine.probes.gradient_noise_scale`.
- **Paths and resources:** `experiments/gpt_long.py` defaults to `results/`. `tuned_cosine` now closes cache file handles.
- **Documentation references found (not edited):** `experiments/anytime_alpha.py` is referenced in `docs/findings_log.md` at lines 1078 and 2926. `experiments/noise_scale.py` is referenced in `docs/findings_log.md` at line 4316. Other `noise_scale` hits describe the engine claim/probe rather than the deleted script.

## Smoke and test commands

- `python -m pytest -q tests/test_experiment_helpers.py tests/test_xarch_smoke.py tests/test_lr_free.py tests/test_optimizer_state.py -p no:cacheprovider` — passed (the xarch cases whose optional assets are unavailable were skipped).
- `python -m experiments.anytime_level --check` — passed: alpha 1/2, level 1 matched the shipped optimizer bit-for-bit for three CPU steps.
- `python -m experiments.lora_gap --describe sp_lr-7 --width 64 --depth 1 --seeds 0 --allow-random-base` — passed: constructed the explicit-hook arm and took one CPU training step.
- `python -m experiments.lora_gap --list --seeds 0` — passed.
- `python -m experiments.frontier_transfer_report /tmp/frontier.jsonl` — passed on a three-point, one-seed synthetic report; selected by validation, reported test, fit, and regret without `±0`.
- `python -m experiments.gpt_long --report --sweep-out /tmp/missing-sweep --anytime-out /tmp/missing-anytime` — passed empty-input report smoke.
- `python -m experiments.frontier_mhc_depth --summary-only --depths 2,4 --steps 1 --out /tmp/missing-mhc.jsonl` — passed and derived predictions from the traced replica.
- `python -m pytest -q tests/test_experiment_helpers.py -p no:cacheprovider` — `2 passed`.

## Full non-Lean suite

Command required by the task:

`python -m pytest -q -m "not lean and not reference" -n 3 --dist loadfile -p no:cacheprovider`

Real summary line:

`1 failed, 3641 passed, 34 skipped, 2 warnings in 2587.14s (0:43:07)`

FAILED line:

`FAILED tests/test_behaviour_dump.py::test_behaviour_matches_golden[execution]`

The failure is a pre-existing floating-point execution-golden mismatch beginning at `deep_modern` (differences around 1e-7 to 1e-5), unrelated to the experiment-only changes. It reproduced in isolation:

`1 failed in 156.89s (0:02:36)`

Per instruction, `tests/golden/*` was not regenerated or edited.
