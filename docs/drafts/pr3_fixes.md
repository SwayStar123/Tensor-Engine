# PR #3 reviewer fixes

## Must-fix

1. **Envelope weight decay / Adam with positions.** `Envelope.__add__` now forms the Cartesian pairwise sums for
   envelopes of the same kind and raises `DerivationError` for mixed min/max envelopes
   (`tensor_engine/exponents.py:126-135`). Coupled weight decay preserves the correlated branches of the update-scale and
   learning-rate envelopes while evaluating every branch through `weight_decay_equilibrium`
   (`tensor_engine/calculus.py:91-121`). Added the reported `deep_transformer(... positions=...)` Adam regression
   (`tests/test_weight_decay.py:93-96`).
2. **SDE NaN and infinity.** `regime` now rejects every non-positive or NaN input with the requested positive-input
   predicate, treats an infinite noise scale as noise-dominated, and keeps an infinite batch signal-dominated
   (`tensor_engine/sde.py:62-91`). Added NaN, infinity, and boundary/tie coverage (`tests/test_claims_schedules.py:174-188`).
3. **Formalization-map claims.** The generator now gives separate single-source and sampled rule-model headlines,
   reports claim share, consistently says “reachable from”, and warns that a few large files dominate line volume
   (`tools/formalization_map.py:102-116, 139-151, 265-286`). Rule-model attribution now comes only from differential-test roots, not the
   `RuleCheck` area name or area-wide inheritance. Updated the README qualification (`README.md:194-197`), regenerated
   `docs/formalization_map.md:44-52`, and added a cheap test that every claim occurs in “Claims by bridge”
   (`tests/test_formalization_map.py:43-47`).

## Should-fix

4. **Weight-decay wording.** The `Optimizer.weight_decay`, `DecayRadius`, and `parameterize` docstrings now explain
   that default `update` sets radius = step (ratio 1), arithmetically recovers the historical lr*wd invariant,
   zero-init falls back to it, and only `init` expresses the equilibrium-radius principle. The draft now states that
   the GPU experiment validates a prediction and does not choose/fix a theory constant
   (`tensor_engine/calculus.py`, `tensor_engine/parameterize.py`, `docs/drafts/parallel.md`).
5. **One decay-radius definition.** `DecayRadius` now lives beside the optimizer calculation in
   `tensor_engine/calculus.py`; `tensor_engine/parameterize.py` imports and uses it rather than duplicating validation.
6. **Codegen weight decay assertion.** The codegen test now checks the exact
   `base_weight_decay * rule.weight_decay.value(ratios)` value, including zero for rules with no decay
   (`tests/test_codegen.py:45-55, 92-99, 122-126`).
7. **Marker codegen path.** Added public `frontend.set_multiplier_values`; generated code uses that instead of private
   `_MULTIPLIERS`. Added an end-to-end marker test on a tied-weight GPT (`tensor_engine/frontend.py:73-75`,
   `tensor_engine/codegen.py:76-83`, `tests/test_codegen.py:92-99`).
8. **Shared initialization plan.** Added `Traced.init_plan`, consumed by both `Traced.init_` and codegen, removing the
   duplicated initialization decision tree (`tensor_engine/frontend.py:159-187`, `tensor_engine/codegen.py:139-143`).
9. **Unsupported optimizer configs.** `codegen.generate` accepts `optimizer=` and fails clearly for engine transform or
   sphere configurations rather than silently dropping them; a regression test covers this
   (`tensor_engine/codegen.py:128-138`, `tests/test_codegen.py:122-126`).
10. **Explicit regime tie.** `regime` explicitly returns SIGNAL at `batch >= boundary` while deriving the boundary
    powers from the claim, so claim term ordering no longer controls ties (`tensor_engine/sde.py:62-91`).
11. **Scope of the SDE claim.** `regime` and `TrainingScale.measured` document that the result covers SGD on a local
    quadratic and that metric-weighted Adam B_noise is an unproved extension (`tensor_engine/sde.py:62-91`).
13. **Freshness.** Covered by item 3's all-claims-in-generated-list test.

## Nits

- Publicized claim-reader scan helpers, moved `importlib` to the imports, reused `claim_names`, and removed the second
  full calculus scan (`tensor_engine/claim_readers.py:8-24,51-52,75-115`, `tools/formalization_map.py:91-116`).
- Changed the claim prose to “exact for an exact full-rank polar” and regenerated its Lean statement
  (`tensor_engine/claims/schedules.py`, `formal/TensorEngine/Generated/Schedules.lean`).
- Replaced `tempfile.mkdtemp()` with pytest's `tmp_path` fixture (`tests/test_codegen.py:45-55, 92-99, 122-126`).

## Test results

- `pytest tests/test_weight_decay.py tests/test_codegen.py tests/test_formalization_map.py tests/test_claims_schedules.py tests/test_behaviour_dump.py tests/test_claims.py -q`: 111 tests passed, including the execution behaviour dump; the command was interrupted during the long derivation dump because of the environment time limit. The behaviour-dump golden files were not modified.
- `cd formal && lake build`: environment limitation: the clean build was still compiling after 15 minutes and was
  stopped. Consequently the 20-minute map generator could not be run against a completed tree.
- `python -m tensor_engine.claims --write`: passed; regenerated the changed Schedules claim statement.
- `python -m tools.formalization_map --write`: not run because the Lean build did not finish. The checked-in doc's
  affected headline was updated from the prior generated counts, but the complete generated block needs regeneration
  when a built Lean tree is available.
