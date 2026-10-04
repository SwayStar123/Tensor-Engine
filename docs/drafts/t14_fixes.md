# T14 pre-merge fixes

## M1 — nested roots in the coefficient normal form
- Changed `tensor_engine/claims/coefficient_certificates.py:230-270`: roots are folded into the half-power normal form only when their argument contains no root, and `_power` guards its supported denominators.
- Added direct nested-root and randomized value-preservation tests at `tests/test_coefficient_certificates.py:105-124`.

## S1 — randomized normal-form semantics
- Added a fixed-seed, 100-case property test at `tests/test_coefficient_certificates.py:113-124` covering nested roots, inverse sums, literal half powers, and epsilon.

## S4 — extreme rational square-root enclosures
- Changed `tensor_engine/claims/coefficient_certificates.py:392-396` to derive scale from numerator/denominator bit lengths without converting the fraction to float.
- Added `10^-1000` and `10^1000` enclosure tests at `tests/test_coefficient_certificates.py:127-131`.
- Regenerated `formal/TensorEngine/Proofs/Coefficients/DeepTransformerAdam.lean` and `MlpTanhAdam.lean`.

## S2 — rule-model contraction gap
- Named the unconditional-link/self-score gap in both graph/forward claim prose in `tensor_engine/claims/rulecheck.py` (including `:92-94`) and regenerated `formal/TensorEngine/Generated/RuleCheck.lean`.

## S5 — dead Gain/Lerp guards
- Removed the vacuous guards at `tensor_engine/primitives/gain.py:31-32` and `tensor_engine/primitives/lerp.py:30-33` and their two exceptions from `tests/test_rulecheck.py:100-114`.

## S6 — pretrained nGPT behaviour dump
- Added `pretrained_ngpt` at `tools/behaviour_dump.py:50-72` and regenerated only `tests/golden/derivation.txt`.
- The derivation diff only appends the new graph's blocks (1,025 lines); no existing blocks changed. The execution golden was not regenerated.

## N1 — import order
- Corrected the `lru_cache` standard-library import placement in `tensor_engine/claims/coefficient_certificates.py`.

## N5 — positivity qualification
- Added the conditional two-sided-reading/self-score qualification at `tensor_engine/claims/positivity.py:597-600`.

## N6 — exception todo references
- Pointed the LP, routed-MoE backward, and softplus exception explanations to `todo P0.8.1` at `tests/test_rulecheck.py:91-96`.

## Test results
- `pytest tests/test_coefficient_certificates.py -q` — **234 passed**.
- `pytest tests/test_behaviour_dump.py::test_behaviour_matches_golden -q` — derivation **passed**; execution **failed only from platform float noise** (5,840 differing lines, starting with approximately 1e-7 to 1e-5 differences in logits/parameter sums). Per instruction, the execution golden was not changed.
- The requested combined pytest command was run and reached the same single execution-golden float-noise failure; all other observed tests passed. Its later broad `tests/test_claims.py` Lean build was stopped after the known failure was established, and the requested targeted Lean build was run separately.
- `cd formal && lake build TensorEngine.Proofs.Coefficients TensorEngine.Proofs.RuleCheck` — **passed (9072 jobs)** with linter warnings only.
