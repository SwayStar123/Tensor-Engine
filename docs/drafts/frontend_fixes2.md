# Frontend review fixes (temporary merge report)

## Changes

- **M1 — pretrained gauge safety:** `tensor_engine/frontend.py:234-242` and generated runtime in
  `tensor_engine/codegen.py:94-105,221-235` reject non-unit multipliers for pretrained checkpoint parameters.
  Tests: `tests/test_codegen.py:206-227` exercises both `Traced` and generated code.
- **S1 — setup ordering and names:** `tensor_engine/frontend.py:67-75,157-163` normalises PyTorch's
  `.parametrizations.<attribute>.original` names. Generated code performs the same mapping at
  `tensor_engine/codegen.py:50-82`. `init_`, `param_groups`, and multiplier application now work in every order;
  repeat application reaches the intended error. State-dict renaming is documented at
  `tensor_engine/frontend.py:223-230`, `tensor_engine/codegen.py:94-99`, and `README.md:86-91`.
  Tests: `tests/test_codegen.py:187-203` covers all six orders in both paths.
- **S2 — one multiplier entry point:** removed generated `apply_factors`; `apply_multipliers` now installs both
  parameter parametrizations and free-factor hooks (`tensor_engine/codegen.py:94-112`). Existing callers and docs
  use the single entry point.
- **S3 — report lifecycle:** deleted `docs/drafts/frontend_fixes.md`; this file replaces it until merge.
- **S4 — structural parameter dispatch:** `tensor_engine/frontend.py:568-625` probes operations structurally to
  distinguish metadata/layout transformations from value maps without an op-name allowlist. Regular one-parameter
  maps require a fixed O(1) constant, finite nonzero value and derivative, and a unit multiplier; their assumption
  is attached to the graph and included in `Derivation.stated` (`tensor_engine/graph.py:163`,
  `tensor_engine/solve.py:988-991`). Multi-parameter arithmetic remains an error. Tests:
  `tests/test_frontend.py:53-102` covers every requested layout, metadata, and value-map expression.
- **Nits:** `_Scale` is module-level (`tensor_engine/frontend.py:78-84`); code generation evaluates each multiplier
  once (`tensor_engine/codegen.py:225-230`); generated `init_` accurately documents pretrained omission
  (`tensor_engine/codegen.py:50-52`); constant `F.rms_norm` gains are treated as constant O(1) gains
  (`tensor_engine/frontend.py:767-779`, tested at `tests/test_frontend.py:114-126`); `plain_step` requires an
  executable transform (`tensor_engine/parameterize.py:93-95`), so unexecuted Adafactor is not emitted as plain
  groups (`tests/test_weight_decay.py:204-208`); tied parameter names receive one shared original and one scale
  parametrization per use (`tests/test_codegen.py:230-250`).

## Results

- `python -m pytest -q tests/test_frontend.py tests/test_codegen.py tests/test_weight_decay.py -p no:cacheprovider`:
  **121 passed**.
- `python -m pytest -q -m "not lean and not reference" -n 3 --dist loadfile -p no:cacheprovider`:
  **3506 passed**; expected environment failures recurred: Python 3.12 `Fraction` positivity formatting and missing
  xarch CIFAR data. `test_behaviour_dump.py::test_behaviour_matches_golden[execution]` also reported floating-point
  last-bit drift; per instruction, the golden was not regenerated. One test-authoring scope error in the new
  constant-gain test was fixed afterward and verified in the targeted suite.
- No Lean build and no golden/test generation were run.
