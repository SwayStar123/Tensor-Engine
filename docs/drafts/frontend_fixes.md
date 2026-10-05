# PyTorch frontend review fixes

Date: 2026-10-05. Branch: `review-fixes`.

## 1. Executable gauge and free-module multipliers

- `tensor_engine/frontend.py:198-240` adds `Traced.apply_multipliers`. It installs a
  `torch.nn.utils.parametrize` multiplier on every named parameter use, including biases and every occurrence of a
  tied parameter. The stored parameter remains the optimizer leaf, so both the forward value and its gradient have
  the gauge factor. It also installs the derived output factors for modules declared through `trace(free=...)`.
- Missing factors for a free module are rejected rather than treated as one (`tensor_engine/frontend.py:229-237`).
  This closes `docs/todo.md` P3.19a; the item is marked done at `docs/todo.md:574-575`.
- `tensor_engine/codegen.py:76-94,122,138-139,201-204` emits the same per-use parameterizations in the standalone
  module. `apply_multipliers(model)` also applies free-module output factors, while the older `apply_factors` entry
  point remains the focused operation used by existing callers.
- `README.md:80-83` now shows the required ordering: initialise and construct groups while names still match the
  original model, then apply forward multipliers, then construct the optimizer from those groups.

Tests: `tests/test_codegen.py:104-141` compares an MLP and a one-block GPT in the multiplier-free (muP) and unit-init
gauges. It checks the effective forward result and first Adam update for both `Traced.apply_multipliers` and generated
standalone code. The pre-fix unit-gauge forward comparisons fail because no `Rule.multiplier` is applied. Existing
tied-head/free-factor and standalone-import tests continue to cover those paths.

## 2. Parameter-only expressions

- The blanket “return the first parameter” shortcut was removed. `tensor_engine/frontend.py:545-567` now passes
  through only explicit layout/view operations, rejects arithmetic involving multiple named parameters, and rejects
  unsupported elementwise transforms with the operation and parameter name in the error.
- The HDiT `scale.sqrt()[:, None, None]` case is retained under an explicit condition: the traced initial parameter
  must be a fixed, strictly positive O(1) constant in every build. Under that condition both `sqrt(scale)` and its
  derivative are O(1), so the parameter and chain-rule exponents are unchanged. Non-positive or non-constant cases
  are rejected rather than guessed.

Tests: `tests/test_frontend.py:20-59` verifies that the HDiT-style square root traces, `square()` raises a named
`FrontendError`, and `a + b` raises an error naming both parameters. The existing full HDiT frontend tests also pass.

## 5. Preserve pretrained checkpoint parameters during init

- `tensor_engine/frontend.py:159-196` documents and implements the distinction already present in `Param`: an init
  plan omits parameters with a truthy `Param.pretrained`, while fresh frozen parameters remain in the plan. `init_`
  now executes the plan by name rather than zipping it with every model parameter, which is necessary for a sparse
  plan.
- Codegen consumes the same `init_plan`, so pretrained names are absent from generated `INIT` without a second
  implementation.

Tests: `tests/test_frozen.py:252-268` seeds a model with checkpoint-like values and verifies all pretrained frozen
weights and biases survive `init_`, the trainable weight is initialised, and an otherwise equivalent fresh frozen
weight is still initialised. Before the fix the pretrained assertions fail.

## 8. Functional norm arguments

- `tensor_engine/frontend.py:716-735` reads `F.normalize`'s positional or keyword `p` and rejects every value other
  than 2 because the IR's `l2` norm primitive does not model other p-norms.
- The same block now detects `F.rms_norm(..., weight=...)`, records that parameter, and builds a gain-bearing norm op
  using it. `eps` is deliberately absent from the exponent IR, consistently with the existing `nn.RMSNorm` and
  `nn.LayerNorm` module path: under the norm primitive's explicit nondegeneracy assumption it changes an O(1)
  constant, not a scaling exponent.

Tests: `tests/test_frontend.py:62-68` verifies that `p=1` is rejected and that a functional RMSNorm weight is the norm
op's recorded gain parameter. Both cases failed before the fix (respectively silent L2 modelling and a missing gain).

## Test results and omissions

- `python -m pytest -q tests/test_codegen.py tests/test_frontend.py tests/test_frozen.py tests/test_hdit.py -p
  no:cacheprovider`: **72 passed**.
- Requested suite, `python -m pytest -q -m "not lean and not reference" -n 3 --dist loadfile -p no:cacheprovider`:
  **3458 passed, 1 failed, 42 errors**. The failures are unrelated/environmental: 34 xarch cases cannot find the local
  CIFAR-10 files, eight positivity cases hit Python 3.12 `Fraction.__format__('+')`, and the platform-sensitive
  execution golden differs only in floating-point low digits. The latter is exactly the platform-sensitive file the
  task says not to regenerate.
- `tests/golden/execution.txt` was **not changed or regenerated**. `tests/golden/derivation.txt` was also unchanged;
  these frontend execution changes do not alter derivations.
- No Lean command or full Lean build was run.

