Reviewed `17f9cccf6`, excluding the changes inherited from #193. Earlier reviews: none; no FIXED/NOT FIXED items apply. Read and reasoned only; no tests or builds run.

## MUST-FIX

- **`tensor_engine/primitives/scale.py:162–171` — Table-backed scaling silently drops masks.** Enabling `limit_masked` admits the table/buffer branch, but `model.linear_map` returns a node without its input mask. Consequently, `Tape.scale` also skips its masked-multiplier checks.

  Concrete graph: contract zero-valued inputs into two-position scores; apply `keymask(window, count=2)`; select key 1 with `slice(position_index=(2, 1))`. This leaves query 0 masked and query 1 visible. Declare the resulting canonical layout, apply a recorded identity scale table, then grouped position softmax with groups `(0, 0)`. Execution produces `[0, 1]`; the TP computation loses the mask and produces `[0.5, 0.5]`. Preserve masks through table scaling and check the effective table multipliers, including division and buffer variants. The new masked-scale test exercises only scalar scaling.

## SHOULD-FIX

- **`tests/test_tp_primitives.py:2555–2560` — The statistical band is uncalibrated for this operating point.** The new growing-copy comparison uses `Comparison.tolerance`, which treats tensor entries as independent and adds an unexplained `0.04` allowance. Repeated KV heads share random values: adding copies increases the entry count without adding independent KV draws. Gradient RMS therefore retains variation from those shared draws that the entry-count formula misses. Increasing seed counts does not establish calibration. Use covariance-aware or seed-level uncertainty and demonstrate null calibration at these settings.

- **`tests/test_tp_primitives.py:2558–2559` — Requested gradient checks can disappear silently.** The test requests four gradient names but requires only `grad scores` and three comparisons total. Those comparisons can come from other names or steps while both projection gradients disappear through `cmp.errors`’ convergence/positive-RMS filters. Assert the required `(step, gradient)` identities before checking their errors.

CHANGES