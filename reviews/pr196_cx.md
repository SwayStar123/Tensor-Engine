Reviewed f5d31747b against #195, excluding the underlying stack. No earlier independent review items were supplied. Read-only review; no tests, builds, or benchmarks run.

## MUST-FIX

- **tensor_engine/primitives/spatial_pool.py:216 — Uncertain tie routing produces unqualified public reference verdicts.** Construct a window `[1 − r⁻²z, 1 + r⁻²z]` using shipped linear, scale, offset, reshape, and max-pool primitives. `Series.WINDOW = 1` drops the order that distinguishes the entries. This code then selects the first entry; torch selects the second when `z > 0`. The derivative with respect to `z` becomes `−r⁻²` instead of `+r⁻²`, corrupting upstream gradients and optimizer updates.

  `model.issue(...)` does not adequately disclose this: `compare()` exposes `trace.issues` only for saturation, and `limit_reference()` returns rows without these issues. Consequently, an uncertain backward calculation can produce ordinary verdicts without its caveat.

  Refuse unresolved ties unless their routing is established, or track truncation and keep affected results explicitly unchecked through the public API. Add an executed negative control with a **pruned deciding order**; `test_spatial_max_pool_tie_through_every_kept_order_takes_the_first_index_and_is_reported` tests an exact tie and misses this failure.

## SHOULD-FIX

None independently identified. The own diff introduces no statistical thresholds requiring additional calibration.

CHANGES