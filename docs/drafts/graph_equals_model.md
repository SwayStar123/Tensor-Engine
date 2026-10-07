# P0.10.1 — Graph equals model

`trace(..., check=True)` now differentially executes the base PyTorch module and the engine's `GraphModel`. Parameters
are copied through `Traced.engine_name`, stack aliases, tied aliases, and embedding transposes. Both executions receive
the exact same `example(model)` tensors. A deterministic linear projection of the output supplies the scalar whose
parameter gradients are compared; tied uses therefore accumulate into the shared leaf on both sides.

The comparison runs at the trace point: parameter and free-module multipliers are one. Random operations retain the
module's train/eval state and use the same seed (1729) for both executions. Float64 uses `rtol=1e-9, atol=1e-11`; float32
uses `rtol=2e-4, atol=2e-5`. These bounds are tight relative to ordinary reordered reductions while allowing the
executor's algebraically equivalent kernels. Half/bfloat16 paths use `3e-2, 4e-3` because their rounding is much larger.

Failures name either `output` or the first parameter gradient. Executor failures are wrapped in `FrontendError` and
retain the operation-specific executor message. `check=False` is documented and explicit; nothing is silently skipped.

## Bugs found

The new check found and fixed three real execution discrepancies: module LayerNorm had been run as RMSNorm and ignored
its epsilon; traced scalar factors (including SDPA's default `1/sqrt(head_dim)`) lost their base coefficient; and a
constant gain supplied to functional RMSNorm was omitted. It also made detached parameter uses frozen in the graph.

## Still open

`GraphModel` still cannot execute spatial convolution/BatchNorm and the frontend intentionally erases fixed-count
position pooling at the exponent level. The existing CNN and fixed-position pooling tests use the new explicit opt-out;
this executor work remains under P0.10.1 rather than being silently treated as checked.

## Tests

Targeted smoke selection: `4 passed in 9.98s`.

The required `python -m pytest -m "not lean" -n 3 --dist loadfile -q` was attempted, but the worker process was
terminated by the environment before pytest emitted a summary (the redirected output file was empty). The combined
frontend/codegen run was likewise terminated near 56%; focused shards were used while developing the fixes.
