# Integration review fixes, round 2

## F1 — parameter maps after views

**Cause.** The finite-difference probe cloned a non-contiguous view and then wrote through `reshape(-1)`. When reshape
had to copy, the write never reached the replacement passed to the operation.

**Fix.** The classifier now probes a contiguous replacement and tests transposed maps on both ordinary matrices and
parameters created from non-contiguous slices (`tensor_engine/frontend.py`; `tests/test_frontend.py`).

## F2 — RNG-preserving probes

**Cause.** The previous test used only deterministic operations and therefore could not exercise RNG restoration.

**Fix.** Evaluation forks the RNG with an explicit device list (empty on CPU), and the regression test directly probes
training dropout, verifies the rejection, and compares the exact RNG state around the probe
(`tensor_engine/frontend.py`; `tests/test_frontend.py`). Removing `fork_rng` makes this test fail.

## F3 — precise rejection assertions

The rejection cases now assert both the parameter name and the applicable specific diagnostic rather than an
alternation that accepted nearly every frontend error (`tests/test_frontend.py`).

## F4 — unreachable generated metadata

Removed `Generated.pretrained_parameters`, `Generated.constant_parameter_maps`, their emitted constants, and the
unreachable generated-runtime checks. Generation still rejects invalid multipliers before producing source
(`tensor_engine/codegen.py`).

## F5 — low-precision classification

**Cause.** A finite difference based on fp16/bf16 epsilon can be smaller than the classifier tolerance for valid
low-slope maps.

**Fix.** Classification uses a float64 contiguous clone, while leaving the model and recorded values untouched. Tests
cover sigmoid and sqrt with fp16 and bf16 parameters (`tensor_engine/frontend.py`; `tests/test_frontend.py`). A dense,
deterministic random perturbation additionally checks that the local slope is the same at every entry of the constant
source.

## F6 — confinement cache after restore

`load_state_dict` now discards `_confinement_view_cache` immediately after optimizer state replacement. A regression
test primes the cache, loads another same-step optimizer state, verifies invalidation, and checks the recomputed null
(`tensor_engine/torch_optim.py`; `tests/test_optimizer_state.py`).

## F7 — shape-independent sampled draws

**Cause.** CPU `randn` handles tail blocks differently when a draw is split at a non-16-element boundary.

**Fix.** Each logical chunk is drawn as one fixed flat stream from its own generator and only then repacked and split
for execution. Tests cover 5x5, 6x6, 7x5, and 9x3 in addition to 8x8 (`tensor_engine/sampled_map.py`;
`tests/test_confinement_null.py`).

## F8 — sampling throughput and pilot

Chunk streams are drawn in slices of at most 2**20 floats, aligned to 16 elements, then packed into
memory-bounded vmap batches. The CPU stream and sample values remain identical across draw and execution bounds,
including odd matrix shapes. A whole chunk is never materialized or concatenated with other chunks.

On the reference Windows/Python 3.14/torch 2.13 machine, the reviewer's measurements show per-sample throughput
about equal to master. Counts round up to multiples of 128. The fixed 128-sample pilot reduces count-selection
variance, but costs about 4 s at 128x344 versus about 1 s for the former 32-sample pilot. This is a startup-cost
tradeoff, not a demonstrated throughput improvement.

## F9 — platform-dependent Muon switch

A strongly restoring sampled-Muon fixture must switch with more than six null standard deviations of
confinement. Resume checks choose two splits before and one after its observed switch, requiring exact equality.
A separate pure-noise Muon fixture checks cold-cache resume without assuming a switch (`tests/test_optimizer_state.py`).

## F10 and review nits — coverage and diagnostics

The setup suite retains atomic validation (all registrations are validated before mutation) for frontend and generated
paths. Existing generation-time rejection covers non-constant initialization, non-finite initialization, and non-unit
constant-map multipliers; initialization planning preserves a constant-map parameter's constant. The regular-map
assumption is recorded in `Derivation.stated`. Generated original-name resolution is now checked against the
frontend helper, and generated `init_` is exercised after parametrization (`tests/test_codegen.py`). Operation messages
use `__name__` instead of raw callable reprs, copy-producing parameter operations have a dedicated error, and the
cross-architecture data skip uses `X.ROOT / "data"` (`tensor_engine/frontend.py`; `tests/test_xarch_smoke.py`).
