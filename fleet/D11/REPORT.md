# F200-D11: execution mode vs the traced graph (dynamic hunt)

master bbf02df, torch 2.16.0 CPU, verified core built. Models are small non-release ones (`common.py`). Each repro
prints `ACCEPTED` / `REFUSED` per case: `python fleet/D11/<file>` from the repo root's `fleet/D11`.
Not covered: CUDA autocast (no GPU here; every autocast result is `torch.autocast("cpu")`), `torch.compile` backends
other than the default, the three release models.

Summary: setup-time mismatches are mostly refused (dropout flag, BatchNorm statistics). What the engine misses is
(a) the eps torch executes for a default-eps norm in reduced precision, (b) anything changed after setup, (c) the
ambient autocast state during trace, (d) `EngineOptimizer` on non-contiguous parameters.

## Findings

### 1. Default norm eps in fp16 / bf16 is read from `finfo(dtype)`, torch executes float32's (wrong branch, accepted)
`eps_measure.py`: `nn.RMSNorm(eps=None)` on fp16 and bf16 inputs executes eps 1.19e-7, not 9.8e-4 / 7.8e-3
(float64: 2.2e-16, as `finfo`).
`repro_reduced_precision_eps.py`: the same model traced with bf16 builds, or under ambient bf16 autocast:
- got: graph `eps = 0.0078125`, stated "floored divisor **floor-bound** branch at norm.weight";
- expected: eps 1.19e-7 and the eps-free branch (the f32 trace's): executed norm output RMS is 0.997, the
  floor-bound reading predicts 0.066.
The graph check passes (both sides run in float64).
Where: `frontend.py:6782`, `frontend.py:7469`, `primitives/base.py:2656` (`default_eps(op, dtype)`, so
`validate`'s `other_eps` reports a false mismatch for a bf16 run and none is real), `roles.py:643`.
Fix: one function "the eps a default-eps norm executes in dtype d", pinned by a differential test against torch per
dtype, read by all four sites.

### 2. `trace` does not fix the ambient autocast state
`repro_dtype_setup.py` B3, `repro_channels_last_step_and_mask.py` F3. The trace fixes RNG, grad and inference mode
(`frontend.py:1133`) but not autocast, so the same call gives another graph inside `with torch.autocast(...)`
(finding 1's eps), or dies in replay: a buffer-masked attention filling `torch.finfo(logits.dtype).min`
- got: `FrontendError: masked_fill failed: value cannot be converted to type c10::BFloat16 without overflow`
  (the literal is float32's lowest, replayed on bf16 scores);
- expected: one graph whatever the caller's context, or a refusal naming autocast.
Fix: add autocast to the execution state the trace and `check_forward` pin (or refuse it by name).

### 3. Mode flips after setup run unseen
Setup refuses a target whose flag differs from the trace (A1, D1: good). After setup nothing looks again:
- `repro_dropout_mode.py` A2: eval-traced graph `[linear, act, linear]`, set up in eval, then `model.train()`:
  dropout(0.5) runs, steps are taken, and the derivation lacks the four statements a train trace carries
  ("fresh masks", "dropout read in eval mode", "mask-independent gradient", readout coherence at fc2).
- `repro_batchnorm_mode.py` D2: batch-statistics graph (`norm`), then `model.eval()` and a step (frozen-BN
  fine-tune): the executed function is the eval trace's `[offset, scale, gain]`.
Expected: refusal at the step, or a stated premise. `held_modes` (`frontend.py:917`, written only at
`frontend.py:6734`) holds BatchNorm alone; dropout's flag is read at `frontend.py:6835` and attention's at 7196
without being recorded.
Fix: record every module whose `training` flag selected a traced function (one mechanism for BN, dropout,
attention dropout), state it in `Derivation.stated`, and have `EngineOptimizer.step` compare the flags it holds.

### 4. Target dtype is not part of the setup check
`repro_dtype_setup.py` B2/B2h/B2b/B6: an f32 trace sets up `.double()`, `.half()` and `.bfloat16()` targets
without a word, and a `.double()` after setup steps. In float64 a default-eps norm executes 2.2e-16 where the branch
premise was read against 1.19e-7 ("against its default epsilon at the traced dtype"); only `validate`
(`validate.py:2068`) compares dtypes. Expected: `check_forward` reports a target dtype whose executed default eps
differs from the traced one (with finding 1's function, fp16 / bf16 targets stay accepted, float64 is flagged).
Where: `frontend.py:2791` (`_placed` casts the inputs), `frontend.py:1113`.

### 5. `EngineOptimizer.step` crashes on a channels_last conv weight
`repro_channels_last_step_and_mask.py`: setup accepts a channels_last target (and tables equal the contiguous
trace's, G5), then
- got: `RuntimeError: view size is not compatible with input tensor's size and stride` at
  `torch_optim.py:403` (`p.view(rows, -1)`), also when the model is converted after setup;
- expected: a step (the matrix reading is layout-free).
Fix: read the matrix through a layout-independent reshape and write back, for every non-contiguous parameter.

### 6. `torch.compile`: sound, with misleading refusals
`repro_compile_channels_last.py`: compiling after setup steps fine, and the compiled forward follows `eval()` (H3,
H4). A compiled module handed to the engine is refused for the wrong reason: as a build, `no layout given for input
'args'` (H1); as a target, `_orig_mod.fc1.weight: the traced forward never reads it` (H2). Expected: unwrap
`OptimizedModule` (`_orig_mod`) or name it in the refusal. Where: `frontend.py:1638` (builds), `frontend.py:1113`.

## Checked, no finding
- f32 trace then bf16 / fp16 autocast steps: a default-eps norm executes the traced eps (finding 1's measurement);
  a `finfo(dtype).min` mask fill changes value (-3.390e38 vs -3.403e38) but is still the dtype's lowest.
- Dropout and BatchNorm mismatches present at setup: refused, with the module named.
- float64 builds trace with eps 2.2e-16, as torch executes.
- A norm over a width^-1 stream: the engine rescales the readin's init, so no floor crossing appears with width.
- Mask built inside forward (`torch.ones(T, T).tril()`): refused as not a fixed table (a refusal, not a mismatch).

Stopped at 6 findings (time box).
