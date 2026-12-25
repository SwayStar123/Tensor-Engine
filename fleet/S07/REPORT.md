F200-S07 | DONE | default norm eps reads finfo(dtype).eps, torch executes float32's eps in fp16/bf16: graph off 32x in bf16, no refusal

# F200-S07: static soundness read of `tensor_engine/frontend.py` 7001-end (master bbf02df)

One confirmed finding (W), two message-quality notes (P), the rest checked clean. Severity as used here: W = silently
wrong graph or coefficient input, P = refusal that is right but reads as a crash, C = uncaught crash, V = validation only.

Setup caveat: the probe batches ran before the verified core finished building (conservative path); probes that
needed it are listed as not exercised, not as clean. Finding 1's repro was re-run with the core built: same output.
torch 2.16.0, CPU.

## Finding 1 (W): the default norm eps is not torch's in half precision

- Where: `frontend.py:7469` (`F.rms_norm`, eps=None) and `frontend.py:6781` (`nn.RMSNorm(eps=None)`) record
  `torch.finfo(record dtype).eps` with `default_eps=True`; execution and validation resolve it the same way
  (`defn/scalar.py:27` `machine_epsilon`, `primitives/base.py:2649` `default_eps`, `validate.py:1928`
  `executed_eps`, `roles.py:643` `_above_floor`).
- Fact (measured, `repro_eps_cast.py`): torch's `rms_norm(eps=None)` executes **float32's** eps (1.19e-7) on float16
  and bfloat16 inputs, not `finfo` (9.77e-4 / 7.81e-3). The engine's reading is 8,192x / 65,536x too large.
- Repro: `python fleet/S07/repro_eps_cast.py`. Output:

  ```
  float16   finfo.eps=0.000977  out rms=0.9980  (finfo.eps would give 0.1730, float32's eps gives 0.9980)
  bfloat16  finfo.eps=0.00781   out rms=0.9983  (finfo.eps would give 0.0620, float32's eps gives 0.9980)
  [functional] traced with no refusal: norm eps=0.000977 default_eps=True; validate.executed_eps at bfloat16 = 0.00781 (torch executes 1.19e-07)
  [module]     traced with no refusal: norm eps=0.000977 default_eps=True; ...
  [None]       traced with no refusal: norm eps=1.19e-07 default_eps=True; ...
      run in float32  : got (graph) max|out|=1.2883   expected (module) max|out|=1.2883
      run in bfloat16 : got (graph) max|out|=0.0405   expected (module) max|out|=1.2891
  ```
- Consequences: (a) a float32 trace run in bf16 (the autocast case): the graph model differs from the module 32x at
  mean square 3e-5; `executed_eps(op, xs[0].dtype, ...)` reads bf16 activations' eps as 7.8e-3, so the floor branch
  (`other_eps`, `_moments`) is judged against the wrong epsilon; `_above_floor` takes the max over fp16/bf16 `finfo`
  and so calls a gain below 0.088 under the floor when torch's floor is 3.5e-4. (b) a module casting to fp16 in
  `forward` records eps=9.77e-4 as "its default epsilon at the traced dtype" in `branch_stated`. The float64 graph
  check cannot see either: it makes casts identities and both sides then use float64's eps.
- Under autocast: an autocast block inside `forward` records float32 (the record run does not show bf16), so the
  trace says 1.19e-7, which happens to be what torch executes; the error appears at execution/validation in bf16.
- General check: one function `torch_default_eps(dtype)` used by the frontend, `machine_epsilon`, `default_eps`,
  `executed_eps` and `_above_floor`, differentially checked against `torch.rms_norm` per floating dtype (measure the
  implied eps as the repro does) rather than assumed from `finfo`.
- Refusal that makes it sound meanwhile: refuse (or state) a `default_eps` norm whose recorded input dtype is not
  float32/float64, and refuse execution/validation of a `default_eps` op in fp16/bf16.

## Notes (P)

- `torch.mul(h, other=2.0)` and `torch.lerp(h, end=..., weight=p)`: refused as `mul: not enough values to unpack
  (expected 2, got 1)` (`frontend.py:9063`, `9211` unpack `args`). Sound, but the reason is a Python unpack error; `add`
  has `positional_operands` (8388) for exactly this, `multiply` / `lerp` do not.

## Checked and clean (traced correctly, or refused)

- Detached parameters: `F.linear(h, w.detach())`, `w.data`, `F.layer_norm(h, s, g.detach())` -> `parameter_detached`,
  `trainable False`. `h * f(h).data`, `.detach().requires_grad_(False)` -> `stop_gradient`.
- Gradient switches: `torch.no_grad()` block, `set_grad_enabled`, `detach_()` -> graph check refuses (gradient differs).
- In-place on aliased activations: `F.relu(h, inplace=True) + h`, `g = h; h += 1`, `g = h.clone(); g[:, 0] = 0` -> refused.
- Casts (7398): float -> int32 / bool refused; `.float()` on a parameter is an identity; `.half()` not lowered (refused).
- `torch.add(alpha=2)` -> scaled operand, correct; `neg`, `square`, `detach` correct; `torch.div(rounding_mode=)`,
  `pow(0.5)`, `squeeze`, `Tensor.lerp` refused.
- Per-build literals: `F.normalize(eps=c * width)`, `F.layer_norm(eps=c * batch)` refused; `F.normalize` defaults
  (`p=2`, `dim=1`, clamp eps 1e-12) read correctly; fixed `eps=` layer/group norm unaffected by finding 1.
- Read only, no probe: `attention_mask` (7002-7047), `multihead_attention`, `param_linear` tie/orientation,
  `extent_free` / `replays` / `stand_in` (the finite-extent caveat `min(B, c)` is already in `docs/todo.md`),
  `spatial_pad`, `feature_pad`, `spatial_interpolate`, `roll`, `count_law`, `reduction` dtype guard, `scan` dtype guard.

## Not exercised

- Anything needing the verified core (`mean(keepdim=True)` broadcast, lowered scalar regions): `verified core
  unavailable` when probed, not re-run. Sections 9230-10931 (matmul, sdpa, reshape, index, concat, copies, getitem) were not read
  in the time budget. Stopped at 1 finding, not 10.
