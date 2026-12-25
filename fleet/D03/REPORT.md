# F200-D03: diffusion architectures, dynamic soundness hunt

Master bbf02df, torch 2.16.0 (diffusers case also on 2.14.1+cpu), diffusers 0.42.0, verified core built, Adam, MSE,
`trace(..., widths=(8, 16))`. Models: `models.py`; driver `run.py <case> [conf]`; raw output in `logs/`.

**No wrong coefficient without refusal was found.** Four findings, all refusal or harness quality.

## Per model

| model | outcome |
|---|---|
| `unet` (GroupNorm res blocks, concat skip, ConvTranspose up) | refused: `conv_transpose2d: transposed convolution is not supported` (frontend.py:122). Reason right. |
| `unet_addskip` (same, interpolate + conv up, additive skip) | answered, 44 params, no issues. Conformance 3 widths x 3 seeds: 574 checks, **0 failing**, 439 unresolved, 22 unchecked (1,078 s). |
| `dit` (adaLN from timestep + class label, SDPA, 2 blocks) | answered, 32 params, no issues. Conformance crashes (finding 3): unchecked. |
| `film` (GroupNorm, FiLM gamma/beta from timestep) | answered, 14 params. Conformance 3 widths x 3 seeds: 193 checks, **0 failing**, 151 unresolved (underpowered at 3 seeds), 4 unchecked. |
| `hourglass` (2x2 token merge, wider inner block, split, `torch.lerp` skip) | literal `reshape(B, 2, 2, 2, 2, w)` refused (frontend.py:9625, reason right and actionable); respelled from `x.shape`: answered, no issues. Conformance 3 widths x 3 seeds: 788 checks, **0 failing**, 640 unresolved, 22 unchecked, 18 unobservable (1,053 s). |
| `time32` / float32-pinned sinusoid | refused (finding 1). |
| diffusers `UNet2DModel` (corpus `diffusers_unet`) | refused (finding 2). |

Respelling (`respell.py`, FiLM net, coefficient fields compared per parameter): `chunk` vs slice vs `torch.split`;
`h*g+b` vs `torch.addcmul` vs `unsqueeze` vs `view(-1, C, 1, 1)`; `F.silu` vs `h*sigmoid(h)`; `(a+a)/2`: all **SAME**.
Hand-written GroupNorm: refused (`layer_norm: does not handle non-token physical layout`, frontend.py:5840).

## Findings

1. **False refusal, misleading reason: float32-pinned sinusoid.** `python run.py time32` variants in `logs/` (first
   runs of `film`, `dit`, `unet_addskip`): `sinusoid()` with `torch.arange(half, dtype=torch.float32)` and `t.float()`.
   Got `graph check output differs (max abs difference 5.36e-08)`; expected answered, or a refusal naming the float32
   cast. Cause: the float64 graph check (frontend.py:2636-2647, tolerance 1e-8 relative) compares a module that pins
   part of its forward to float32 against a float64 graph. Adding `.to(weight.dtype)` (diffusers' spelling) gives a
   different refusal, `to: a feature map of integer or per-sample scalar inputs ... enters the network only through a
   linear map`; a buffer for the frequencies answers. General fix: the check detects a dtype pinned inside the forward
   (module output precision below float64) and says so, or compares at the module's realised precision.
2. **`diffusers_unet` refuses; the corpus expects it traced** (tests/test_community_model_corpus.py:423, `None`).
   `python diffusers_unet.py`, same on torch 2.16.0 and 2.14.1 (the pin): `hidden_states_30: the axes of operand
   model.mid_block.resnets.0.conv1.bias are unknown (no recorded layout, and its rank is not the op's)`
   (defn/pointwise.py:107). So the corpus test fails here at the pinned torch too. The reason is not right:
   `diffusers_debug.py` (`logs/diffusers_debug.log`) shows the op is `conv1(h) + temb[:, :, None, None]`; the named
   operand is the conv output, executed rank 4 like the op. It has no recorded layout because the attention block's
   residual add (`hidden_states_25`) drops the layout its reshape recorded, so `_missing` (pointwise.py:46-55) assumes
   the canonical rank 3 against temb's recorded `(batch, n, 1, 1)`. Not unsound (a refusal). General fix: an add keeps
   the layout one operand records when shapes agree (or a channel-axis conv output records its own). No minimal repro:
   `repro_reshaped.py` variants with batch-sized `t` all answer.
3. **Conformance harness crash on a class-label input.** `python dit_crash.py`: `module_conformance` raises a bare
   `RuntimeError: The size of tensor a (2) must match the size of tensor b (65)` from `executed_extents`
   (validate.py:4316). Op `add_1 = time(t) + label(y)`: the timestep operand is `(2, 8)`, the label embedding
   `(2, 65, 8)`; both record layout `(batch, 1, n)`. `validate._inputs` (validate.py:805-822) draws every id input as
   `(batch, T)`, so a per-sample label (layout `"B"`) gets a position axis. Expected: the row measured, or a stated
   refusal. General fix: `_inputs` reads each input's recorded position extent.
4. **Scalar timestep times a frequency buffer: refusal with a raw torch error.** `python repro_reshaped.py temb`
   (`t` scalar, layout `""`, `a = t * self.freqs` with 4 frequencies): `mul_1: operation mul failed: The size of
   tensor a (8) must match the size of tensor b (4) at non-singleton dimension 2`. Expected answered (the batch-sized
   `t[:, None] * freqs[None]` spelling answers) or a refusal that names the cause. Not diagnosed further.

## Not done

The `dit` conformance row (finding 3); the unresolved checks (underpowered at 3 seeds, so a passing row is weak evidence); depth axis; optimizers other than Adam; finding 2's minimal
repro; finding 4's cause. apt initially failed until `apt-get update`.
