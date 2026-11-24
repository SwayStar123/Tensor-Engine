# dit author notes (not shown to blind agents)

Frozen at 36fae2e31 (`engine/commit.txt`), runner job exit=0 (`engine/freeze.done`). `engine_case.py`:
`trace(build, example, None, {"x": "BCHW", "t": "B", "y": "B"}, axes={"head_dim": (16, 32), "depth": (1, 2),
"heads": (2, 4)})` with `build = Model(width=head_dim * heads, depth, heads)`, example = `training_batch(2)` inputs
(integer timesteps, integer labels); `derive_for(graph, ADAM)`, `parameterize(derivation, ADAM)`; default assumptions,
no geometry, no `free=`, no training scale. torch names = engine names (`engine/names.json` identity); table rows
cover all 22 parameters of case.md (`pos_embed` frozen: `-`).

Reference: facebookresearch/DiT `models.py` (DiT-XL/2 structure; `initialize_weights`). Kept faithful: conv patch
embed with xavier on the flattened kernel, fixed 2-D sin-cos `pos_embed` as a frozen `nn.Parameter`, timestep
frequency embedding computed in `forward` from integer timesteps (traced: the engine states it as a fixed O(1) input
feature map), `nn.Embedding` class table N(0, 0.02), t-MLP weights N(0, 0.02), xavier-uniform elsewhere, zero biases,
adaLN `chunk(6)` / `chunk(2)` modulation with `unsqueeze(1)` broadcasts, LayerNorm without affine (eps 1e-6), GELU-tanh
MLP ratio 4, adaLN-Zero (block and final modulation linears and the final linear zero), MSE noise loss.

## Crashes (Python errors)

1. `repro_heads_width_scores.py` (log `engine/repro_heads_width_scores.log`, exit=1): one attention block traced along
   `width` and `heads` together, head_dim = width / heads (each axis alone derives; `probe_heads_contract.log`: MHA and
   SDPA alike). Last line: `ValueError: term 0 of 2 (expected 1)` (rulelang/semantics.py `_eval_Term`, from the
   `contract` delta rule of the scores, whose `over` dim is `heads^-1 n`). Expected: a derivation. This is the
   case brief's axis set as written (width, depth, heads at fixed width). Concession: traced along (head_dim, heads)
   with width = heads x head_dim (`probe_heads_fixed_dim.log`: derives) — the same two-parameter family of sizes in
   other coordinates (n = H h), so the answer is the same family's; the case.md axes say so.
2. `repro_layer_norm_runtime_shape.py` (exit=1): `F.layer_norm(h, h.shape[-1:])`. Last line:
   `TypeError: object of type 'Node' has no len()`. Expected: traces like nn.LayerNorm or a FrontendError. Met while
   bisecting (my probe, not DiT's code, which uses `nn.LayerNorm`); no concession needed.
3. `repro_undetermined_zero_adaln.py` (exit=1): DiT's final layer (zero-init linear of the conditioning -> shift /
   scale modulating a LayerNorm output -> zero-init linear). `derive_for` and the table succeed; `Derivation.undetermined()`
   raises. Last line: `ValueError: cannot capture final desiderata: variables absent from solver call: Dshared[ada.bias],
   Dshared[ada.weight], F[ada.bias], F[ada.weight], mu[ada.bias]`. In the freeze: `engine/undetermined.error.txt` (same
   error on every adaLN parameter). Expected: a list. No concession (the table is unaffected); bisect in
   `probe_undetermined*.log` (it needs a dense conditioning input; with an `nn.Embedding` conditioning only, no crash).

## Refusals (clean FrontendError)

1. `repro_modulate_head_split.py` (exit=1): adaLN modulation `x * (1 + s[:, None]) + b[:, None]` (any per-example
   broadcast onto tokens, even the shift alone: `probe_modulate_forms.log`), then a Linear and a head-split reshape.
   Last line: `FrontendError: reshape: reshape changes the features of a tensor whose positions come from a conv or
   flatten (a recorded physical layout ['batch', 'pos', 'feat']); splitting its features needs a redistribution rule`.
   The broadcast multiply materialises a physical token layout that a later head split refuses; the same message as the
   corpus's SD3 MMDiT. Expected: traces (timm attention after a modulated LayerNorm is the core of DiT). Equivalent
   writings (`[:, None]`, view, expand_as, addcmul, tokens-first broadcast) refuse too. Concession: attention as
   `nn.MultiheadAttention(width, heads, batch_first=True)` (traced by its module rule): the same function as timm's
   Attention with qkv_bias (fused q/k/v projection + bias, 1/sqrt(head_dim), output projection + bias); the fused
   `in_proj_weight` gets DiT's xavier init on (3n, n) and zero bias. Parameter names change to `attn.mha.*`.
2. `repro_unpatchify.py` (exit=1): DiT's `unpatchify` (reshape tokens into the patch grid and features into
   (p, p, c), einsum, reshape). Last line: `FrontendError: reshape: runtime position axis split/merged by reshape is
   not supported`. Also refused: permute form, `F.fold` ("operation fold does not handle non-token physical layout"),
   `pixel_shuffle`, `unflatten` (`probe_unpatchify.log`). Concession: the model returns the per-patch prediction
   (B, 16, 16) and the target noise is patchified the same way (`patchify`): the MSE loss is the same number.
3. `repro_label_drop.py` (exit=1): DiT's classifier-free-guidance label dropout (`token_drop`: `torch.rand` mask,
   `torch.where` to a null class). Last line: `FrontendError: unsupported op _VariableFunctionsClass.rand at rand: a
   hand-written random mask. ...`. Concession: no label dropout and no null-class row (10 x n table). Not the
   distinguishing feature; the null row would be one more table row.

Concessions in all: attention module form, per-patch output, no CFG label dropout, (h, H) coordinates. Kept: every
adaLN-Zero feature. Sizes reduced (8 x 8 latent, patch 2, 32 frequency features vs DiT's 256) to keep traces small.

## Knobs

None: `derivation.factors` empty, every multiplier 1. The engine's derived multipliers are carried by parameters (lint
`gauge`): scores multiplier head_dim^-1 vs the fixed 1/sqrt(head_dim) carried by the fused in_proj (q, k AND v share it:
one parameter, one rule), as in W6 vitmoe.

## Engine output worth a look

- `in_proj_weight` (fused q/k/v): init head_dim^(-3/4) heads^(-1/2), lr head_dim^(-5/4) heads^-1: the q/k
  sqrt(head_dim) reparameterisation applied to v's rows too (stated.txt: "slice maximality unchecked", "row-block step
  unchecked"). `in_proj_bias` gets lr head_dim^(-1/4), wd head_dim^(1/4) (gauge carry), and `out_proj.weight` init
  L^-1 head_dim^(-1/4) heads^(-1/2) — asymmetric in head_dim vs heads where a blind μP answer will be symmetric in n.
- Two `[conflict]` lints: "the stated desiderata conflict with stability (no stable parameterization exists ...)" on
  rays head_dim=1 (scores) and head_dim=1/heads=1 (x_embedder pinned sigma) — yet a table is produced.
- `[unchecked]` liveness lint fails to execute the graph: "The size of tensor a (385) must match the size of tensor b
  (2) ... after 'y_embedder.weight'" (the class embedding added to the timestep embedding).
- adaLN weights: zero init, lr (hH)^-1, eps L^-1 (hH)^-1 in blocks (no L in lr), final adaLN eps (hH)^-1; adaLN biases
  lr 1. Residual depth factor L^-1 sits on out_proj / fc2 (init and lr), not on the zero-init gates.
- `final_layer.linear.*`: zero init, eps 1 (weight) — readout.
- `engine/stated.txt` includes "input feature map" (the sinusoidal timestep features read as an O(1) dense input).
