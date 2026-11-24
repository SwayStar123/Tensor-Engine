# W7_unet author notes (not shown to blind agents)

Frozen at 36fae2e31 (`engine/commit.txt`), `engine/freeze.done` exit=0; `table.txt` covers all 128 parameters,
torch names = engine names (`names.json` identity).

## Trace

- `trace(build, example, None, {"x": "BCHW", "timesteps": "B"}, axes={"width": (32, 64), "depth": (1, 2)})`, example
  4 x 3 x 8 x 8 images + 4 integer timesteps; `derive_for(graph, ADAM)`, `parameterize(derivation, ADAM)`; default
  assumptions, no geometry, no `free=`. The model returns the predicted noise; the MSE loss is the engine's generic
  output loss (case.md states MSE).
- The sinusoidal timestep features (width n, frequencies computed in forward from `arange`) trace as an "input
  feature map" (stated): `time_in` is read as a hidden matrix with a growing fan-in (init n^-1/2, lr n^-1).
- `model_faithful.py` is the first, improved-DDPM-verbatim version (flat `input_blocks` / `output_blocks` lists,
  a skip after every block, `nn.Identity` skip, FiLM chunk after unsqueeze, fused-qkv `QKVAttentionLegacy`).

## Refusals (clean `FrontendError`; each repro's log is `engine/<repro>.log`)

1. `repro_depth_flat_list.py` — improved-DDPM's flat numbered `input_blocks` list (a deeper build renumbers the
   modules after the first level): `FrontendError: a build lacks parameters of the base build: ['input_blocks.2.bias',
   'input_blocks.2.weight', 'input_blocks.3.conv.bias']`. `model_faithful.py` hit it as `FrontendError: a build lacks parameters of the base
   build: ['input_blocks.2.0.conv.bias', 'input_blocks.2.0.conv.weight', 'input_blocks.3.0.conv1.bias']`.
   Expected: per-level stacks found. Concession: one container per level (`down.<level>.blocks`, `up.<level>.blocks`).
2. `repro_depth_skips.py` — a skip taken after EVERY block and read by the decoder (DDPM / improved-DDPM: the up path
   has depth + 1 blocks per level, each consuming one skip):
   `FrontendError: stack 'decoder': repeated block connections are not sequential`. Expected: a depth axis over
   U-Net levels. Concession (the largest one): one skip per level, taken after the level's block sequence; the up path
   concatenates it once and a non-repeated `merge` ResBlock (with a 1x1 skip conv) maps it back, followed by the
   repeated sequence. The channel change moved from the first ResBlock of a level to the stride-2 downsample conv
   (n -> 2n) and the upsample conv (2n -> n) (as in lucidrains' denoising-diffusion-pytorch), so each repeated
   sequence is identical blocks. Depth then counts ResBlocks per level in the repeated sequences only.
3. `repro_identity_skip.py` — the residual written `self.skip(x) + h` with `self.skip = nn.Identity()`
   (improved-DDPM's `skip_connection`): `FrontendError: no residual add found in stacks ['blocks']`. Expected: the
   residual add found through an identity module. Concession: `skip = None` for equal channels,
   `(x if self.skip is None else self.skip(x)) + h` (identical function).
4. `repro_chunk_layout.py` — FiLM written as improved-DDPM does it: unsqueeze the emb output to (B, 2C, 1, 1), then
   `chunk(2, dim=1)`: `FrontendError: chunk: operation chunk does not handle non-token physical layout`.
   Concession: chunk the (B, 2C) tensor first, then unsqueeze (identical function).
5. `repro_film_add.py` — `h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]`:
   `FrontendError: add: operation add does not handle non-token physical layout` (a Python scalar plus the unsqueezed
   (B, C, 1, 1) tensor). `probe_film_variants.py`: `(1 + scale)[:, :, None, None]`, `h + h * s + b`, `h * s + b`,
   `h + b` all trace; only the scalar add on the unsqueezed tensor is refused. Concession: `(1 + scale)[:, :, None,
   None]` (identical function).
6. `repro_fused_qkv_attention.py` — improved-DDPM `QKVAttentionLegacy` (fused 1x1 Conv1d qkv, reshape to
   (B*heads, 3C/heads, T), split): `FrontendError: reshape_1: reshape changes the features of a tensor whose positions
   come from a conv or flatten (a recorded physical layout ['batch', 'feat', 'pos']); splitting its features needs a
   redistribution rule` (W6 met fused-qkv view + split on tokens; still refused in conv layout).
7. `repro_single_head_sdpa.py` — single-head attention written with a head axis of size 1 ((b, 1, T, c) into
   `F.scaled_dot_product_attention`): `FrontendError: scaled_dot_product_attention: contraction requires 1 position
   axes`. Expected: a one-head attention. Not needed by the concession (2 heads), recorded as met.

Concession for 6 (and crash 1 below): separate `nn.Linear` q / k / v / proj_out on the (B, T, C) tokens, 2 heads,
`F.scaled_dot_product_attention` (default scale 1 / sqrt(head_dim) = improved-DDPM's (head_dim)^-1/4 on q and k each).
Same function class (a 1x1 conv is a per-pixel linear; fused qkv = the three stacked); only Adafactor's factored
statistics (W7_unet_adafactor) see the split of the fused matrix into three.

## Crashes

1. `repro_attn_out_conv1d.py` — DDPM's AttnBlock layout (single head, 1x1 Conv1d q / k / proj_out on the (B, C, T)
   tensor, explicit einsum scores, softmax): the graph check feeds `proj_out` the attention output in the wrong
   layout: `FrontendError: graph check could not run an engine op: Given groups=1, weight of size [8, 8, 1], expected
   input[2, 16, 8] to have 8 channels, but got 16 channels instead` (a wrapped torch RuntimeError: input (b, T, C)
   given to a conv expecting (b, C, T)). `probe_conv1d_reduce*.py`: the Conv1d on the flat tensor, the einsum scores,
   the v projection and the residual all trace; only a Conv1d reading the `einsum("bts,bcs->bct")` output crashes.
   Expected: trace (or a clean refusal). Concession: token layout with Linear projections (above).
2. `repro_undetermined_film.py` — `derivation.undetermined()` on a conv residual stack whose blocks read a per-sample
   embedding through a FiLM linear: `ValueError: cannot capture final desiderata: variables absent from solver call:
   Dlocal[blocks.0.emb.bias], ... sigma[blocks.0.emb.bias], sigma[blocks.0.emb.weight]`. The freeze hit it as
   `engine/undetermined.error.txt` (all 16 FiLM `emb` parameters absent). W6 met `derivation.undetermined()` raising;
   the table is unaffected (no concession).

## Other concessions / choices

- Two resolution levels (8 x 8, 4 x 4), CHANNEL_MULT (1, 2), attention only at 4 x 4, GroupNorm 8 groups (DDPM: 32
  groups at 128 channels), 2 heads (improved-DDPM default heads 4 / DDPM 1), no dropout: size only.
- DDPM / improved-DDPM zero-init (init_scale 0 / `zero_module`) of every ResBlock's conv2, every attention output
  projection and the final conv: kept (the brief names only the output conv; the papers zero all three). Consequence:
  at step 1 only `out.*` has a nonzero gradient.
- Init: N(0, 1/fan_in) for every conv / linear weight, zero biases (explicit in `reset_parameters`), not torch's
  kaiming-uniform default.

## Knobs

None: no `factors.txt`, every multiplier column is 1, no `free=`. The attention score's fixed 1/sqrt(head_dim) (derived
n^-1) is carried by q / k (lint `gauge`, "exchange midpoint" stated: q.weight, k.weight init n^-3/4, lr n^-5/4; q.bias
lr n^-1/4). A blind solver may put all of it on one of q / k: an exact gauge.

## Engine output worth a look (not fixed)

- lint has two `[conflict]` lines: "the stated desiderata conflict with stability (no stable parameterization
  exists ...)" for the scores of the attention in `up.0.blocks` (rays width=1) and of `down.1.blocks` (rays depth=1,
  width=1), yet a table is produced with no issue / asterisk for those attention parameters. Suspicious.
- lint `[unchecked] liveness: the graph does not execute at these sizes after 'add': getitem_3: input has 16448
  elements, but traced reshape requires 64` — the liveness checker cannot replay the graph (dead parameters not
  checked).
- `*.attn.k.bias`: `-` everywhere (softmax-invariant, dead). Kept as in the source.
- Zero-init writes in the repeated sequences (`conv2`, `attn.proj_out`): lr L^-1 n^-1 (bias L^-1), wd L n, but eps
  n^-1 with no L, while every other in-sequence parameter has eps L^-1 n^-1 and lr without L. The same writes outside
  sequences (merge, mid) have lr n^-1. Check depth eps against the blind answer.
- Input / output: `conv_in.weight` init 1, lr 1 (fan-in 27 fixed), eps n^-1; `out.weight` (zero) lr n^-1, eps 1;
  `out.bias` lr 1.
- `time_in.weight` (fan-in = n sinusoid features) is treated as a hidden matrix (init n^-1/2, lr n^-1, eps n^-1).
- The FiLM linears (`*.emb.*`) get ordinary hidden rules (init n^-1/2, lr n^-1, bias lr 1) although they are the
  parameters the undetermined() crash says are absent from the final solver call.
- No parameter's init or lr depends on depth except the zero-init writes; norm gains / biases eps carry L^-1 inside
  sequences.
- lint `gauge` lists 13 exact rescaling symmetries (GroupNorm after every write) and notes the drift with no weight
  decay restoring them; diagnostic.
