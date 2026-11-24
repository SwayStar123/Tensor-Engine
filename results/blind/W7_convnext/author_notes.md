# convnext author notes (not shown to blind agents)

Frozen at 36fae2e31 (`engine/commit.txt`), exit=0. `trace(build, example, None, {"image": "BCHW"},
axes={"width": (32, 64), "depth": (1, 2)})`, example batch 4 x 3 x 32 x 32; `derive_for(graph, LION)`,
`parameterize(derivation, LION)`; default assumptions, no geometry, no `free=`. torch names = engine names
(`engine/names.json` identity, 43 parameters, all in `table.txt`).

## Refusals

- `repro_channels_first_ln.py` (log `engine/repro_channels_first_ln.log`): the reference ConvNeXt `LayerNorm`
  (`data_format="channels_first"`: `u = x.mean(1, keepdim=True)`, `s = (x - u).pow(2).mean(1, keepdim=True)`,
  `(x - u) / sqrt(s + eps)`, `weight[:, None, None] * x + bias[:, None, None]`) on an NCHW conv output:
  `tensor_engine.errors.FrontendError: sub: operation sub does not handle non-token physical layout`.
  Expected: a channel LayerNorm. `x - u` subtracts a keepdim reduction (N x 1 x H x W) from N x C x H x W, two
  different physical layouts; `visit_materialized` only accepts add/sub of equal layouts or a constant table.
  Concession: the stem / downsampling LayerNorm is written as timm's `LayerNorm2d` (permute to NHWC,
  `F.layer_norm`, permute back): the identical function (same gradients in the smoke test), same parameters.

## Crashes

None.

## Other choices

- 3 stages (not 4) and a 2 x 2 stride-2 stem (not 4 x 4 stride 4) for 32 x 32 images. A first freeze at 16 x 16
  (stage resolutions 8, 4, 2) gave the identical table but a correct `[dead]` lint: at 2 x 2 resolution a padded
  7 x 7 depthwise kernel only reads its centre 3 x 3, so 40 of 49 kernel entries never reach the loss. 32 x 32
  (last stage 4 x 4) reads every entry; that is the frozen run.
- Init: `trunc_normal_(std=0.02)` for every conv / linear weight, zero biases, LayerNorm (1, 0), LayerScale 1e-6, as
  the reference (head_init_scale 1). Drop path omitted (0 in the small reference configs at eval; not traceable as
  a deterministic map).

## Knobs

None: no `factors.txt`, every multiplier column is 1. LayerScale's depth factor is carried by `gamma` itself
(init L^-1, lr L^-1, wd L), not by a residual multiplier.

## Engine output worth a look

- `declared P_eff`: the sign update reads P_eff = 1 effective positions per step although every conv / linear weight
  sees 4 x 256 (stage 0) ... positions per step; the hidden lr n^-1 rests on it.
- Depth: only `gamma` moves with L (init / lr L^-1). `pwconv2.weight` and biases are depth-free since the gain
  multiplies the whole branch. `undetermined.txt` lists LN-gauge tradeoffs on both axes (e.g. downsample LN gain vs
  the following conv, block LN gain vs `pwconv1`, `pwconv1` vs `gamma` on depth with gain -1, and on width
  `downsample_layers.S.1.weight` vs the next `dwconv.weight` with engine value -1/2): the table picks one gauge;
  a blind answer may sit at another point of the same orbit.
- Depthwise kernels: init / lr / wd width-independent (fan-in 49 fixed); stem conv likewise (fan-in 12).
- `head.weight`: init n^-1, lr n^-1, wd n; `norm.*` before it: 1.
- Stated: `nondegenerate reads` open for `pwconv1.bias` (read by GELU); `non-lazy tensors` open for permutes / mean;
  sign-rule gaps listed for `head.weight` ("gain has no sign rule; gelu is not monotone; ...").
- Pipeline: `engine/undetermined.txt` holds the list of Tradeoff objects (freeze.py prints `derivation.undetermined`).
