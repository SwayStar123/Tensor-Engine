F200-D02 | NEGATIVE | no silent wrong coefficient on torchvision/timm-style models; one conformance miss on a guarded (`^`) table

# F200-D02: dynamic soundness hunt, torchvision / timm-style models

Master bbf02df, torch 2.16.0+cpu, torchvision 0.29.2, timm 1.0.30, verified core built (`tools/build_core.py`).
Public path only: `trace -> derive_for(ADAM) -> parameterize -> format_table`, plus `validate.module_conformance`.
Ran well past the 45 min budget (core build, slow conformance on 4 vCPU).

Scripts (run from this directory; logs in `logs/`): `harness.py`, `models.py`, `p02_spell.py <resnet|mb|cnx>`,
`p03_real.py <case>`, `p04_more.py <act|norm|group|dense|pool|gate>`, `p05_conf.py <resnet|mbse|cnx>`,
`p06_res.py <res|zero|bias>`, `p07_last.py <bn|pad|scalar|reg|depth>`, `p08_bottleneck.py [seeds]`.
`p09_direct.py` does not run: setup refuses the `^` table off the base build (see F1).

## Result

No answered model gave a table that differs from an equivalent spelling's. 36 spelling pairs were both answered and all
36 tables are identical (about 29 strictly equivalent, the rest near-equivalents such as GroupNorm(1) vs GroupNorm(4)
or circular vs zero padding); every other respelling was refused with a reason. One conformance gate
miss (F1), on a table the engine already marks `^` and refuses to set up at another width.

## Per model

| model (tiny) | outcome |
|---|---|
| own ResNet basic block, BN train / eval | answered; tables identical |
| torchvision `Bottleneck` ResNet, ResNeXt (groups=2), train | answered, every row `^` (eps-dominated branch of `bn3.weight`) |
| same, eval | answered, no `^` |
| torchvision ConvNeXt, train / eval | answered |
| timm ConvNeXt (layer scale 1e-6), `conv_mlp=True`, train / eval | answered |
| own MobileNet block (depthwise), with SE | answered |
| own ConvNeXt block, width x depth, layer scale None / 1e-6 / 1.0 | answered; L^-1 lands on the last gain (fc2, or gamma) |
| conv bias before BN | train: bias row has no lr (dead); eval: live. Correct both ways |
| torchvision MobileNetV2 | refused: `the builds trace to different graphs` (`_make_divisible`) |
| torchvision MobileNetV3 | refused: SE width `(8, 8, 16)` not one power law |
| timm EfficientNet | refused: `batch_norm does not handle non-token physical layout` |
| timm ResNet / SE-ResNet | refused: `bn2.weight` exactly zero at init (`zero_init_last`) |
| timm ConvNeXt GRN | refused: `norm does not handle non-token physical layout` |
| own ConvNeXt, layer scale 0 | refused: gain exactly zero at init |
| width x resolution axes (mean / adaptive pool / sum / amax head) | all refused: growing position reduction / pooled count not modelled |
| torchvision `BasicBlock` | not probed: it has no width argument (`base_width=64` only) |

## Spelling pairs (answered on both sides, tables identical)

Residual: `out + x`, `x + out`, `out += x`, `torch.add`, `stack().sum(0)`, `out - (-x)`. Head: adaptive pool + flatten vs
`mean((2, 3))`. BN: default, `track_running_stats=False`, `momentum=None`, one BN held in eval. GroupNorm(1) vs
GroupNorm(4) vs LayerNorm2d. ConvNeXt NHWC Linear vs NCHW 1x1 conv; layer scale `(c,)` view, `(c, 1, 1)`, NHWC;
init 1e-6 vs 1.0. SE: conv vs Linear, `x * s` vs `s * x`, sigmoid vs `0.5 (tanh(s / 2) + 1)`, hardsigmoid vs
`relu6(s + 3) / 6`. Activations: silu vs `y * sigmoid(y)`, hardswish vs `y * relu6(y + 3) / 6` vs `y * hardsigmoid(y)`,
relu vs `clamp(min=0)` vs `(y + |y|) / 2`. Pools: `avg_pool2d(2)` vs adaptive, `max_pool2d(2)` vs adaptive. Padding:
`padding=1` vs `F.pad` + `padding=0` vs circular. Stride-2 conv vs stride-1 conv + `max_pool2d(1, 2)`. Scalars:
`0.5 * f`, `f / 2`, `f * 0.5`, `f * tensor(0.5)`; `(x + f) / sqrt(2)` three ways. StochasticDepth p=0.2 vs p=0.
DenseNet `conv(cat(x, y))` vs `conv_a(x) + conv_b(y)`: the split weights get the fused weight's row.

Refused respellings (reasons in `logs/`): functional `conv2d` / `batch_norm`, manual BN, InstanceNorm, GroupNorm with
groups growing, `lerp`, `mul_`, einsum, `maximum`, `y * (y > 0)`, `clamp(0, 6)`, `hardtanh`, `mish`, `erf`, `exp`,
chunk / split / slice of channels, strided slice, reshape pooling, `interpolate(mode="area")`, Dropout / Dropout2d on
NCHW, torchvision `FrozenBatchNorm2d`, flatten-then-mean, `avg_pool2d(x, x.shape[-1])`, `sum / (H * W)`.

Not equivalent, shown for the record: SE with a fixed reduced width changes fc1 / fc2 to readout / input rules.

## Conformance rows (3 widths x 3 seeds, `p05_conf.py`)

ResNet (BN train), MobileNet + SE, ConvNeXt: every forward / grad / param / init slope is within 0.2 of the engine's
exponent except noisy SE rows (se 0.3 to 0.6). None passes the gate: all 3-seed rows read `underpowered` (the gate
asks 4 to 260 seeds), so a 3 x 3 row neither confirms nor refutes. ConvNeXt with layer scale 1e-6: 16 step / decay rows
read exactly zero (the branch is below float32 resolution of the stream), reported as misses, not as unmeasurable.

## F1 (candidate): fixed-width conv -> train-mode BN, first-step sizes off the derivation

Not a silent wrong coefficient: the table is marked `^` and setup refuses another width without `confirmed=`.

`p08_bottleneck.py 8`: stem(3->16) -> conv1(16->n) -> conv2(n->n) -> conv3(n->16) -> bn3 -> + skip, BN in train mode
(torchvision `Bottleneck` when only `width_per_group` scales). Rows: conv3.weight init n^-1, lr n^-1, eps 1.

Got (widths 8, 16, 32; 8 seeds; `validate.misses` at the run's level):

- `delta conv3.weight`: engine +0.00, measured -0.52, se 0.029. A powered miss, 9 se past the 0.25 allowance.
- `step` (the class's own step's change of the loss inputs; engine +0.00 as an upper bound): conv1.weight +0.37,
  conv2.weight +0.47, conv3.weight +0.42, bn2.bias +0.42 (se 0.06 to 0.10). Above the bound, but the gate calls them
  underpowered (12 to 20 seeds).
- forward, grad, param and init rows agree (conv3 forward -0.50 / -0.43, grad +0.50 / +0.44).

Expected: delta and step at n^0, or the rows reported undetermined at the first step.

Reading (unverified): conv3's output is n^-1/2 at init and bn3 divides by it, so every upstream step is amplified by
n^1/2 until conv3 aligns; the derivation sizes conv3 for the aligned state (README rule 3), which the first steps
are not in. The eval-mode table has identical exponents and no `^`.

Where: the `^` footer is `tensor_engine/parameterization.py:151`; the refusal is `require_branch`
(`parameterization.py:326`); the rows come from `validate.module_conformance` (`validate.py:4325`).
`tests/known_misses.py` lists no such case.

General fix: none proposed with confidence. Either the first-step reading of a parameter whose only consumer is a
normaliser of a vanishing output should be derived (a transient lr / step bound per norm rule, not per layer role),
or these rows should be `undetermined` at the first step so `delta` and `step` are not gated at n^0. A failing
conformance case or a `known_misses` entry is the minimum.

## Not done

Batch-size axis with BN; BN eval with non-default running statistics; more than one optimizer (Adam only);
conformance on the real torchvision / timm builds (too slow here).
