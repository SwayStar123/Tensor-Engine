# F200-V24: shipped conformance (`validate.verify`) on untouched community models

Setup: master bbf02df, corpus pins (torch 2.14.1+cpu, torchvision 0.29.1, transformers 5.20.2, timm 1.0.30;
`tests/requirements-corpus.txt`), libgmp-dev 6.3.0, verified core built (`core.available()` True). ADAM, width
axis traced at (32, 64), measured at ratios (1, 4, 16) = widths 32, 128, 512, pilot 4 seeds, max 64.
Builders: `fleet/V24/models.py` (corpus builders for GPT-2 / T5 / ViT). Run: `python -m fleet.V24.run <model>`;
trace-only: `python -m fleet.V24.smoke`. Raw JSON in `fleet/V24/out/`.

| model | trace | verify | reason / result |
|---|---|---|---|
| GPT-2 (HF, 1 layer) | traced | refused | `UnsupportedMeasurementError: row slices on a stack, or on rows stored transposed: not the engine's rows` (HF `Conv1D` stores in x out; fused c_attn slices) |
| T5 (HF, 1+1 layers) | traced | measuring at report time | passed trace/derive/setup; confirmation still running after 7+ min CPU |
| ViT (HF) | traced | refused | `FrontendError: at {'width': 32}, the target's forward is not the traced graph: the builds trace differently at ..._patch_embeddings_projection` — at the trace's own base width (`fleet/V24/probe_vit.py`, raised in `_check_folds` via `check_forward`) |
| Whisper-tiny encoder (4 layers, 2 heads) | traced | refused | same as ViT, at `model_conv1` (base width 32) |
| ResNet-18 (timm) | refused | — | `layer1_0_bn2: learned gain 'layer1.0.bn2.weight' has an entry exactly zero at init` (timm `zero_init_last=True`); with `zero_init_last=False` it traces (109 ops; not verified) |
| ConvNeXt-tiny (timm, dims w/4..2w) | traced (360 ops) | measuring at report time | |
| Mamba block (HF, slow path) | refused | — | fx: bare `NameError: module is not installed as a submodule` (`ACT2FN[...]` builds an nn.Module in forward); `use_export=True`: `FrontendError: conv1d ... lowers to different Core ATen graphs in different builds` |

T5 and ConvNeXt were still measuring when the 75-min wall ran out (each capped at 25 min by `timeout 1500`); rerun `python -m fleet.V24.run t5|convnext_tiny` for their verdicts.
No answered model has a miss beyond the band yet, so no known_misses lines are proposed.

## Findings (proposed tests)

1. **Error leak (frontend).** A module built inside forward escapes `trace` as torch.fx's `NameError`, not a
   `FrontendError` naming the op (CLAUDE.md: unsupported ops fail explicitly with their name). Reproducer
   `fleet/V24/repro_inline_module.py`; proposed failing test in its docstring.
2. **Self-mismatch at the base width (ViT, Whisper).** `check_forward` refuses the trace's own base build at its
   base scale. Both models start with a conv patch/feature embed, but a minimal conv + linear model verifies fine
   (`fleet/V24/repro_conv.py`), so the trigger is not conv alone (undiagnosed; reproducer `probe_vit.py`). Proposed
   failing test: `validate.verify(_hf_vit, IMAGE_INPUT, {"image": "BCHW"}, ADAM, {"width": (32, 64)},
   objective=CROSS_ENTROPY).refused == ""` or a refusal that is not a self-mismatch.
3. GPT-2's refusal and ResNet-18's zero-gain refusal are explicit, stated limits (not bugs).

Harness notes: torch 2.16 has no matching torchvision (timm import fails), hence the corpus pins. Whisper-tiny's 6
heads do not divide power-of-two widths: 2 heads used. ResNet stage-1 widths avoid 64 (timm's fixed 64-channel stem
drops layer1's downsample there, a structural change between builds).
