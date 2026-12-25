F200-D01 | DONE | HF ViT and Whisper derive but setup refuses them at every width, base included (conv refold skipped in check_forward); T5/Llama/Mistral answered, no wrong coefficient found

Setup: master bbf02df, torch 2.16.0, transformers 5.20.2 (corpus pin; torch pin 2.14.1 not installed), verified core built (GMP 6.3).
Path: public `trace` -> `derive_for(ADAM)` -> `parameterize`; builds = `tests/test_community_model_corpus.py`'s.

| model | trace/derive | setup (`check_forward`/`init_`) | 3-width x 3-seed `module_conformance` |
|---|---|---|---|
| T5 (rel. bias, cross-attn) | answered (`table_t5.txt`) | ok | no fired miss; 323 underpowered, own rows undetermined |
| Whisper enc-dec (conv, sinusoid) | answered (`table_whisper.txt`) | **REFUSED, finding 1** | blocked by finding 1 |
| ViT (patch conv, CLS) | answered (`table_vit.txt`) | **REFUSED, finding 1** | blocked by finding 1 |
| Llama (RoPE, GQA, SwiGLU, RMSNorm) | answered | ok | no fired miss (196 underpowered) |
| Mistral (sliding window 2) | answered, same rows as Llama | ok | no fired miss (198 underpowered) |

## Finding 1: setup refuses every conv front-end model traced through Dynamo, at the traced width itself
Repro: `python -m fleet.D01.repro_conv_setup vit` (or `whisper`). `traced.check_forward(build(w), {"width": w})` for w = 8, 16, 32:
got `REFUSED: ... the builds trace differently at model_model_vit_embeddings_patch_embeddings_projection` (Whisper: `model_model_encoder_conv1`).
Expected: pass (the target is the traced build). Llama passes. So `init_`, `apply_multipliers`, `param_groups`, `validate.verify` and `module_conformance` all fail on HF ViT and Whisper.
Root cause (`python -m fleet.D01.repro_refold`): FX fails, Dynamo inlines `nn.Conv2d` to `torch.conv2d`. The probes are canonicalised with
`_canonical(gm, model, ...)`, whose `_refold_convolutions` (`tensor_engine/frontend.py:3469`) maps conv2d back to the owning module.
`Traced._check_folds` (`frontend.py:1213`) calls `_canonical(folded, folded, inputs)`: the fold GraphModule owns no `nn.ConvNd`
("ConvNd submodules: []"), so nothing refolds, and `probes.built` (`frontend.py:5556`) sees call_module vs call_function.
General fix: give `_canonical`/`_refold_convolutions` the module that owns the parameters (the isolated target) and resolve
each get_attr through `gm` itself, not through `model.named_parameters()`. Add a corpus test that runs `check_forward` on each traced case
(the corpus only traces and derives, so this went unseen).

## Hunted, no error found
- Equivalent respellings (`respell.py`; `respell_vit.txt`, `respell_t5.txt`): moving the score scale into q (ViT 1/d instead of 1/sqrt d; T5 q·1/d_kv)
  gives rows exactly covariant with stock (W_A = c W_B => init, lr x c; eps, wd / c), cross-attention included. The engine's q/k split
  changes with where the scale sits (exchange midpoint), which is an exact Adam symmetry.
- Tied heads (T5 d_model^-1/2, Whisper proj_out) carried by the final norm (n^-1/2, n^-1), covariant. Frozen sinusoidal table: no rule.
- Watch: cross-attention q and its pre-norm get eps n^-3/2 (init-gradient reading, a q-only path); T5 q/k `own` measured -0.75 (undetermined at 3 seeds).
