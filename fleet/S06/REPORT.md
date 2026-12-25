F200-S06 | DONE | 1 finding (P): a norm module's eps that varies with width is read from the base build only; functional norms refuse the same model

# F200-S06: frontend.py 3501-7000, static soundness read

Master bbf02df. About 45 min, no subagents. The read was partial: probes covered module rules, constants and
parameter maps; the unread parts are listed at the end.

Setup note: the verified core did not build here (elan installed, `build_core.py` failed at the GMP configure step),
so `derive_for` refused one probe ("verified core unavailable"). Every result below is at `trace`, which does not
need the core.

## Finding 1 (P): module norm eps is not compared across builds

- **Where:** `tensor_engine/frontend.py:6779` (`feature_norm_module`): `eps = mod.eps` reads the base build only. The
  only cross-build eps check in the function (6755-6757) is inside the eval-mode batch-norm branch.
- **What happens:** `nn.RMSNorm`, `nn.LayerNorm` and train-mode `nn.BatchNorm1d` built with `eps=width**2` are
  accepted. The graph holds one constant eps (16.0); the builds have 16, 64, 256. No refusal, nothing stated.
- **Why it matters:** the graph differs from the model at every width but the base, and an eps that is not small
  against the statistic changes the norm's output scale with width. The base-build execution check cannot see it.
- **Inconsistent with:** `F.layer_norm` and a hand-written RMS norm with the same eps are refused ("normalization
  epsilon varies between builds"); `group_norm` (6914) and eval batch norm also compare.
- **Repro:** `python fleet/S06/repro_norm_eps.py` prints got (accepted, eps [16.0]) vs expected (refusal) for the
  three modules, and the functional control's refusal.
- **General check:** every module attribute a module rule reads into the graph is read from all builds and passed
  through `compare` (as `activation` does at 6813-6815), so a rule cannot hold a base-only value. A positive
  certificate: the rule returns the per-build tuple, and the builder refuses a non-constant one unless the op has a
  law for it.
- **Sound refusal:** "`{path}`: normalization epsilon varies between builds", as the functional path gives.

## Checked and clean

- Width-valued constants multiplied in: scalar buffer, `torch.tensor(float(width))`, `torch.ones(width).sum()` are
  read as `scale` with factor n. A width-sized buffer and `new_full` with a width value are refused.
- Parameter value maps at a constant init (`relu(g)`, `g.abs()` at ones) are value maps with f' = 1, not layout;
  `clamp(max=1)` is refused.
- Activation modules whose options vary by build: ELU, CELU, Softshrink, Threshold, RReLU, AlphaDropout and
  FeatureAlphaDropout are refused (different lowerings); Hardtanh, Softplus threshold, and GELU changing
  `approximate` are refused.
- `nn.Dropout` whose rate is not a power law in width is refused; `nn.Dropout1d` on a BF input is refused.
- `nn.Softmax`, `nn.Softmax2d`, `nn.LogSoftmax(dim=0)` on the MLP stream are refused.
- By reading only: `convolution_module` compares kernel, stride, padding, dilation and padding mode;
  `unfold_module` and `group_norm` compare their configuration; `embedding_module` compares its options on the
  runtime-id path.

## Not judged

- `nn.LeakyReLU(1 / width)` is accepted with `negative_slope` 0.25 in the op. The docstring at 6808 says the graph
  holds the base value and the law is checked by `compare`; I did not check whether a consumer reads that law.
- `embedding_module`'s fixed-index path (6578) reads `padding_idx`, `max_norm`, `scale_grad_by_freq` from the base
  build only; not probed.

## Not read

Rotary matching (3753-4078), stack and block detection (4257-4800), `_permutation_order`, `_Builder` extent and
dim tracking (4947-5330), stream continuation, the parameter-selector code (5993-6077), `feature_input`, table
selection, `placeholder`, `random_draw`, `drawn_axes`, `attention` and `attention_mask`.
