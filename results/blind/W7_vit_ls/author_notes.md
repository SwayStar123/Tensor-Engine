# vit_ls author notes (not shown to blind agents) — STATUS: FROZEN

Frozen at 36fae2e31 (`engine/commit.txt`), one runner job, exit=0. Descriptor: the shipped `tensor_engine.MUON` =
`Chain(Orthogonal(), "muon")` unchanged.

## Trace

- `trace(build, example, None, {"image": "BCHW"}, axes={"width": (32, 64), "depth": (1, 2)})`, example batch
  4 x 3 x 8 x 8 (20 token uses per step; 16 for the patch conv, 4 for the head); `derive_for(graph, MUON)`,
  `parameterize(derivation, MUON)`; default assumptions, no geometry, no `free=`. torch names = engine names.
- Faithful timm / DeiT-III block, traced verbatim: fused `qkv` Linear -> `reshape(b, t, 3, H, hd).permute(2, 0, 3, 1,
  4).unbind(0)` (wave 6's fused-QKV `view` + `split` refusal does not fire on this form), `F.scaled_dot_product_attention`
  with its default 1/sqrt(head_dim), LayerScale `x * gamma` on both branches, class token via `torch.cat`, learned
  position embedding, head on `[:, 0]`.
- Init: every Linear / Conv2d weight, the class token and the position embedding N(0, 0.02^2) (`INIT_STD`; timm's
  trunc_normal at std .02 truncates at +-2 absolute, a no-op), zero biases, LayerNorm (1, 0), LayerScale constant
  `LAYERSCALE_INIT` = 0.1 (CaiT's value for depth <= 18). Image 8, patch 4, MLP ratio 4 (ViT's), 2 heads fixed.

## Descriptor as case.md states it

`Orthogonal`: Nesterov momentum mu = 0.95 (B <- mu B + G, M = G + mu B), `orthogonalise`: X = M / (||M||_F + eps),
transposed when rows > cols, 5 quintic steps (3.4445, -4.7750, 2.0315), no shape factor. Matrices are the traced
parameters with in-dims (`Param.is_matrix`): patch conv (n x f48), `cls_token` (n x f1: an input one-hot "embedding"),
`pos_embed` (n x f5: a position-index lookup), qkv (n96 x n32, one matrix), proj, fc1, fc2, head. Vectors run
`Elementwise(memory_class=FIXED)` (Adam; betas (0.9, 0.95) are the case's choice, no axis moves them).
Premises in case.md translate `orthogonal_flat_spectrum`, `orthogonal saturated Newton-Schulz branch`, `damped
normalisation floor`, `orthogonal input-covariance capture` / `row-space share`, and `full_rank_gradient` (see below).

## Crashes

- `repro_undetermined_fused_qkv.py` (log `engine/repro_undetermined_fused_qkv.log`): `derivation.undetermined()` on one
  fused-QKV attention block raises
  `ValueError: cannot capture final desiderata: variables absent from solver call: Dlocal[getitem_3_layout], ... mu[qkv.bias], mu[qkv.weight], sigma[qkv.bias], sigma[qkv.weight]`
  (from `claims/solver_certificates.py:73 capture`). Optimizer-independent: `control_undetermined.py` gives the same
  error under ADAM. Same error in the frozen case (`engine/undetermined.error.txt`). Expected: the undetermined
  report (or an empty one). Concession: none (the table is unaffected; freeze.py records report errors).
- `repro_undetermined_attention_muon.py` (log `engine/repro_undetermined_attention_muon.log`): with SEPARATE q / k / v
  projections under MUON, `derivation.undetermined()` raises
  `AttributeError: 'NoneType' object has no attribute 'get'` (`uniqueness.py:508 effects_at`:
  `alt.params[name].grad.get("t")`). Shown by `control_undetermined.py`; not on the frozen model's path (which hits the
  fused-QKV error first). Concession: none.

## Refusals

None.

## Knobs

None: no `factors.txt`, every multiplier column 1, no `free=`. The engine carries every derived freedom on parameters:
- score multiplier n^-1 vs the source's fixed 1/sqrt(head_dim) = n^-1/2: lint `gauge` puts n^-1/4 on the fused
  qkv weight (init n^-3/4) and qkv bias and n^+1/4 on proj (init n^-1/4, lr n^1/4): v shares the qkv tensor, so proj
  undoes v's share.
- depth: entirely on the LayerScale vectors (init L^-1, lr L^-1, wd L); proj / fc2 carry no L. Lint `gauge`: ls2.gamma
  x c^-1 with fc2 x c is an exact symmetry, so a blind L^-1 on fc2 instead of gamma is the same model.

## Engine output worth a look (not fixed)

- `full_rank_gradient` ("rank R >= every fan") is in the rests_on of qkv / proj / fc1 / fc2, although the traced step
  declares 20 uses < every fan (32, 64): Muon (polar) keeps rank "full" and does not read the rank off the graph,
  while SOAP on the same graph does (`rank reading`). Polar Muon's lr is rank-free and its eps reads ||M||_F, so no
  exponent should move, but the premise contradicts the declared counts. case.md words it as the momentum's rank.
- qkv.weight eps L^-1 n^(1/4) here vs L^-1 n^(-1/4) under SOAP (W7_vit_ls_soap) on the identical graph, while every
  other matrix's eps agrees between the two optimizers (fc1/fc2 L^-1, proj L^-1 n^-1/4, head n^1/2, embeddings
  n^-1/2). With the rank a fixed count (20), Muon's ||M||_F and SOAP's singular value ||G||_F / sqrt(r) have the same
  width exponent, so the n^(1/2) gap on qkv alone is unexplained (qkv carries `eps below the trained gradient` under
  SOAP only).
- diagnostics: `unmet nondegenerate: scaled_dot_product_attention_probs reads scores at n^(-1/2)` and "order solution
  kept: the enforced solution still violates nondegenerate" on width=1 and depth=1, width=1 rays: the derived
  parameterization leaves the attention scores' trained part vanishing like n^-1/2 (lint `vanishing` on qkv).
- `[dead] qkv.bias`: the k-bias rows (32-63) cancel in softmax; kept (timm has it).
- `cls_token` and `pos_embed` are orthogonalised as n x 1 / n x 5 matrices (lr n^1/2, init 1, eps n^-1/2, wd n^-1/2):
  the descriptor's choice; reference Muon setups usually give embeddings to AdamW.
- lr * wd = 1 everywhere (decay sized by the update).
- previous-solve fixed point stated (3 saturation divisors held at the previous solve's value; not proved maximal).
