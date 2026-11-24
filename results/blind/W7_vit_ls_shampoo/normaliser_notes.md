# vit_ls_shampoo normaliser notes

## Counts

220 cells (22 parameters x 5 coefficients x 2 axes, no knobs, betas fixed): AGREE 201, DIFF 17,
EPS_TRAINED_KNOWN 2, ONE_SIDED 0, NA_BOTH 0.

- DIFF, embeddings eps_init:depth (engine 0, blind -1 / -1/2 / -1): `patch_embed.weight`, `patch_embed.bias`,
  `pos_embed`.
- DIFF, qkv / proj width: `blocks.*.attn.qkv.weight` init, lr, eps_init, eps_trained, wd; `blocks.*.attn.qkv.bias`
  lr, eps_init, eps_trained, wd; `blocks.*.attn.proj.weight` init, lr, eps_init, eps_trained, wd. (Engine:
  qkv n^-3/4 init / n^-1/4 lr, proj n^-1/4 init / n^1/4 lr; blind: plain n^-1/2 init with qkv lr n^-1/2, proj lr 0.)
- EPS_TRAINED_KNOWN: `blocks.*.norm1.{weight,bias}:eps_trained:width` (engine -1 = blind eps_init; blind eps_trained -1/2).

## Reading

- Engine `blocks.0.*` mapped to `blocks.*.*`. Engine init std `0` -> "zero"; `1` on LayerNorm gains -> "const";
  `1` on weights -> exponent 0; `L^-1` on `ls*.gamma` -> width 0, depth -1 (value of the constant, as in
  W7_convnext). The blind side also reports the gamma constant's exponents (it says so in its assumptions).
- The engine's single eps column used for both eps_init and eps_trained. Multiplier, 1-beta1, 1-beta2 columns all 1
  (not cells).
- Blind JSON parsed without repair; `init_std` given as a bare string ("zero" / "const") for zero / constant inits,
  read as that value on both axes.
- Blind open families whose chosen member differs from the engine (stated on side A in `referee_cells.md`):
  pos_embed eps_init depth in [-1, 0] (chose -1); qkv.weight eps_trained width in [0, 1] (chose 1); qkv.bias
  eps_trained width in [-1, -1/2] (chose -1/2); qkv.weight wd width 0 or 1/2 (chose 0); zero-init wd ~ 1/lr
  reading (qkv.bias wd); LayerScale / output-weight rescaling family (bears on proj cells; its family moves gamma
  and proj together, so the engine's member, proj rescaled with gamma unchanged, is not in it). Also declared: the
  k slice of qkv.bias has zero gradient. Open families whose chosen member equals the engine's (AGREE): LN gain /
  following-matrix symmetry (pinned at LN init), head init <= -1 (chose -1).
- The blind side lists one unresolved stability issue (upstream updates growing attention logits with width,
  slopes 0.1-0.37) and says two of its cells are unconfirmed by its own checks (qkv eps_trained +1 trending; the
  embeddings' trained depth 0 still read about -1 after 30 steps).
- No parameter omitted by either side (22 on both).
- A/B coin: 0 -> A = blind, B = engine.

## Blind assumptions that differ from `engine/stated.txt` (names only)

- Blind "Shampoo update = rank-r partial isometry, lr = spectral size, lr ~ sqrt(f_out/f_in)" vs engine
  "spectrum_sized_eps", "rank reading", "lag lift", "attained step magnitude".
- Blind "patch-token gradients add incoherently over blocks at init (L^-1/2), coherently trained" vs engine
  "trained depth coherence", "depth coherence policy", "eps below the trained gradient".
- Blind "attention logit stability bounded per parameter through Delta q . k, shared qkv lr n^-1/2" vs engine
  "activation alignment", "aligned head change", "spread attention", "nondegenerate reads: open (scores)".
- Blind "eps sized to the dominant q/k slice" vs engine "row-block spectra comparable".
- Blind "zero-initialised parameters take their trained size ~ lr" (wd reading): no engine counterpart; engine
  "grown update operator: decay" (lr wd = Theta(1)).
- Engine-only: "eps below the trained gradient", "attainment step undetermined", "readout coherence, generic
  constants", random / trained backward independence family, use-sum noncancellation, norm eps dominance.
