# vit_ls_soap normaliser notes

Counts (220 cells, 22 parameters x 5 coefficients x 2 axes, no knobs): AGREE 214, DIFF 6, EPS_TRAINED_KNOWN 0,
ONE_SIDED 0, NA_BOTH 0.

- DIFF: `patch_embed.weight:eps_init:depth`, `patch_embed.bias:eps_init:depth` (engine 0, blind -1/2; blind
  eps_trained 0 agrees); `blocks.*.attn.qkv.weight:eps_{init,trained}:width` (engine -1/4, blind +1/4);
  `blocks.*.attn.qkv.bias:eps_{init,trained}:width` (engine -5/4, blind -3/4). The qkv eps_trained cells are not
  EPS_TRAINED_KNOWN: the blind eps_init differs from the engine's eps too.
- Reading: engine `blocks.0.*` mapped to `blocks.*.*`; engine init std `0` read as "zero"; engine init std `1` on the
  LayerNorm gains read as "const" (as in W7_gnn); `ls1.gamma` / `ls2.gamma` init `L^-1` compared as exponents (width 0,
  depth -1) of the constant value, which is how the blind side gave them. Multiplier, 1-beta1, 1-beta2 columns all 1.
- Blind open families, chosen member equal to the engine's (AGREE): head.weight init (<= -1, chose -1); pos_embed
  eps_init depth (0 or -1/2, chose 0); LayerScale / output-projection rescaling family (chose b = c = 0); v-compensation
  in proj vs ls1.gamma (chose proj). Open with a different chosen member (DIFF, stated to the referee):
  qkv.bias eps_init width (-3/4 chosen, -5/4 the alternative, which is the engine's value). Both sides: k rows of
  qkv.bias have zero gradient (engine lint `[dead]`, blind open item).
- Blind JSON parsed without repair; no parameter omitted by either side.
- Engine statements relevant to the disputes that the referee does not see (not open / n.a. declarations):
  `eps below the trained gradient` (author notes: qkv and qkv.bias eps sized at an onset reading below the trained
  gradient), lint `[gauge]` (score multiplier n^-1/2 carried as qkv n^-1/4, proj n^1/4).
- Blind assumptions with no engine `stated.txt` counterpart by name: SOAP as orthogonalised update with spectral norm
  Theta(1); eps sized on the dominant part of a mixed tensor; criterion 5 applied literally giving wd = -lr; complete
  (1/L) depth regime carried by gamma. Engine-stated names the blind side matches: `rank reading`,
  `orthogonal_flat_spectrum` / `spectrum_sized_eps`, `eigenbasis_diagonal_gradient`.
- A/B coin: 0 -> A = blind, B = engine.
- Solver remarks (data): with the real 10-step refresh the blind solver saw the diagonal-eigenbasis premise fail at
  n=512 (update spectral norm 17-36 vs ~3) and update rank grow with width under fresh batches.
