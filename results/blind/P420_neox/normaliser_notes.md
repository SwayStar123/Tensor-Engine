# P420 neox: normaliser notes

Counts (160 cells = 20 parameters x 4 coefficients x 2 axes; no knobs on either side): AGREE 156, AGREE_IN_FAMILY 4,
DIFF 0, ONE_SIDED 0, NA_BOTH 0. No referee run.

- AGREE_IN_FAMILY: `eps` width exponent of `query.weight`, `query.bias`, `key.weight`, `key.bias` (engine -5/4, blind
  -3/4; depth -1 on both). The blind answer lists this eps as open, family {-5/4 at init (unaligned logit gradient),
  -3/4 trained (aligned)}, and picks -3/4; the family contains the engine's value, so AGREE_IN_FAMILY per the brief.
  The two sides differ on which gradient regime eps should track; the lead may choose to referee it anyway.
- Reading: LayerNorm gains (`input_layernorm`, `post_attention_layernorm`, `final_layer_norm` `.weight`) blind
  init_std "const"; engine init_std exponent 0 (rules.json status "exponent", no factor) on the source's ones init.
  Read as the same answer (constant init kept) and marked AGREE; engine cell shows "0 (constant init, factor n^0 L^0)".
- Engine zero-init biases (table "0", rules.json status zero_init) read as "zero"; blind says "zero": AGREE.
- Naming: blind uses `layers.*.`, engine `layers.0.` (names.json identity map); matched 1:1, no parameter omitted.
- Blind q/k split family (q coords n^-a, k n^-(1/2-a), pick a=1/4) contains the engine's exchange-midpoint values; those
  cells are literal AGREE.
- `engine/undetermined.error.txt` exists (recorded engine crash in the uniqueness report: "cannot capture final
  desiderata: variables absent from solver call" for q/k weights/biases and the q/k views); no `undetermined.txt`.
  Ignored for normalisation as instructed. `freeze.done` exit=0 07:22:44 (the earlier exit=1 file from 07:19 was a stale
  pre-requeue freeze).
- Coin flipped (1 -> A = engine), recorded in ab_key.json though no cell is disputed.
- Blind assumptions differing from `engine/stated.txt` (names only): eps tracks the trained (aligned) gradient (engine:
  "eps below the trained gradient", plus the q/k eps choice above); RoPE treated as scale-neutral orthogonal map;
  dL/dlogits Theta(1); zero-gradient key.bias entries on unrotated features (blind open item; no engine counterpart
  seen); embed_out init std family <= n^-1; stream-writer init std family <= n^-1/2 L^-1; wd read with P at trained
  magnitude for zero-init biases.
