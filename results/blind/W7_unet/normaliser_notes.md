# unet normaliser notes

Counts: 1280 cells (128 parameters x {init_std, lr, eps_init, eps_trained, wd} x {width, depth}, no knobs):
AGREE 1238, DIFF 18, ONE_SIDED 24, EPS_TRAINED_KNOWN 0, NA_BOTH 0. A/B coin 0 -> A = blind, B = engine.

- DIFF (eps width, three attention blocks `down.1.blocks.*.attn`, `mid_attn`, `up.0.blocks.*.attn`): q.weight, q.bias,
  k.weight, eps_init and eps_trained: engine -5/4, blind -3/4. Every other q / k cell (init, lr, wd, eps depth) agrees.
- ONE_SIDED: `*.attn.k.bias` lr / eps_init / eps_trained / wd, both axes, in the same three blocks (engine `-`:
  zero gradient; blind gives numbers copied from q.bias).
- 42 disputed cells > 40: the two `up.0.blocks.*.attn.k.bias|eps_trained|*` cells are marked "judge by derivation".

Readings:
- Engine `blocks.0` rows mapped to blind `blocks.*` keys; engine init `0` read as "zero", init `1` on GroupNorm gains
  as "const" (W7_resnet_bn / W7_gnn precedent), `conv_in.weight` init `1` as exponent 0. Multiplier, 1-beta1, 1-beta2
  columns all 1 and not cells (betas fixed, no knobs). One engine eps column used for both eps cells.
- Blind `init_std` given as a bare string ("zero" / "const") for vectors and zero-init weights: applied to both axes.
- k.bias: both sides say its gradient is exactly zero, but the blind side lists numbers for it (copied from q.bias,
  "no effect"); compared literally, so ONE_SIDED, with both declarations stated on the referee sheet.
- Blind open families: q / k split (a + b = 1/2, chosen a = b = 1/4: init / lr / wd agree with the engine, eps does
  not); conv1 scale gauge (chosen g = 0, AGREE); merge skip.bias / conv2.bias degenerate sum (AGREE); group-mean part
  of conv1.bias zero-gradient (AGREE, both give lr 0).
- Blind JSON parsed without repair; no parameter omitted by either side. `blind_answer.md` is a transcription of the
  session's final result text (decoded from the event JSON).

Blind assumptions with no direct counterpart in `engine/stated.txt` (names only): Adam sign-like with worst-case
alignment; q / k as logit factors (vs engine "exchange midpoint"); CompleteP-like 1/L on zero-init branch outputs
only (engine "structural depth depth", "depth coherence policy", "trained depth coherence"); gradient scales same at
first steps and trained, eps_init = eps_trained (engine "eps below the trained gradient", "attainment step
undetermined"); wd = -lr exponent with GroupNorm gains decayed literally (engine "grown update operator"). Shared:
sinusoidal features as an n-dimensional O(1) input (engine "input feature map").
