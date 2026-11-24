# convnext normaliser notes

Counts (430 cells, 43 parameters x {init_std, lr, eps_init, eps_trained, wd} x {width, depth}, no knobs): AGREE 258,
NA_BOTH 172 (every eps cell: Lion has no eps; engine eps column `-`, blind "n/a"), DIFF 0, ONE_SIDED 0,
EPS_TRAINED_KNOWN 0. No referee (nothing disputed); `referee_cells.md` says so, `referee_unblinded.json` is empty.

- Readings: engine rows `stages.S.0.*` mapped to blind keys `stages.S.*.*`; engine init std `0` read as "zero"; engine
  init std `1` on the constant-initialised LayerNorm gains (`downsample_layers.0.1.weight`, `downsample_layers.S.0.weight`,
  `stages.S.*.norm.weight`, `norm.weight`) read as "const" (as in W7_resnet_bn / W7_gnn); `stages.S.*.gamma`: engine
  L^-1 on the constant, blind numeric exponents (width 0, depth -1): compared as exponents. Engine factor `n` / `L`
  read as exponent 1. Multiplier, 1-beta1, 1-beta2 columns are all 1 and not cells (betas fixed, no knobs).
- Blind open families, chosen member equal to the engine's value (AGREE): gamma vs pwconv2 depth split (a in [0,1],
  chose a = 1); gamma vs pwconv2 and LN affine vs following linear width split (chose b = c = 0); head init
  (<= -1 or zero, chose -1).
- No parameter omitted by either side (43 engine rows, 43 blind keys); blind JSON parsed without repair.
- Blind assumptions not among engine `stated.txt` names: Lion step +/-lr per entry independent of gradient scale;
  inputs to width-scaled maps Theta(1) because LN / GELU precedes them; non-scaling kernel fan-ins; gamma carries the
  1/L residual factor; wd matched in layer-output terms (lr*wd = const); LN gains decayed towards 0. The blind
  side notes the early-step hidden-matrix change is smaller with many positions per step (engine counterpart:
  "declared P_eff", "tested-use noncancellation"). Engine-only items include "LayerNorm uncorrelated coordinates",
  "bounded centred share", "norm eps dominance", "nondegenerate reads", "non-lazy tensors", "depth coherence
  policy", "trained depth coherence", "grown update operator".
- A/B coin (no referee used): 1 -> A = engine.
- Solver session: `session_01PBa7UFkUxiE4xXa5MkxsDn` (replaces the lost first-lead session); answer in
  `blind_answer.md` (finished in ~4 minutes; JSON block present).
