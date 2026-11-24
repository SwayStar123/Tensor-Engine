# mamba2 normaliser notes

Counts: 220 cells (22 parameters x {init_std, lr, eps_init, eps_trained, wd} x {width, depth}): AGREE 200, DIFF 20,
ONE_SIDED 0, NA_BOTH 0, EPS_TRAINED_KNOWN 0. No knob cells (case has none; both sides agree). No beta cells (the case
does not list them as coefficients; engine `1-beta1` / `1-beta2` columns, all 1, dropped).

DIFF (two linked groups, width axis only):
- B / C path: `B_proj.weight`, `C_proj.weight` init_std (engine -1, blind -1/2) and eps_init / eps_trained of
  `B_proj`, `C_proj`, `conv_B`, `conv_C` (weights and biases). The blind side declares the B/C_proj init family
  [-1, -1/2] and picks -1/2 (its stated -1 member gives eps_init -1 / -3/2, the engine's eps values); DIFF per the
  brief. Its eps_init (-1/2) differs from the engine eps, so the eps_trained cells are DIFF, not EPS_TRAINED_KNOWN.
- dt path: eps_init / eps_trained width of `dt_proj.weight`, `dt_bias`, `A_log` (engine -2, blind -1).

Readings:
- Engine `blocks.0.*` rows mapped to blind `blocks.*.*`; names.json is the identity; all 22 keys on both sides.
- Engine init column: `0` -> "zero" (encoder.bias, conv biases, head.bias); `1` on the five constant-filled parameters
  (both norm gains, mixer.norm.weight, D, A_log) -> "const" (blind uses the same words). `dt_bias` (random log-uniform
  init in the source; the engine notes read it as a fixed O(1) constant) has engine `1` read as exponents 0, 0; blind
  gives numeric 0, 0: AGREE. Random-init conv taps `1` -> 0, 0.
- Engine single eps column used for both eps_init and eps_trained.
- Blind `head.weight` init -1 departs from the source's fan_in^-1/2 init (a declared open family "<= -1", picked -1);
  equals the engine's n^-1: AGREE.

Blind assumptions with no direct counterpart in `engine/stated.txt` (names only): Adam step entries Theta(lr)
(eps negligible); 1/L entering only through out_proj (CompleteP-like alpha = 1); B/C gradient random-at-init vs
aligned-when-trained; eps_trained ignoring the B/C backward path; lr*wd size-independent for zero/const-init vectors;
eps_init at the init gradient with the init dt law. Engine-only examples: eps below the trained gradient, sub-Gaussian
input at exp_1, regular map of a constant parameter, readout coherence (B_proj / C_proj / head read as readouts),
common part of copy sum at the repeat_interleaves / expands.
