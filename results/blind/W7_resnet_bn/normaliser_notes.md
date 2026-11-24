# resnet_bn normaliser notes

Counts: 492 cells (41 parameters x {init_std, lr, wd, one_minus_beta1} x {width, depth, batch}): AGREE 489, DIFF 3,
ONE_SIDED 0, NA_BOTH 0. No knob cells (case has none). No eps cells (SGD has no eps; both sides agree: blind "n/a").

DIFF (one linked group, the stem conv, width axis only):
- conv1.weight:init_std:width (engine 0, blind -1/2)
- conv1.weight:lr:width (engine 1, blind 0)
- conv1.weight:wd:width (engine -1, blind 0)
The blind side declares the family init a / lr 1+2a / wd -(1+2a) for every BN-followed conv and picks a = -1/2;
the engine's values are the a = 0 member (DIFF per the brief: different member of a declared family).

Readings:
- Engine D (training length) powers dropped (D fixed in the case). Engine `1-beta1` column = `one_minus_beta1`;
  blind key `one_minus_momentum` read as the same coefficient. Engine `1-beta2` column (`B D^-1`) has no counterpart
  for SGD (no second moment): no cell.
- init_std: engine init column read as exponents; constant-init BN gains with all-zero exponents written "const",
  zero-init shifts "zero" (blind uses the same words). `stages.k.*.bn2.weight`: engine L^-1 on the constant, blind
  gives numeric exponents (0, -1, 0) for the constant value: compared as exponents (AGREE).
- init_std batch cells: engine has no B factor on init (0); blind gave batch 0.
- Engine rows `stages.k.0.*` mapped to blind keys `stages.k.*.*`. Blind uses all 41 parameter keys; none omitted.

Blind assumptions with no counterpart in `engine/stated.txt` (names only): conv-scale gauge choice (source init kept);
weight decay of BN-followed convs balanced on the pre-BN output (engine: "grown update operator: decay"); momentum
rule saturation (1 - mu <= 1). Engine-only: "LayerNorm uncorrelated coordinates" (the net has only BatchNorm),
"sgd sized by its largest gradient", "inits held on joint rays".
