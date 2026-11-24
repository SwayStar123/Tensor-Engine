# resnet_bn author notes (not shown to blind agents)

Frozen at 36fae2e31 (`engine/commit.txt`), runner job exit=0; `engine/table.txt` covers all 41 parameters of the
depth-1 base build (`engine/names.json` is the identity map), batch factors included (no `schedule.txt` needed).

## Engine call

- `trace(build, example (4 x 3 x 8 x 8), None, {"x": "BCHW"}, axes={"width": (32, 64), "depth": (1, 2)},
  scale_bases={"batch": 4, "tokens": 4096})`; `derive_for(graph, SGD)`;
  `parameterize(derivation, SGD, training=TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))`.
  Default assumptions, no geometry, no `free=`. `tokens` (D) is the run's total data; it is held fixed in the case,
  so the table's D powers do not enter the comparison (case.md: fixed epochs, steps ~ 1/B).
- SGD descriptor: `Chain(Identity(), "sgd")`, heavy-ball momentum (m <- mu m + g, step m), memory class SLOW (the
  momentum clock moves with batch/duration, hence the `1-beta1` column). Weight decay convention: the engine's wd is
  `theta <- theta (1 - lr wd)` before the step (`torch_optim` docstring; `gradient_coupled_l2` off), not
  torch.optim.SGD's L2 added to the gradient (and through momentum). case.md writes the engine's convention out.
- Training-mode BatchNorm with the batch axis is accepted: the derivation states `batch-coupled statistics`
  (leading order in B), written neutrally in case.md's training regime.

## Refusals

- `repro_stage_transition.py` (log `engine/repro_stage_transition.log`): the classic `_make_layer` stage (first block
  is the stride-2 transition with a 1x1 shortcut, the rest identical; depth = blocks per stage) is refused along depth:
  `tensor_engine.errors.FrontendError: stack 'stage': added blocks do not execute the same operations as the base block ('1' pairs with none of ['0']; children that do not trace alone pair with none: [])`
  (full model: same error on `stack 'stages.1'`). Expected: the stack is the stage's identical blocks after its
  first one (torchvision/CIFAR ResNet layout). Concession: the transition blocks moved out of the stage containers
  (`transitions[i]` before `stages[i+1]`), and depth = the identical blocks per stage, so stages 2 and 3 hold 1 + L
  blocks rather than L. Same blocks, same order, same computation; only the depth count of stages 2 / 3 shifts by one.

## Not a refusal, but worth noting

- First freeze with `TrainingScale.noise_dominated(duration_exponent=None)` (D fixed in the case): every lr and wd
  came out `undetermined (duration exponent not asserted ...)`, including their width and depth parts, though D does
  not move. Asserting gamma_D = -1/2 (the engine's matched horizon) was needed to get any lr/wd at all; it changes only
  the D powers, which are fixed here. case.md states it as a given fact.

## Knobs

None: no `factors.txt`, every multiplier is 1. The residual branch scale is carried by the stored `bn2.weight` of the
stacked blocks (init L^-1, i.e. its ones-init scaled by 1/L).

## Engine output worth a look (not fixed)

- `1-beta2` column is filled (`B D^-1`) for SGD, which has no second moment.
- lr ~ B^2 at fixed D with 1-mu ~ B: the effective lr / (1 - mu) ~ B (linear scaling) and the momentum's horizon in
  data (1/(1-mu) steps x B images) held fixed. The engine moves momentum because SGD's memory class defaults to SLOW;
  a blind answer keeping mu fixed would give lr ~ B. Compare carefully.
- Depth: stacked convs lr L^+1 (init unchanged, n^-1/2), stacked `bn2` gain init L^-1 and lr L^-1, `bn2.bias` lr
  L^-1; transitions, stem and head carry no L. The convs' lr L follows from the branch gain L^-1 shrinking their
  gradient (they are scale-invariant under BatchNorm).
- Width: stem conv and every BatchNorm gain / shift lr n (SGD input-like vectors), hidden convs lr 1 / init n^-1/2,
  head init n^-1 / lr n^-1; `fc.bias` init held at 1 while the source's default bound shrinks as n^-1/2.
- `stated.txt` includes `LayerNorm uncorrelated coordinates` although the net has only BatchNorm (whose statistic is
  over batch and positions, not features): a generic norm statement applied by name or a mislabel.
- `stated.txt` "grown update operator: decay: Decoupled weight decay ..." confirms the decoupled wd convention.
- `lint.txt`: `gauge` findings for every BN-preceded conv (scale invariance; wd restores it) and for the
  positive-homogeneity chain head <-> last BNs; diagnostic.
- Pipeline: `engine/rules.json.error` — `freeze.py` calls `export_rules` without the `training=` the rules were
  rendered with ("rules do not match the derivation and rendering options"); a freeze.py limitation, not a case result.
