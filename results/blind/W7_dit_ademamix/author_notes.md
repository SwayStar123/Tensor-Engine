# dit_ademamix author notes (not shown to blind agents)

Frozen at 36fae2e31 (`engine/commit.txt`), runner job exit=0. `model.py` is `W7_dit/model.py` copied unchanged (all
of `W7_dit/author_notes.md`'s concessions, crashes and refusals apply: attention as `nn.MultiheadAttention`,
per-patch output, no CFG label dropout). Here heads stay 2 (the default), so the (width, heads) crash does not arise:
`axes={"width": (32, 64), "depth": (1, 2)}`, `scale_bases={"batch": 2, "tokens": 2 * 100_000}`.

## Engine inputs (all stated in case.md's "Training regime")

- Optimizer `ADEMAMIX` = `Chain(AdEMAMix(), "ademamix")`: inner `Elementwise()` (Adam, per-entry v, eps outside the
  sqrt, bias-corrected m1 and v), alpha 5, memory 1000 (1 - beta3 = (1 - beta1) / 1000), warmup 0; coupled decay
  `theta (1 - lr wd)` (torch_optim). Memory class: the inner's default, SLOW (1 - beta1, 1 - beta2 ~ B/D); beta3 on the
  first-moment clock (stated `ademamix slow clock`).
- `parameterize(derivation, ADEMAMIX, training=TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))`:
  A ~ sigma D^-1/2 (iso-horizon family), sigma fixed, Delta Theta(1), A/sigma = 1/2 at the base, axis ranges one point
  (transferred end's dominance asserted), Gaussian innovations; gamma_D = -1/2 asserted (the matched horizon for Adam).
  Exposure 1 for every parameter (no routing). These premises are in each rule's `assumes`, not in
  `derivation.stated`, so `engine/stated.txt` does not list them.
- Axis names in the table: `B` = batch, `D` = tokens (here: examples processed; case.md's "duration").

The batch / duration factors are in `engine/table.txt` (lr, eps, wd, 1-beta1, 1-beta2 columns), so no schedule.txt.

## Crashes / refusals new to this case

- `engine/rules.json.error`: `export_rules` raised "rules do not match the derivation and rendering options: [...]"
  because `freeze.py` calls it without `training=` (the rules were rendered with a training scale). A pipeline call,
  not an engine result; the table is the frozen answer.
- `engine/undetermined.error.txt`: the same `Derivation.undetermined()` crash as dit (`W7_dit/repro_undetermined_zero_adaln.py`).

## Knobs

None: `derivation.factors` empty, every multiplier 1 (lint `gauge`: the scores multiplier is carried by the fused
in_proj, as in dit).

## Engine output worth a look

- Width / depth exponents equal dit's with n = H h (in_proj init n^(-3/4), lr n^(-5/4); out_proj init L^-1 n^(-1/4)).
- Batch / duration: every trained parameter lr x B^(1/2) D^(-1/2), eps x B^(-1/2) (no D), wd x B^(1/2) D^(-1/2)
  (so lr wd ~ B/D per step), 1 - beta1 = 1 - beta2 = B D^-1. AdEMAMix comes out exactly as slow-memory Adam; the slow
  EMA's alpha = 5 changes nothing (stated: `ademamix slow-moment bound` notes the paper's (0.9, 0.999, 0.9999) breaks
  beta3^2 < beta2, the condition under which the slow term is bounded; the run here uses those base betas).
- eps of the zero-init readout `final_layer.linear.*` is B^(-1/2) with no width factor.
- Same lints as dit (two `[conflict]`, failed `[unchecked]` liveness execution, `[vanishing]`, `[gauge]`).
