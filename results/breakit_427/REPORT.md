# Break-it: PR #427 (cl-norm-eps, f74e183c3), NORM_EPS_DOMINANCE removed

Reviewer: Opus 5.5 (claude-opus-5-5). Code executed at f74e183 (this branch = that head plus these files only; no
engine code changed). Every execution is a GraphModel run at float64 (`validate._model_and_inputs`) with seeds 0, 1, 2.
Raw output sits beside each script (`*.out`). Re-run from the repo root: `python results/breakit_427/<script>.py`
(`onset_l2.py --execute`).

## Verdicts

| # | Attack | Outcome |
|---|---|---|
| A1 | (c)/(a) onset ("above") crossover never reaches `Rule.past_crossover` | **BROKEN** (`onset_l2.py`) |
| A2 | (a) declared 1e-4 multiplier behind a ReLU: base read at 1, location printed as derived | **BROKEN, but stated** (`unit_base.py`) |
| C1 | (c) differential, both branches, width: mlp, stacked norms, post-norm residual, tied E, gated product, l2 | HELD: 0 unflagged differing fields over 48 derivation pairs (`differential.py`) |
| C2 | (c) the same along depth: stem norm, normalised branch write | HELD: 0 unflagged (`differential_depth.py`) |
| D1 | (d) order-0 moments (no crossover, no branch statement) | HELD: 0 differing fields, 12 pairs (`order0.py`) |
| B1 | (b) exact symmetries | HELD by audit, not executed: see below |

## A1 BROKEN: the onset crossover is recorded but flags nothing

Graph: x → W_in → W_mid → scale(width¹, base_factor 1e-4) → **L2** norm over the width (eps 1e-6, moment order +1) →
W_out, Adam. The only difference between the two runs is whether `hidden` declares `base_size=32`.

- **Undeclared:** the base moment is only bounded below (side `at least`, ratio 100). `floor_bound` is False, so the
  engine reads the eps-free branch. `_eps_crossovers` records `holds=above` at ~100x: by the engine's own record the
  branch holds only above 100x, and 1x is below it. `past_crossovers` keeps `holds == "below"` only
  (`parameterization.py:118`), so **every field of every rule has `past_crossover` empty**. Norm gain: init n^½,
  lr 1, eps n^-3/2.
- **Declared:** floor-bound, crossover below at 3.125x, all fields flagged. Norm gain: init 1, lr n^-½, eps n^-1.

Executed (out RMS of the norm, engine forward exponent 0 in both runs):

```
[undeclared] width x0.25..x2: m = 6.4e-08, 1.5e-07, 3.7e-07, 7.4e-07 (< eps 1e-06)
   measured octave slopes of out RMS: ['+0.563', '+0.451', '+0.338'] (engine: 0)
[declared]   measured octave slopes of out RMS: ['+0.063', '-0.049', '-0.162'] (engine: 0)
```

Below its onset the undeclared rule's gain init n^½ makes the output grow like n^½. The engine reports the rule as
determined at 1x–2x (the trace and target sizes). Only the model-wide statement `floored divisor base branch` covers
it, and that statement asserts "the mean ... second moment is above its epsilon". It is false here (3.7e-7 < 1e-6 at
1x), and the engine's own lower bound cannot support it. Fix direction: an `above` crossover at a ratio > 1 must make
the fields undetermined *below* it (or refuse the eps-free reading on an `at least` base whose onset lies above 1).

## A2 BROKEN (stated): a derivable base read at 1, and its location printed as if derived

Graph: x → W_in → **ReLU** → W_mid → scale(width^-1, base_factor 1e-4) → RMSNorm (eps 1e-6) → W_out. `Act` has no
`base_value`, so the norm's base is `UNIT`. The engine reads the eps-free branch and every rule says "undetermined past
crossover at width ~1e+03x". The same graph without the ReLU derives the base, reads the floor-bound branch (norm gain
init n, lr n) and records no crossover.

```
with ReLU:  m = 5.8e-09 at 1x (eps 1e-06); measured octave slopes ['-0.956', '-0.952', '-1.059'] vs engine 0
no ReLU:    measured octave slopes ['+0.098', '-0.004', '-0.049'] vs engine 0
```

The engine's exponent is wrong at 0.5x–4x, where every field is reported determined. The real crossover lies below
0.01x, not at 1e3x. Mitigation: the all-fields `floored divisor base branch` statement ("scaled: not derived ... at 1")
covers it. Two defects remain:
1. `PastCrossover.at` / `__str__` print a UNIT-read location ("~1e+03x") exactly like a derived one. The caveat that
   the location is not derived lives only on the internal `Crossover`.
2. A ReLU of a Gaussian has a closed-form RMS. The missing `base_value` discards a declared 1e-4 multiplier and flips
   the branch.

## B1 (b) exact symmetries: HELD by audit

Every consumer of `invariance` / `rescaling` found by grep (`absorption`, `copies.Symmetry`, `mix.upstream_stated`,
`capture.certificates`, `provenance.broadcast_parameter_means`, `onset` with `exact`, `rescaling._projected`,
`exchange`, `liveness`, `tp/kappa`, `delta_rule` self-read) either drops a stated slot (`exact=True`, `free` excludes
`stated`) or carries `relies` into `param_stated` (`_state_invariance_premises`). The PR's
`test_norm_exact_invariance.py` already executes the exchange, gauge, liveness, decay-tangency, kappa and gate cases,
so I did not duplicate them. Neither the audit nor its tests found a premise-resting move read as exact.

## Not done

- No release-size model, DepthRead stack model or nGPT residual was executed. DepthRead and the normalised residual
  always read `UNIT`, so A2's location defect applies to them by construction (not executed).
- The init row certificate (`measurable.rows`) was not attacked beyond reading its tests.
- No pytest or Lean run.
