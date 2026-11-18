# Engine vs μP width offset: ablation preregistration (2026-11-18, before any ablation run)

Validation only; no engine change. Base: `research/transfer_compare` (dense, widths 64 → 128 → 256, its harness,
grids, seeds 0–2 and analysis).

## Every difference between the arms (dense, `check.py`, `/tmp` dump of per-parameter coefficients)

Neither arm has a multiplier or a free module factor (MultiplierFree gauge; μP's base-width form has none). Betas are
equal. Width exponents are equal for every parameter. What differs:

| item | engine | μP |
|---|---|---|
| ε | 1e-8 × rule: n⁻¹ on tok and hidden, L⁻¹ on in-projections (wq wk wv w1 w3) and norm gains, 1 on out | 1e-8 |
| depth factor (L = 4) | L⁻¹ on residual-output (wo, w2) init std and lr | none |
| base init std, input (tok) | 0.99 (nn.Embedding's N(0,1), read at trace) | 0.02 |
| base init std, hidden | module default 1/√(3 fan_in): 0.072 (fan_in 64), w2 0.043 | 0.02 |
| base init std, output | 0.072 | 0.02 |

Swapping exactly these to μP's values turns the engine arm into the μP arm **bitwise** (init tensors, lr, ε; `check.py`
at widths 64, 256), and `variants.build("engine", ...)` reproduces a logged transfer_compare engine run bitwise
(dense 64, 2⁻⁸, seed 0: 0.2625545029486349). So the logged engine and μP runs are the ablation's two endpoints, and the
list above is complete.

## What the existing data already says (not a prediction)

On dense the engine's **drift is not larger than μP's**: engine −0.23 / −0.25 (68% boot intervals ±≤0.05), μP −0.40 /
−0.39 at 128 / 256. The engine's larger regret there comes from its shift (+0.43 / +0.45 vs +0.36 / +0.34), of which
+0.20 is grid rounding of its transferred lr (proxy grid best −8.0 vs parabola optimum −8.20). So the question to
attribute on dense is: why does the engine's regret exceed μP's (rounding, curvature, drift), and which difference
moves the drift. The hybrids' larger engine drift mixes in the architecture effect and is out of scope (budget).

## Variants (engine with the listed items swapped to μP's), each tuned at dense 64 and transferred

`eps`, `depth`, `init` (all three init classes), `init_input`, `init_output`, `init_hidden`. `all` = μP arm and
`engine` = engine arm, taken from transfer_compare's logs (bitwise identical).

## Predictions

- **P1 eps: null.** At init, per-parameter grad RMS / ε is ≥ 6e4 (engine) and ≥ 6e3 (μP) at widths 64 and 256, so
  ε cannot act. Proxy grid best stays −8.0; drift at 128 / 256 within ±0.10 octave of the engine's; regret within
  ±0.002 nats of the engine's. The engine's ε rule keeps grad/ε width-constant (μP's ratio falls with width), as it
  is meant to; it is not the cause.
- **P2 depth: moves the proxy optimum, not the drift.** Removing L⁻¹ multiplies the residual-output lr and init by 4.
  Proxy optimum moves down by 0.25–1.0 octave. |Δdrift| ≤ 0.15 octave at 128 and 256 (a width-independent constant
  on 2 of 7 matrices per block).
- **P3 init: carries the drift difference.** `init` drift lies closer to μP's (−0.40) than to the engine's (−0.23)
  at both 128 and 256. Its proxy optimum moves down by ≥ 0.5 octave.
- **P4 within init, the output init is the main drift contributor.** Initial logits have RMS ≈ σ_out √n · O(1),
  which falls as n^-½ under both arms: engine 0.58 → 0.29, μP 0.16 → 0.08 from 64 to 256, a finite-width term 3.6×
  larger in the engine. `init_output` moves the drift by more than `init_input` or `init_hidden`. Low confidence in
  the sign of each sub-effect; the embedding (σ 1 vs 0.02) is predicted to move the proxy optimum most.
- **P5 verdict.** No engine rule is wrong: the offset is a finite-width effect of O(1) base constants the theory leaves
  open (the μP gauge takes them from the module's own init). The ε and depth rules are the limit-correct ones.

Falsifiers: P1 fails if `eps` moves drift by > 0.1 or proxy grid best; P3/P5 fail if `init` leaves drift at the
engine's value while `eps` or `depth` moves it to μP's; a rule would be wrong if a swap changes the drift **growth**
with width (128 → 256) rather than a one-off offset.

## Measured per variant

Proxy optimum (parabola, 68% bootstrap), drift and shift at 128 / 256, regret vs own best grid point (mean ± SE,
paired seeds), plus the regret the parabola predicts at the proxy optimum (removes grid rounding).
