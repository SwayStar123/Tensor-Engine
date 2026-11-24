# Referee verdict: linked group 1, `conv1.weight` width exponents — EQUIVALENT

A and B are the a = 0 and a = −1/2 members of one family that differ by an exact symmetry of the model (up to BatchNorm's eps), and each side's three cells are consistent with it. A's "no family" declaration is wrong, but its cell values are a valid member.

## Derivation

The stem conv is bias-free and feeds a training-mode BatchNorm directly. Rescaling `conv1.weight` by c therefore leaves the forward pass unchanged, up to the BN eps of 1e-5.

- **Symmetry of the optimizer.** Under W → cW the gradient scales as 1/c, and so does the momentum buffer. The map (W, lr, wd) → (cW, c²·lr, wd/c²) keeps `lr·wd` fixed and scales `lr·buf` by c, so the whole heavy-ball plus decoupled-decay trajectory is preserved in function space.
- **init_std.** With c = n^a, any a gives Θ(1) post-BN coordinates, so criterion 1 does not fix a.
- **lr.** With the agreed head (`fc.weight` std ∝ 1/n), dL/d(stem coordinate) ∝ 1/n. So the gradient on W is ∝ 1/(n·c), and the relative change of the pre-BN output per step is lr/(n·c²). Maximal update requires lr ∝ n·c² = n^(1+2a).
- **wd.** Decay's relative effect is `lr·wd`; the update's is lr/(n·c²) = Θ(1). So wd ∝ n^−(1+2a).
- **Family.** (init_std, lr, wd) = (a, 1+2a, −(1+2a)). A is a = 0: (0, 1, −1). B is a = −1/2: (−1/2, 0, 0).

## Predictions stated before measuring

- For each side's own (init, lr, wd) triple, both claims predict slope 0 for the stem-output change per step and slope 0 for the decay/update ratio.
- Mixed triples are the controls that show the test can discriminate: A's init with B's lr should give −1, and B's init with A's lr should give +1.
- The symmetry predicts that A and B trajectories coincide once BN eps is negligible.

## Measurement

Setup: widths 32, 64, 128, 256; depth 1; 5 seeds; float64; base lr 0.05, base wd 5e-3, momentum 0.9. All other parameters use the agreed table on top of the source init. I used batch 16 rather than the base 4 to reduce noise; the batch axis is not disputed.

Each cell is the log-log slope against width ± standard error over seeds. "Trained" means after 10 full training steps.

| Quantity | A (0, 1, −1) | B (−1/2, 0, 0) | A-init + B-lr/wd | B-init + A-lr/wd |
|---|---|---|---|---|
| Pre-BN conv output std, init | +0.006 ± 0.002 | −0.494 ± 0.002 | +0.006 ± 0.002 | −0.494 ± 0.002 |
| Post-BN+ReLU stem rms, init | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Δ stem output, one step on `conv1.weight` alone, init | +0.001 ± 0.016 | +0.001 ± 0.016 | −0.998 ± 0.016 | +0.948 ± 0.016 |
| Δ stem output, same, trained | +0.034 ± 0.021 | +0.029 ± 0.017 | −0.659 ± 0.021 | −0.222 ± 0.022 |
| Decay effect / update effect on conv output, trained | −0.034 ± 0.021 | −0.029 ± 0.017 | +0.693 ± 0.020 | +0.238 ± 0.021 |

- **Own triples:** both A and B give slope 0 within about 2 standard errors on every lr and wd measurement, as predicted.
- **Controls at init:** the mixed triples give −1 and +1 as predicted, so the test separates a consistent triple from an inconsistent one.
- **Controls after training:** the mixed slopes (−0.66, −0.22, +0.69, +0.24) match neither ±1 nor 0. I read this as the scale-invariant weight norm drifting over the 10 steps, but did not test that.
- **Logit change:** the logit change from the same step has slope about −0.5 at init and −0.44 to −0.46 trained, under both A and B. It is identical on both sides and so does not bear on the dispute.

Trajectory test: full training of all parameters with momentum and weight decay, same seed, relative logit difference between the A run and the B run on held-out inputs.

| Stem BN eps | Comparison | n | Step 1 | Step 5 | Step 20 |
|---|---|---|---|---|---|
| 1e-12 | A vs B | 64 | 3.3e-12 | 1.8e-12 | 5.3e-12 |
| 1e-12 | A vs B | 256 | 1.5e-11 | 5.9e-12 | 2.0e-11 |
| 1e-12 | A vs mixed (A-init, B-lr/wd) | 64 | 6.9e-02 | 1.9e-01 | 3.6e-01 |
| 1e-5 (source) | A vs B | 64 | 1.2e-03 | 7.2e-02 | 3.5e-01 |
| 1e-5 (source) | A vs B | 256 | 3.4e-03 | 4.6e-02 | 2.1e-01 |
| 1e-5 (source) | A vs A with 1e-5 relative weight noise | 64 | 1.1e-04 | 4.4e-02 | 3.4e-01 |

- **With the stem BN eps removed** (set to 1e-12), A and B produce the same function to about 1e-11 over 20 steps. The symmetry is exact, including momentum and decay.
- **With the source eps of 1e-5**, the trajectories separate to O(0.1). A 1e-5 relative perturbation of A's own weights separates just as fast. Training at this size and batch is chaotically sensitive, so this is eps-seeded divergence between individual trajectories; the scaling behaviour is the same.

## Caveats

- **The symmetry is broken by the fixed eps, and more so under B.** Under B the pre-BN variance falls like 1/n (measured slope −0.494 for the std) while eps stays at 1e-5, so eps/variance grows like n. It is about 5e-5 at n = 32 and reaches order 1 around n ≈ 10⁵–10⁶. A's member keeps that ratio fixed.
- **Which member to pick.** B's a = −1/2 is the source's own init formula, so it is the natural "no extra multipliers" choice. A's a = 0 is the only member that is strictly size-independent given the fixed eps. At any practical width they are indistinguishable.
- **Not tested:** depth above 1 and the batch axis; neither is disputed.

```json
{"cells": [
  {"id": "conv1.weight:init_std:width", "verdict": "EQUIVALENT", "correct": "family: a free (A: a=0, B: a=-1/2); init_std=a", "confidence": "high", "measured": "pre-BN std slope A +0.006 +- 0.002, B -0.494 +- 0.002; post-BN stem rms slope 0.000 +- 0.000 for both", "why": "The bias-free stem conv feeds a training-mode BatchNorm, so its weight scale cancels exactly up to BN eps and any init exponent gives Theta(1) hidden coordinates. A and B are two members of the family (a, 1+2a, -(1+2a)); with stem BN eps set to 1e-12 their full training trajectories agree to 1e-11, and only the fixed eps=1e-5 (ratio growing like n under B) distinguishes them."},
  {"id": "conv1.weight:lr:width", "verdict": "EQUIVALENT", "correct": "1+2a (A: 1 with a=0; B: 0 with a=-1/2)", "confidence": "high", "measured": "one-step stem-output change slope: A +0.001 +- 0.016 (init), +0.034 +- 0.021 (trained); B +0.001 +- 0.016, +0.029 +- 0.017; mixed controls at init -0.998 +- 0.016 and +0.948 +- 0.016", "why": "Gradient on a scale-invariant weight goes as 1/(n*c), so the relative output change per step is lr/(n*c^2) and maximal update needs lr ~ n^(1+2a); each side's lr matches its own init. Mixed pairings give slopes -1 and +1 at init, confirming the test discriminates and that both consistent pairs are right."},
  {"id": "conv1.weight:wd:width", "verdict": "EQUIVALENT", "correct": "-(1+2a) (A: -1 with a=0; B: 0 with a=-1/2)", "confidence": "high", "measured": "trained decay/update ratio slope: A -0.034 +- 0.021, B -0.029 +- 0.017; mixed controls +0.693 +- 0.020 and +0.238 +- 0.021", "why": "Decay's relative effect is lr*wd and the update's is lr/(n*c^2)=Theta(1), so wd ~ n^-(1+2a), which keeps lr*wd width-independent on both sides. The map (W, lr, wd) -> (cW, c^2 lr, wd/c^2) is an exact symmetry of heavy-ball SGD with decoupled decay through BatchNorm, so A's lack of a declared family is an omission but its cells are a valid member."}
]}
```
