# Referee report: 6 disputed cells

A is right on five of the six cells; the sixth (`qkv.bias:eps_init:width`) is a genuine two-reading case where A's "open" declaration is correct. All slopes are log-log fits over 6 seeds, float64, CPU.

Setup notes that affect how far to trust the numbers:

- **Inits from context:** `qkv` std n^-3/4, `proj` std n^-1/4, `ls1.gamma` = 0.1/L, `patch_embed` unchanged.
- **Inits I had to supply (not in the context rows):** `fc1`/`fc2` std n^-1/2, `ls2.gamma` = 0.1/L, `head.weight` std n^-1. The head choice is the one implied by the agreed `proj` eps (-1/4) and `patch_embed` eps (-1/2, -1) width exponents.
- **Trained runs:** only `qkv.weight` and `proj.weight` were trained, with SOAP implemented as specified and the context lrs, on one fixed batch. eps was set to a fraction of the measured step-1 typical singular value, so it favours neither claim.
- **Discarded run:** a first trained run (base lr 0.05, eps fraction 0.01) blew attention logits up to std ≈ 48 at n = 512 and killed the query gradients. I do not use it; the three gentler runs below are stable.

## Group 1: `patch_embed` eps_init along depth

**Derivation.** Only the class token reaches the head, and the class token does not come from `patch_embed`. So the patch-embedding gradient has no identity-path term: it flows only through the attention branches (class token attending to patches). That is a sum of L branch Jacobians, each carrying gamma ~ 1/L. At init the blocks' weights are independent, so the sum is incoherent: L · (1/L) · L^-1/2 = L^-1/2. After training the blocks align and the sum becomes Θ(1), which matches the agreed `eps_trained` depth exponent of 0.

**Predictions before measuring.** A: slope -1/2. B: slope 0.

**Measurement** (step-1 gradient, L = 1, 2, 4, 8, 16, 32):

| quantity | n | slope ± se |
|---|---|---|
| `patch_embed.weight` typical singular value (‖G‖_F/√16) | 32 | -0.459 ± 0.023 |
| `patch_embed.weight` typical singular value | 128 | -0.513 ± 0.015 |
| `patch_embed.bias` gradient rms | 32 | -0.465 ± 0.043 |
| `patch_embed.bias` gradient rms | 128 | -0.510 ± 0.025 |

A diagnostic confirmed the mechanism: the stream gradient on the class-token position is depth-independent (≈ 2.0 at every L), while on the patch positions it falls 6.9e-3 → 3.5e-3 → 2.1e-3 → 0.9e-3 for L = 1, 4, 16, 64.

**Verdict: A for both cells (-1/2).** B's 0 is the trained value, not the first-steps value.

## Group 2: fused `attn.qkv` eps along width

**Derivation.** Write the stream gradient coordinate as n^-1 (implied by the agreed context).

- **Value rows.** The backward signal is proj^T δ, with coordinates n^-1/4 · √n · n^-1 = n^-3/4. That gives the bias scale directly. For the weight, the singular value is ‖δ_v‖ · ‖x‖ = n^-1/4 · n^1/2 = n^+1/4.
- **Query rows at init.** The logit gradient is an unaligned inner product (~n^-1/2), times key coordinates over √d (n^-3/4), giving n^-5/4: a factor n^-1/2 below the value rows, as A states.
- **Query rows trained.** Once values align with the backward signal and queries with keys, the logit gradient is Θ(1) and the query rows rise to n^-3/4, level with the value rows.
- **Key bias.** Exactly zero gradient (measured ~1e-19 to 1e-21).
- **Weight.** It is one 3n × n matrix with shared L and R, so its singular values are those of the stacked gradient, which the value rows dominate in both regimes: +1/4. B's -1/4 is what the query sub-block alone would give at init.

**Predictions before measuring.** Weight typical singular value: A +1/4, B -1/4. Bias: A -3/4 (value rows), B -5/4.

**At init** (n = 32, 64, 128, 256, 512; L = 1):

| quantity | slope ± se |
|---|---|
| `qkv.weight` whole-matrix typical singular value | +0.242 ± 0.027 |
| value-row block of the weight gradient | +0.242 ± 0.027 |
| query-row block of the weight gradient | -0.279 ± 0.054 |
| bias, value rows (rms) | -0.761 ± 0.035 |
| bias, query rows (rms) | -1.279 ± 0.054 |
| bias, all rows (rms) | -0.761 ± 0.035 |

**After training** (three stable configurations: steps / base lr / eps fraction):

| quantity | 20 / 0.01 / 0.1 | 40 / 0.01 / 0.3 | 20 / 0.02 / 0.3 |
|---|---|---|---|
| weight, whole matrix | +0.309 ± 0.023 | +0.247 ± 0.019 | +0.239 ± 0.034 |
| weight, query-row block | +0.017 ± 0.085 | -0.182 ± 0.094 | -0.008 ± 0.090 |
| bias, value rows | -0.660 ± 0.034 | -0.685 ± 0.030 | -0.687 ± 0.062 |
| bias, query rows | -0.984 ± 0.085 | -1.182 ± 0.094 | -1.008 ± 0.090 |
| bias, all rows | -0.660 ± 0.034 | -0.688 ± 0.030 | -0.689 ± 0.062 |

The trained runs are pre-asymptotic for the query rows: centred attention logits were still only 0.02–0.09, so query–key alignment is partial. The query rows moved from -1.28 toward -3/4 but only reached about -1.0 to -1.2, short of the predicted -3/4. The value rows and the whole-matrix spectrum sit at A's values throughout.

**Verdicts.**

- **`qkv.weight:eps_init:width` — A (+1/4).** Measured +0.24; B's -1/4 is 18 standard errors away.
- **`qkv.weight:eps_trained:width` — A (+1/4).** Measured +0.24 to +0.31 across configurations.
- **`qkv.bias:eps_trained:width` — A (-3/4), medium confidence.** The entrywise rms is -0.66 to -0.69 and the value rows match. The query rows are drifting the right way but had not converged, so that half rests on the derivation.
- **`qkv.bias:eps_init:width` — CONVENTION.** Adam is entrywise and there really are two row populations at init: value rows at -3/4 and query rows at -5/4, both measured. A's declaration of openness is correct, and B's -5/4 is exactly the query-row reading. The text supports -3/4 better: it matches the rms scale, the trained value and the weight cell. The cost is that query-bias steps are damped by n^-1/2 at the first steps.

Group consistency: A's four cells are mutually consistent (weight = bias × ‖x‖ = n^-3/4 · n^1/2) and consistent with the agreed `proj` eps of -1/4. B's set amounts to sizing on the query rows at init in every cell. That is wrong for the shared-factor matrix and wrong after training.

```json
{"cells": [
 {"id": "patch_embed.weight:eps_init:depth", "verdict": "A", "correct": "-1/2", "confidence": "high", "measured": "-0.459 +- 0.023 (n=32), -0.513 +- 0.015 (n=128)", "why": "Only the class token reaches the head, so patch_embed's gradient flows solely through L attention branches each scaled by gamma ~ 1/L, which sum incoherently at init to L^-1/2. B's 0 is the aligned (trained) value, not the first-steps value."},
 {"id": "patch_embed.bias:eps_init:depth", "verdict": "A", "correct": "-1/2", "confidence": "high", "measured": "-0.465 +- 0.043 (n=32), -0.510 +- 0.025 (n=128)", "why": "Same backward signal as the weight: an incoherent sum of L branch paths of size 1/L gives L^-1/2 at init. The measured bias-gradient rms follows -1/2 at both widths."},
 {"id": "blocks.*.attn.qkv.weight:eps_init:width", "verdict": "A", "correct": "1/4", "confidence": "high", "measured": "+0.242 +- 0.027 (query-row block alone: -0.279 +- 0.054)", "why": "The fused 3n x n matrix shares one L and R, so its typical singular value is set by the dominant value rows: n^-1/4 * n^1/2 = n^1/4. B's -1/4 is the query sub-block's scale, which is n^-1/2 below and does not set the spectrum."},
 {"id": "blocks.*.attn.qkv.weight:eps_trained:width", "verdict": "A", "correct": "1/4", "confidence": "high", "measured": "+0.309 +- 0.023, +0.247 +- 0.019, +0.239 +- 0.034 (three training configs)", "why": "After training the value rows stay at n^1/4 and the query rows rise toward them, so the typical singular value remains n^1/4. The whole-matrix slope stays near +1/4 in every stable trained run."},
 {"id": "blocks.*.attn.qkv.bias:eps_init:width", "verdict": "CONVENTION", "correct": "-3/4 (value rows; -5/4 if sized on query rows)", "confidence": "medium", "measured": "value rows -0.761 +- 0.035; query rows -1.279 +- 0.054; all rows rms -0.761 +- 0.035", "why": "At init the entrywise Adam gradient has two populations, value rows n^-3/4 and query rows n^-5/4 (key rows exactly zero), so A's open declaration is right and each claim matches one population. The -3/4 reading fits the rms scale and the trained value better, at the cost of damping query-bias steps by n^-1/2 initially."},
 {"id": "blocks.*.attn.qkv.bias:eps_trained:width", "verdict": "A", "correct": "-3/4", "confidence": "medium", "measured": "all rows -0.660 +- 0.034, -0.688 +- 0.030, -0.689 +- 0.062; query rows -0.98 to -1.18 (pre-asymptotic)", "why": "With values aligned to the backward signal and queries to keys, both row populations have gradient n^-3/4, matching the measured rms and value rows. The query rows moved from -1.28 toward -3/4 but had not converged because attention logits were still small in the runs."}
]}
```
