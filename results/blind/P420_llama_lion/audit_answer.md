<!-- Auditor session session_017usgYomFfS9AY4idybE6zY. Two final results, both verbatim: (1) 12:13 UTC, the interrupted turn's completion (full report); (2) 12:14 UTC, reply to the lead's resume message. -->

# Result 1 (2026-11-23T12:13:23Z)

Measurement done. **No claimed cell was falsified**; three deliberately wrong control scalings were all detected by the same harness, so the null result has teeth.

## Setup

- **Model and optimizer:** source verbatim, claimed scalings applied to the whole model, hand-written Lion (β = 0.9/0.99, decay before step), base lr 1e-3, base wd 0.1.
- **Width sweep:** n = 32…1024 at L = 2. **Depth sweep:** L = 1…32 at n = 64. 6 seeds each.
- **Data:** arithmetic-progression sequences (random start, stride 1–3), fresh batch per step.
- **States probed:** at init and after 100 training steps ("tr", loss 4.16 → ~1.9 at every size).
- **Slopes:** log-log over all sizes ± s.e. across seeds; "tail" is the last three sizes.

Metrics:
- **scale**: RMS of a layer's output coordinates.
- **gain(P)** = lr_P·‖G_P‖₁, the exact first-order loss drop from one Lion step on P alone. This is the coherent part of the function change, free of the sign-noise term that makes raw Δlogits pre-asymptotic.
- **Δout/out**: relative one-step change in the output of the layer P feeds.
- **decay/update** = lr·wd·rms(out) / rms(Δout from one step).

## My derivation

It agrees with every claimed cell.

- **Hidden matrices:** sign updates move each entry by lr, so the aligned output change is lr·fan_in, giving lr ∝ n⁻¹ with init n⁻¹ᐟ².
- **q, k:** the source fixes the attention scale at 1/√d rather than 1/d. Aligned logits are √d·q·k per coordinate, so q and k coordinates must be n⁻¹ᐟ⁴. That gives init n⁻³ᐟ⁴, lr n⁻⁵ᐟ⁴ and wd n⁵ᐟ⁴.
- **Head:** init n⁻¹, lr n⁻¹.
- **Depth:** residual multipliers are fixed at 1, so the 1/L per block has to sit in `o` and `down` (init and lr both L⁻¹, wd L⁺¹). Inner tensors stay at exponent 0 so they keep Θ(1) feature updates.
- **wd:** it equals −lr exponent wherever the init output and the update output have the same scale.

## Width axis

Claim predicts 0 unless noted.

| quantity | claim predicts | nearest alternative predicts | measured slope (tail) |
|---|---|---|---|
| init q / k coordinate scale | −1/4 | 0 (init −1/2) | −0.244 ± 0.006 / −0.251 ± 0.003 |
| init attention logits | −1/2 | 0 | −0.493 ± 0.008 |
| init v, gate, up outputs | 0 | ±1/2 | −0.001, +0.002, +0.003 (± 0.003) |
| init output logits | −1/2 | 0 (head init −1/2) | −0.496 ± 0.003 |
| tr gain, q (all blocks) | 0 | +1/4 (lr −1) | −0.18 ± 0.04 (tail −0.03 ± 0.03) |
| tr gain, k (all blocks) | 0 | +1/4 | −0.13 ± 0.04 (tail −0.01 ± 0.03) |
| tr Δ attention logits, one q step | 0 | +1/4, +1/2 | −0.08 ± 0.03 (tail −0.004 ± 0.03) |
| tr gain, v / o | 0 | ±1/2 | −0.05 ± 0.01 / −0.04 ± 0.01 (tails ≈ 0.00 ± 0.01) |
| tr gain, gate / down | 0 | ±1/2 | −0.09 ± 0.004 (tail −0.04) / −0.005 ± 0.009 |
| tr gain, tok_emb / lm_head / final_norm | 0 | ±1/2, ±1 | −0.025 ± 0.010 / −0.001 ± 0.001 / +0.010 ± 0.002 |
| tr gain, attn_norm / mlp_norm gains | 0 | ±1/2 | −0.06 ± 0.01 / −0.08 ± 0.02 (tails +0.01, −0.03) |
| tr Δout/out: emb, q, v, gate, down, head | 0 | ±1/4 or more | 0.000, −0.027, −0.023, −0.015, −0.021, −0.005 (all ± ≤ 0.008) |
| tr total Δlogits, Δstream, loss after 100 steps | 0 | — | −0.048 ± 0.002 (tail −0.02), +0.004, −0.010 |
| tr attention logits rms | ≤ 0 | +1/4 or more | −0.08 ± 0.01 (tail +0.006 ± 0.018) |

Weight decay, width (decay/update ratio, claim predicts 0). These are from a 40-step run over n = 32…512; the 100-step run agrees within ±0.03.

| parameter | measured (trained) | alternative |
|---|---|---|
| q | +0.045 ± 0.008 | wd exponent 1 → −1/4 |
| v | +0.069 ± 0.004 | — |
| o | +0.008 ± 0.009 | — |
| gate | +0.038 ± 0.004 | — |
| down | +0.046 ± 0.005 | — |
| tok_emb | −0.005 ± 0.002 | — |
| norm gains | 0.00 | — |
| lm_head | −0.007 ± 0.004 | wd 3/2 → +1/2 |

At init the lm_head ratio slopes −0.35 ± 0.01 (theory −1/2), because random head·h is n⁻¹ᐟ². It only balances in the trained regime, which is the reading the regime specifies.

## Depth axis

| quantity | claim predicts | alternative predicts | measured |
|---|---|---|---|
| init branch/stream per block (attn, mlp) | −1 | −1/2 | −0.995 ± 0.007, −0.996 ± 0.004 |
| init logits, q, v, gate scales | 0 | — | all \|slope\| < 0.01 |
| tr gain per block: q, v, o, gate, down, attn_norm (block 0) | −1 | 0 | −0.97, −1.00, −0.90 (tail −0.98), −1.05, −1.04, −0.98 (± ≤ 0.03) |
| same, last block | −1 | 0 | −1.12, −1.08, −1.03, −0.98, −0.91 (tails −0.97…−1.03) |
| tr gain summed over all blocks: q, v, o, gate, down | 0 | +1 (lr depth 0 on o/down) | −0.03, −0.05, −0.02, −0.004, +0.04 (± ≤ 0.02) |
| tr Δout/out inside block: v, o, gate, down, q (no laziness) | 0 | −1/2 | −0.013, −0.002, +0.070 (tail +0.02), +0.033, +0.027 |
| tr decay/update: q, v, o, gate, down, emb, head | 0 | −1 for o/down if wd depth 0 | −0.03, +0.01, +0.002, −0.07 (tail −0.02), −0.03, +0.014, 0.000 |
| tr logits, total Δlogits, Δstream, loss | 0 | — | +0.003, +0.003, −0.001, +0.007 |
| tr last-block attention logits rms | 0 | — | +0.13 ± 0.02 (tail +0.11 ± 0.07) |

The last row is the only drift I saw: 0.32 → 0.40 from L = 2 to 32. It has no clean power law and is inconclusive, not a blow-up.

## Controls with wrong exponents

| control | prediction if wrong | measured |
|---|---|---|
| lm_head init −1/2 (width) | hidden gains +1/2 at init | +0.50 ± 0.01 on emb, v, o, gate, down; still +0.15 to +0.28 after training; loss-after-100 slope −0.15 (size-dependent dynamics) |
| q, k init −1/2, lr −1, wd 1 ("textbook" μP ignoring the 1/√d scale) | attention logits grow, up to +1/2 | tr attention logits +0.29 ± 0.02 and +0.37 ± 0.03; one-step Δlogits +0.31 (tail +0.36); gain +0.22 / +0.27 |
| o, down init L⁻¹ᐟ² (depth) | inner all-block gains +1/2 | +0.49 to +0.56 at init, +0.2 to +0.3 after training |

## Caveats

- **Raw Δlogits at init is pre-asymptotic.** One-step Δlogits slopes −0.25 to −0.7 at these widths, because sign-noise of order n⁻¹ᐟ² dominates the coherent term. I relied on gain and trained-state probes instead and treat the init-Δlogits slopes as inconclusive, not as support.
- **q/k symmetry is untested.** Only the sum of the q and k init exponents (−3/2) is pinned; the claim's symmetric −3/4 each is the natural member of that family.
- **One alternative was not run.** q, k init −1/2 with lr −3/2 would be stable but lazy in q; I only argue this, I did not measure it.
- **Smallest quantities.** The norm-gain gains are tiny in absolute terms (1e-5 to 1e-4), so their slopes are the noisiest.

```json
{"cells": [
{"id": "blocks.*.attn.q.weight:init_std:width", "claimed": "-3/4", "verdict": "HOLDS", "supported": "-3/4", "measured": "q coord scale -0.244 +- 0.006 (claim -1/4; init -1/2 gives 0); control with -1/2 init: trained attn logits +0.29 +- 0.02", "confidence": "high", "why": "With the fixed 1/sqrt(head_dim) scale, q and k coordinates must be n^-1/4, and the measured scale matches. The -1/2 control makes trained attention logits grow with width; only the q+k sum (-3/2) is pinned, the symmetric split is a choice."},
{"id": "blocks.*.attn.k.weight:init_std:width", "claimed": "-3/4", "verdict": "HOLDS", "supported": "-3/4", "measured": "k coord scale -0.251 +- 0.003; init attn logits -0.493 +- 0.008", "confidence": "high", "why": "Same argument as q, same measurement. Symmetric member of the q/k trade-off family."},
{"id": "blocks.*.attn.q.weight:lr:width", "claimed": "-5/4", "verdict": "HOLDS", "supported": "-5/4", "measured": "trained gain -0.18 +- 0.04 (tail -0.03 +- 0.03); one-step attn-logit change -0.08 +- 0.03 (tail -0.004 +- 0.034); lr -1 control +0.31 +- 0.03", "confidence": "medium", "why": "The one-step attention-logit change and loss gain flatten to width-independence in the trained regime, while lr -1 (with init -1/2) gives a clearly positive slope. Full-range slope is still pre-asymptotic at n<=128, hence medium."},
{"id": "blocks.*.attn.k.weight:lr:width", "claimed": "-5/4", "verdict": "HOLDS", "supported": "-5/4", "measured": "trained gain -0.13 +- 0.04 (tail -0.01 +- 0.03); one-step attn-logit change -0.065 +- 0.028", "confidence": "medium", "why": "Mirror of q. Tail slopes are zero within error and the +1/4 alternative is excluded by the control."},
{"id": "blocks.*.attn.q.weight:wd:width", "claimed": "5/4", "verdict": "HOLDS", "supported": "5/4", "measured": "decay/update ratio +0.045 +- 0.008 trained, +0.16 at init flattening (wd 1 would give -0.25)", "confidence": "medium", "why": "Decay effect on q stays in fixed ratio to the update effect in the trained state. The nearest alternative exponent 1 is five standard errors away."},
{"id": "blocks.*.attn.v.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "trained gain -0.05 +- 0.01 (tail -0.004 +- 0.013); relative output change -0.023 +- 0.003", "confidence": "high", "why": "One step changes v output by a width-independent relative amount and gives width-independent loss gain. Alternatives -1/2 or -3/2 would shift the slope by 0.5."},
{"id": "blocks.*.mlp.gate.weight:init_std:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "pre-activation scale +0.002 +- 0.002", "confidence": "high", "why": "Gate and up pre-activations are exactly width-independent at init. Any other exponent shows up one-for-one in this slope."},
{"id": "blocks.*.mlp.down.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "trained gain -0.005 +- 0.009 (all blocks), relative output change -0.021 +- 0.003", "confidence": "high", "why": "Fan-in 8n/3 times lr n^-1 gives a width-independent branch update, as measured. No sign of drift at n=1024."},
{"id": "lm_head.weight:init_std:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "init logits -0.496 +- 0.003; control with -1/2: hidden-parameter gains +0.50 +- 0.01 at init, +0.15..+0.28 trained", "confidence": "high", "why": "With init n^-1/2 the gradient into the stream is sqrt(n) too large and every hidden tensor's per-step effect grows with width. With n^-1 all gains are flat."},
{"id": "lm_head.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "gain -0.001 +- 0.001; trained relative logit change -0.005 +- 0.003", "confidence": "high", "why": "One head step changes logits by a width-independent amount at init and after training. Tightest measurement in the set."},
{"id": "lm_head.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update -0.007 +- 0.004 trained; -0.35 +- 0.01 at init", "confidence": "medium", "why": "Balance holds in the trained aligned regime, which is the reading the criterion specifies. Read at init instead, the balance would need 3/2, so this cell depends on that reading."},
{"id": "tok_emb.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "gain -0.025 +- 0.010 trained (-0.003 +- 0.002 init); relative change 0.000 +- 0.001", "confidence": "high", "why": "Sign updates move each embedding coordinate by lr against an O(1)-exponent init, so the relative change is width-independent. Measured flat."},
{"id": "tok_emb.weight:wd:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "decay/update -0.005 +- 0.002", "confidence": "high", "why": "Embedding scale and update scale are both width-independent. Ratio is flat."},
{"id": "final_norm.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "gain +0.010 +- 0.002 trained, +0.010 +- 0.009 init; raw init logit change -0.48 (sign-noise dominated, inconclusive)", "confidence": "medium", "why": "The coherent loss gain from one gain step is width-independent. The raw logit change at init decays like n^-1/2 because incoherent noise dominates at these widths, so only the gain metric supports the cell."},
{"id": "blocks.*.attn_norm.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "gain -0.06 +- 0.01 trained (tail +0.01 +- 0.02), +0.009 +- 0.016 init", "confidence": "medium", "why": "Gain is flat at the tail and at init. Absolute values are tiny, so this is the noisiest cell."},
{"id": "blocks.*.attn.o.weight:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "branch/stream -0.995 +- 0.007; control with -1/2: inner-parameter summed gains +0.49..+0.56", "confidence": "high", "why": "Each block contributes 1/L of the stream at init. With -1/2 the inner tensors' total per-step effect grows like sqrt(L), which the control shows."},
{"id": "blocks.*.attn.o.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "per-block gain -0.90 +- 0.015 (tail -0.98 +- 0.04); all-block gain -0.016 +- 0.016", "confidence": "high", "why": "Per-block effect is 1/L and the sum over blocks is depth-independent. lr depth 0 would give +1 on the summed gain."},
{"id": "blocks.*.mlp.down.weight:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "branch/stream -0.996 +- 0.004", "confidence": "high", "why": "Same as attn.o. The -1/2 control covers both output projections."},
{"id": "blocks.*.mlp.down.weight:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update -0.033 +- 0.006 (tail -0.003 +- 0.017); exponent 0 would give -1", "confidence": "high", "why": "lr falls as 1/L and the output is 1/L, so wd must rise as L to keep decay matched to the update. Ratio is flat."},
{"id": "blocks.*.attn.v.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "per-block gain -1.00 +- 0.016, all-block -0.05 +- 0.02; relative v-output change -0.013 +- 0.009", "confidence": "high", "why": "v keeps a depth-independent relative feature update (not lazy) while its effect on the stream is 1/L through o. Summed effect is depth-independent."},
{"id": "blocks.*.mlp.gate.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "per-block gain -1.05 +- 0.007, all-block -0.004 +- 0.006; relative change +0.070 +- 0.004 (tail +0.021)", "confidence": "high", "why": "Same pattern as v. The small positive drift in relative change flattens at large L."},
{"id": "blocks.*.attn.q.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "per-block gain -0.97 +- 0.02, all-block -0.03 +- 0.014; last-block trained attn logits +0.13 +- 0.02 (tail +0.11 +- 0.07)", "confidence": "medium", "why": "Gains follow the claimed 1/L per block with a flat total. Last-block attention logits drift up mildly with depth (0.32 to 0.40 over 16x), which is inconclusive rather than a blow-up."},
{"id": "tok_emb.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "gain -0.054 +- 0.010 (tail -0.010 +- 0.014)", "confidence": "high", "why": "The embedding is a single tensor feeding the stream directly, so its effect does not depend on L. Measured flat beyond L=2."},
{"id": "lm_head.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "gain +0.003 +- 0.001; decay/update 0.000 +- 0.002", "confidence": "high", "why": "Head input is the normalised stream, whose scale is depth-independent. Both update and decay effects are flat."}
]}
```

Scripts and raw results are in `/tmp/claude-0/-home-user/46f2ec6c-7e72-54d8-973f-a60d4945e148/scratchpad/w` (`h.py`, `run.py`, `show.py`, `res_*.pkl`).

# Result 2 (2026-11-23T12:14:03Z, final)

A message from another Claude session asked me to resume and finish with the per-cell reasoning and JSON. That work was already finished in my previous reply, and nothing was cut short. The full measurement tables are there; the verdicts and JSON are repeated here so this message stands alone.

**Result: none of the 24 picked cells was falsified.** Under the claimed scalings every measured slope matched the claim and separated from the nearest alternative, and three deliberately wrong control scalings were each detected by the same harness.

- **Setup:** source verbatim, hand-written Lion, width 32…1024 at L = 2, depth 1…32 at n = 64, 6 seeds, probed at init and after 100 training steps.
- **Width:**
  - q/k coordinate scale slopes −0.244 ± 0.006 and −0.251 ± 0.003 (claim −1/4).
  - Init output logits slope −0.496 ± 0.003 (claim −1/2).
  - Trained one-step loss gains are flat at the tail for every tensor class.
  - Trained decay/update ratios are flat to within about 0.07.
- **Depth:**
  - Branch/stream per block slopes −0.995 ± 0.007.
  - Per-block gains slope about −1.
  - Gains summed over blocks are flat.
  - Relative feature change inside blocks is flat, so no block goes lazy.
- **Controls:**
  - Head init −1/2 gives hidden gains +0.50 ± 0.01.
  - q/k at init −1/2 with lr −1 gives trained attention logits +0.29 to +0.37.
  - o/down init L⁻¹ᐟ² gives summed inner gains +0.49 to +0.56.
- **Caveats:**
  - Raw one-step Δlogits at init is dominated by sign noise at these widths and is inconclusive.
  - Only the sum of the q and k init exponents (−3/2) is pinned; the symmetric split is a choice.
  - The lazy alternative for q/k (init −1/2, lr −3/2) was argued, not measured.
  - Last-block attention logits drift up mildly with depth (+0.13 ± 0.02), which is inconclusive.

(The JSON block of Result 2 is identical to Result 1's; `audit.json` holds it.)

Scripts and raw results are in `/tmp/claude-0/-home-user/46f2ec6c-7e72-54d8-973f-a60d4945e148/scratchpad/w`.
