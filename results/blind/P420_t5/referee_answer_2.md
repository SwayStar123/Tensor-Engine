# Referee verdict, linked group 1: A is right on all nine cells

The encoder's eps depth exponent should equal the decoder's (A's values). B's extra −1/2 is real at step 0 only and disappears once training aligns the decoder's cross-attention blocks.

## Derivation

eps must track the gradient scale of each parameter (criterion 4). The encoder receives gradient only through `memory`, which feeds the cross-attention of all L decoder blocks:

dLoss/dmemory = Σ_l V_lᵀ A_lᵀ O_lᵀ g_l, where each term is Θ(1/L) because `cross_attn.o` carries the 1/L branch scale.

- **At init:** the O_l, V_l are independent across blocks, so the L terms add incoherently: √L · (1/L) = L^(-1/2). Every encoder gradient is L^(-1/2) smaller than its decoder counterpart, which is B's value.
- **After training:** each ΔO_l ∝ (1/L) · g ⊗ (V_l A m), so V_lᵀ ΔO_lᵀ g ∝ (1/L) · V_lᵀV_l A m · |g|². V_lᵀV_l has an identity component common to all blocks, so the L terms add coherently: L · (1/L) = Θ(1). The −1/2 disappears.

So the squared memory gradient behaves like a/L + b·c(t)², where c(t) is the trained alignment. For any fixed number of steps ≥ 1 the coherent term dominates as L grows. The regime specifies worst-case alignment after training, so the after-training values apply: hidden-type parameters −1, `o`/`wo` 0, `final_norm` 0, identical to the decoder rows. A's stated at-init/after-training split is exactly this picture.

## Measurement

Setup: width 32, the shared depth scaling both sides agree on (`o`/`wo` init and lr ∝ 1/L), AdamW with negligible eps and no weight decay, lr 0.01.

**Predictions stated beforehand** for the slope of the encoder/decoder gradient-RMS ratio against L:

| | At init | After training | Coherence |Σ_l g_l|² / Σ_l |g_l|² |
|---|---|---|---|
| A | −1/2 | → 0 | grows ∝ L |
| B | −1/2 | −1/2 | stays ≈ 1 |

**Experiment 2** (L = 2…64, 5 seeds, 4 cycled batches with a learnable rule, per-block memory gradients separated):

| Step | Coherence at L = 2…64 | Coherence slope (L≥16) | Memory-grad slope (all L / L≥16) | `wi` enc/dec (L≥16) | `wo` enc/dec (L≥16) | `final_norm` enc/dec (L≥16) |
|---|---|---|---|---|---|---|
| 0 | 0.97, 0.97, 1.02, 0.93, 0.98, 1.01 | +0.06±0.05 | −0.46±0.02 / −0.47±0.06 | −0.42±0.06 | −0.39±0.04 | −0.50±0.11 |
| 2 | 1.01, 1.11, 1.16, 1.26, 1.71, 2.15 | +0.35±0.11 | −0.35±0.04 / −0.29±0.14 | −0.39±0.10 | −0.38±0.11 | −0.40±0.19 |
| 5 | 1.10, 1.26, 1.82, 2.75, 4.36, 7.30 | +0.70±0.06 | −0.24±0.03 / −0.02±0.05 | +0.02±0.09 | +0.03±0.10 | −0.14±0.14 |
| 10 | 1.16, 1.25, 1.74, 2.38, 4.45, 7.06 | +0.76±0.11 | −0.26±0.04 / −0.03±0.08 | −0.05±0.07 | −0.05±0.06 | +0.09±0.15 |
| 20 | 1.08, 1.23, 1.42, 1.86, 2.99, 5.43 | +0.44±0.04 (all L); +0.74±0.12 | −0.20±0.04 / +0.08±0.10 | −0.05±0.13 | +0.04±0.12 | +0.14±0.12 |

- Step 0 reproduces −1/2 with coherence ≈ 1, as both sides predict.
- After training, coherence grows with L (the 1 + cL shape) and the large-L slopes are consistent with 0 and 3–5 standard errors away from −1/2 at steps 5 and 10.
- The all-L fits (−0.2 to −0.26) are pre-asymptotic: they mix the incoherent and coherent terms at small L.

**Experiment 1** (single memorised batch, L = 2…32, 6 seeds, all nine parameter types):

- Step 0: enc/dec slopes −0.40 to −0.60 for all nine types.
- Steps 3–10: slopes −0.11 to −0.28 with standard errors of 0.03–0.08 for most types (0.2 for q/k at step 10). This is intermediate and by itself inconclusive.
- Encoder `final_norm` at step 1: 0.00±0.04.
- By step 30 the loss had collapsed to about 0.1 and the fits were noisy, so that step carries no weight.

## Verdict

**A** for all nine cells. B's values are exactly right only for the first step; with a tiny base eps, A's choice makes eps relatively too large by √L on that step, which is transient. Under B, eps is too small by √L for the rest of training. Confidence is medium-high rather than high because the after-training slope is cleanly 0 only at L ≥ 16.

```json
{"cells": [
 {"id": "encoder.blocks.*.attn_norm.weight:eps:depth", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "enc/dec grad slope -0.40+-0.03 at init; -0.16+-0.04 (step 3), -0.18+-0.08 (step 10), L<=32, pre-asymptotic", "why": "Encoder gradients arrive through L cross-attention branches that add incoherently at init (extra L^-1/2) but coherently after training (no extra factor). The regime asks for the trained, aligned scale, so the exponent equals the decoder's -1; the proxy memory-gradient slope is -0.02+-0.05 for L>=16 at step 5."},
 {"id": "encoder.blocks.*.attn.q.weight:eps:depth", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "enc/dec grad slope -0.48+-0.06 at init; -0.11+-0.08 (step 3), -0.28+-0.21 (step 10), L<=32", "why": "Same mechanism: the memory gradient is a/L + b*c^2 in squared scale, and the coherent term dominates at large L after any training. B's -3/2 is the step-0 value only."},
 {"id": "encoder.blocks.*.attn.k.weight:eps:depth", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "enc/dec grad slope -0.48+-0.05 at init; -0.11+-0.08 (step 3), -0.22+-0.20 (step 10), L<=32", "why": "Same mechanism as q: the extra L^-1/2 on encoder gradients is an init-only incoherence effect. After training the encoder gradient scales with depth like the decoder's."},
 {"id": "encoder.blocks.*.attn.v.weight:eps:depth", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "enc/dec grad slope -0.46+-0.03 at init; -0.14+-0.04 (step 3), -0.21+-0.05 (step 10), L<=32, pre-asymptotic", "why": "Cross-attention contributions to the memory gradient become coherent after training (coherence ratio grows from 1 to about 7 at L=64). The encoder then matches the decoder's depth exponent."},
 {"id": "encoder.blocks.*.attn.o.weight:eps:depth", "verdict": "A", "correct": "0", "confidence": "medium", "measured": "enc/dec grad slope -0.45+-0.03 at init; -0.14+-0.04 (step 3), -0.21+-0.06 (step 10), L<=32, pre-asymptotic", "why": "The o gradient is the stream gradient times an O(1) activation, and the encoder stream gradient is Theta(1) in L once the decoder's cross-attention is aligned. B's -1/2 holds only at init."},
 {"id": "encoder.blocks.*.ff_norm.weight:eps:depth", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "enc/dec grad slope -0.45+-0.03 at init; -0.19+-0.04 (step 3), -0.13+-0.06 (step 10), L<=32, pre-asymptotic", "why": "Same mechanism: 1/L from the branch scale, with no additional L^-1/2 after training. The init-only deficit vanishes with alignment."},
 {"id": "encoder.blocks.*.ff.wi.weight:eps:depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "enc/dec grad slope -0.48+-0.02 at init; L>=16: +0.02+-0.09 (step 5), -0.05+-0.07 (step 10), -0.05+-0.13 (step 20)", "why": "Measured directly up to L=64: the encoder/decoder gradient ratio has slope -1/2 at init and about 0 at large L after training. The trained regime gives the decoder's exponent, -1."},
 {"id": "encoder.blocks.*.ff.wo.weight:eps:depth", "verdict": "A", "correct": "0", "confidence": "high", "measured": "enc/dec grad slope -0.48+-0.02 at init; L>=16: +0.03+-0.10 (step 5), -0.05+-0.06 (step 10), +0.04+-0.12 (step 20)", "why": "Measured directly up to L=64: the ratio slope goes from -1/2 at init to about 0 after training. The exponent equals the decoder wo's, 0."},
 {"id": "encoder.final_norm.weight:eps:depth", "verdict": "A", "correct": "0", "confidence": "medium", "measured": "enc/dec grad slope -0.59+-0.04 at init; L>=16: -0.14+-0.14 (step 5), +0.09+-0.15 (step 10), +0.14+-0.12 (step 20); memory-grad slope -0.02+-0.05 (step 5, L>=16)", "why": "The gain's gradient is the memory gradient itself, a sum over L cross-attention blocks that is L^-1/2 at init and Theta(1) once the blocks align. A's 0 is the trained value and B's -1/2 is the init value."}
]}
```
