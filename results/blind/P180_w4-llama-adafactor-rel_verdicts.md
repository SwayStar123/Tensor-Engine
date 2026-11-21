# P180 w4 (Llama, relative-step Adafactor): Stage-2 referee verdicts

Canonical gauge of the cells file (μ = 1, 1/L branch multiplier folded into `wo`, `w2`). Sources read: the question, the
cells file, `C:/blind/p180-models/llama.py` (checked to match the question's source byte-for-byte).

## DIFF 1: weight decay λ of the seven block matrices (wq, wk, wv, wo, w1, w3, w2)

**Verdict: R1=R3 (λ ∝ n^1/2 L^0, i.e. ηλ = Θ(1)). R2 (λ ∝ n^-1/2, ηλ ∝ n^-1) is wrong. Confidence: high** (wv, wo, w1,
w3, w2); **medium for wq, wk**, where λ is nearly irrelevant (see below), so R1=R3 is right only through the ε1 interplay.

Derivation.
- The step is decay first, then a relative update: W⁺ = (1 − ηλ)W − η RMS((1 − ηλ)W) Q' = (1 − ηλ)·[W − η RMS(W) Q'].
  Decay is an exact global rescaling of the tensor each step; it only ever multiplies W by (1 − ηλ). Over the fixed T
  steps the cumulative decay is (1 − ηλ)^T. For a tuned λ to transfer, this factor has to be width-independent, so
  ηλ = Θ(1). With η ∝ n^-1/2 (agreed), λ ∝ n^1/2.
- Same answer in function space. Per step the decay changes the layer output by ηλ·Wz, entries ηλ·Θ(1), because W0 acts
  like a CLT sum. The update changes it by η RMS(W) Q' z, entries Θ(1)·η_base, because the update is coherent and acts like
  an LLN sum. So "decay the size of the update" means ηλ = Θ(1). The entrywise comparison (decay entries ηλ n^-1/2 vs
  update entries n^-1, ratio λ, which would suggest λ = Θ(1)) is the wrong measure: it ignores CLT vs LLN contraction.
- Under R2, ηλ ∝ n^-1, so (1 − ηλ)^T → 1. At large width the tuned decay switches off: λ does not transfer, and its
  optimum would drift like n^1. R2 is also internally inconsistent. Its λ = 1 cells for the embedding, gains and readout
  (η = 1) keep ηλ = Θ(1), and its hidden cells break that. R2's remark that a relative step and decoupled decay both act
  in proportion to |W| (no equilibrium radius) is true, but it implies that ηλ is the invariant quantity, which supports
  n^1/2.
- Depth: ηλ L^0 for both interior and exit matrices. Decay shrinks each branch's weights by a Θ(1) fraction per step,
  which changes each branch's output by Θ(1/L), as the updates do. All three agree on L^0.
- wq, wk: the forward pass is exactly invariant to the scale of wq and wk (the per-head `F.rms_norm` follows them). Under
  that rescaling G → G/c, M → M/c and V → V/c² (up to ε1), so Q and the relative step ΔW/RMS(W) do not change. Decay on
  these two matrices therefore acts only through ε1/G² (shrinking W raises G by 1/RMS(W)) and through the rms_norm eps.
  Keeping that interplay width-independent again needs ηλ = Θ(1), so R1=R3 is right. If ε1 is negligible, though, either
  value transfers the function. R1 and R3 could have flagged this near-irrelevance.

Experiment (`C:/blind/p180-referee-w4-llama-adafactor-rel/decay_probe.py`).
- Setup: the question's exact Adafactor update. All other hyperparameters as in the AGREE cells, with σ_wo, σ_w2 ÷ L and
  σ_out ∝ 1/n. Vocabulary reduced to 512 (a deviation from the question's 50304). Data: a fixed random Markov chain;
  batch 8×32 as in the question. L = 2, n ∈ {64, 128, 256, 512}, 20 steps, seeds 0, 1, 2. Base η0 = 0.02 at n = 256.
- Measurement: each pair of runs is identical (same seed, same batches) except that decay is on in one. I compare the
  final normed features on a held batch (D_feat, RMS of the difference) and the held loss (|Δloss|). I fit log-log
  slopes in n per seed and report mean ± sd over the seeds.
- Decay on the 7 hidden matrices only, λ0 = 0.25 (linear regime, ηλT ≈ 0.1 at the reference width), `out_hidden_lam025.txt`:
  - R1/R3 rule: slope(D_feat) = +0.087 ± 0.008 and slope(|Δloss|) = +0.094 ± 0.014. This is width-stable; the residual
    drift is about the size of the agreed rules' own no-decay feature-change slope, −0.084 ± 0.008.
  - R2 rule: slope(D_feat) = −0.724 ± 0.009 and slope(|Δloss|) = −0.773 ± 0.012. The decay effect vanishes, heading
    toward the predicted n^-1.
- D_logit falls even under R1/R3 (−0.35 ± 0.01). The logit difference includes the path through the random part of the
  readout init, which vanishes like n^-1/2 because σ_out ∝ n^-1. The feature and loss metrics are the clean measures.
- λ0 = 2 run (`out_hidden.txt`): the effect saturates (branches shrink to ≈ 0.44 or less), so it was not used for slopes.
- Decay on wq, wk only, λ0 = 2, `out_qk.txt`: the effect is about 1e-3 in D_feat and about 1e-4 in loss, against 0.05 to
  0.3 for the other matrices. This confirms that λ for wq, wk is functionally near-irrelevant.

Raw cells:

| cell | verdict | confidence |
|---|---|---|
| `blocks.*.mixer.wq.weight` λ | R1=R3 (n^1/2); it matters only via ε1/G² and the rms_norm eps (scale-invariant through QK-norm) | medium |
| `blocks.*.mixer.wk.weight` λ | R1=R3 (n^1/2); same caveat | medium |
| `blocks.*.mixer.wv.weight` λ | R1=R3 | high |
| `blocks.*.mixer.wo.weight` λ | R1=R3 | high |
| `blocks.*.mlp.w1.weight` λ | R1=R3 | high |
| `blocks.*.mlp.w3.weight` λ | R1=R3 | high |
| `blocks.*.mlp.w2.weight` λ | R1=R3 | high |

## AGREE cells: shared-error check

No shared error found. I checked each group from first principles:
- **Hidden σ n^-1/2.** The default `nn.Linear` init is right; the exit matrices carry L^-1 (α = 1 with the 1/L branch
  multiplier). η ∝ n^-1/2 because RMS(W) ≈ n^-1/2 throughout (the accumulated updates have n^-1 entries), so ΔW has n^-1
  entries (μP Adam-class), and this holds equally for the exits in the canonical gauge (the relative step is invariant
  under the branch-multiplier map).
- **Embedding.** σ = 1, η = 1, ε1 ∝ n^-2: its gradient entries are ∂ℓ/∂x ≈ n^-1.
- **Readout.** σ ∝ n^-1, η = 1, ε1 = 1: δ_logits ⊗ x̂ is Θ(1).
- **Gains and final norm.** Block gains: ε1 ∝ n^-2 L^-2, since their gradient is W_qᵀ δ_q (and the like) ≈ n^-1 L^-1. Final
  norm: ε1 ∝ n^-2. η = 1 for both.
- **ε1 of the matrices.** Interior: ε1 ∝ n^-2 L^-2 (δ at the interior ≈ n^-1 L^-1 under the 1/L exit). Exit: ε1 ∝ n^-2.
- **β fixed.** Batch, sequence length and step count are fixed.
- **Attention scale.** head_dim is fixed and QK-norm bounds the logits, so the 1/√d vs 1/d choice of the attention
  scale is moot.
- **Embedding ε1 with absent rows.** Most embedding rows have zero gradient at 256 tokens/step. With ε1 ∝ n^-2, the
  factored V stays homogeneous in n (r_absent ≈ n·ε1, c ≈ vocab·ε1 + Σ present G²), so the absent rows do not break the rule.
- **Sanity run.** In the probe, the no-decay feature change under the agreed rules is width-stable (0.327 / 0.315 / 0.327
  at n = 128 / 256 / 512, seed 0; slope −0.084 ± 0.008 over 64–512, with n = 64 the outlier).

Notes, not errors:
- α = 1 (CompleteP-style 1/L) is a choice within α ∈ [½, 1]. All three make it, and it is the choice that keeps each
  block's features non-lazy.
- λ and σ for wq, wk are functionally relevant only through ε1 and the rms_norm eps (scale invariance through QK-norm).

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | λ of wv, wo, w1, w3, w2 (5 cells) | R1=R3 (λ ∝ n^1/2, ηλ = Θ(1)) | high |
| 1 | λ of wq, wk (2 cells) | R1=R3 (functionally near-irrelevant via QK-norm scale invariance; it matters only via ε1) | medium |

No shared error in the AGREE cells.
