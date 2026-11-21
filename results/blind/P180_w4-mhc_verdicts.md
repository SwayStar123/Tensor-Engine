# P180 w4-mhc: blind referee verdicts

What I read: the question, the canonical cells file and `C:/blind/p180-models/mhc.py`. Scripts and raw JSON are in
`C:/blind/p180-referee-w4-mhc/`.

## Experimental setup (shared by every measurement below)

- `probe.py` imports the source model unchanged. It runs in float64 with the RMSNorm ε forced to float32's
  `finfo.eps` = 1.19e-7, the value `eps=None` takes in float32. This separates the true ε terms from rounding.
- Init follows the agreed rules: σ ∝ n⁻¹ for `hc.fn`, `collapse.fn` and `head`; σ ∝ L⁻¹ for `wo` and `w2`; the source
  defaults elsewhere. Every base value equals the source default at n = 64.
- Data is a fixed random bigram chain over V = 256 (softmax(3·N(0,1)) rows), batch 8 × 32. Model seeds vary.
- Training uses AdamW with the agreed learning rates: 2e-3·64/n for matrices, ÷L on the exits, 3e-3 for vectors and
  scalars. ε = 1e-30, so the raw gradient scale is measured, with no weight decay.
- The quantity measured is the RMS of the gradient entries (= √v̂ at step 1). For `hc.fn` it is taken per row group:
  pre rows 0:4, post rows 4:8, res rows 8:24.
- Slopes are log-log fits of the seed-pooled RMS. The spread is the sd over 200 bootstrap resamples of the seeds
  (`fit_pooled.py`).
- "other" pools every sublayer except `blocks.0.attn`. That sublayer is reported on its own: its four input streams are
  exact copies of the embedding at every step.
- Runs:
  - width, init: n = 64…1024, L = 2, 12 seeds (`init12.json`).
  - width, training: n = 64…512, L = 2, 4 seeds, steps 0/1/3/10/30/60 (`train.json`).
  - depth: n = 128, L = 1…16, 6 seeds, steps 0 and 10 (`depth.json`). Per-position breakdowns use `perlayer.py` and
    `perlayer_n.py`.
  - control: RMSNorm ε = 0 (`init_noeps.json`).
  - stream asymmetry: `asym.py`.

## Mechanism (derivation used throughout)

At init the four streams agree up to O(n^-1/2) per-token contrasts δ_j. These come only from the random rows of
`hc.fn` (σ n⁻¹ gives logits of n^-1/2, times the 0.01 gate). The read and the mixing then see these contrasts and
little else:

- **Read A (`pre`).** The body input is RMSNorm(Σ A_j X_j), which is scale-invariant. So ∂ℓ/∂A_j = ⟨∂ℓ/∂u, δ_j − δ̄_A⟩
  plus an RMSNorm-ε term. The first is an incoherent dot product at init: √n · n⁻¹ · n^-1/2 = **n⁻¹**. The ε term is
  ⟨∂ℓ/∂û, x̄⟩ · ε_rms, i.e. **1.2e-7 · n^-1/2**.
- **Mixing B (`res`).** The Sinkhorn output is doubly stochastic, so its tangent has zero row and column sums. The
  logit gradient therefore kills every row-only part (⟨ḡ, δ_j⟩) and every column-only part (⟨γ_k, x̄⟩) of
  G_jk = ⟨g_k, X_j⟩. Only the interaction ⟨γ_k, δ_j⟩ survives:
  - It couples the stream contrast (n^-1/2 relative) with the backward contrast (n^-1/2 relative, n^-3/2 per entry).
  - At init the dot product is incoherent: √n · n^-1/2 · n^-3/2 = **n^-3/2**.
  - The column-sum leak (1 − colsum = 1.0e-6) has zero first variation at uniform logits. Its logit dependence is
    O(e·Δ²): measured 1−colsum = 1.0e-6 ± 3e-16 at logit scale 0.01.
- **Collapse.** The final RMSNorm plays the role of the read's RMSNorm, so the collapse has the read's structure.
- **Gates.** A gate's gradient carries the projection logit, n^-1/2 at init, so it is the bias's gradient times n^-1/2.
  In training that logit becomes Θ(1).

## DIFF 1: depth (L) exponents of σ, η, ε, λ (all 29 rows)

**Verdict: R1, for every depth with 2L·e ≪ 1 (L ≪ ~5·10⁵ blocks; see the res-row correction below). R2 is right only
about the strict L → ∞ limit at fixed e = 10⁻⁶. R3 is not comparable. Confidence: medium.**

**The leak.** The final column normalisation leaks exactly 1.0e-6 per sublayer at near-uniform logits (computed:
1 − colsum = 9.99999e-7). Over 2L sublayers a common stream shrinks by (1 − e)^{2L}: 0.998 at L = 10³, 0.82 at 10⁵,
0.14 at 10⁶.
- **Strict limit (fixed e).** The skip has a memory of about 1/(2e) ≈ 5·10⁵ sublayers. With r = L⁻¹ the stream
  magnitude tends to 0, and once (r/2e)² ≲ 1.2e-7 the RMSNorm ε takes over. So no single monomial holds: the branch
  scale would have to be about 1/min(L, 1/(2e)).
- R2's "undetermined" is the correct statement of that limit, but it is over-cautious for every trainable depth and does
  not give the crossover.
- R1 states the regime as an assumption. It phrases it as holding L·e fixed, which changes a constant the question
  fixes. Read as a regime statement it is correct.
- R3 changes the forward pass (an interpolated skip), so its L exponents belong to a different model.

**Within the regime: depth probe.** n = 128, L = 1…16, 6 seeds, init and step 10, L-slopes of the gradient RMS. Every
R1 exponent it tests holds:

| parameters | measured L-slope | R1 |
|---|---|---|
| in-branch `wq`, `w1` | −1.00 ± 0.004 | L⁻¹ |
| exits `wo`, `w2` | +0.004 ± 0.004 | L⁰ |
| `embed`, `head`, final `norm` | ≈ 0 | L⁰ |
| block norms | −0.95 ± 0.01 | L⁻¹ |
| post: `base_post` / `alpha_post` / `fn_post` | −0.84 / −0.92 / −0.95 | L⁻¹ |
| pre: `base_pre` / `alpha_pre` / `fn_pre` | −1.95 ± 0.04 / −2.11 / −1.99 | L⁻² |
| collapse | −0.92 … −1.10 | L⁻¹ |

The init, η and λ L-exponents of the body (CompleteP-style α = 1) are a consistent choice, not tested beyond these
gradient scales.

**Correction to R1: the res rows.** The interior `hc.alpha_res` / `hc.base_res` gradients scale like **L⁻²**:

| L | interior `base_res` |
|---|---|
| 2 | 8e-11 |
| 4 | 1.6e-11 |
| 8 | 4.3e-12 |
| 16 | 1.1e-12 |

Only the last sublayer, the one next to the collapse, scales like L⁻¹ (3.3e-10, 1.4e-10, 1.0e-10, 4.2e-11). R1's L⁻¹
for the res rows is an over-statement for every interior block.

**Not stated by any answer: the read and the mixing are depth-degenerate in the source.** With B near-uniform, stream
contrasts are erased every sublayer and recreated at O(r). A Θ(1) change in A or B therefore moves the output by only
O(1/L²) per layer, and no learning rate fixes this, because B is bounded. R2 points at this ("contrasts held to O(r)").

## DIFF 2: Adam ε of `hc.alpha_pre`, `hc.base_pre` (attn and mlp; 4 cells)

**Verdict: R1, n^-3/2 and n⁻¹. Confidence: high for `base_pre`, medium for `alpha_pre`.**

**Init** (12 seeds, n = 64…1024):

| parameter | pooled n-slope | per position | R1 / R2 / R3 |
|---|---|---|---|
| other `base_pre` | −1.008 ± 0.026 | −0.98, −1.05, −1.00 | n⁻¹ / n^-1/2 / n^-1/2 |
| other `alpha_pre` | −1.39 ± 0.06 | −1.38, −1.35, −1.43 | n^-3/2 / n⁻¹ / n⁻¹ |

**The ε control.** Setting the RMSNorm ε to 0 leaves these values unchanged (`base_pre` 6.12e-8 against 6.14e-8).

**Where R2/R3's exponent comes from.** It is the RMSNorm-ε term. It is isolated in `blocks.0.attn`, the only place
where it exists, because the streams there coincide exactly:
- `base_pre` is 9e-12 at n = 64 with slope −0.40 ± 0.11; `fn_pre` has slope −0.54 ± 0.01.
- With ε = 0 it drops to 1e-19, the rounding floor.
- It is about 7000 times smaller than the contrast term. The two cross only at n ~ 10⁹.

So R2/R3's exponent is a formal asymptote. Their ε, tuned at n = 64, would dominate the true gradient by (n/64)^{1/2}
at every practical width. R1's ε is never larger than the gradient.

**Training** (4 seeds, n = 64…512, `base_pre` slope): −0.84 at step 3, −0.81 at 10, −0.93 at 30, −1.11 at 60. It stays
at n⁻¹. `alpha_pre` is noisy (−1.1 to −1.6), and is never at R2/R3's n⁻¹ consistently.

**L part:** R1's L⁻² is confirmed (see DIFF 1).

## DIFF 3: Adam ε of `hc.alpha_res`, `hc.base_res` (attn and mlp; 4 cells)

**Verdict: none. The init truth is n^-3/2 for `base_res` and n⁻² for `alpha_res`. R2 = R3 is the nearer and safer of
the two answers, still one n^-1/2 too large at init; R1 is two powers too large. Confidence: high that R1 is wrong,
medium on "none" against R2 = R3.**

**Init** (12 seeds, n = 64…1024):

| parameter | pooled n-slope | per position | R1 / R2 = R3 |
|---|---|---|---|
| `base_res` | −1.444 ± 0.026 | −1.50, −1.51, −1.44 | n^-1/2 / n⁻¹ |
| `alpha_res` | −1.89 ± 0.09 | −2.04, −2.08, −1.89 | n⁻¹ / n^-3/2 |
| `hc.fn` res rows | −1.48 ± 0.02 | | |

**R1's mechanism.** R1 relies on row- and column-sum defects, and their contribution is unmeasurable:
- In `blocks.0.attn` no contrasts exist, and the res gradient is ≤ 1e-27 in float64, i.e. zero.
- The first variation of the leak vanishes at uniform logits (see Mechanism).

**R2/R3's mechanism.** Their reason ("only the n^-1/2 asymmetries reach the loss") is correct. Their arithmetic
misses that the product of the two contrasts is incoherent at init, which costs another n^-1/2.

**Training.** The exponent drifts as symmetry breaking makes the dot product coherent, so no single monomial holds over
training:

| step | `base_res` slope |
|---|---|
| 3 | −0.63 ± 0.26 |
| 10 | −0.35 ± 0.05 |
| 30 | −0.67 ± 0.06 |
| 60 | −0.99 ± 0.10 |

**L part:** see DIFF 1. Interior blocks scale like L⁻² and the last sublayer like L⁻¹, so R1's L⁻¹ holds only for the
last sublayer.

## DIFF 4: Adam ε of `collapse.fn.weight`, `collapse.alpha`, `collapse.base` (3 cells)

**Verdict: R1, n⁻¹, n^-3/2 and n⁻¹, as the init scale and the ε that never dominates. Confidence: medium.**

**Init** (12 seeds, n-slopes):

| parameter | n-slope | R1 / R2 = R3 |
|---|---|---|
| `collapse.fn` | −0.999 ± 0.013 | n⁻¹ / n^-1/2 |
| `collapse.alpha` | −1.52 ± 0.10 | n^-3/2 / n⁻¹ |
| `collapse.base` | −0.983 ± 0.039 | n⁻¹ / n^-1/2 |

The RMSNorm ε contributes nothing: with ε = 0, `collapse.base` is 5.19e-7 against 5.38e-7. So R3's stated mechanism,
the final norm's ε, is not what sets the scale.

**Training.** The exponents drift toward R2/R3's values: at step 30, `base` −0.49, `alpha` −0.66, `fn` −0.51. The cause
is the contrast term turning coherent, not the norm's ε.

**Which value transfers.** R1's ε becomes negligible in training, which keeps the update maximal. R2/R3's ε dominates
at init by (n/64)^{1/2}.

**L part:** R1's L⁻¹ is confirmed (−0.92 … −1.10 at init, about −1.05 at step 10). R3's L⁰ is not convertible.

## DIFF 5: Adam ε of `hc.fn.weight`, L part (2 cells)

**Verdict: R1, L⁻² for the source, in the regime of DIFF 1. Confidence: medium.**

The row groups scale as follows: pre rows L^-1.99 ± 0.02, res rows L⁻² in interior blocks (L⁻¹ next to the collapse),
post rows L⁻¹. The smallest group sets the fused ε, so the answer is L⁻². R2 leaves it undetermined; R3's L⁻¹ is for its
own forward pass.

## DIFF 6: R2's λ entries filled from its ηλ rule (28 rows)

**Verdict: equivalent. This is an extraction, and no value differs. Confidence: high.**

## Errors shared by all three answers in AGREE cells

1. **The ε of `hc.fn.weight` is n⁻¹ in all three (an n-AGREE cell). Confidence: medium.**
   - One ε serves three row groups that scale differently at init: post n^-0.50 ± 0.01, pre n^-1.00 ± 0.01, res
     n^-1.48 ± 0.02.
   - n⁻¹ dominates the res rows at init by n^{1/2}. The value that dominates no group is n^-3/2. This is also what R2's
     and R3's own rule ("the smallest active row group") gives once the res rows are scaled correctly.
   - In training the res rows drift to about n⁻¹ (−1.03 at step 60). So n⁻¹ is a training-phase value, not the init
     value; the honest answer is that no single monomial covers the row groups.
2. **σ ∝ n⁻¹ for `hc.fn` (and `collapse.fn`) collapses the four streams into one as n → ∞. Confidence: medium as an
   issue; whether it counts as an error depends on whether non-degenerate stream contrasts are required.**
   - Measured stream asymmetry ‖X_k − X̄‖/‖X̄‖ (`asym.py`, 3 seeds, n = 64…512):
     - with σ ∝ n⁻¹ it is ∝ n^-1/2 at init (3.8e-4 → 1.4e-4) and after 60 steps (3.2e-2 → 1.0e-2);
     - with the source default σ ∝ n^-1/2 it is width-stable, about 3e-2 after 60 steps at every n.
   - Under the agreed init the read A and the mixing B act only on a vanishing signal. This is why their gradients are
     suppressed, and the answers' controller ε exponents (DIFF 2–4) depend on that init choice.
   - None of the answers notes that the mHC reduces to a single stream in this limit.
3. **The `blocks.*` wildcard hides two exceptions. Confidence: high on the facts, low severity.**
   - In `blocks.0.attn` the input streams are exact copies at every step. Its `alpha_res`, `base_res` and `hc.fn` res
     rows have no effect on the function: they get zero gradient (≤ 1e-27 in float64). Its `alpha_pre` and `base_pre`
     act only through the RMSNorm ε (about 1e-11, against 6e-8 elsewhere). They should be reported as irrelevant.
   - The last sublayer's res gradient scales like L⁻¹, while the interior blocks scale like L⁻².
4. **Not an error.** The agreed post-row ε (`base_post` n^-1/2, `alpha_post` n⁻¹) is the init scale. By steps 10–30 the
   post gradients reach n⁰ (slopes −0.10 … +0.05), so ε becomes negligible, which is safe. Every other AGREE /
   L-only n exponent I measured matches:

| parameter | measured n-slope | agreed |
|---|---|---|
| `embed` | −1.00 | ε n⁻¹ |
| `head` | 0.00 | n⁰ |
| `wq` | −1.01 | n⁻¹ |
| `w2` | −1.00 | n⁻¹ |
| block norms | −1.00 | n⁻¹ |
| final norm | −1.2 at init, −0.9 in training | n⁻¹ |

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | L exponents of σ, η, ε, λ (116) | R1 within 2L·e ≪ 1, except the res-row ε (interior L⁻², last sublayer L⁻¹); R2 only for the strict fixed-e limit; R3 n/c | medium |
| 2 | ε of `hc.alpha_pre`, `hc.base_pre` (4) | R1 (n^-3/2, n⁻¹; L⁻²) | high (`base`), medium (`alpha`) |
| 3 | ε of `hc.alpha_res`, `hc.base_res` (4) | none: n⁻², n^-3/2 at init; R2 = R3 nearer; training drifts to about n⁻¹ … n^-1/2 | high (R1 wrong), medium (none) |
| 4 | ε of `collapse.fn`, `alpha`, `base` (3) | R1 (n⁻¹, n^-3/2, n⁻¹; L⁻¹); R2/R3's values only in later training | medium |
| 5 | ε of `hc.fn` L part (2) | R1 (L⁻²) | medium |
| 6 | R2's λ extraction (28) | equivalent | high |
