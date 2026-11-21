# P180 w4 (Llama, AdamW, width / depth / batch / duration): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`Llama(width=n, depth=L)`, AdamW on every parameter, batch B and
duration D in the stated gradient-noise convention). Every value is the scaling of a quantity relative to its tuned value
at the reference point (n = 256, L = 1, B = 8, D = 2^20), written as a monomial in n, L, B, D. `1` = no scaling,
`const Θ(1)` = deterministic order-one init (RMSNorm gains, initialised to ones; std exactly 0). Rows are the 12
`named_parameters()` rows; `blocks.*` covers every block index (no answer distinguishes an index).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂: `U = m̂ / (√v̂ + ε)`. If a parameter's gradient entries have scale s,
  an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed.
- **Batch / duration:** the cells hold the noise-dominated monomials (the question's reference case), as all three
  answers' tables do.

## Conversion rules

### 1. Residual-branch multiplier on a branch exit (used by one answer: R2)

R2 writes `x' = x + L^-1 · wo(y)` and `x'' = x' + L^-1 · w2(h)` in every block, with its exit matrices W_B (`wo`, `w2`, no
bias) carrying hyperparameters (σ_B, η_B, ε_B, λ_B). Each branch output is the output of that single matrix, so define the
canonical matrix W = L^-1 W_B. The network function is identical: f_R2(θ, W_B) = f_canonical(θ, L^-1 W_B).

- **Gradients.** ∂ℓ/∂W_B = L^-1 ∂ℓ/∂W, so Adam's moments satisfy m_B = L^-1 m and v_B = L^-2 v exactly at every step (linear /
  quadratic in the gradient; bias correction is a scalar common to both).
- **Adam step (ε outside the root).** ΔW_B = −η_B m̂_B / (√v̂_B + ε_B) = −η_B L^-1 m̂ / (L^-1 √v̂ + ε_B) = −η_B m̂ / (√v̂ + L ε_B).
  Hence ΔW = L^-1 ΔW_B = −(L^-1 η_B) m̂ / (√v̂ + L ε_B): **η = L^-1 η_B, ε = L ε_B** (ε scales with the gradient, which is L
  times larger in the canonical gauge).
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.
- **Init.** σ = L^-1 σ_B. **Multiplier.** μ = 1.
- **β.** Unchanged (the moment recursions are linear in the gradient scale).
- **Everything else.** The function, hence the whole trajectory, is identical, so every other parameter's gradient (the
  gains, `wq`/`wk`/`wv`, `w1`/`w3` inside the branches, `tok`, `norm`, `out`) is identical in the two gauges at every step;
  their hyperparameters, ε included, carry over unchanged. The L^-1 the multiplier puts on the branch-interior adjoint in
  R2's gauge is, canonically, the L^-1 carried by the trained exit matrix W = L^-1 W_B itself; R2's interior ε (n^-1 L^-1
  B^-1/2) already contains it.
- **Exactness.** The map is exact through training for AdamW with ε outside the root (with the ε rescaling above), bias
  correction, decoupled decay and any betas. At L = 1 the multiplier is 1, so reference constants are unchanged.

Applied to R2's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`: raw (σ n^-1/2, μ L^-1 on the branch, η n^-1 B^1/2
D^-1/2, ε n^-1 L^-1 B^-1/2, λ n B^1/2 D^-1/2) → canonical (**σ n^-1/2 L^-1, μ 1, η n^-1 L^-1 B^1/2 D^-1/2, ε n^-1 B^-1/2,
λ n L B^1/2 D^-1/2**). No other R2 row changes.

R1 and R3 already use the canonical gauge (R3 states that the 1/L is absorbed into the init and lr of `wo` and `w2`); no
conversion.

### 2. ε and weight-decay conventions

All three answers use ε added to √v̂ (their ε values sit at the gradient-entry scale, e.g. `out.weight` ε = B^-1/2 with an
order-one readout gradient) and decoupled decay with ηλ the per-step shrink. No conversion.

### 3. Equivalent notations unified

Exponent tuples (a, b, c, d) over (n, L, B, D) written as monomials; "Exactly ones", "Zero, gain initialized to one" and an
init `1` on a constant-init gain → `const Θ(1)`; init `1` / (0,0,0,0) on the randomly initialised embedding → `1`
(order-one entries); 1 − β exponents (0,0,1,−1) → `B D^-1`. No answer's parameterisation failed to map to the canonical
gauge.

## Update assignment

The question puts AdamW on every parameter. All three answers do so for all 12 rows. No scope deviation.

## DIFF list (classified, not judged)

No cell differs after conversion: every init, multiplier, learning rate, ε, weight decay and β cell agrees across R1, R2
and R3.

Qualifiers attached to agreeing cells (not DIFFs; recorded so the cells are read with them):

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | η, ε, λ of every row, outside the noise-dominated case | noise-dominated monomials only | same monomials, plus a non-monomial crossover: η × √(1 + c²B/D), ε ∝ √(B^-1 + c²D^-1), λ ÷ √(1 + c²B/D) (normalised at the reference), crossover at c²B/D ≍ 1 | same monomials, plus the same crossover factor h = √(1 + a²B/D) / (its reference value) on η and ε and h^-1 on λ | scope: beyond the noise-dominated cells; R2 and R3 give the same crossover |
| 2 | ε and λ of every row | values given | values given; says stability and feature learning alone leave them undetermined, fixed here by preserving the tuned ε-to-gradient-RMS ratio and the cumulative decay over the run | values given; says the displacement convention alone leaves them undetermined, fixed here by preserving relative Adam damping and cumulative shrinkage | qualifier on the reading of the question, same values |
| 3 | 1 − β1, 1 − β2 of every row | B D^-1 | B D^-1 long-run; exact alternative β = β_0^(4096/S) | B D^-1 long-run; exact rule β = β_0^(4096/S) | notation: same exponent |
| 4 | η of every row | values given | values given; says the lr rule is undetermined without an assumption on temporal noise correlation (fresh or weakly correlated minibatch noise assumed) | values given; assumes fresh or weakly correlated minibatch noise | qualifier, same values |

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | update | 12 | 0 | 0 |
| AdamW | init std σ | 12 | 0 | 0 |
| AdamW | forward multiplier μ | 12 | 0 | 0 |
| AdamW | learning rate η | 12 | 0 | 0 |
| AdamW | Adam ε (added to √v̂) | 12 | 0 | 0 |
| AdamW | weight decay λ | 12 | 0 | 0 |
| AdamW | 1-β1 | 12 | 0 | 0 |
| AdamW | 1-β2 | 12 | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| (none) | | | | | |

## Full canonical cell tables

### AdamW: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wk.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wv.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wo.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w3.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w2.weight` | AdamW | AdamW | AdamW | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AGREE |

### AdamW: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### AdamW: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 L^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 L^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 | AGREE |
| `norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `out.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |

### AdamW: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `norm.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `out.weight` | B^-1/2 | B^-1/2 | B^-1/2 | AGREE |

### AdamW: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wq.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n L B^1/2 D^-1/2 | n L B^1/2 D^-1/2 | n L B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w1.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n L B^1/2 D^-1/2 | n L B^1/2 D^-1/2 | n L B^1/2 D^-1/2 | AGREE |
| `norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `out.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |

### AdamW: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |

### AdamW: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
