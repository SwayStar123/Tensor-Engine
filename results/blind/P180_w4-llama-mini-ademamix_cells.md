# P180 w4 (Llama, GQA + QK-norm, SwiGLU; Adam-mini and AdEMAMix): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned value at the reference point
(n = 256, L = 1), written as a monomial in the width n and the depth L (`1` = no scaling, `0` = zero init, `const Θ(1)` =
deterministic constant init of order one, whose std is exactly 0). Rows are the model's `named_parameters()`; `blocks.*`
stands for every block index (no answer distinguishes indices).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **ε:** the question's convention, added to the root: `m̂ / (√v̂_b + ε)` (Adam-mini), `(m̂ + α m2) / (√v̂ + ε)` (AdEMAMix). If a
  parameter's gradient entries have scale s, an ε tracking it scales as s. All three answers already use this convention.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas.
- **Optimizer assignment:** the question puts one optimizer on every parameter in each table (Adam-mini in Table 1, with the
  question's blocks; AdEMAMix in Table 2). All three answers use that assignment, so no optimizer / update column is needed.

## Conversion rules

### 1. Residual-branch multiplier on a branch exit (used by two answers: R1 and R3)

R1 and R3 write each block as `x' = x + L^-1 · wo(y)` and `x'' = x' + L^-1 · w2(s)`, where `wo` is the last operation of the
attention branch and `w2` the last operation of the SwiGLU branch, with hyperparameters (σ_B, η_B, ε_B, λ_B) on the stored
W_B. Define the canonical matrix W = L^-1 W_B. The network function is identical: f_B(θ, W_B) = f_canonical(θ, L^-1 W_B).

- **Gradients.** ∂ℓ/∂W_B = L^-1 ∂ℓ/∂W exactly, at every step.
- **Adam-mini.** m_B = L^-1 m entrywise; each block's second moment (mean over the block of G², the block being an output row of
  `wo` / `w2`) satisfies v_B,b = L^-2 v_b; bias corrections are scalars common to both. So
  ΔW_B = −η_B m̂_B / (√v̂_B,b + ε_B) = −η_B m̂ / (√v̂_b + L ε_B), and ΔW = L^-1 ΔW_B: **η = L^-1 η_B, ε = L ε_B**.
- **AdEMAMix.** m, the slow EMA m2 (no bias correction) and √v̂ all scale by L^-1 exactly, so the same map holds:
  **η = L^-1 η_B, ε = L ε_B**; α and the betas are unchanged.
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.
- **Init.** σ = L^-1 σ_B.
- **Everything else.** The function, hence the whole trajectory, is identical, so every other parameter (the RMSNorm gains,
  `wq`, `wk`, `wv`, `w1`, `w3`, `tok`, `norm`, `out`) has identical gradients and optimizer states at every step in both gauges:
  its hyperparameters, ε included, carry over unchanged. The L^-1 that the branch multiplier puts on the branch-interior
  gradients in R1/R3's gauge is, in the canonical gauge, the L^-1 carried by the exit matrix W = L^-1 W_B itself.
- **Exactness.** The map is exact through training (any betas, any α, ε added to the root, decoupled decay) because the
  multiplier sits on the output of a single matrix. A float64 check of this map on a small residual network with a branch exit
  matrix, an upstream matrix and a gain (Adam-mini with row blocks, and AdEMAMix with α = 5, β3 = 0.9999; 29 steps, c = 0.25 and
  3) reproduced the trajectories of all three parameters to ≤ 3·10^-15.

Applied to R1's and R3's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`, both tables: raw (σ n^-1/2, μ L^-1 on the
branch, η n^-1, ε n^-1 L^-1, λ n) → canonical (**σ n^-1/2 L^-1, μ 1, η n^-1 L^-1, ε n^-1, λ n L**). No other row changed.

### 2. Equivalent notations unified

Exponent pairs (p, q) meaning (n/256)^p L^q, written as monomials; "Ones" (gains initialised to one) and an init reported as `1`
for a constant-init gain → `const Θ(1)`; an init reported as `1` or (0, 0) for the randomly initialised embedding table →
`1` (order-one entries, the source's default); "keep β fixed" → `1`. One answer's Table 2 entry for `blocks.*.mlp.w3.weight`
η is written (−1, −1+1); it is read as (−1, 0) = n^-1 (the arithmetic as written; the same answer says its Table 2 has the same
powers as its Table 1, where the entry is (−1, 0)).

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

No cell differs after conversion: every init, multiplier, learning rate, ε, weight decay and β cell agrees in both tables.
R1, R2 and R3 agree with each other on every cell.

Items outside the cells, recorded for completeness:

| # | item | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | AdEMAMix β3 and α (not a tabulated quantity) | fixed (β3 = 0.9999, α = 5) | no value given; its assumptions say the slow EMA is a first-moment filter on the same time scale as the first moment (fixed here) | fixed (β3 = 0.9999, α = 5) | scope: not a cell |
| 2 | Qualifications on the AdEMAMix values | the slow EMA has the gradient's scale at every fixed positive step; first-step numerator exactly 1.0005 G | its assumptions say the unmultiplied slow term \|m2\| / (√v̂ + ε) is bounded uniformly over time and every gradient history only if β3² < β2, which the question's betas violate, and that it claims O(1) update entries only while α\|m2\| / (√v̂ + ε) stays O(1) on training gradients | fixed EMA coefficients, bias corrections and α introduce no powers of n or L at a fixed step count | qualification, not a cell |
| 3 | Alternatives to the tabled ε and λ | a smaller ε negligible on active gradients, and zero or vanishing decay, are also compatible | none named | ε/s growing changes the effective lr to η(1 + ε/s) (a sum of powers); zero or vanishing decay has no required exponent | qualification, not a cell (all three table the ε that tracks the gradient scale and ηλ fixed) |

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Adam-mini | init std σ | 12 | 0 | 0 |
| Adam-mini | forward multiplier μ | 12 | 0 | 0 |
| Adam-mini | learning rate η | 12 | 0 | 0 |
| Adam-mini | ε (added to √v̂_b) | 12 | 0 | 0 |
| Adam-mini | weight decay λ | 12 | 0 | 0 |
| Adam-mini | 1-β1 | 12 | 0 | 0 |
| Adam-mini | 1-β2 | 12 | 0 | 0 |
| AdEMAMix | init std σ | 12 | 0 | 0 |
| AdEMAMix | forward multiplier μ | 12 | 0 | 0 |
| AdEMAMix | learning rate η | 12 | 0 | 0 |
| AdEMAMix | ε (added to √v̂) | 12 | 0 | 0 |
| AdEMAMix | weight decay λ | 12 | 0 | 0 |
| AdEMAMix | 1-β1 | 12 | 0 | 0 |
| AdEMAMix | 1-β2 | 12 | 0 | 0 |

Total: 168 AGREE, 0 DIFF, 0 not comparable.

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| (none) | | | | | |

## Full canonical cell tables

### Table 1 (Adam-mini): init std σ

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

### Table 1 (Adam-mini): forward multiplier μ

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

### Table 1 (Adam-mini): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (Adam-mini): ε (added to √v̂_b)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (Adam-mini): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wk.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wv.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wo.weight` | n L | n L | n L | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n | n | n | AGREE |
| `blocks.*.mlp.w3.weight` | n | n | n | AGREE |
| `blocks.*.mlp.w2.weight` | n L | n L | n L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 1 (Adam-mini): 1-β1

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

### Table 1 (Adam-mini): 1-β2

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

### Table 2 (AdEMAMix): init std σ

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

### Table 2 (AdEMAMix): forward multiplier μ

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

### Table 2 (AdEMAMix): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (AdEMAMix): ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (AdEMAMix): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wk.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wv.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wo.weight` | n L | n L | n L | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n | n | n | AGREE |
| `blocks.*.mlp.w3.weight` | n | n | n | AGREE |
| `blocks.*.mlp.w2.weight` | n L | n L | n L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 2 (AdEMAMix): 1-β1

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

### Table 2 (AdEMAMix): 1-β2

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
