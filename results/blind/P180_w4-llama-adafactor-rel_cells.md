# P180 w4 (Llama, relative-step Adafactor): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (reference n = 256,
L = 1), written as a monomial in n (width) and L (depth): `1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic
order-one init (std exactly 0). Rows are the model's `named_parameters()`; `blocks.*` = every block index (no answer
distinguishes an index). One table: the question's single optimizer (Table 1, relative-step Adafactor on every parameter).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **Update:** the question's U = RMS(W)·Q', Q' = Q / max(1, RMS(Q)), Q = M̂ / √V̂; η is the relative step size multiplying U.
- **ε1:** the question's convention, added entrywise to G² before the factored second moment is formed. If a parameter's
  gradient entries have scale s, an ε1 tracking them scales as s². (No answer used another convention; no ε conversion.)
- **Weight decay:** decoupled, applied first: `W ← (1 − ηλ) W`, then `W ← W − η RMS(W) Q'`.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas.

## Conversion rules

### 1. Residual-branch multiplier 1/L on a branch exit (used by two answers: R1 and R3)

R1 and R3 both write `x = x + mixer(attn_norm(x)) / L` and `x = x + mlp(mlp_norm(x)) / L` (coefficient 1 at L = 1). The
attention branch returns `self.wo(·)` and the SwiGLU branch returns `self.w2(·)`, so in each branch the multiplier sits on
the output of a single matrix W_B (`mixer.wo.weight`, `mlp.w2.weight`), with hyperparameters (σ_B, η_B, ε1_B, λ_B). Define
the canonical matrix W = L^-1 W_B. The network function is identical: f_R(θ, W_B) = f_canonical(θ, L^-1 W_B).

- **Gradients.** G_B = ∂ℓ/∂W_B = L^-1 G, at every step.
- **First moment.** M_B = L^-1 M exactly (linear in G; the bias correction is a common scalar).
- **Factored second moment.** S_B = G_B² + ε1_B = L^-2 (G² + L² ε1_B). With ε1 = L² ε1_B, S_B = L^-2 S, so the row sums
  r_B = L^-2 r, column sums c_B = L^-2 c, and V_B = r_B c_Bᵀ / Σr_B = L^-2 V (bias correction is a common scalar).
- **Normalised step.** Q_B = M̂_B / √V̂_B = (L^-1 M̂) / (L^-1 √V̂) = Q, so Q'_B = Q' (the clipping reads the same RMS(Q)).
- **Decay.** W_B ← (1 − η_B λ_B) W_B is W ← (1 − η_B λ_B) W: the same shrink factor.
- **Relative step.** RMS(W_B) = L·RMS(W), read after the decay in both gauges. W_B ← W_B − η_B RMS(W_B) Q' gives
  W ← W − η_B (RMS(W_B)/L) Q' = W − η_B RMS(W) Q'. Hence **η = η_B** (the relative step size is invariant), and with it
  **λ = λ_B** (ηλ unchanged).
- **Init.** σ = L^-1 σ_B.
- **Result:** σ × L^-1, μ → 1, η unchanged, **ε1 × L²**, λ unchanged.
- **Everything else.** The function, and so the whole trajectory, is identical, so every other parameter's gradient
  (branch interiors upstream of the exit, the RMSNorm gains, the embedding, the readout) is identical in the two gauges at
  every step, and its hyperparameters, ε1 included, carry over unchanged. The L^-1 that the multiplier puts on the
  branch-interior gradients in R1's and R3's gauge is, in the canonical gauge, carried by the exit matrix W = L^-1 W_B
  itself; their interior ε1 (n^-2 L^-2) already contains it.
- **Exactness.** The map is exact through training (not only at init) for this Adafactor variant with any betas, any
  clipping threshold, decoupled decay, and no floor on RMS(W). It holds only because the multiplier sits on a single
  matrix's output. A 20-step numerical check of this exact update (factored V with ε1 inside, bias correction, clipping,
  decay first, relative step) gives max |W − W_B/L| = 1.7e-16 with ε1 = L² ε1_B, and 9e-2 without the L² factor.

Applied to R1's and R3's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`: raw (σ n^-1/2, μ L^-1 on the branch,
η n^-1/2, ε1 n^-2 L^-2, λ n^1/2) → canonical (**σ n^-1/2 L^-1**, μ 1, η n^-1/2, **ε1 n^-2**, λ n^1/2). No other row of R1 or
R3 needed conversion. R2's table already uses the canonical gauge (μ = 1, no branch multiplier).

### 2. Equivalent notations unified

Exponent pairs (a, b) over ((n/256), L) written as monomials; "deterministic 1, std 0", "exactly ones" and an init reported
as `1` for an RMSNorm gain → `const Θ(1)`; an init reported as `1` for the randomly initialised embedding → `1` (order-one
entries, exponent 0); "fixed betas" / exponents (0,0) for both β → `1`; R2's absolute monomials in n and L are read as the
same exponents relative to the reference point.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Weight decay λ of the seven block matrices: `mixer.wq`, `mixer.wk`, `mixer.wv`, `mixer.wo`, `mlp.w1`, `mlp.w3`, `mlp.w2` (7 cells) | n^1/2 | n^-1/2 | n^1/2 | Substantive: the implied per-step shrink ηλ (η = n^-1/2 in all three) is `1` for R1 and R3 and n^-1 for R2. R1 and R3 say their λ column preserves the tuned per-step shrinkage ηλ (R3: so decay also changes RMS(W) by the same factor before each step), and both add that stability and maximal updates alone do not determine the decay strength. R2 gives no per-cell reason; its assumption list notes that a weight-relative step and decoupled decay both act in proportion to the weight's own size, so neither sets an equilibrium radius. |

Every other cell (every init, multiplier, learning rate, ε1, β, the four λ cells of the embedding, gains and readout, and
the update assignment) agrees after conversion. R1 and R3 agree with each other on every cell.

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Adafactor (relative) | update | 12 | 0 | 0 |
| Adafactor (relative) | init std σ | 12 | 0 | 0 |
| Adafactor (relative) | forward multiplier μ | 12 | 0 | 0 |
| Adafactor (relative) | learning rate η (relative) | 12 | 0 | 0 |
| Adafactor (relative) | ε1 (added to G²) | 12 | 0 | 0 |
| Adafactor (relative) | weight decay λ | 5 | 7 | 0 |
| Adafactor (relative) | 1-β1 | 12 | 0 | 0 |
| Adafactor (relative) | 1-β2 | 12 | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Adafactor (relative) | `blocks.*.mixer.wq.weight` | weight decay λ | n^1/2 | n^-1/2 | n^1/2 |
| Adafactor (relative) | `blocks.*.mixer.wk.weight` | weight decay λ | n^1/2 | n^-1/2 | n^1/2 |
| Adafactor (relative) | `blocks.*.mixer.wv.weight` | weight decay λ | n^1/2 | n^-1/2 | n^1/2 |
| Adafactor (relative) | `blocks.*.mixer.wo.weight` | weight decay λ | n^1/2 | n^-1/2 | n^1/2 |
| Adafactor (relative) | `blocks.*.mlp.w1.weight` | weight decay λ | n^1/2 | n^-1/2 | n^1/2 |
| Adafactor (relative) | `blocks.*.mlp.w3.weight` | weight decay λ | n^1/2 | n^-1/2 | n^1/2 |
| Adafactor (relative) | `blocks.*.mlp.w2.weight` | weight decay λ | n^1/2 | n^-1/2 | n^1/2 |

## Full canonical cell tables

### Update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.attn_norm.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.mixer.wq.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.mixer.wk.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.mixer.wv.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.mixer.wo.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.mlp_norm.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.mlp.w1.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.mlp.w3.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `blocks.*.mlp.w2.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `norm.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |
| `out.weight` | Adafactor (relative) | Adafactor (relative) | Adafactor (relative) | AGREE |

### Init std σ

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

### Forward multiplier μ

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

### Learning rate η (relative step size)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ε1 (added to G²)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-2 | n^-2 | n^-2 | AGREE |
| `blocks.*.attn_norm.weight` | n^-2 L^-2 | n^-2 L^-2 | n^-2 L^-2 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-2 L^-2 | n^-2 L^-2 | n^-2 L^-2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-2 L^-2 | n^-2 L^-2 | n^-2 L^-2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-2 L^-2 | n^-2 L^-2 | n^-2 L^-2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-2 | n^-2 | n^-2 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-2 L^-2 | n^-2 L^-2 | n^-2 L^-2 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-2 L^-2 | n^-2 L^-2 | n^-2 L^-2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-2 L^-2 | n^-2 L^-2 | n^-2 L^-2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-2 | n^-2 | n^-2 | AGREE |
| `norm.weight` | n^-2 | n^-2 | n^-2 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^1/2 | n^-1/2 | n^1/2 | DIFF |
| `blocks.*.mixer.wk.weight` | n^1/2 | n^-1/2 | n^1/2 | DIFF |
| `blocks.*.mixer.wv.weight` | n^1/2 | n^-1/2 | n^1/2 | DIFF |
| `blocks.*.mixer.wo.weight` | n^1/2 | n^-1/2 | n^1/2 | DIFF |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^1/2 | n^-1/2 | n^1/2 | DIFF |
| `blocks.*.mlp.w3.weight` | n^1/2 | n^-1/2 | n^1/2 | DIFF |
| `blocks.*.mlp.w2.weight` | n^1/2 | n^-1/2 | n^1/2 | DIFF |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### 1-β1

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

### 1-β2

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
