# P180 w4 (Llama, SOAP with rank-one steps): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (reference n = 256,
L = 1), written as a monomial in n (width) and L (depth): `1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic
order-one init (std exactly 0). Rows are the model's `named_parameters()`; `blocks.*` = every block index (no answer
distinguishes an index). Two tables, the question's two stipulated gradient laws: Table 1 (each rotated gradient spread over
about fan_out^1/2 · fan_in^1/2 entries) and Table 2 (concentrated on one rotated entry). In both, SOAP on every 2-D weight
and AdamW on the RMSNorm gains, as the question assigns.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **Update:** the question's U: for SOAP, U = Q_L [(Q_Lᵀ M̂ Q_R) / (√V̂ + ε)] Q_Rᵀ; for AdamW, U = m̂ / (√v̂ + ε). η multiplies U.
- **ε:** the question's convention. SOAP's ε is added to √V̂ in the rotated basis; Adam's ε (gains) is added to √v̂. If the
  entries ε is added to have scale s, an ε tracking them scales as s. (No answer used another convention; no ε conversion.)
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas. The refresh interval (10 steps) is fixed in every answer.
- `irrelevant (zero gradient)`: the answer states the parameter's loss gradient is identically zero, so the quantity does not
  affect training.

## Conversion rules

### 1. Residual-branch multiplier 1/L on a branch exit (used by two answers: R1 and R3)

R1 and R3 both write `x = x + mixer(attn_norm(x)) / L` and `x = x + mlp(mlp_norm(x)) / L` (coefficient 1 at L = 1). The
attention branch returns `self.wo(·)` and the SwiGLU branch returns `self.w2(·)`, so in each branch the multiplier sits on
the output of a single matrix W_B (`mixer.wo.weight`, `mlp.w2.weight`), with hyperparameters (σ_B, η_B, ε_B, λ_B). Define
the canonical matrix W = L^-1 W_B. The network function is identical: f_R(θ, W_B) = f_canonical(θ, L^-1 W_B).

- **Gradients.** G_B = ∂ℓ/∂W_B = L^-1 G at every step.
- **Gram statistics and bases.** L_B = L^-2 L_stat and R_B = L^-2 R_stat (quadratic in G). A positive rescaling of a symmetric
  matrix moves no eigenvector, and the question says adding ε I moves none either, so Q_L and Q_R are the same in both
  gauges (in exact arithmetic; in floating point a repeated eigenvalue's basis is fixed by roundoff in either gauge, which
  changes no exponent).
- **Moments.** M_B = L^-1 M (linear in G); the rotated second moment V_B = L^-2 V (quadratic in the rotated gradient, kept in
  its accumulation coordinates in both gauges alike); bias corrections are common scalars.
- **SOAP step.** U_B = Q_L [(L^-1 Q_Lᵀ M̂ Q_R) / (L^-1 √V̂ + ε_B)] Q_Rᵀ = Q_L [(Q_Lᵀ M̂ Q_R) / (√V̂ + L ε_B)] Q_Rᵀ, i.e. U_B
  is the canonical U at **ε = L ε_B**. Then ΔW = L^-1 ΔW_B = −(L^-1 η_B) U: **η = L^-1 η_B**.
- **Decay.** W_B ← (1 − η_B λ_B) W_B is W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.
- **Init.** σ = L^-1 σ_B.
- **Result:** σ × L^-1, μ → 1, η × L^-1, **ε × L**, λ × L, β unchanged.
- **Everything else.** The function, and so the whole trajectory, is identical, so every other parameter's gradient
  (branch interiors `wv`, `w1`, `w3`, `wq`, `wk` upstream of the exit, the RMSNorm gains, the embedding, the readout) is
  identical in the two gauges at every step, and its hyperparameters, ε included, carry over unchanged. The L^-1 that the
  multiplier puts on the branch-interior and in-block gain gradients in R1's and R3's gauge is, in the canonical gauge,
  carried by the exit matrix W = L^-1 W_B itself; their interior ε (n^-1/2 L^-1 in Table 1, L^-1 in Table 2) and in-block
  gain ε (n^-1 L^-1) already contain it.
- **Exactness.** The map is exact through training (not only at init) for this SOAP update with any betas, any refresh
  schedule, bias correction and decoupled decay. It holds only because the multiplier sits on a single matrix's output. A
  25-step numerical check of this exact update (Gram statistics, eigenbasis refresh at step 1 and every 10 steps, V kept
  unrotated, bias correction, decay) on a loss of W_B/L gives max |W − W_B/L| = 1.3e-15 with ε = L ε_B, and 3.1e-2 without
  the L factor.

Applied to R1's and R3's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`:

| table | raw (σ, μ on branch, η, ε, λ) | canonical (σ, μ, η, ε, λ) |
|---|---|---|
| Table 1 | n^-1/2, L^-1, n^-1/2, n^-1/2 L^-1, n^1/2 | **n^-1/2 L^-1**, 1, **n^-1/2 L^-1**, **n^-1/2**, **n^1/2 L** |
| Table 2 | n^-1/2, L^-1, 1, L^-1, 1 | **n^-1/2 L^-1**, 1, **L^-1**, **1**, **L** |

No other row of R1 or R3 needed conversion. R2's tables already use the canonical gauge (μ = 1, no branch multiplier).

### 2. Matrix orientation

SOAP is symmetric under transposing the stored matrix (L and R swap, U transposes), so a parameter's exponents do not depend
on whether it is read as (rows × columns) or its transpose. No orientation conversion was needed (`tok.weight` is stored
vocabulary × width).

### 3. Equivalent notations unified

Exponent pairs (a, b) over ((n/256), L) written as monomials; "gain = 1", "0, init to 1" (std 0, value 1) and an init reported
as `1` for an RMSNorm gain → `const Θ(1)`; an init reported as `1` (or (0,0)) for the randomly initialised embedding → `1`
(order-one entries, exponent 0); "fixed betas" / exponents (0,0) for both β → `1`; "irrelevant", "Irrelevant" and
"irrelevant, use positive" → `irrelevant (zero gradient)`; the query/key init "(−1/2,0), optional" and "Default (−1/2,0) is
fine" → `n^-1/2`. Absolute monomials in n and L are read as the same exponents relative to the reference point.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | η, ε, λ of `blocks.*.mixer.wq.weight` and `blocks.*.mixer.wk.weight`, both tables (12 cells) | irrelevant (zero gradient) | Table 1: η n^-1/2, ε n^-1/2 L^-1, λ n^1/2; Table 2: η 1, ε L^-1, λ 1 (the same rule as `wv`, `w1`, `w3`) | irrelevant (zero gradient) | Substantive: whether the query and key weights are trained at all. R1 and R3 say that with a one-token sequence the causal softmax is the scalar 1 and its derivative is zero, so these weights get identically zero loss gradient and their optimizer settings do not affect training (R3: keep ε positive if zero gradients are passed to the optimizer). R2 gives these rows values and no reason specific to them. |
| 2 | 1 − β1 and 1 − β2 of `wq` and `wk`, both tables (8 cells) | 1 | 1 | irrelevant (zero gradient) | Extraction, a consequence of #1: R1 states fixed betas for every row (and, in prose, that the query/key optimizer settings are irrelevant); R3 states fixed betas only for the active tensors and calls the query/key settings immaterial. No answer scales β for any parameter. |

Every other cell (every init, multiplier, update assignment, the remaining learning rates, ε, weight decays and β) agrees
after conversion. R1 and R3 agree with each other on every cell except those of #2.

**Context (not cells).** R1 and R3 both state that Table 1's stipulated spread cannot hold at an actual eigenbasis refresh
with zero-initialised statistics and a fixed number of rank-one steps (after t steps a refreshed basis puts the current
gradient on at most t coordinates per side, exactly one at step 1), give Table 1 conditional on the stipulation, and say that
under Table 1's hidden-matrix learning rates the actual first-step updates would be too small by n^-1/2 in the blocks (R3: and
by n^-1/4 at the embedding and readout). Both say the transfer criterion leaves ε and λ partly free: their ε is set to the
active rotated-entry scale and their λ preserves the tuned per-step shrink ηλ. R3 adds that an ε of the order of the
gradient's Frobenius norm gives the Table 2 learning-rate powers under either law. R2 makes no comment on the stipulations.
The question states both laws as inputs; these remarks are recorded, not scored.

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 (SOAP, spread) | update | 12 | 0 | 0 |
| Table 1 (SOAP, spread) | init std σ | 12 | 0 | 0 |
| Table 1 (SOAP, spread) | forward multiplier μ | 12 | 0 | 0 |
| Table 1 (SOAP, spread) | learning rate η | 10 | 2 | 0 |
| Table 1 (SOAP, spread) | ε | 10 | 2 | 0 |
| Table 1 (SOAP, spread) | weight decay λ | 10 | 2 | 0 |
| Table 1 (SOAP, spread) | 1-β1 | 10 | 2 | 0 |
| Table 1 (SOAP, spread) | 1-β2 | 10 | 2 | 0 |
| Table 2 (SOAP, concentrated) | update | 12 | 0 | 0 |
| Table 2 (SOAP, concentrated) | init std σ | 12 | 0 | 0 |
| Table 2 (SOAP, concentrated) | forward multiplier μ | 12 | 0 | 0 |
| Table 2 (SOAP, concentrated) | learning rate η | 10 | 2 | 0 |
| Table 2 (SOAP, concentrated) | ε | 10 | 2 | 0 |
| Table 2 (SOAP, concentrated) | weight decay λ | 10 | 2 | 0 |
| Table 2 (SOAP, concentrated) | 1-β1 | 10 | 2 | 0 |
| Table 2 (SOAP, concentrated) | 1-β2 | 10 | 2 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Table 1 (SOAP, spread) | `blocks.*.mixer.wq.weight` | learning rate η | irrelevant (zero gradient) | n^-1/2 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wk.weight` | learning rate η | irrelevant (zero gradient) | n^-1/2 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wq.weight` | ε | irrelevant (zero gradient) | n^-1/2 L^-1 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wk.weight` | ε | irrelevant (zero gradient) | n^-1/2 L^-1 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wq.weight` | weight decay λ | irrelevant (zero gradient) | n^1/2 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wk.weight` | weight decay λ | irrelevant (zero gradient) | n^1/2 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wq.weight` | 1-β1 | 1 | 1 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wk.weight` | 1-β1 | 1 | 1 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wq.weight` | 1-β2 | 1 | 1 | irrelevant (zero gradient) |
| Table 1 (SOAP, spread) | `blocks.*.mixer.wk.weight` | 1-β2 | 1 | 1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wq.weight` | learning rate η | irrelevant (zero gradient) | 1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wk.weight` | learning rate η | irrelevant (zero gradient) | 1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wq.weight` | ε | irrelevant (zero gradient) | L^-1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wk.weight` | ε | irrelevant (zero gradient) | L^-1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wq.weight` | weight decay λ | irrelevant (zero gradient) | 1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wk.weight` | weight decay λ | irrelevant (zero gradient) | 1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wq.weight` | 1-β1 | 1 | 1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wk.weight` | 1-β1 | 1 | 1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wq.weight` | 1-β2 | 1 | 1 | irrelevant (zero gradient) |
| Table 2 (SOAP, concentrated) | `blocks.*.mixer.wk.weight` | 1-β2 | 1 | 1 | irrelevant (zero gradient) |

## Full canonical cell tables

### Table 1 (SOAP, spread): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | SOAP | SOAP | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | SOAP | SOAP | SOAP | AGREE |

### Table 1 (SOAP, spread): init std σ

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

### Table 1 (SOAP, spread): forward multiplier μ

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

### Table 1 (SOAP, spread): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^1/4 | n^1/4 | n^1/4 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | irrelevant (zero gradient) | n^-1/2 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | irrelevant (zero gradient) | n^-1/2 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-3/4 | n^-3/4 | n^-3/4 | AGREE |

### Table 1 (SOAP, spread): ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-3/4 | n^-3/4 | n^-3/4 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | irrelevant (zero gradient) | n^-1/2 L^-1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | irrelevant (zero gradient) | n^-1/2 L^-1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n^1/4 | n^1/4 | n^1/4 | AGREE |

### Table 1 (SOAP, spread): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1/4 | n^-1/4 | n^-1/4 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | irrelevant (zero gradient) | n^1/2 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | irrelevant (zero gradient) | n^1/2 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^1/2 L | n^1/2 L | n^1/2 L | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^1/2 L | n^1/2 L | n^1/2 L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^3/4 | n^3/4 | n^3/4 | AGREE |

### Table 1 (SOAP, spread): 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | 1 | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (SOAP, spread): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | 1 | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (SOAP, concentrated): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | SOAP | SOAP | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | SOAP | SOAP | SOAP | AGREE |

### Table 2 (SOAP, concentrated): init std σ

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

### Table 2 (SOAP, concentrated): forward multiplier μ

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

### Table 2 (SOAP, concentrated): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | irrelevant (zero gradient) | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | irrelevant (zero gradient) | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |

### Table 2 (SOAP, concentrated): ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | irrelevant (zero gradient) | L^-1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | irrelevant (zero gradient) | L^-1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |

### Table 2 (SOAP, concentrated): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | irrelevant (zero gradient) | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | irrelevant (zero gradient) | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | L | L | L | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | L | L | L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |

### Table 2 (SOAP, concentrated): 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | 1 | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (SOAP, concentrated): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wk.weight` | 1 | 1 | irrelevant (zero gradient) | DIFF |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |
