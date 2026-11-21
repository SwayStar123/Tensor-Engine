# P180 w4-llama-ngpt (Llama, AdamW on the hypersphere): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (n = 256, L = 1),
written as a monomial in n (width) and L (number of blocks): `1` = no scaling, `const Θ(1)` = deterministic order-one init
(the RMSNorm gains' ones, std exactly 0), `N/A (no decay)` = the question gives this weight no weight decay (its fixed
norms replace it). Rows are the model's `named_parameters()`; `blocks.*` stands for every block index (no answer
distinguishes an index). There is one table, the question's only optimizer (Table 1).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s,
  ε tracking it scales as s. All three answers use this convention; no ε convention conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`, only on the three RMSNorm gain rows (the question's assignment).
- **Update (column "update"):** the question's assignment. `Adam + row renorm` = raw Adam step, then every row of length n
  rescaled to its init norm (`tok.weight`, `wq`, `wk`, `wv`, `w1`, `w3`, `out.weight`); `Adam + column renorm` = the same with
  the columns of length n (`wo`, `w2`); `AdamW, decoupled decay` = the RMSNorm gains, no rescaling.
- **σ on a fixed-norm weight** is its init std, which sets the norm it is held at.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas. No other momentum coefficient exists.

## Conversion rules

### 1. Branch-exit multiplier on `wo` and `w2` (used by two answers: R1 and R2)

R1 and R2 each write `x ← x + L^-1 · mixer(attn_norm(x))` and `x ← x + L^-1 · mlp(mlp_norm(x))`, with μ = 1 on every
parameter and their tables in that gauge. In the source, `mixer(...)` returns `self.wo(·)` and `mlp(...)` returns `self.w2(·)`,
both bias-free linear maps, so the multiplier r = L^-1 sits on the output of a single matrix W_B (W_B = `wo` or `w2`), with
that answer's hyperparameters (σ_B, η_B, ε_B). Define the canonical matrix W = r W_B. The network function is identical:
f_R(θ, W_B) = f_canonical(θ, r W_B).

- **Gradients.** ∂ℓ/∂W_B = r ∂ℓ/∂W at every step, so Adam's moments satisfy m_B = r m and v_B = r² v exactly (bias correction
  is a scalar common to both, any β1, β2).
- **Adam step.** U_B = m̂_B / (√v̂_B + ε_B) = m̂ / (√v̂ + ε_B / r). The raw step W_B ← W_B − η_B U_B maps to
  W ← W − (r η_B) m̂ / (√v̂ + ε_B / r): **η = r η_B, ε = ε_B / r** (ε added to √v̂).
- **Column renorm.** The rescaling sends each length-n column w_j to c_j w_j / ‖w_j‖ with c_j its init norm. It is positively
  homogeneous: the canonical columns are r times the R-gauge columns, and so are their init norms (r c_j), so
  rescaling commutes with W = r W_B. The map is exact through the whole run, renorm included.
- **Init.** σ = r σ_B (this also sets the canonical fixed column norms, r times the R-gauge ones).
- **Decay.** None on these weights (question); nothing to convert.
- **Everything else.** The function, and therefore the whole trajectory, is identical, so every other parameter's
  gradients are identical in the two gauges at every step. Their hyperparameters, ε included, carry over unchanged. The
  factor r that the multiplier puts on the branch-interior adjoint (and on the block gains' gradients) in the R gauge is,
  in the canonical gauge, the factor carried by the exit matrix W = r W_B itself; R1's and R2's interior ε (n^-1 L^-1)
  already contain it.
- **Reference point.** At L = 1 the multiplier is 1, so base values are unchanged; only exponents move.
- **Numerical check.** Six steps of bias-corrected Adam with column renorm on a small tanh regression, run once with the
  multiplier (r = 1/4) and once in the canonical gauge (η × r, ε / r, σ × r), give identical effective matrices (max
  absolute difference 0.0).

Applied with r = L^-1 to R1's and R2's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`: raw (σ n^-1/2, μ L^-1 on
the branch, η n^-1, ε n^-1 L^-1) → canonical (**σ n^-1/2 L^-1, μ 1, η n^-1 L^-1, ε n^-1**). In the canonical gauge the
source's default init of these two matrices is thus divided by L (both answers keep the source init in their own gauge).
No other row of R1 or R2 changes. R3's table is already in the canonical gauge (no multiplier); no conversion applied.

### 2. Equivalent notations unified

Exponent pairs (a, b) meaning "multiply the reference value by (n/256)^a L^b" → the monomial n^a L^b. "Deterministic ones",
"zero std, all ones" and an init `1` on a constant-init gain → `const Θ(1)`. An init `1` / (0,0) on `tok.weight` (a random
N(0,1) table in the source) → `1` (order-one entries). "Off", "0 fixed" and `-` for the fixed-norm weights' decay →
`N/A (no decay)`. "Fixed betas", (0,0) exponents for β1 and β2, and `1` in a 1 − β column → `1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

None. After conversion the three answers agree on every cell: update assignment, init, multiplier, learning rate, ε,
weight decay and both betas, for every parameter. Every answer used the question's update assignment (row renorm, column
renorm on `wo` and `w2`, plain AdamW with decay on the gains), so there is no scope DIFF either.

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 | update | 12 | 0 | 0 |
| Table 1 | init std σ | 12 | 0 | 0 |
| Table 1 | forward multiplier μ | 12 | 0 | 0 |
| Table 1 | learning rate η | 12 | 0 | 0 |
| Table 1 | Adam ε (added to √v̂) | 12 | 0 | 0 |
| Table 1 | weight decay λ | 12 | 0 | 0 |
| Table 1 | 1-β1 | 12 | 0 | 0 |
| Table 1 | 1-β2 | 12 | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| (none) | | | | | |

## Full canonical cell tables

### Table 1: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | Adam + row renorm | Adam + row renorm | Adam + row renorm | AGREE |
| `blocks.*.attn_norm.weight` | AdamW, decoupled decay | AdamW, decoupled decay | AdamW, decoupled decay | AGREE |
| `blocks.*.mixer.wq.weight` | Adam + row renorm | Adam + row renorm | Adam + row renorm | AGREE |
| `blocks.*.mixer.wk.weight` | Adam + row renorm | Adam + row renorm | Adam + row renorm | AGREE |
| `blocks.*.mixer.wv.weight` | Adam + row renorm | Adam + row renorm | Adam + row renorm | AGREE |
| `blocks.*.mixer.wo.weight` | Adam + column renorm | Adam + column renorm | Adam + column renorm | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW, decoupled decay | AdamW, decoupled decay | AdamW, decoupled decay | AGREE |
| `blocks.*.mlp.w1.weight` | Adam + row renorm | Adam + row renorm | Adam + row renorm | AGREE |
| `blocks.*.mlp.w3.weight` | Adam + row renorm | Adam + row renorm | Adam + row renorm | AGREE |
| `blocks.*.mlp.w2.weight` | Adam + column renorm | Adam + column renorm | Adam + column renorm | AGREE |
| `norm.weight` | AdamW, decoupled decay | AdamW, decoupled decay | AdamW, decoupled decay | AGREE |
| `out.weight` | Adam + row renorm | Adam + row renorm | Adam + row renorm | AGREE |

### Table 1: init std σ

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

### Table 1: forward multiplier μ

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

### Table 1: learning rate η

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

### Table 1: Adam ε (added to √v̂)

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

### Table 1: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |
| `blocks.*.mixer.wk.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |
| `blocks.*.mixer.wv.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |
| `blocks.*.mixer.wo.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |
| `blocks.*.mlp.w3.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |
| `blocks.*.mlp.w2.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | N/A (no decay) | N/A (no decay) | N/A (no decay) | AGREE |

### Table 1: 1-β1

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

### Table 1: 1-β2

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

