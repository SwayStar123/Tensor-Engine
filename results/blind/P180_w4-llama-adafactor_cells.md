# P180 w4 (Llama, Adafactor): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`Llama(width=n, depth=L)`, reference n = 256, L = 1; Table 1 =
Adafactor with an unfactored second moment, momentum and update clipping; Table 2 = Adafactor with a factored second
moment and momentum, no clipping; every parameter on the table's update). Every value is the scaling of a quantity
relative to its tuned base value, written as a monomial in n and L (`1` = no scaling, `const Θ(1)` = deterministic
order-one init, whose std is exactly 0). Rows are the model's `named_parameters()`; `blocks.*` = every block index
(no answer distinguishes indices).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **ε:** the question's ε1, added to G² entrywise before the second moment is formed (in the factored variant, before the
  row and column sums). If a parameter's gradient entries have scale s, an ε1 tracking them scales as s². All three
  answers report ε1 in these units (each states or shows that ε1 tracks the squared gradient: e.g. ε1 = 1 for
  `out.weight`, whose gradient entries are O(1)), so no ε convention conversion was needed.
- **Weight decay:** decoupled, `W ← W − ηλ W − η U`. All three keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed. All three keep β1 = 0.9, β2 = 0.95 fixed for every tensor; none
  introduces another momentum coefficient.
- **Update:** each answer gives both tables with every parameter on that table's update, as the question assigns.
- No Muon-type update appears in this question; there is no normaliser ε.

## Conversion rules

### 1. Residual-branch multiplier on a branch exit (used by two answers: R2 and R3)

R2 and R3 write each residual addition as `x ← x + L^-1 · F(x)`, with F the attention branch `mixer(attn_norm(x))` and
the SwiGLU branch `mlp(mlp_norm(x))`, applied to the branch output immediately before the addition, with μ = 1 on every
parameter. In the source both branch outputs are the output of a single bias-free matrix: `mixer` returns `wo(y)` and
`mlp` returns `w2(h)`. So `x + L^-1 wo(y) = x + (L^-1 W_o^B) y`, and likewise for `w2`. Define the canonical matrices
W = L^-1 W^B for `wo` and `w2`. The network function is identical: f_answer(θ, W^B) = f_canonical(θ, L^-1 W^B).

- **Gradients.** ∂ℓ/∂W^B = L^-1 ∂ℓ/∂W, so G^B = L^-1 G exactly at every step (same trajectory, see below).
- **Table 1 (unfactored, clipped).** M^B = L^-1 M. V^B = β2 V^B + (1 − β2)(L^-2 G² + ε1^B) = L^-2 · [β2 V + (1 − β2)(G² +
  L² ε1^B)]: so V^B = L^-2 V with canonical ε1 = L² ε1^B. Bias correction is a scalar common to both. Hence Q^B =
  M̂^B / √V̂^B = Q, RMS(Q^B) = RMS(Q), so the clipping divisor max(1, RMS(Q)) and U^B = U are identical.
- **Table 2 (factored, unclipped).** S^B = G^B² + ε1^B = L^-2 (G² + L² ε1^B) = L^-2 S, so r^B = L^-2 r, c^B = L^-2 c,
  Σr^B = L^-2 Σr, and V^B = r^B c^Bᵀ / Σr^B = L^-2 V with canonical ε1 = L² ε1^B. Hence U^B = U.
- **Step and decay.** W^B ← W^B − η^B λ^B W^B − η^B U maps to W ← W − η^B λ^B W − (L^-1 η^B) U: **η = L^-1 η^B, ηλ =
  η^B λ^B so λ = L λ^B, ε1 = L² ε1^B, σ = L^-1 σ^B**.
- **Everything else.** The function, and therefore the whole trajectory, is identical, so the gradient of every other
  parameter (branch interiors, the block RMSNorm gains, the embedding, the final norm, the readout) is identical in the two
  gauges at every step; their hyperparameters, ε1 included, carry over unchanged. The L^-1 that the branch multiplier puts on
  the branch-interior gradients in R2's and R3's gauge is, in the canonical gauge, carried by the exit matrix's own scale
  W = L^-1 W^B; their interior ε1 (n^-2 L^-2) already contains it.
- **Exactness.** Exact through training for both Adafactor variants, with or without clipping, any betas and any
  decoupled decay, because the multiplier sits on the output of a single matrix. Checked numerically on the source model
  (n = 256, L = 3, reduced vocabulary, float64, 4 steps of each variant): canonical vs multiplier gauge with the mapped
  hyperparameters agree to 2·10^-13 relative (unfactored, clipped) and 2·10^-15 (factored); the ε1 map matters (a wrong
  ε1 map gave a 30% mismatch under the near-sign early updates).

Applied to R2's and R3's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` in both tables: raw (σ n^-1/2,
branch multiplier L^-1, η n^-1, ε1 n^-2 L^-2, λ n) → canonical (μ 1, **σ n^-1/2 L^-1, η n^-1 L^-1, ε1 n^-2, λ n L**). No
other row of either answer changed. R1's tables already use the canonical gauge; no conversion was applied.

### 2. Equivalent notations unified

Exponent pairs (p_n, p_L) written as monomials; an RMSNorm gain reported as "zero std, gain starts / initialised at 1" or
as an init of `1` → `const Θ(1)`; the embedding's order-one random init (source default N(0, 1)) reported as (0, 0) or `1`
→ `1`; "β1, β2 fixed" → `1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

None. After conversion the three answers agree on every cell of both tables, including every init, multiplier,
learning rate, ε1, weight decay, β and update assignment.

Qualifications attached to agreeing cells (not DIFFs):

- R2 and R3 present the ε1 and λ columns as the choice that preserves the tuned relative floor (ε1 / s²) and the
  per-step shrink ηλ, and say stability alone does not force them; R3 adds that a smaller positive floor is also
  compatible, and that a floor chosen independently would call for η ∝ a √(1 + ε1/s²) (a = n^-1 for a dense
  projection, 1 for the embedding or a gain). R2 and R3 note that zero decay stays zero (exponent irrelevant).
- R1 lists, among its assumptions, that update clipping changes no exponent (Table 1) and that the factored second
  moment tracks G² entrywise (Table 2); R2 and R3 make the same two points in prose (factoring and clipping change
  constants, not exponents).
- R2 and R3 note that the rules assume the data excite each feature (e.g. a sequence of one repeated token gives Q / K
  zero gradient; unseen embedding rows get no gradient).

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 | update | 12 | 0 | 0 |
| Table 1 | init std σ | 12 | 0 | 0 |
| Table 1 | forward multiplier μ | 12 | 0 | 0 |
| Table 1 | learning rate η | 12 | 0 | 0 |
| Table 1 | ε1 (added to G²) | 12 | 0 | 0 |
| Table 1 | weight decay λ | 12 | 0 | 0 |
| Table 1 | 1-β1 | 12 | 0 | 0 |
| Table 1 | 1-β2 | 12 | 0 | 0 |
| Table 2 | update | 12 | 0 | 0 |
| Table 2 | init std σ | 12 | 0 | 0 |
| Table 2 | forward multiplier μ | 12 | 0 | 0 |
| Table 2 | learning rate η | 12 | 0 | 0 |
| Table 2 | ε1 (added to G²) | 12 | 0 | 0 |
| Table 2 | weight decay λ | 12 | 0 | 0 |
| Table 2 | 1-β1 | 12 | 0 | 0 |
| Table 2 | 1-β2 | 12 | 0 | 0 |

## Raw DIFF cells

None.

## Full canonical cell tables

Relative to the source's default init (nn.Linear std ∝ fan_in^-1/2, nn.Embedding N(0, 1), RMSNorm gains 1), the
canonical init changes `wo` and `w2` (default ÷ L) and `out.weight` (std ∝ n^-1 instead of n^-1/2); every other init is
the source default.

### Table 1: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.attn_norm.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.mixer.wq.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.mixer.wk.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.mixer.wv.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.mixer.wo.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.mlp_norm.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.mlp.w1.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.mlp.w3.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `blocks.*.mlp.w2.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `norm.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |
| `out.weight` | unfactored, clipped | unfactored, clipped | unfactored, clipped | AGREE |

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

### Table 1: ε1 (added to G²)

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

### Table 1: weight decay λ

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

### Table 2: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.attn_norm.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.mixer.wq.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.mixer.wk.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.mixer.wv.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.mixer.wo.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.mlp_norm.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.mlp.w1.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.mlp.w3.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `blocks.*.mlp.w2.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `norm.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |
| `out.weight` | factored, unclipped | factored, unclipped | factored, unclipped | AGREE |

### Table 2: init std σ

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

### Table 2: forward multiplier μ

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

### Table 2: learning rate η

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

### Table 2: ε1 (added to G²)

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

### Table 2: weight decay λ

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

### Table 2: 1-β1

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

### Table 2: 1-β2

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
