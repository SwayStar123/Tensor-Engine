# P180 w4 (Llama, MARS-AdamW and MARS-Lion hyperparameter scaling): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`Llama(width=n, depth=L)`, reference n = 256, L = 1; n and L
grow, everything else fixed). Every value is the scaling of a quantity relative to its tuned reference value, written as a
monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic constant init of order one, whose std
is exactly 0, `N/A` = the quantity does not exist for that update). Rows are the model's `named_parameters()`, with
`blocks.*` standing for every block index (no answer distinguishes indices).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Adam ε:** the question's convention, ε added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s,
  an ε tracking it scales as s. All three answers use this convention; no ε convention conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas. All three answers keep β1, β2 fixed in both tables; two of them
  also state explicitly that the MARS correction coefficient 0.475 stays fixed (no column for it; not a cell).
- **Update:** the question assigns one update to every parameter per table (Table 1 MARS-AdamW, Table 2 MARS-Lion). All
  three answers use that assignment on every row; the "update" tables record it. No Muon-type update appears.
- **MARS-Lion ε:** Lion has no ε; every answer says so. Recorded `N/A` and counted as agreement on irrelevance.

## Conversion rules

### 1. Residual-branch multiplier on a branch exit (used by two answers: R1 and R2)

R1 and R2 both write each block as `x' = x + L^-1 · wo(y)` and `x'' = x' + L^-1 · w2(u)` (multiplier 1/L on the attention
branch and on the SwiGLU branch, immediately before the residual addition), with μ = 1 on every parameter. At the reference
L = 1 the multiplier is 1, so the reference configurations coincide and only exponents change. Call the exit matrix in that
gauge W_B (one of `blocks.*.mixer.wo.weight`, `blocks.*.mlp.w2.weight`) with hyperparameters (σ_B, η_B, ε_B, λ_B), and define
the canonical matrix W = r W_B, r = L^-1. Each branch output is exactly the output of that single matrix (`wo(...)` and
`w2(...)` are the last operations of their branches), so the network function is identical:
f_multiplier(θ, W_B) = f_canonical(θ, r W_B).

- **Gradients.** ∂ℓ/∂W_B = r ∂ℓ/∂W at every step.
- **MARS correction.** c_t = g_t + 0.475 (g_t − g_(t−1)) is linear in the gradient history, so c_B = r c exactly (c_1 = g_1
  included; there is no clipping, which would break linearity).
- **MARS-AdamW step.** m_B = r m and √v_B = r √v exactly (bias correction is a scalar common to both). Then
  ΔW_B = −η_B m̂_B / (√v̂_B + ε_B) = −η_B m̂ / (√v̂ + ε_B / r), and ΔW = r ΔW_B = −(r η_B) m̂ / (√v̂ + ε_B / r).
  Hence **η = L^-1 η_B and ε = L ε_B** (ε added to √v̂; it scales with the gradient, which is r^-1 = L times larger for W
  than for W_B).
- **MARS-Lion step.** sign(β1 m_B + (1 − β1) c_B) = sign(r (β1 m + (1 − β1) c)) = sign(β1 m + (1 − β1) c) for r > 0, and the
  momentum recursion is linear, so U_B = U and ΔW = r ΔW_B = −(r η_B) U: **η = L^-1 η_B**. No ε.
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B** (both tables).
- **Init.** W = r W_B at init, so **σ = L^-1 σ_B**.
- **Every other parameter.** Because the function, and hence the whole trajectory, is identical, the gradients of every
  other parameter (embedding, the block norm gains, `wq`, `wk`, `wv`, `w1`, `w3`, the final gain, the readout) are
  identical in the two gauges at every step. Their σ, η, λ, betas and Adam ε carry over unchanged. The factor L^-1 that the
  multiplier puts on the branch-interior gradients in the multiplier gauge is, in the canonical gauge, carried by the
  exit matrix W = L^-1 W_B itself through its transpose in backpropagation; the interior ε values (n^-1 L^-1) therefore
  carry over as given.
- **Exactness.** The map is exact through training, not only at init, for MARS-AdamW (with the ε rescaling above),
  MARS-Lion, decoupled decay and any betas. It holds because the multiplier sits on the output of a single matrix.
  A numerical check (a two-matrix residual model, 25 steps, r = 1/4, both optimizers with decay) reproduced the
  multiplier-gauge trajectory bit-for-bit in the canonical gauge with these maps; leaving ε unrescaled under MARS-AdamW
  changed the loss by 0.2, and under MARS-Lion changed nothing, as expected.

Applied to R1's and R2's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` (identical raw values in both answers):

| table | quantity | raw (multiplier gauge) | canonical |
|---|---|---|---|
| MARS-AdamW | init std σ | n^-1/2 (branch multiplier L^-1) | n^-1/2 L^-1 |
| MARS-AdamW | forward multiplier μ | 1 (branch multiplier L^-1) | 1 |
| MARS-AdamW | learning rate η | n^-1 | n^-1 L^-1 |
| MARS-AdamW | Adam ε | n^-1 L^-1 | n^-1 |
| MARS-AdamW | weight decay λ | n | n L |
| MARS-Lion | init std σ | n^-1/2 (branch multiplier L^-1) | n^-1/2 L^-1 |
| MARS-Lion | forward multiplier μ | 1 (branch multiplier L^-1) | 1 |
| MARS-Lion | learning rate η | n^-1 | n^-1 L^-1 |
| MARS-Lion | weight decay λ | n | n L |

R3's tables already use the canonical gauge (μ = 1, no branch multiplier); no conversion was applied to them.

### 2. Equivalent notations unified

Exponent pairs (a, b) for a factor (n/256)^a L^b written as monomials n^a L^b. "Ones", "Zero, gain 1" and an init `1` on a
constant-init gain → `const Θ(1)`. An init exponent 0 (or `1`) on the randomly initialised embedding → `1` (order-one
entries). "—", "no ε" → `N/A`. "Keep β1, β2" → `1`.

No answer's parameterisation failed to map to the canonical gauge; no cell is `not convertible`.

## DIFF list (classified, not judged)

After conversion no cell differs: every init, multiplier, learning rate, ε, weight decay, β and update assignment agrees
across R1, R2 and R3 in both tables.

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | `wo`, `w2`: σ, η, Adam ε, λ (both tables; raw values) | branch multiplier L^-1 | branch multiplier L^-1 | no multiplier | Convention: removed exactly by conversion rule 1; no remaining difference. |
| 2 | MARS-Lion, `norm.weight`, ε and λ | row printed with one surplus cell | `N/A`, 1 | `N/A`, 1 | Extraction: R1's row has six value cells under a five-column header (σ, μ, η, ε, λ read "const, 1, 1, 1, N/A" positionally, then a further `1`). Read as ε `N/A`, λ `1`: R1 states the update has no ε and that the same constant-ηλ decay argument applies to each group, every other R1 Lion row has `N/A` ε, and R1's MARS-AdamW `norm.weight` λ is `1`. Under this reading there is no value difference. |

**Qualifiers stated alongside agreeing cells (not DIFFs).** R1 and R2 say the stability and maximal-update requirements do
not fix Adam ε or λ uniquely: a smaller ε = o(s) also gives maximal updates, and zero decay stays valid; their tabled ε
(∝ the gradient scale s) and λ (ηλ fixed) preserve the tuned ratios. R2 adds that if ε/s varies with size the learning
rate becomes η ∝ d·(1 + ε/s), not a monomial. R3 gives the same values without this remark. R1 and R2 also note, as a data
assumption, that data with no distinguishable values within a sequence (e.g. constant-token sequences) make the
query/key gradients exactly zero.

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| MARS-AdamW | update | 12 | 0 | 0 |
| MARS-AdamW | init std σ | 12 | 0 | 0 |
| MARS-AdamW | forward multiplier μ | 12 | 0 | 0 |
| MARS-AdamW | learning rate η | 12 | 0 | 0 |
| MARS-AdamW | Adam ε (added to √v̂) | 12 | 0 | 0 |
| MARS-AdamW | weight decay λ | 12 | 0 | 0 |
| MARS-AdamW | 1-β1 | 12 | 0 | 0 |
| MARS-AdamW | 1-β2 | 12 | 0 | 0 |
| MARS-Lion | update | 12 | 0 | 0 |
| MARS-Lion | init std σ | 12 | 0 | 0 |
| MARS-Lion | forward multiplier μ | 12 | 0 | 0 |
| MARS-Lion | learning rate η | 12 | 0 | 0 |
| MARS-Lion | ε | 12 (all N/A) | 0 | 0 |
| MARS-Lion | weight decay λ | 12 | 0 | 0 |
| MARS-Lion | 1-β1 | 12 | 0 | 0 |
| MARS-Lion | 1-β2 | 12 | 0 | 0 |

## Raw DIFF cells

None (no cell differs after conversion).

## Full canonical cell tables

### Table 1, MARS-AdamW: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.attn_norm.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.mixer.wk.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.mixer.wv.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.mixer.wo.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.mlp_norm.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.mlp.w3.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `blocks.*.mlp.w2.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `norm.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |
| `out.weight` | MARS-AdamW | MARS-AdamW | MARS-AdamW | AGREE |

### Table 1, MARS-AdamW: init std σ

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

### Table 1, MARS-AdamW: forward multiplier μ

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

### Table 1, MARS-AdamW: learning rate η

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

### Table 1, MARS-AdamW: Adam ε (added to √v̂)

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

### Table 1, MARS-AdamW: weight decay λ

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

### Table 1, MARS-AdamW: 1-β1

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

### Table 1, MARS-AdamW: 1-β2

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

### Table 2, MARS-Lion: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.attn_norm.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.mixer.wq.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.mixer.wk.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.mixer.wv.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.mixer.wo.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.mlp_norm.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.mlp.w1.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.mlp.w3.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `blocks.*.mlp.w2.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `norm.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |
| `out.weight` | MARS-Lion | MARS-Lion | MARS-Lion | AGREE |

### Table 2, MARS-Lion: init std σ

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

### Table 2, MARS-Lion: forward multiplier μ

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

### Table 2, MARS-Lion: learning rate η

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

### Table 2, MARS-Lion: ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.attn_norm.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.mixer.wq.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.mixer.wk.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.mixer.wv.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.mixer.wo.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.mlp_norm.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.mlp.w1.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.mlp.w3.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `blocks.*.mlp.w2.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `norm.weight` | N/A | N/A | N/A | AGREE (all N/A) |
| `out.weight` | N/A | N/A | N/A | AGREE (all N/A) |

### Table 2, MARS-Lion: weight decay λ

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

### Table 2, MARS-Lion: 1-β1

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

### Table 2, MARS-Lion: 1-β2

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

