# P180 w4 (Llama, SOAP on matrices, AdamW on gains): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`Llama(width=n, depth=L)`, reference n = 256, L = 1; batch, sequence
length, steps, vocabulary and data fixed). Every value is the scaling of a quantity relative to its tuned reference value,
written as a monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic constant init of order
one, whose std is exactly 0). Rows are the model's `named_parameters()`; `blocks.*` stands for every block index (no
answer distinguishes indices).

The question defines one optimizer configuration, so there is one table (Table 1): SOAP on every 2-D weight (every
`nn.Linear` weight, `tok.weight`, `out.weight`) and AdamW on the RMSNorm gains (`attn_norm`, `mlp_norm`, `norm`). An
"update" column records which update each answer applied to each row.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **SOAP ε:** the question's convention, added to √V̂ in the rotated basis,
  `U = Q_L [(Q_Lᵀ M̂ Q_R) / (√V̂ + ε)] Q_Rᵀ`. If the rotated gradient entries have scale s, an ε tracking them scales as s.
- **Adam ε (gains):** the question's convention, `m̂ / (√v̂ + ε)`; an ε tracking a gradient-entry scale s scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed per tensor (λ exponent =
  −(η exponent)), so no λ convention conversion was needed.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas. The SOAP Gram-matrix coefficient is the question's β2 and is
  covered by the 1 − β2 column. All three answers keep every β fixed.
- **Init σ:** std exponent relative to the reference. The source's `nn.Linear` default is std ∝ fan_in^-1/2 and
  `nn.Embedding` is N(0, 1). Where an answer says the source init must change (`out.weight` in all three; the two
  branch-exit matrices in two answers), the cell is the answer's corrected std.

## Conversion rules

### 1. Residual-branch multiplier on a branch exit (used by one answer: R3)

R3 writes each block as `x ← x + L^-1 · wo(y)` and `x ← x + L^-1 · w2(h)` (μ = 1 on every parameter, the 1/L applied to
each branch output immediately before the addition), with stored matrices W_B and hyperparameters (σ_B, η_B, ε_B, λ_B).
Each multiplier sits on the output of a single matrix (`mixer.wo.weight`, `mlp.w2.weight`). Define the canonical matrix
W = L^-1 W_B. The network function is identical, f_R3(θ, W_B) = f_canonical(θ, L^-1 W_B), and at L = 1 both are the
source.

- **Gradients.** G_B = ∂ℓ/∂W_B = L^-1 G with G = ∂ℓ/∂W, exactly at every step.
- **SOAP statistics.** The Gram accumulators scale as L_B = L^-2 L_stat and R_B = L^-2 R_stat. A positive scalar factor and
  the added εI move no eigenvector, so Q_L and Q_R are the same in both gauges (for a repeated eigenvalue, e.g. a null
  space, any orthonormal basis of the eigenspace is admissible, and the admissible set is the same in both gauges).
  Then M_B = L^-1 M, the rotated gradient G'_B = L^-1 G', and V_B = L^-2 V entrywise (V is accumulated in the same
  coordinates in both gauges; bias corrections are common scalars).
- **SOAP step.** U_B = Q_L [(L^-1 Q_Lᵀ M̂ Q_R) / (L^-1 √V̂ + ε_B)] Q_Rᵀ = Q_L [(Q_Lᵀ M̂ Q_R) / (√V̂ + L ε_B)] Q_Rᵀ, the
  canonical U with ε = L ε_B. Hence ΔW = L^-1 ΔW_B gives **η = L^-1 η_B, ε = L ε_B**.
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.
- **Init.** **σ = L^-1 σ_B**; μ becomes 1.
- **Everything else.** The function, and therefore the whole trajectory, is identical, so the gradients of every other
  parameter (branch-input projections, RMSNorm gains, embedding, readout) are identical in the two gauges at every step,
  and their hyperparameters, the gains' Adam ε included, carry over unchanged. The L^-1 that R3's multiplier puts on the
  branch-interior cotangent is, in the canonical gauge, carried by the stored exit matrix W = L^-1 W_B; R3's interior ε
  values (L^-1 on the input projections, n^-1 L^-1 on the block gains) already contain it.
- **Exactness.** Exact through training for SOAP as the question defines it (refresh schedule, V kept in its accumulated
  coordinates, bias correction, any betas), for AdamW and for decoupled decay, with the ε rescaling above. A numerical
  check of the SOAP map (square full-rank toy matrix, 27 steps across three basis refreshes, scale factor 1/4)
  reproduces W = L^-1 W_B to 9e-16 on entries of order 0.4. With a rank-deficient Gram matrix the eigen-solver's choice
  inside the null space is set by roundoff, so two runs can differ by that choice; this is a property of SOAP, not of the
  gauge, since the admissible bases are the same in both.

Applied to R3's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`: raw (σ n^-1/2, μ 1 with branch multiplier L^-1,
η 1, ε L^-1, λ 1) → canonical (**σ n^-1/2 L^-1, μ 1, η L^-1, ε 1, λ L**). Nothing else in R3's table changes.

R1 states the same equivalence in the reverse direction (with 1/L on the branch outputs: σ and η × L, ε and λ ÷ L for the
two exit matrices); it matches the rule above. R1's table already uses the canonical gauge, so no conversion was applied.

### 2. ε convention

All three answers report SOAP's ε added to √V̂ in the rotated basis and Adam's ε added to √v̂, the question's convention.
No ε conversion was applied. (R1 describes its SOAP ε as tracking the gradient's Frobenius-norm scale, R3 as tracking the
leading gradient singular value; for the gains both track the per-coordinate gradient scale.)

### 3. Equivalent notations unified

Exponent pairs (a, b) on (n/256)^a L^b written as monomials `n^a L^b`; `n^(1/2)` → `n^1/2`; `L^-1 n^-1` → `n^-1 L^-1`;
"gain initialized to 1" (with or without "zero", meaning zero std) and init `1` on a constant-init gain → `const Θ(1)`;
init `1` or (0, 0) on the randomly drawn embedding → `1` (order-one entries, no scaling); "keep β1, β2" / exponents (0, 0)
→ `1`; per-block rows given for block 0 only or with `*` → `blocks.*`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | SOAP ε of `blocks.*.mixer.wk.weight` and `blocks.*.mixer.wv.weight` (2 cells) | L^-1 | n^-1/2 L^-1 | L^-1 | Substantive: the n-scaling of the rotated-basis gradient entries of the key and value projections, whose output fan is n/4 (`kv_heads · 64`). R1 and R3 set ε at the gradient's Frobenius-norm scale (R1) or leading-singular-value scale (R3), Θ(1/L) for every branch-input projection, with the gradient rank bounded by the fixed 256 tokens per step (R1's reason for wk: each key serves a fixed number of query heads, so the sharing contributes a constant factor). R2 gives no per-row reason; its assumption list reads the gradient's rank as min(tokens per step, fan_out, fan_in) with the Frobenius norm spread evenly over that many singular values. For n ≤ 1024 the key/value output fan n/4 is below the 256 tokens per step, so that count grows with n for these two matrices; for every other matrix it is 256 over the same range. |

Every other cell, including every update assignment, init, multiplier, learning rate, weight decay and β, and the ε of
every other row, agrees after conversion. R1 and R3 agree with each other on every cell.

Recorded for every answer alike (not cells): R1 and R3 both present their ε as one point of a sufficient family (any
ε ≳ S with η ∝ η_table·(1 + ε/S), S the gradient scale), say that an ε well below S leaves the dynamics after step 1
undetermined, and say decoupled decay may also be weaker or zero; their tables use ε ∝ S and fixed ηλ. R3 adds that init
stability alone would admit a branch scale L^-1/2; its table uses L^-1. R2 gives single monomials and states no family.

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 | update | 12 | 0 | 0 |
| Table 1 | init std σ | 12 | 0 | 0 |
| Table 1 | forward multiplier μ | 12 | 0 | 0 |
| Table 1 | learning rate η | 12 | 0 | 0 |
| Table 1 | ε (SOAP: added to √V̂ rotated; gains: Adam, added to √v̂) | 10 | 2 | 0 |
| Table 1 | weight decay λ | 12 | 0 | 0 |
| Table 1 | 1-β1 | 12 | 0 | 0 |
| Table 1 | 1-β2 | 12 | 0 | 0 |

The update column counts R2's gain rows as AGREE: R2's table heading names only SOAP and it states no per-row update; its
gain rows carry lr `1` and an ε at the per-coordinate gradient scale (`n^-1 L^-1`, `n^-1`), equal to R1's and R3's AdamW
gains, and are read as the question's assignment (cells marked "inferred").

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Table 1 | `blocks.*.mixer.wk.weight` | ε (SOAP: added to √V̂ rotated; gains: Adam, added to √v̂) | L^-1 | n^-1/2 L^-1 | L^-1 |
| Table 1 | `blocks.*.mixer.wv.weight` | ε (SOAP: added to √V̂ rotated; gains: Adam, added to √v̂) | L^-1 | n^-1/2 L^-1 | L^-1 |

## Full canonical cell tables

### Table 1: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW (inferred, see note) | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | AdamW (inferred, see note) | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | SOAP | SOAP | AGREE |
| `norm.weight` | AdamW | AdamW (inferred, see note) | AdamW | AGREE |
| `out.weight` | SOAP | SOAP | SOAP | AGREE |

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
| `tok.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |

### Table 1: ε (SOAP: added to √V̂ rotated; gains: Adam, added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | L^-1 | n^-1/2 L^-1 | L^-1 | DIFF |
| `blocks.*.mixer.wv.weight` | L^-1 | n^-1/2 L^-1 | L^-1 | DIFF |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |

### Table 1: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | L | L | L | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | L | L | L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |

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

