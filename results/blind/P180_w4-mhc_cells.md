# P180 w4-mhc (mHC language model, AdamW): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (n = 64, L = 1),
written as a monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` = the source's deterministic init held
at its value: 0.01 for the gates `alpha*`, 1 for the RMSNorm gains; its std is exactly 0). Rows are the
`named_parameters()` names; `blocks.*` stands for every block index (no answer distinguishes an index). The question has
one optimizer (AdamW on every parameter), so there is one table, with eight quantities.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier; the forward pass exactly as in the source,
  including its fixed constants (the Sinkhorn's 20 rounds and ε = 10⁻⁶, the RMSNorm ε).
- **Adam ε:** the question's convention, added to √v̂: U = m̂ / (√v̂ + ε). If a parameter's gradient entries have scale s,
  an ε tracking it scales as s. All three answers use this convention (R3 labels its column "outside the root"; R2 says
  the relevant scale for ε is √v̂, a gradient magnitude). No ε conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep the per-step shrink ηλ fixed (λ exponent =
  −η exponent). R2 and R3 say this is a convention the transfer criterion alone leaves open (zero decay may stay zero).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas. **Update:** AdamW on every parameter (the question's
  assignment); all three answers use it.
- **ε as a bound:** R2 and R3 state that their ε entries are the first-step gradient magnitude and that any smaller order
  also keeps the update maximal (the ε exponent is not unique); R1 gives one value per row.
- **Cell markers.**
  - `(L: undet.)`: the answer gives the n exponent at fixed L and states the L exponent undetermined (conversion rule 3).
  - R3 column, every σ, η, ε, λ cell: the L exponent belongs to R3's own depth form of the skip, which is not
    convertible to the source's forward pass at L > 1 (rule 2). It is shown for information; R3 is compared on n only.
    The μ, β and update cells are compared in full: after rule 1 R3 has μ = 1 on every parameter (its skip change is a
    change of the forward pass, DIFF item 1, not a parameter multiplier), and every answer keeps the betas fixed.
  - `(*)`: R3 flags the value as a formal asymptotic power that rests on the finite Sinkhorn and the positive RMSNorm ε,
    with possibly extremely small prefactors.
  - `†`: R2's table has no λ entry for this row; filled from R2's stated rule (λ follows the inverse of the learning
    rate, ηλ fixed) (rule 4).
- **Status codes.** `AGREE`: the three cells are identical. `DIFF`: the n exponents differ. `L-only`: the n exponents
  agree in all three; R2 leaves L undetermined and R1's and R3's L exponents coincide. `L-only, R1≠R3`: the n exponents
  agree, R2 leaves L undetermined, and R1's and R3's L exponents differ.

## Conversion rules

### 1. Multiplier h = L⁻¹ on the branch write C·F (used by one answer: R3). Exact.

R3 writes every sublayer as X' = X + h(BᵀX − X) + h C F with h = L⁻¹ (equal to the source at L = 1). F is the body's
output, `wo(y)` in attention and `w2(·)` in SwiGLU, so h C F = `post` · (h W_B) y: h multiplies the output of a single
matrix W_B ∈ {`wo`, `w2`}, with R3's hyperparameters (σ_B, η_B, ε_B, λ_B). Define W = h W_B. The network function is
identical: f_R3(θ, W_B) = f'(θ, h W_B), where f' is R3's model with μ = 1 on W.

- **Gradients.** ∂ℓ/∂W_B = h ∂ℓ/∂W, so Adam's moments satisfy m_B = h m and v_B = h² v exactly at every step (bias
  correction is a scalar common to both).
- **Adam step.** U_B = m̂_B / (√v̂_B + ε_B) = m̂ / (√v̂ + ε_B / h). Hence ΔW = h ΔW_B = −(h η_B) m̂ / (√v̂ + ε_B / h):
  **η = h η_B = L⁻¹ η_B, ε = ε_B / h = L ε_B** (ε added to √v̂).
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = λ_B / h = L λ_B**.
- **Init.** σ = h σ_B = L⁻¹ σ_B.
- **Everything else.** The function, hence the whole trajectory, is identical, so every other parameter's gradient is
  identical at every step and its hyperparameters, ε included, carry over unchanged. The factor h that R3's gauge puts on
  the branch-interior gradients (its ε n⁻¹ L⁻¹ for `wq`, `w1`, the norm gains, ...) is, after conversion, carried by the
  trained exit W = h W_B itself; those entries are unchanged.
- **Exactness.** Exact through training for AdamW with any betas, ε added to √v̂ (with the rescaling above) and decoupled
  decay. It removes only the h on C F; the h on the skip remains (rule 2).

Applied to R3's `blocks.*.attn.body.wo.weight` and `blocks.*.mlp.body.w2.weight`: raw (σ n^-1/2, branch multiplier L⁻¹,
η n⁻¹, ε n⁻¹ L⁻¹, λ n) → canonical (**σ n^-1/2 L⁻¹, μ 1, η n⁻¹ L⁻¹, ε n⁻¹, λ n L**). No other row changes.

### 2. Interpolated skip X + h(BᵀX − X) (R3). Not convertible.

After rule 1, R3's stream update is X'_k = Σ_j M_jk X_j + C_k F with M = (1 − h) I + h B, where B is the source's
Sinkhorn output. This factor sits on a residual combination, not on one matrix's output, and no exact map exists:

- The source's `sinkhorn` ends with a column normalisation, so each column sum of its output is s_k = u_k / (u_k + e),
  e = 10⁻⁶, where u_k is the column sum before the last division. The preceding row normalisation makes every row sum
  below 1, so u_k < 4 and **every column sum the source's mixing can produce is below ρ = 4 / (4 + e)**, for any logits
  and any parameter values.
- M's column sums are (1 − h) + h s_k = 1 − h e / (u_k + e). This is below ρ only if h > (u_k + e) / (4 + e). At the
  source's init (zero `base_res`, gate 0.01, so near-uniform logits) u_k ≈ 1, so for h ≤ 1/4 (L ≥ 4) M's column sums
  exceed every column sum the source's mixing can output. No choice of the source's parameters, inits or multipliers
  reproduces R3's forward pass at those depths.
- R3 says so itself: applying h to C F alone gives a different model, which it says fails in the infinite-depth limit.

Consequence: R3's L exponents (every σ, η, ε, λ cell) are derived for a different forward pass at L > 1 and are marked
not convertible in L (shown, not scored). At L = 1, h = 1 and R3's forward pass equals the source's; h does not depend on
n, and R3 gives each n exponent independently of L, so R3's n exponents are compared.

### 3. Depth exponents left undetermined (R2)

R2 states that its entries are width exponents at fixed L and that the depth exponents of σ, η, ε, λ are undetermined
for the source as specified; it gives μ and the betas as (0, 0) in both n and L. Recorded as `(L: undet.)` on every σ, η,
ε, λ cell, the deterministic inits included (R2's statement is blanket; for the zero inits the L part is only formal,
since zero stays zero at any L). R2's fixed-depth prescription keeps the source's branch multiplier 1 (no conversion).

### 4. R2's missing weight-decay entries (extraction)

R2's table has four numeric columns (init, η, ε, λ) but every row except `embed.weight` carries three numbers before its
reason. The third number is ε, not λ: under R2's stated rule (ηλ fixed) λ would be the negated η exponent, and the third
numbers (e.g. `head.weight` 0, `hc.alpha_res` −3/2) are not; they match R2's prose on gradient scales. The λ of those
rows is filled from R2's stated rule "λ follows the inverse of whatever learning rate is used" and marked `†`.

### 5. Equivalent notations unified

Exponent pairs (a, b) over (n, L) or factors (n/64)^a L^b → monomials n^a L^b; a width-only exponent a → n^a; "ones",
"value 1", or an order-one constant written as `1` on an RMSNorm gain → `const Θ(1)`; "0.01", "value 0.01", or `1` on a
gate → `const Θ(1)`; "zeros", "value 0" → `0`; an embedding init exponent 0 (order-one random entries) → `1`; "keep β1 =
0.9 and β2 = 0.95", "(0, 0)" or fixed betas → `1`.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Depth (L) exponents of σ, η, ε, λ, all 29 rows (116 cells) | L exponents for the source's forward pass with μ = 1 (exits `wo`, `w2`: σ, η ∝ L⁻¹, λ ∝ L; ε ∝ L⁻¹ or L⁻² on in-branch and controller rows, see the tables) | undetermined | L exponents for its interpolated skip (rule 2; not convertible) | Substantive and scope: whether the source's depth transfer is determined as written. R2 and R3 both give this reason: the final column normalisation bounds every column sum of the mixing by 4/(4 + 10⁻⁶) < 1 for every logit, so the common stream shrinks by that factor at every sublayer. R2: with any branch scale r(L) → 0 (L^-1/2 and L⁻¹ included) the unnormalised streams then go to zero at depths ∝ L and the fixed RMSNorm ε matters, so no depth exponents follow; stream contrasts are also held to O(r). R3: replaces the skip by an O(h) step from the identity. R1 states in its assumptions that the leakage over L blocks stays bounded only while L times the Sinkhorn ε (times a constant set by a bound H on the logits) is small, and that it holds the Sinkhorn ε times the depth fixed, i.e. takes that ε ∝ L⁻¹ (the question fixes it at 10⁻⁶). |
| 2 | Adam ε of the pre-read gate and bias, `hc.alpha_pre`, `hc.base_pre` (attn and mlp; 4 cells) | n^-3/2 L⁻², n⁻¹ L⁻² | n⁻¹, n^-1/2 | n⁻¹ (L⁻¹), n^-1/2 (L⁻¹) | Substantive: one extra n^-1/2 in R1. R2: a gate's gradient carries the small initial projection logit (n^-1/2); a bias shifts the read logit directly. R3: the streams coincide at init, so a read weight rescales the body input, and through the following RMSNorm the positive ε leaves a width-independent sensitivity, so the read row scales like the write row. R1 gives no per-row reason; its assumptions include that a coefficient's gradient (a sum over a growing number of coordinates) is read at init with the output gradient independent of the vector it multiplies. L parts also differ (R1 L⁻², R3 L⁻¹, R3 not convertible in L). |
| 3 | Adam ε of the residual-mixing gate and bias, `hc.alpha_res`, `hc.base_res` (attn and mlp; 4 cells) | n⁻¹ L⁻¹, n^-1/2 L⁻¹ | n^-3/2, n⁻¹ | n^-3/2 (L⁻¹), n⁻¹ (L⁻¹) | Substantive: one extra n^-1/2 in R2 and R3. Both give this reason: at uniform logits the first variation of the Sinkhorn output's total mass is zero (permutation symmetry and the softmax's row-shift invariance), so only the O(n^-1/2) logit and stream asymmetries reach the loss. R1 gives no per-row reason; its assumptions include that at vanishing logits the mixing is uniform, the streams agree after one block, and the mixing's parameters reach the common stream only through its row- and column-sum defects. |
| 4 | Adam ε of the collapse, `collapse.fn.weight`, `collapse.alpha`, `collapse.base` (3 cells) | n⁻¹ L⁻¹, n^-3/2 L⁻¹, n⁻¹ L⁻¹ | n^-1/2, n⁻¹, n^-1/2 | n^-1/2, n⁻¹, n^-1/2 (L⁰) | Substantive: one extra n^-1/2 (and an L⁻¹) in R1. R3: the RMSNorm-ε calculation at the final norm gives an order-one tangent for a collapse logit, contracted against the independent head (n^-1/2). R2: the bias shifts the collapse logits directly; the gate's gradient carries the small initial collapse logit. R1 gives no per-row reason (its coefficient-gradient assumption, item 2, applies). |
| 5 | Adam ε of `hc.fn.weight` (attn and mlp; 2 cells), L part only | n⁻¹ L⁻² | n⁻¹ | n⁻¹ (L⁻¹) | n exponents agree. L: R1 L⁻², R3 L⁻¹ (R3 not convertible in L), R2 undetermined. R2 and R3 set the one ε of this fused projection by its smallest active row group (the residual-mixing rows); R1 gives no per-row reason (its L⁻² equals its pre-read rows'). |
| 6 | λ of R2, every row but `embed.weight` (28 parameter rows, 13 of its table rows) | (given) | filled from the stated ηλ rule (`†`) | (given) | Extraction (rule 4): no value differs in n after filling. |

Every n exponent of every init, multiplier, learning rate and weight decay agrees in all three answers, and so do all
betas and the update assignment. R1 and R3 agree on every L exponent except the Adam ε of the pre-read rows, `hc.fn`
and the collapse (items 2, 4, 5). R2 and R3 agree on every n exponent.

## AGREE counts (29 parameter rows per quantity)

| quantity | AGREE | DIFF (n exponents differ) | L-only (n agree; R1 = R3 in L) | L-only, R1≠R3 in L | n/c (whole cell) |
|---|---|---|---|---|---|
| update | 29 | 0 | 0 | 0 | 0 |
| init std σ | 0 | 0 | 29 | 0 | 0 |
| forward multiplier μ | 29 | 0 | 0 | 0 | 0 |
| learning rate η | 0 | 0 | 29 | 0 | 0 |
| Adam ε (added to √v̂) | 0 | 11 | 16 | 2 | 0 |
| weight decay λ | 0 | 0 | 29 | 0 | 0 |
| 1-β1 | 29 | 0 | 0 | 0 | 0 |
| 1-β2 | 29 | 0 | 0 | 0 | 0 |

## Raw DIFF cells

Cells whose n exponents differ, and cells whose n exponents agree but whose R1 and R3 L exponents differ. The L-only cells (R2 undetermined in L, R1 = R3 in L) are every remaining σ, η, ε, λ cell; they are in the full tables and are DIFF item 1.

| parameter | quantity | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| `blocks.*.attn.hc.fn.weight` | Adam ε (added to √v̂) | n^-1 L^-2 | n^-1 (L: undet.) | n^-1 L^-1 (*) | L-only, R1≠R3 |
| `blocks.*.attn.hc.alpha_pre` | Adam ε (added to √v̂) | n^-3/2 L^-2 | n^-1 (L: undet.) | n^-1 L^-1 (*) | DIFF |
| `blocks.*.attn.hc.alpha_res` | Adam ε (added to √v̂) | n^-1 L^-1 | n^-3/2 (L: undet.) | n^-3/2 L^-1 (*) | DIFF |
| `blocks.*.attn.hc.base_pre` | Adam ε (added to √v̂) | n^-1 L^-2 | n^-1/2 (L: undet.) | n^-1/2 L^-1 (*) | DIFF |
| `blocks.*.attn.hc.base_res` | Adam ε (added to √v̂) | n^-1/2 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 (*) | DIFF |
| `blocks.*.mlp.hc.fn.weight` | Adam ε (added to √v̂) | n^-1 L^-2 | n^-1 (L: undet.) | n^-1 L^-1 (*) | L-only, R1≠R3 |
| `blocks.*.mlp.hc.alpha_pre` | Adam ε (added to √v̂) | n^-3/2 L^-2 | n^-1 (L: undet.) | n^-1 L^-1 (*) | DIFF |
| `blocks.*.mlp.hc.alpha_res` | Adam ε (added to √v̂) | n^-1 L^-1 | n^-3/2 (L: undet.) | n^-3/2 L^-1 (*) | DIFF |
| `blocks.*.mlp.hc.base_pre` | Adam ε (added to √v̂) | n^-1 L^-2 | n^-1/2 (L: undet.) | n^-1/2 L^-1 (*) | DIFF |
| `blocks.*.mlp.hc.base_res` | Adam ε (added to √v̂) | n^-1/2 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 (*) | DIFF |
| `collapse.fn.weight` | Adam ε (added to √v̂) | n^-1 L^-1 | n^-1/2 (L: undet.) | n^-1/2 (*) | DIFF |
| `collapse.alpha` | Adam ε (added to √v̂) | n^-3/2 L^-1 | n^-1 (L: undet.) | n^-1 (*) | DIFF |
| `collapse.base` | Adam ε (added to √v̂) | n^-1 L^-1 | n^-1/2 (L: undet.) | n^-1/2 (*) | DIFF |

## Full canonical cell tables

### AdamW: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.fn.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.alpha_pre` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.alpha_post` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.alpha_res` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.base_pre` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.base_post` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.base_res` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.body.wq.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.body.wk.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.body.wv.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.body.wo.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.fn.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.alpha_post` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.alpha_res` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.base_pre` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.base_post` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.base_res` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.body.w1.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.body.w3.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.body.w2.weight` | AdamW | AdamW | AdamW | AGREE |
| `collapse.fn.weight` | AdamW | AdamW | AdamW | AGREE |
| `collapse.alpha` | AdamW | AdamW | AdamW | AGREE |
| `collapse.base` | AdamW | AdamW | AdamW | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `head.weight` | AdamW | AdamW | AdamW | AGREE |

### AdamW: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.hc.fn.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.attn.hc.alpha_pre` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `blocks.*.attn.hc.alpha_post` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `blocks.*.attn.hc.alpha_res` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `blocks.*.attn.hc.base_pre` | 0 | 0 (L: undet.) | 0 | L-only |
| `blocks.*.attn.hc.base_post` | 0 | 0 (L: undet.) | 0 | L-only |
| `blocks.*.attn.hc.base_res` | 0 | 0 (L: undet.) | 0 | L-only |
| `blocks.*.attn.norm.weight` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `blocks.*.attn.body.wq.weight` | n^-1/2 | n^-1/2 (L: undet.) | n^-1/2 | L-only |
| `blocks.*.attn.body.wk.weight` | n^-1/2 | n^-1/2 (L: undet.) | n^-1/2 | L-only |
| `blocks.*.attn.body.wv.weight` | n^-1/2 | n^-1/2 (L: undet.) | n^-1/2 | L-only |
| `blocks.*.attn.body.wo.weight` | n^-1/2 L^-1 | n^-1/2 (L: undet.) | n^-1/2 L^-1 | L-only |
| `blocks.*.mlp.hc.fn.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.mlp.hc.alpha_pre` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `blocks.*.mlp.hc.alpha_post` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `blocks.*.mlp.hc.alpha_res` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `blocks.*.mlp.hc.base_pre` | 0 | 0 (L: undet.) | 0 | L-only |
| `blocks.*.mlp.hc.base_post` | 0 | 0 (L: undet.) | 0 | L-only |
| `blocks.*.mlp.hc.base_res` | 0 | 0 (L: undet.) | 0 | L-only |
| `blocks.*.mlp.norm.weight` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `blocks.*.mlp.body.w1.weight` | n^-1/2 | n^-1/2 (L: undet.) | n^-1/2 | L-only |
| `blocks.*.mlp.body.w3.weight` | n^-1/2 | n^-1/2 (L: undet.) | n^-1/2 | L-only |
| `blocks.*.mlp.body.w2.weight` | n^-1/2 L^-1 | n^-1/2 (L: undet.) | n^-1/2 L^-1 | L-only |
| `collapse.fn.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `collapse.alpha` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `collapse.base` | 0 | 0 (L: undet.) | 0 | L-only |
| `norm.weight` | const Θ(1) | const Θ(1) (L: undet.) | const Θ(1) | L-only |
| `head.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |

### AdamW: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | AGREE |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE |
| `collapse.alpha` | 1 | 1 | 1 | AGREE |
| `collapse.base` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |

### AdamW: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.hc.fn.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.hc.base_pre` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.hc.base_post` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.hc.base_res` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.norm.weight` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.body.wq.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.attn.body.wk.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.attn.body.wv.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.attn.body.wo.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `blocks.*.mlp.hc.fn.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.mlp.hc.base_post` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.mlp.hc.base_res` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.mlp.norm.weight` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.mlp.body.w1.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.mlp.body.w3.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.mlp.body.w2.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `collapse.fn.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `collapse.alpha` | 1 | 1 (L: undet.) | 1 | L-only |
| `collapse.base` | 1 | 1 (L: undet.) | 1 | L-only |
| `norm.weight` | 1 | 1 (L: undet.) | 1 | L-only |
| `head.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |

### AdamW: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.attn.hc.fn.weight` | n^-1 L^-2 | n^-1 (L: undet.) | n^-1 L^-1 (*) | L-only, R1≠R3 |
| `blocks.*.attn.hc.alpha_pre` | n^-3/2 L^-2 | n^-1 (L: undet.) | n^-1 L^-1 (*) | DIFF |
| `blocks.*.attn.hc.alpha_post` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 (*) | L-only |
| `blocks.*.attn.hc.alpha_res` | n^-1 L^-1 | n^-3/2 (L: undet.) | n^-3/2 L^-1 (*) | DIFF |
| `blocks.*.attn.hc.base_pre` | n^-1 L^-2 | n^-1/2 (L: undet.) | n^-1/2 L^-1 (*) | DIFF |
| `blocks.*.attn.hc.base_post` | n^-1/2 L^-1 | n^-1/2 (L: undet.) | n^-1/2 L^-1 (*) | L-only |
| `blocks.*.attn.hc.base_res` | n^-1/2 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 (*) | DIFF |
| `blocks.*.attn.norm.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `blocks.*.attn.body.wq.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `blocks.*.attn.body.wk.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `blocks.*.attn.body.wv.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `blocks.*.attn.body.wo.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `blocks.*.mlp.hc.fn.weight` | n^-1 L^-2 | n^-1 (L: undet.) | n^-1 L^-1 (*) | L-only, R1≠R3 |
| `blocks.*.mlp.hc.alpha_pre` | n^-3/2 L^-2 | n^-1 (L: undet.) | n^-1 L^-1 (*) | DIFF |
| `blocks.*.mlp.hc.alpha_post` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 (*) | L-only |
| `blocks.*.mlp.hc.alpha_res` | n^-1 L^-1 | n^-3/2 (L: undet.) | n^-3/2 L^-1 (*) | DIFF |
| `blocks.*.mlp.hc.base_pre` | n^-1 L^-2 | n^-1/2 (L: undet.) | n^-1/2 L^-1 (*) | DIFF |
| `blocks.*.mlp.hc.base_post` | n^-1/2 L^-1 | n^-1/2 (L: undet.) | n^-1/2 L^-1 (*) | L-only |
| `blocks.*.mlp.hc.base_res` | n^-1/2 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 (*) | DIFF |
| `blocks.*.mlp.norm.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `blocks.*.mlp.body.w1.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `blocks.*.mlp.body.w3.weight` | n^-1 L^-1 | n^-1 (L: undet.) | n^-1 L^-1 | L-only |
| `blocks.*.mlp.body.w2.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `collapse.fn.weight` | n^-1 L^-1 | n^-1/2 (L: undet.) | n^-1/2 (*) | DIFF |
| `collapse.alpha` | n^-3/2 L^-1 | n^-1 (L: undet.) | n^-1 (*) | DIFF |
| `collapse.base` | n^-1 L^-1 | n^-1/2 (L: undet.) | n^-1/2 (*) | DIFF |
| `norm.weight` | n^-1 | n^-1 (L: undet.) | n^-1 | L-only |
| `head.weight` | 1 | 1 (L: undet.) | 1 | L-only |

### AdamW: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 (L: undet.) | 1 | L-only |
| `blocks.*.attn.hc.fn.weight` | n | n (L: undet.) † | n | L-only |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.attn.hc.base_pre` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.attn.hc.base_post` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.attn.hc.base_res` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.attn.norm.weight` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.attn.body.wq.weight` | n | n (L: undet.) † | n | L-only |
| `blocks.*.attn.body.wk.weight` | n | n (L: undet.) † | n | L-only |
| `blocks.*.attn.body.wv.weight` | n | n (L: undet.) † | n | L-only |
| `blocks.*.attn.body.wo.weight` | n L | n (L: undet.) † | n L | L-only |
| `blocks.*.mlp.hc.fn.weight` | n | n (L: undet.) † | n | L-only |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.mlp.hc.base_post` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.mlp.hc.base_res` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.mlp.norm.weight` | 1 | 1 (L: undet.) † | 1 | L-only |
| `blocks.*.mlp.body.w1.weight` | n | n (L: undet.) † | n | L-only |
| `blocks.*.mlp.body.w3.weight` | n | n (L: undet.) † | n | L-only |
| `blocks.*.mlp.body.w2.weight` | n L | n (L: undet.) † | n L | L-only |
| `collapse.fn.weight` | n | n (L: undet.) † | n | L-only |
| `collapse.alpha` | 1 | 1 (L: undet.) † | 1 | L-only |
| `collapse.base` | 1 | 1 (L: undet.) † | 1 | L-only |
| `norm.weight` | 1 | 1 (L: undet.) † | 1 | L-only |
| `head.weight` | n | n (L: undet.) † | n | L-only |

### AdamW: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | AGREE |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE |
| `collapse.alpha` | 1 | 1 | 1 | AGREE |
| `collapse.base` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |

### AdamW: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | AGREE |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE |
| `collapse.alpha` | 1 | 1 | 1 | AGREE |
| `collapse.base` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
