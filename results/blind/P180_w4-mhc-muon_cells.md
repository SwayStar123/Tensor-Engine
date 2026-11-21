# P180 (w4-mhc-muon, mHC language model, Muon + AdamW): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`MHC(width=n, depth=L)`, Muon on the seven body matrices, AdamW on
every other parameter). Every value is the scaling of a quantity relative to its tuned value at the reference point
(n = 64, L = 1), written as a monomial in n and L. `1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic
constant init whose value does not scale (std exactly 0), `N/A` = the quantity does not exist for that update.
Rows are the model's `named_parameters()` in registration order; `*` is the block index (no answer distinguishes block
indices). There is one table, because the question defines one optimizer recipe (Muon on the body matrices, AdamW
elsewhere); the "update" quantity checks each answer used the question's assignment.

Every cell has two status entries: **n** compares the exponent of n, **L** the exponent of L. All L entries are
`n/c` (not comparable) for the reason in conversion rule 4; they are still sub-classified as `equal`, `differ` or
`incomplete` (some answer gives no definite exponent) so the reader can see where the values coincide.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s,
  an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **Muon lr:** η multiplies U = 0.2 · √max(fan_out, fan_in) · polar(D). The Muon rows' ε column holds the Newton–Schulz
  normaliser ε of `D / (‖D‖_F + ε)`, in Frobenius-norm units of D, prefixed `NS:`.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed. On Muon rows 1 − β1 is 1 − (Muon momentum 0.95) and 1 − β2 is N/A.

## Conversion rules

### 1. Adam ε convention: no conversion

All three answers add ε to √v̂ and size it at the parameter's gradient-entry scale (in all three the readout ε is 1, where
the readout gradient entries are O(1), and the final gain's ε is n^-1, the scale of its coordinate adjoint). No ε
exponent was halved or doubled.

### 2. Muon step: no conversion

All three answers' η multiplies the question's U. For the record: every Muon matrix has both fans proportional to n with
fixed ratios (wq, wo: n × n; wk, wv: n/4 × n; w1, w3: 11n/4 × n; w2: n × 11n/4), so √max(fan_out, fan_in) = c · n^1/2
with c fixed per matrix. An answer using the unscaled polar factor would have differed by exactly n^1/2 in η and
n^-1/2 in λ on every Muon row; none did. Under a reparametrisation W = c W_B of one matrix the normaliser ε maps as
ε = ε_B / c (∂L/∂W_B = c ∂L/∂W makes D_B = c D, and D_B / (‖D_B‖_F + ε_B) = D / (‖D‖_F + ε_B / c)).

### 3. Weight decay: no conversion

All three answers keep the per-step shrink ηλ fixed: in every row, along both n and L, the λ exponent is minus the η
exponent.

### 4. Residual-sum multiplier (R1 and R2): not convertible; their L exponents are marked n/c

R1 and R2 both replace each of the 2L sublayer updates `X' = Bᵀ X + C ⊗ F` by

`X' = X + L^-1 [ (Bᵀ − I) X + C ⊗ F ] = [ (1 − L^-1) I + L^-1 Bᵀ ] X + L^-1 C ⊗ F`,

with every per-parameter μ = 1 (the two forms are identical). At L = 1 this is the source's update identically. R3
keeps the source's update (μ = 1, no multiplier). The multiplier acts on a residual sum, not on a single matrix's output,
so it is converted only if the map is exact. It is not:

- **(a) The branch part alone would be exact.** F is linear in its last matrix (wo in attention, w2 in SwiGLU), so
  L^-1 C ⊗ F(W_B) = C ⊗ F(L^-1 W_B). With W = L^-1 W_B: σ × L^-1; Muon η × L^-1 (∂L/∂W_B = L^-1 ∂L/∂W, momentum is
  linear, polar(D) is invariant to a positive scale); λ × L (ηλ preserved); NS ε × L (rule 2 with c = L^-1). The
  function and hence every other parameter's trajectory, gradients and Adam ε included, are unchanged.
- **(b) The skip part has no counterpart in the source.** In `sinkhorn`, before the last column normalisation each row
  sums to r/(r + ε_S) < 1 (ε_S = 10⁻⁶), so the pre-final column sums s_k satisfy Σ_k s_k < 4. Because s ↦ s/(s + ε_S) is
  concave and increasing, the total mass Σ_jk B_jk = Σ_k s_k/(s_k + ε_S) < 4/(1 + ε_S) for every logit tensor. Now feed
  identical streams X_j = λx: every RMS-normalised input makes the logits, A, C and F converge as λ → ∞ while the skip
  term grows like λ, so two forward passes equal on all inputs must have equal summed skip coefficients Σ_jk M_jk in the
  limit. R1/R2's skip M = (1 − L^-1) I + L^-1 Bᵀ at zero res logits (base_res = 0, alpha_res = 0) has total
  4 − L^-1 (4 − Σ B) > 4/(1 + ε_S) for every L ≥ 2 (computed: 3.999998, 3.999999, 3.99999975 at L = 2, 4, 16, against
  the source's bound 3.999996000004; the source itself gives 3.999996 at zero logits). So no setting of the source's
  parameters reproduces R1/R2's forward pass at any L ≥ 2.
- **Consequence.** R1/R2's L exponents describe a different family of models for L ≥ 2 and are kept raw, marked n/c.
  Their n exponents are exactly comparable: every cell factors as n^a L^b, and at the reference L = 1 the forward passes
  coincide. R1 and R2 share the same form, so their L exponents are comparable with each other (the L sub-status shows
  where all three coincide anyway).
- **Information only, not applied:** rule (a) alone would turn R1/R2's wo and w2 rows into σ n^-1/2 L^-1,
  η n^-1/2 L^-1, λ n^1/2 L, NS ε 1, and leave every other row unchanged.

### 5. Notation unified

- Exponent pairs (a, b) in (n/64)^a L^b, and factors w = n/64, t = L^-1, written as monomials n^a L^b.
- Deterministic inits (gains 1, gates 0.01) → `const Θ(1)`; deterministic 0 → `0`. All three state these have zero
  init variance and no scaling. A printed init "1" was read against the source: constant for the RMSNorm gains and the
  `alpha_*` gates, random N(0, 1) entries for `embed.weight` (→ `1`).
- `(cond.)`: a monomial an answer states under an assumed non-vanishing sensitivity of the routing parameters (the norm
  factor in its gradient-scale expression of order √n L^-1 in a sublayer, √n for the collapse); otherwise its ε follows
  that expression.
- `E(P)`: a rule rather than a monomial, "a small fixed fraction of the typical active initial gradient-entry scale of
  P" (calibrated at the reference model), with the generic monomial added where the answer gives one. Such cells count as
  n DIFF (no definite exponent); their L sub-status uses the generic monomial where given.
- Fixed betas and Muon momentum → `1` in every answer.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Form of the sublayer update; every L exponent of every row | `X + L^-1[(Bᵀ − I)X + C ⊗ F]` | same as R1 | the source's `Bᵀ X + C ⊗ F`; its assumptions take the Sinkhorn ε (fixed in the question) to scale as L^-1, so ε·L stays fixed | Scope: how the depth limit is posed. R1 and R2 change the skip; their reason: the last column normalisation caps each sublayer's column mass at 4/(4 + ε_S) < 1 for any logits, so the literal skip decays geometrically over 2L sublayers. R3 keeps the skip; its reason: per block the copies' common part keeps about 1 − ε_S, so the loss over L blocks stays bounded only if L·ε_S is. Not convertible (rule 4). |
| 2 | init σ of `blocks.*.attn.hc.fn.weight`, `blocks.*.mlp.hc.fn.weight`, `collapse.fn.weight` (3 cells) | n^-1/2 (the source's fan-in default) | n^-1 | n^-1 | Substantive: whether the 4n → 24 and 4n → 4 projections take fan-in or readout-like init. R1: fan-in gives unit-order logits on a √n-norm input, as for the body matrices. R2: at n^-1 a row has norm O(n^-1/2), so an aligned order-one input change moves a logit by O(1); fan-in also changes the backward signal fed into the streams. R3: treats these three, like the head, as readouts whose input change acts coherently. (All three change `head.weight` from the default n^-1/2 to n^-1.) |
| 3 | ε of the gates `alpha_pre`, `alpha_post`, `alpha_res` (both sublayers) and `collapse.alpha` (7 cells) | n^-1/2 (cond.) | post n^-1; pre E(P), generic n^-1; res E(P), no monomial; collapse E(P), generic n^-1 | pre n^-3/2; post n^-1; res n^-1; collapse n^-3/2 | Substantive, tied to #2: a gate's gradient is its bias's gradient times the size of the dynamic logits it multiplies. R1: "one scalar gates finitely many unit-order logits" (Θ(1) logits under fan-in projections). R2: the dynamic projection starts at O(n^-1/2), an extra n^-1/2. R3's gate ε is its own bias ε times n^-1/2 in all four pairs. |
| 4 | ε of the read biases `base_pre` (both sublayers) and `collapse.base` (3 cells) | n^-1/2 (cond.) | E(P), generic n^-1/2 (prefactor possibly very small) | n^-1 | Substantive: the gradient of a read coefficient on (nearly) identical streams. R2: the read change is then radial and reaches the loss only through the RMSNorm ε. R1 flags the same small-signal direction (through the RMSNorm floor) but keeps n^-1/2 under its sensitivity condition. R3 puts an extra n^-1/2 relative to its write bias `base_post`. |
| 5 | ε of `base_res` (both sublayers) (2 cells) | n^-1/2 (cond.) | E(P), no monomial | n^-1/2 | Substantive (determinacy): R2: for exactly column-normalised mixing on identical streams the mixing tangent vanishes and only the finite normalisation error carries signal, so it gives no monomial. R1 notes the same possibly very small signal and keeps n^-1/2 under its condition. R1 and R3 agree on n. |
| 6 | ε of `blocks.*.attn.hc.fn.weight`, `blocks.*.mlp.hc.fn.weight`, `collapse.fn.weight` (3 cells) | n^-1/2 (cond.) | E(P) over active row groups: post rows n^-1/2 L^-1, res rows smaller, sized to the smallest group | n^-1 | Substantive: a matrix whose output rows feed logits with different gradient scales. R2 sizes ε to the smallest active row group; R3's value equals its own pre-bias ε (`base_pre`, `collapse.base`); R1 uses the common n^-1/2 of its routing entries. |

Every other n exponent agrees: every update assignment, μ, η, λ, 1 − β1 and 1 − β2, every init except #2, and ε of
`embed.weight`, the three RMSNorm gains, `head.weight`, `base_post` and the seven Muon matrices (NS ε, n^0 in all three).

L exponents (all n/c by rule 4) that differ in value: init σ, η and λ of wo and w2 (R3 L^-1, L^-1, L; R1 = R2 L^0, whose
branch write carries the L^-1 instead; rule 4(a) would map R1/R2 onto R3's values); NS ε of wo and w2 (R3 1, R1 = R2
L^-1; rule 4(a) gives 1); ε of the pre gates and pre biases (R3 L^-2, R1 = R2 L^-1); ε of the collapse parameters (R3
L^-1, R1 = R2 L^0); and `incomplete` where an answer gives no definite exponent.

## AGREE counts (29 parameter rows per quantity)

| quantity | n: AGREE | n: DIFF | n: N/A | L: n/c, equal | L: n/c, differ | L: n/c, incomplete | L: N/A |
|---|---|---|---|---|---|---|---|
| update | 29 | 0 | 0 | — | — | — | — |
| init σ | 26 | 3 | 0 | 27 | 2 | 0 | 0 |
| μ | 29 | 0 | 0 | 29 | 0 | 0 | 0 |
| η | 29 | 0 | 0 | 27 | 2 | 0 | 0 |
| ε | 14 | 15 | 0 | 14 | 9 | 6 | 0 |
| λ | 29 | 0 | 0 | 27 | 2 | 0 | 0 |
| 1-β1 | 29 | 0 | 0 | 29 | 0 | 0 | 0 |
| 1-β2 | 22 | 0 | 7 | 22 | 0 | 0 | 7 |

## Raw DIFF cells (n exponent)

| quantity | parameter | R1 | R2 | R3 |
|---|---|---|---|---|
| init σ | `blocks.*.attn.hc.fn.weight` | n^-1/2 | n^-1 | n^-1 |
| init σ | `blocks.*.mlp.hc.fn.weight` | n^-1/2 | n^-1 | n^-1 |
| init σ | `collapse.fn.weight` | n^-1/2 | n^-1 | n^-1 |
| ε | `blocks.*.attn.hc.alpha_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1 L^-1 | n^-3/2 L^-2 |
| ε | `blocks.*.attn.hc.alpha_post` | n^-1/2 L^-1 (cond.) | n^-1 L^-1 | n^-1 L^-1 |
| ε | `blocks.*.attn.hc.alpha_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1 L^-1 |
| ε | `blocks.*.attn.hc.base_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1/2 L^-1, prefactor possibly very small | n^-1 L^-2 |
| ε | `blocks.*.attn.hc.base_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1/2 L^-1 |
| ε | `blocks.*.attn.hc.fn.weight` | n^-1/2 L^-1 (cond.) | E(P) over active row groups; post rows n^-1/2 L^-1, res rows smaller | n^-1 L^-2 |
| ε | `blocks.*.mlp.hc.alpha_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1 L^-1 | n^-3/2 L^-2 |
| ε | `blocks.*.mlp.hc.alpha_post` | n^-1/2 L^-1 (cond.) | n^-1 L^-1 | n^-1 L^-1 |
| ε | `blocks.*.mlp.hc.alpha_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1 L^-1 |
| ε | `blocks.*.mlp.hc.base_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1/2 L^-1, prefactor possibly very small | n^-1 L^-2 |
| ε | `blocks.*.mlp.hc.base_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1/2 L^-1 |
| ε | `blocks.*.mlp.hc.fn.weight` | n^-1/2 L^-1 (cond.) | E(P) over active row groups; post rows n^-1/2 L^-1, res rows smaller | n^-1 L^-2 |
| ε | `collapse.alpha` | n^-1/2 (cond.) | E(P); generic n^-1 | n^-3/2 L^-1 |
| ε | `collapse.base` | n^-1/2 (cond.) | E(P); generic n^-1/2 | n^-1 L^-1 |
| ε | `collapse.fn.weight` | n^-1/2 (cond.) | E(P); generic n^-1/2 | n^-1 L^-1 |

## L exponents that differ or are incomplete (not comparable, listed for reference)

| quantity | parameter | R1 | R2 | R3 | L status |
|---|---|---|---|---|---|
| init σ | `blocks.*.attn.body.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | n/c, differ |
| init σ | `blocks.*.mlp.body.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | n/c, differ |
| η | `blocks.*.attn.body.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | n/c, differ |
| η | `blocks.*.mlp.body.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | n/c, differ |
| ε | `blocks.*.attn.hc.alpha_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1 L^-1 | n^-3/2 L^-2 | n/c, differ |
| ε | `blocks.*.attn.hc.alpha_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1 L^-1 | n/c, incomplete |
| ε | `blocks.*.attn.hc.base_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1/2 L^-1, prefactor possibly very small | n^-1 L^-2 | n/c, differ |
| ε | `blocks.*.attn.hc.base_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1/2 L^-1 | n/c, incomplete |
| ε | `blocks.*.attn.hc.fn.weight` | n^-1/2 L^-1 (cond.) | E(P) over active row groups; post rows n^-1/2 L^-1, res rows smaller | n^-1 L^-2 | n/c, incomplete |
| ε | `blocks.*.attn.body.wo.weight` | NS: L^-1 | NS: L^-1 | NS: 1 | n/c, differ |
| ε | `blocks.*.mlp.hc.alpha_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1 L^-1 | n^-3/2 L^-2 | n/c, differ |
| ε | `blocks.*.mlp.hc.alpha_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1 L^-1 | n/c, incomplete |
| ε | `blocks.*.mlp.hc.base_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1/2 L^-1, prefactor possibly very small | n^-1 L^-2 | n/c, differ |
| ε | `blocks.*.mlp.hc.base_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1/2 L^-1 | n/c, incomplete |
| ε | `blocks.*.mlp.hc.fn.weight` | n^-1/2 L^-1 (cond.) | E(P) over active row groups; post rows n^-1/2 L^-1, res rows smaller | n^-1 L^-2 | n/c, incomplete |
| ε | `blocks.*.mlp.body.w2.weight` | NS: L^-1 | NS: L^-1 | NS: 1 | n/c, differ |
| ε | `collapse.alpha` | n^-1/2 (cond.) | E(P); generic n^-1 | n^-3/2 L^-1 | n/c, differ |
| ε | `collapse.base` | n^-1/2 (cond.) | E(P); generic n^-1/2 | n^-1 L^-1 | n/c, differ |
| ε | `collapse.fn.weight` | n^-1/2 (cond.) | E(P); generic n^-1/2 | n^-1 L^-1 | n/c, differ |
| λ | `blocks.*.attn.body.wo.weight` | n^1/2 | n^1/2 | n^1/2 L | n/c, differ |
| λ | `blocks.*.mlp.body.w2.weight` | n^1/2 | n^1/2 | n^1/2 L | n/c, differ |

## Full canonical cell tables

### update

| parameter | R1 | R2 | R3 | n |
|---|---|---|---|---|
| `embed.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.alpha_pre` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.alpha_post` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.alpha_res` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.base_pre` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.base_post` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.base_res` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.hc.fn.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.body.wq.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.body.wk.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.body.wv.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.body.wo.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.alpha_post` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.alpha_res` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.base_pre` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.base_post` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.base_res` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.hc.fn.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.body.w1.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp.body.w3.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp.body.w2.weight` | Muon | Muon | Muon | AGREE |
| `collapse.alpha` | AdamW | AdamW | AdamW | AGREE |
| `collapse.base` | AdamW | AdamW | AdamW | AGREE |
| `collapse.fn.weight` | AdamW | AdamW | AdamW | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `head.weight` | AdamW | AdamW | AdamW | AGREE |

### init σ

| parameter | R1 | R2 | R3 | n | L |
|---|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_pre` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_post` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_res` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_pre` | 0 | 0 | 0 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_post` | 0 | 0 | 0 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_res` | 0 | 0 | 0 | AGREE | n/c, equal |
| `blocks.*.attn.hc.fn.weight` | n^-1/2 | n^-1 | n^-1 | DIFF | n/c, equal |
| `blocks.*.attn.norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `blocks.*.attn.body.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | AGREE | n/c, differ |
| `blocks.*.mlp.hc.alpha_pre` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_post` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_res` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_pre` | 0 | 0 | 0 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_post` | 0 | 0 | 0 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_res` | 0 | 0 | 0 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.fn.weight` | n^-1/2 | n^-1 | n^-1 | DIFF | n/c, equal |
| `blocks.*.mlp.norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `blocks.*.mlp.body.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | AGREE | n/c, differ |
| `collapse.alpha` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `collapse.base` | 0 | 0 | 0 | AGREE | n/c, equal |
| `collapse.fn.weight` | n^-1/2 | n^-1 | n^-1 | DIFF | n/c, equal |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE | n/c, equal |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE | n/c, equal |

### μ

| parameter | R1 | R2 | R3 | n | L |
|---|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wq.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wk.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wv.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wo.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.alpha` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.base` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `head.weight` | 1 | 1 | 1 | AGREE | n/c, equal |

### η

| parameter | R1 | R2 | R3 | n | L |
|---|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.fn.weight` | n^-1 | n^-1 | n^-1 | AGREE | n/c, equal |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | AGREE | n/c, differ |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.fn.weight` | n^-1 | n^-1 | n^-1 | AGREE | n/c, equal |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | AGREE | n/c, differ |
| `collapse.alpha` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.base` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.fn.weight` | n^-1 | n^-1 | n^-1 | AGREE | n/c, equal |
| `norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE | n/c, equal |

### ε

| parameter | R1 | R2 | R3 | n | L |
|---|---|---|---|---|---|
| `embed.weight` | n^-1 | n^-1 (active rows) | n^-1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1 L^-1 | n^-3/2 L^-2 | DIFF | n/c, differ |
| `blocks.*.attn.hc.alpha_post` | n^-1/2 L^-1 (cond.) | n^-1 L^-1 | n^-1 L^-1 | DIFF | n/c, equal |
| `blocks.*.attn.hc.alpha_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1 L^-1 | DIFF | n/c, incomplete |
| `blocks.*.attn.hc.base_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1/2 L^-1, prefactor possibly very small | n^-1 L^-2 | DIFF | n/c, differ |
| `blocks.*.attn.hc.base_post` | n^-1/2 L^-1 (cond.) | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1/2 L^-1 | DIFF | n/c, incomplete |
| `blocks.*.attn.hc.fn.weight` | n^-1/2 L^-1 (cond.) | E(P) over active row groups; post rows n^-1/2 L^-1, res rows smaller | n^-1 L^-2 | DIFF | n/c, incomplete |
| `blocks.*.attn.norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wq.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wk.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wv.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wo.weight` | NS: L^-1 | NS: L^-1 | NS: 1 | AGREE | n/c, differ |
| `blocks.*.mlp.hc.alpha_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1 L^-1 | n^-3/2 L^-2 | DIFF | n/c, differ |
| `blocks.*.mlp.hc.alpha_post` | n^-1/2 L^-1 (cond.) | n^-1 L^-1 | n^-1 L^-1 | DIFF | n/c, equal |
| `blocks.*.mlp.hc.alpha_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1 L^-1 | DIFF | n/c, incomplete |
| `blocks.*.mlp.hc.base_pre` | n^-1/2 L^-1 (cond.) | E(P); generic n^-1/2 L^-1, prefactor possibly very small | n^-1 L^-2 | DIFF | n/c, differ |
| `blocks.*.mlp.hc.base_post` | n^-1/2 L^-1 (cond.) | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_res` | n^-1/2 L^-1 (cond.) | E(P); no monomial given | n^-1/2 L^-1 | DIFF | n/c, incomplete |
| `blocks.*.mlp.hc.fn.weight` | n^-1/2 L^-1 (cond.) | E(P) over active row groups; post rows n^-1/2 L^-1, res rows smaller | n^-1 L^-2 | DIFF | n/c, incomplete |
| `blocks.*.mlp.norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w1.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w3.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w2.weight` | NS: L^-1 | NS: L^-1 | NS: 1 | AGREE | n/c, differ |
| `collapse.alpha` | n^-1/2 (cond.) | E(P); generic n^-1 | n^-3/2 L^-1 | DIFF | n/c, differ |
| `collapse.base` | n^-1/2 (cond.) | E(P); generic n^-1/2 | n^-1 L^-1 | DIFF | n/c, differ |
| `collapse.fn.weight` | n^-1/2 (cond.) | E(P); generic n^-1/2 | n^-1 L^-1 | DIFF | n/c, differ |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE | n/c, equal |
| `head.weight` | 1 | 1 | 1 | AGREE | n/c, equal |

### λ

| parameter | R1 | R2 | R3 | n | L |
|---|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.fn.weight` | n | n | n | AGREE | n/c, equal |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wq.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wk.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wv.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE | n/c, equal |
| `blocks.*.attn.body.wo.weight` | n^1/2 | n^1/2 | n^1/2 L | AGREE | n/c, differ |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.fn.weight` | n | n | n | AGREE | n/c, equal |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w1.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w3.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w2.weight` | n^1/2 | n^1/2 | n^1/2 L | AGREE | n/c, differ |
| `collapse.alpha` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.base` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.fn.weight` | n | n | n | AGREE | n/c, equal |
| `norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `head.weight` | n | n | n | AGREE | n/c, equal |

### 1-β1

| parameter | R1 | R2 | R3 | n | L |
|---|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wq.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wk.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wv.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wo.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.alpha` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.base` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `head.weight` | 1 | 1 | 1 | AGREE | n/c, equal |

### 1-β2

| parameter | R1 | R2 | R3 | n | L |
|---|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.attn.body.wq.weight` | N/A | N/A | N/A | N/A | N/A |
| `blocks.*.attn.body.wk.weight` | N/A | N/A | N/A | N/A | N/A |
| `blocks.*.attn.body.wv.weight` | N/A | N/A | N/A | N/A | N/A |
| `blocks.*.attn.body.wo.weight` | N/A | N/A | N/A | N/A | N/A |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `blocks.*.mlp.body.w1.weight` | N/A | N/A | N/A | N/A | N/A |
| `blocks.*.mlp.body.w3.weight` | N/A | N/A | N/A | N/A | N/A |
| `blocks.*.mlp.body.w2.weight` | N/A | N/A | N/A | N/A | N/A |
| `collapse.alpha` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.base` | 1 | 1 | 1 | AGREE | n/c, equal |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `norm.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
| `head.weight` | 1 | 1 | 1 | AGREE | n/c, equal |
