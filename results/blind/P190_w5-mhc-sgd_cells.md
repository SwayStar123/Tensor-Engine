# P190 w5 (mHC language model, heavy-ball SGD): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (an mHC Llama-style model with 4 Sinkhorn-mixed residual streams,
width n, depth L = number of blocks, reference n = 64, L = 1; one optimizer: SGD with heavy-ball momentum β = 0.9,
U = M, decoupled decay W ← W − ηλW − ηU). Every value is the scaling of a quantity relative to its tuned reference
value, written as a monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic order-one
init, std exactly 0; "(asymmetric)" = a fixed vector or matrix with distinct entries). 29 `named_parameters()` rows;
`blocks.*` = every block index (no answer distinguishes indices).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass as written in the source
  (skip path `Σ_j B_jk X_j` with the source Sinkhorn, 20 rounds, ε = 10⁻⁶).
- **ε:** the question's optimizer has none. Every answer says so; cells `N/A`.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ at its reference value
  (λ exponent = −(η exponent)); R1 and R2 add that stability and feature learning alone do not fix λ. No conversion.
- **β:** the update's only coefficient is the momentum β; reported in the 1−β slot (`1` = fixed). The update has no β2.
- **Update:** the question puts every parameter on heavy-ball SGD; all three answers do (table "update").

## Conversion rules

### 1. Multiplier on the whole sublayer increment (used by R1 and R2): not convertible in L

R1 and R2 each replace every sublayer's update `X⁺ = S(X)`, `S(X)_k = Σ_j B_jk X_j + C_k F`, by

    X⁺ = X + ρ (S(X) − X) = (1 − ρ) X + ρ Σ_j B_jk X_j + ρ C_k F,   ρ = L^-1,

in both sublayers of every block, and give all their exponents in this forward pass (R1: "X⁺ = X + (S(X) − X)/L";
R2: "X⁺ = X + ρ[(BᵀX − X) + C⊗F]", ρ = L^-1; the two forward passes are the same). The multiplier sits on a residual
sum, not on a single matrix's output, so it is converted only if the map is exact. It is not:

- **The ρ on C_k F alone is exact:** ρ C_k F = C_k F' with F' the branch whose last matrix (`wo`, `w2`) is ρ W_B.
  For heavy-ball SGD with W = ρ W_B: G_B = ρ G, so M_B = ρ M and ΔW = ρ ΔW_B = −(ρ² η_B) M, hence η = ρ² η_B,
  ηλ = η_B λ_B (λ = λ_B η_B / η), σ = ρ σ_B; every other parameter sees an identical function and keeps its values.
- **The skip change has no exact map.** The source mixing B is a Sinkhorn output; its last step is a column
  normalisation of a matrix whose rows each sum to at most 1, so its column sums are σ_k = c_k/(c_k + ε) with c_k > 0,
  Σ_k c_k ≤ 4. Hence for **every** input and every parameter value Σ_k (1/σ_k − 1) = ε Σ_k 1/c_k ≥ 16ε/Σ_k c_k ≥ 4ε.
  The modified mixing (1 − ρ) I + ρ B has column sums σ'_k = 1 − ρ(1 − σ_k), so Σ_k (1/σ'_k − 1) ≈ ρ Σ_k (1/σ_k − 1),
  which at near-uniform logits (c_k ≈ 1; e.g. at init, where the projection logits vanish with n and the biases are
  zero) is ≈ 4ε/L < 4ε for L ≥ 2. So no value of the source's parameters reproduces the modified skip: for L > 1 the
  modified forward is a different model. (Numerical check, 20000 random 4 × 4 logit matrices: min Σ_k (1/σ_k − 1) =
  4.000004 ε over Sinkhorn outputs; the modified mixing gives 2.000001 ε, 1.000000 ε, 0.250000 ε at L = 2, 4, 16.)
- **Consequence.** At L = 1 (ρ = 1) the two forward passes are identical, and both answers write every value as one
  monomial (n/64)^a L^b, so their **n-exponents are exact statements about the source model** and are compared
  (status `n AGREE` / `n DIFF`, or `value AGREE` / `value DIFF` for deterministic inits). Their **L-exponents are
  statements about the modified forward** and are marked `L n/c` against R3 in every cell. R1 and R2 use the same
  modified forward, so their L-exponents are comparable with each other: they are equal in every cell. Where R3's
  L-exponent also differs numerically from R1/R2's raw one, the cell says `(raw L differs)` (20 cells, listed below);
  this is information, not a DIFF.
- **Partial map (not applied).** Applying only the exact branch-write part above to R1/R2's `wo` and `w2` rows would
  turn their raw (σ n^-1/2, η L, λ L^-1) into (σ n^-1/2 L^-1, η L^-1, λ L); the skip path would still differ from the
  source, so this is not a conversion to the canonical gauge.
- Both answers say the literal source skip does not transfer over depth with the fixed Sinkhorn ε: R1 bounds the
  stream RMS at init, with L^-1 only on C F, by a constant times q^{2L} + (1 − q^{2L})/(L(1 − q)), q = 4/(4 + ε),
  which tends to 0; R2 states that for the literal skip rule it cannot derive transferable depth exponents.

### 2. Sinkhorn ε over depth (R3): recorded, nothing to convert

R3 keeps the source forward (μ = 1, source skip) and states, as an assumption of its depth rules, that the Sinkhorn's
ε is scaled as L^-1 (ε·L held fixed), so that the retained common stream mode exp(−Θ(εL)) stays Θ(1); with the
source's fixed ε it states the depth loss of that mode stays within a tolerance τ when 4·exp(8H)·L·ε ≤ τ (H a bound on
the mixing logits). This changes a fixed numeric constant, not a multiplier; R3's cells are read as canonical, with
this condition recorded (DIFF item 1).

### 3. Equivalent notations unified

Exponent pairs (a, b) of (n/64, L) → `n^a L^b`; "std zero, value 1", "std zero, value 0.01", an init printed `1` for a
constant gain or gate → `const Θ(1)`; an init printed `1` or (0, 0) for a random tensor (the embedding) → `1` (order-one
entries); "zero vector", zero init printed `0` → `0`; "irrelevant / inapplicable / –" for ε → `N/A`; "β = 0.9 has
exponents (0, 0)", "fixed" → `1`. No ε or decay convention conversion was needed.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Forward pass over depth; every L-exponent (29 rows × init, μ, η, λ, 1−β) | multiplier L^-1 on the whole increment of all 2L sublayers (skip weight 1 − 1/L on the identity), Sinkhorn ε kept at 10⁻⁶ | same as R1 | source forward unchanged; depth rules state the Sinkhorn ε scaled as L^-1 (ε·L fixed), or 4·exp(8H)·L·ε small | Substantive (structural): how the Sinkhorn column-sum leakage (column sums ≤ 4/(4+ε) < 1) is handled as L → ∞. R1, R2: with a fixed ε and L^-1 only on the writes the streams decay to zero, so the skip itself is rescaled. R3: keeps the skip and conditions the depth rules on ε·L fixed. Makes every R1/R2 L-exponent n/c against R3 (rule 1). |
| 2 | Init of `blocks.*.attn.hc.base_post`, `blocks.*.mlp.hc.base_post`, `collapse.base` (3 cells) | const Θ(1) (asymmetric; example (−0.6, −0.2, 0.2, 0.6)) | const Θ(1) (asymmetric) | 0 (source default) | Substantive: whether the four streams' symmetry must be broken by the biases at init. R1, R2: with n^-1-std controller projections the random logits vanish as n grows (R1: O(n^-1/2)), so with equal (zero) biases all streams start with equal writes and collapse weights at leading order; both mark this as beyond the source defaults. R3 gives no reason in its table; its assumptions state that at zero bias and vanishing projection the mixing is uniform and the streams agree after one block. |
| 3 | Init of `blocks.*.attn.hc.base_res`, `blocks.*.mlp.hc.base_res` (2 cells) | 0 | const Θ(1) (asymmetric) | 0 | Substantive: the same question as #2 for the mixing logits. R1 keeps `base_res` zero (asymmetry only in `base_post`, `collapse.base`); R2 also offsets `base_res`, noting that row shifts of its logits are exactly null. |
| 4 | 1−β2, all 29 rows | N/A | N/A | 1 | Convention: the update has no β2; R3 prints a fixed-β column for it. Marked n/c. |

Every n-exponent of every init, μ, η and λ cell agrees across the three answers; the only canonical-side differences
are the bias init values (#2, #3). R1 and R2 agree with each other on every cell except #3.

## AGREE counts (29 parameter rows per quantity)

AGREE / DIFF count the canonical part (n-exponent, or the value for deterministic inits). For the quantities marked †
the L-part of R1/R2 is n/c against R3 in every row; the last two columns give the R1–R2 L comparison and the number of
rows where R3's raw L-exponent differs numerically from theirs.

| table | quantity | AGREE | DIFF | not comparable | L-part: R1 = R2 | raw L: R3 ≠ R1/R2 |
|---|---|---|---|---|---|---|
| Table 1 | update | 29 | 0 | 0 | – | – |
| Table 1 | init std σ † | 24 | 5 | 0 | 29 | 2 |
| Table 1 | forward multiplier μ † | 29 | 0 | 0 | 29 | 0 |
| Table 1 | learning rate η † | 29 | 0 | 0 | 29 | 9 |
| Table 1 | ε | 29 (all N/A) | 0 | 0 | – | – |
| Table 1 | weight decay λ † | 29 | 0 | 0 | 29 | 9 |
| Table 1 | 1−β (momentum) † | 29 | 0 | 0 | 29 | 0 |
| Table 1 | 1−β2 | 0 | 0 | 29 | – | – |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Table 1 | `blocks.*.attn.hc.base_post` | init std σ | const Θ(1) (asymmetric) | const Θ(1) (asymmetric) | 0 |
| Table 1 | `blocks.*.mlp.hc.base_post` | init std σ | const Θ(1) (asymmetric) | const Θ(1) (asymmetric) | 0 |
| Table 1 | `collapse.base` | init std σ | const Θ(1) (asymmetric) | const Θ(1) (asymmetric) | 0 |
| Table 1 | `blocks.*.attn.hc.base_res` | init std σ | 0 | const Θ(1) (asymmetric) | 0 |
| Table 1 | `blocks.*.mlp.hc.base_res` | init std σ | 0 | const Θ(1) (asymmetric) | 0 |

## Raw L-exponents that differ numerically (n/c: R1/R2 in the forward of rule 1, R3 in the source forward)

| parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|
| `blocks.*.attn.body.wo.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 L^-1 |
| `blocks.*.mlp.body.w2.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 L^-1 |
| `blocks.*.attn.hc.alpha_pre` | learning rate η | L | L | L^2 |
| `blocks.*.attn.hc.base_pre` | learning rate η | L | L | L^2 |
| `blocks.*.attn.body.wo.weight` | learning rate η | L | L | L^-1 |
| `blocks.*.mlp.hc.alpha_pre` | learning rate η | L | L | L^2 |
| `blocks.*.mlp.hc.base_pre` | learning rate η | L | L | L^2 |
| `blocks.*.mlp.body.w2.weight` | learning rate η | L | L | L^-1 |
| `collapse.fn.weight` | learning rate η | n^-1 | n^-1 | n^-1 L |
| `collapse.alpha` | learning rate η | 1 | 1 | L |
| `collapse.base` | learning rate η | 1 | 1 | L |
| `blocks.*.attn.hc.alpha_pre` | weight decay λ | L^-1 | L^-1 | L^-2 |
| `blocks.*.attn.hc.base_pre` | weight decay λ | L^-1 | L^-1 | L^-2 |
| `blocks.*.attn.body.wo.weight` | weight decay λ | L^-1 | L^-1 | L |
| `blocks.*.mlp.hc.alpha_pre` | weight decay λ | L^-1 | L^-1 | L^-2 |
| `blocks.*.mlp.hc.base_pre` | weight decay λ | L^-1 | L^-1 | L^-2 |
| `blocks.*.mlp.body.w2.weight` | weight decay λ | L^-1 | L^-1 | L |
| `collapse.fn.weight` | weight decay λ | n | n | n L^-1 |
| `collapse.alpha` | weight decay λ | 1 | 1 | L^-1 |
| `collapse.base` | weight decay λ | 1 | 1 | L^-1 |

## Full canonical cell tables

R1 and R2 columns: n-exponents canonical (exact at L = 1); L-exponents in the forward pass of rule 1. R3: canonical.

### Table 1 (SGD + heavy-ball): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.hc.fn.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.hc.alpha_pre` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.hc.alpha_post` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.hc.alpha_res` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.hc.base_pre` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.hc.base_post` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.hc.base_res` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.norm.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.body.wq.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.body.wk.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.body.wv.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.attn.body.wo.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.hc.fn.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.hc.alpha_post` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.hc.alpha_res` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.hc.base_pre` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.hc.base_post` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.hc.base_res` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.norm.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.body.w1.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.body.w3.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `blocks.*.mlp.body.w2.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `collapse.fn.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `collapse.alpha` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `collapse.base` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `norm.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |
| `head.weight` | SGD + heavy-ball | SGD + heavy-ball | SGD + heavy-ball | AGREE |

### Table 1 (SGD + heavy-ball): init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.fn.weight` | n^-1 | n^-1 | n^-1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_pre` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `blocks.*.attn.hc.alpha_post` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `blocks.*.attn.hc.alpha_res` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `blocks.*.attn.hc.base_pre` | 0 | 0 | 0 | value AGREE · L n/c |
| `blocks.*.attn.hc.base_post` | const Θ(1) (asymmetric) | const Θ(1) (asymmetric) | 0 | value DIFF · L n/c |
| `blocks.*.attn.hc.base_res` | 0 | const Θ(1) (asymmetric) | 0 | value DIFF · L n/c |
| `blocks.*.attn.norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `blocks.*.attn.body.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | n AGREE · L n/c |
| `blocks.*.attn.body.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | n AGREE · L n/c |
| `blocks.*.attn.body.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | n AGREE · L n/c |
| `blocks.*.attn.body.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | n AGREE · L n/c (raw L differs) |
| `blocks.*.mlp.hc.fn.weight` | n^-1 | n^-1 | n^-1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_pre` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_post` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_res` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `blocks.*.mlp.hc.base_pre` | 0 | 0 | 0 | value AGREE · L n/c |
| `blocks.*.mlp.hc.base_post` | const Θ(1) (asymmetric) | const Θ(1) (asymmetric) | 0 | value DIFF · L n/c |
| `blocks.*.mlp.hc.base_res` | 0 | const Θ(1) (asymmetric) | 0 | value DIFF · L n/c |
| `blocks.*.mlp.norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `blocks.*.mlp.body.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | n AGREE · L n/c |
| `blocks.*.mlp.body.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | n AGREE · L n/c |
| `blocks.*.mlp.body.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | n AGREE · L n/c (raw L differs) |
| `collapse.fn.weight` | n^-1 | n^-1 | n^-1 | n AGREE · L n/c |
| `collapse.alpha` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `collapse.base` | const Θ(1) (asymmetric) | const Θ(1) (asymmetric) | 0 | value DIFF · L n/c |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | value AGREE · L n/c |
| `head.weight` | n^-1 | n^-1 | n^-1 | n AGREE · L n/c |

### Table 1 (SGD + heavy-ball): forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.fn.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.body.wq.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.body.wk.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.body.wv.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.body.wo.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `collapse.fn.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `collapse.alpha` | 1 | 1 | 1 | n AGREE · L n/c |
| `collapse.base` | 1 | 1 | 1 | n AGREE · L n/c |
| `norm.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `head.weight` | 1 | 1 | 1 | n AGREE · L n/c |

### Table 1 (SGD + heavy-ball): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | n | n | n | n AGREE · L n/c |
| `blocks.*.attn.hc.fn.weight` | n^-1 L | n^-1 L | n^-1 L | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_pre` | L | L | L^2 | n AGREE · L n/c (raw L differs) |
| `blocks.*.attn.hc.alpha_post` | L | L | L | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_res` | L | L | L | n AGREE · L n/c |
| `blocks.*.attn.hc.base_pre` | L | L | L^2 | n AGREE · L n/c (raw L differs) |
| `blocks.*.attn.hc.base_post` | L | L | L | n AGREE · L n/c |
| `blocks.*.attn.hc.base_res` | L | L | L | n AGREE · L n/c |
| `blocks.*.attn.norm.weight` | n L | n L | n L | n AGREE · L n/c |
| `blocks.*.attn.body.wq.weight` | L | L | L | n AGREE · L n/c |
| `blocks.*.attn.body.wk.weight` | L | L | L | n AGREE · L n/c |
| `blocks.*.attn.body.wv.weight` | L | L | L | n AGREE · L n/c |
| `blocks.*.attn.body.wo.weight` | L | L | L^-1 | n AGREE · L n/c (raw L differs) |
| `blocks.*.mlp.hc.fn.weight` | n^-1 L | n^-1 L | n^-1 L | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_pre` | L | L | L^2 | n AGREE · L n/c (raw L differs) |
| `blocks.*.mlp.hc.alpha_post` | L | L | L | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_res` | L | L | L | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_pre` | L | L | L^2 | n AGREE · L n/c (raw L differs) |
| `blocks.*.mlp.hc.base_post` | L | L | L | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_res` | L | L | L | n AGREE · L n/c |
| `blocks.*.mlp.norm.weight` | n L | n L | n L | n AGREE · L n/c |
| `blocks.*.mlp.body.w1.weight` | L | L | L | n AGREE · L n/c |
| `blocks.*.mlp.body.w3.weight` | L | L | L | n AGREE · L n/c |
| `blocks.*.mlp.body.w2.weight` | L | L | L^-1 | n AGREE · L n/c (raw L differs) |
| `collapse.fn.weight` | n^-1 | n^-1 | n^-1 L | n AGREE · L n/c (raw L differs) |
| `collapse.alpha` | 1 | 1 | L | n AGREE · L n/c (raw L differs) |
| `collapse.base` | 1 | 1 | L | n AGREE · L n/c (raw L differs) |
| `norm.weight` | n | n | n | n AGREE · L n/c |
| `head.weight` | n^-1 | n^-1 | n^-1 | n AGREE · L n/c |

### Table 1 (SGD + heavy-ball): ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.hc.fn.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.hc.alpha_pre` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.hc.alpha_post` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.hc.alpha_res` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.hc.base_pre` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.hc.base_post` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.hc.base_res` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.norm.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.body.wq.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.body.wk.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.body.wv.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.attn.body.wo.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.hc.fn.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.hc.alpha_pre` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.hc.alpha_post` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.hc.alpha_res` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.hc.base_pre` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.hc.base_post` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.hc.base_res` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.norm.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.body.w1.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.body.w3.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.mlp.body.w2.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `collapse.fn.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `collapse.alpha` | N/A | N/A | N/A | AGREE (N/A) |
| `collapse.base` | N/A | N/A | N/A | AGREE (N/A) |
| `norm.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `head.weight` | N/A | N/A | N/A | AGREE (N/A) |

### Table 1 (SGD + heavy-ball): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | n^-1 | n^-1 | n^-1 | n AGREE · L n/c |
| `blocks.*.attn.hc.fn.weight` | n L^-1 | n L^-1 | n L^-1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_pre` | L^-1 | L^-1 | L^-2 | n AGREE · L n/c (raw L differs) |
| `blocks.*.attn.hc.alpha_post` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_res` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.attn.hc.base_pre` | L^-1 | L^-1 | L^-2 | n AGREE · L n/c (raw L differs) |
| `blocks.*.attn.hc.base_post` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.attn.hc.base_res` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.attn.norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | n AGREE · L n/c |
| `blocks.*.attn.body.wq.weight` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.attn.body.wk.weight` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.attn.body.wv.weight` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.attn.body.wo.weight` | L^-1 | L^-1 | L | n AGREE · L n/c (raw L differs) |
| `blocks.*.mlp.hc.fn.weight` | n L^-1 | n L^-1 | n L^-1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_pre` | L^-1 | L^-1 | L^-2 | n AGREE · L n/c (raw L differs) |
| `blocks.*.mlp.hc.alpha_post` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_res` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_pre` | L^-1 | L^-1 | L^-2 | n AGREE · L n/c (raw L differs) |
| `blocks.*.mlp.hc.base_post` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_res` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.mlp.norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w1.weight` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w3.weight` | L^-1 | L^-1 | L^-1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w2.weight` | L^-1 | L^-1 | L | n AGREE · L n/c (raw L differs) |
| `collapse.fn.weight` | n | n | n L^-1 | n AGREE · L n/c (raw L differs) |
| `collapse.alpha` | 1 | 1 | L^-1 | n AGREE · L n/c (raw L differs) |
| `collapse.base` | 1 | 1 | L^-1 | n AGREE · L n/c (raw L differs) |
| `norm.weight` | n^-1 | n^-1 | n^-1 | n AGREE · L n/c |
| `head.weight` | n | n | n | n AGREE · L n/c |

### Table 1 (SGD + heavy-ball): 1-β (momentum β; the question's β1 slot)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.fn.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_pre` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_post` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.alpha_res` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.base_pre` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.base_post` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.hc.base_res` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.norm.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.body.wq.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.body.wk.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.body.wv.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.attn.body.wo.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `collapse.fn.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `collapse.alpha` | 1 | 1 | 1 | n AGREE · L n/c |
| `collapse.base` | 1 | 1 | 1 | n AGREE · L n/c |
| `norm.weight` | 1 | 1 | 1 | n AGREE · L n/c |
| `head.weight` | 1 | 1 | 1 | n AGREE · L n/c |

### Table 1 (SGD + heavy-ball): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `embed.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.hc.fn.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.hc.alpha_pre` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.hc.alpha_post` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.hc.alpha_res` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.hc.base_pre` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.hc.base_post` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.hc.base_res` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.norm.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.body.wq.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.body.wk.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.body.wv.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.attn.body.wo.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.hc.fn.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.hc.alpha_pre` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.hc.alpha_post` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.hc.alpha_res` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.hc.base_pre` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.hc.base_post` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.hc.base_res` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.norm.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.body.w1.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.body.w3.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `blocks.*.mlp.body.w2.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `collapse.fn.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `collapse.alpha` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `collapse.base` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `norm.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
| `head.weight` | N/A | N/A | 1 | n/c (no β2 in this update) |
