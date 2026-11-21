# P180 w4 (ViT, Muon on block matrices + AdamW elsewhere): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`ViT(width=n, n_layer=L)`, reference n = 64, L = 1). Every value is the
scaling of a quantity relative to its tuned reference value, written as a monomial in n and L (`1` = no scaling, `0` = zero
init, `const Θ(1)` = deterministic order-one init whose std is exactly 0, `N/A` = the quantity does not exist for that
update). The question has one optimizer configuration (its "Table 1": Muon on `blocks.*.{qkv,proj,fc1,fc2}.weight`, AdamW on
every other tensor), so there is one table, with an "update" column. `blocks.*` rows: every answer gives every block index
the same value (no index-dependent rule), so no row is split.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂ outside the root, `m̂ / (√v̂ + ε)`. If a parameter's gradient entries have
  scale s, an ε tracking it scales as s.
- **Muon ε:** the Newton–Schulz input normaliser in `N / (‖N‖_F + ε)`, Frobenius-norm units; shown as `NS: ...`.
- **Weight decay:** decoupled, `W ← W − ηλW − ηU`.
- **Muon lr:** η multiplies the question's `U = 0.2·√max(fan_out, fan_in)·O`. Every answer uses exactly this U (each states the
  0.2·√max(fan_out, fan_in) factor as part of its update), so no shape conversion was needed.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed. For Muon rows the 1 − β1 column holds 1 − (Muon's Nesterov momentum
  coefficient 0.95); 1 − β2 is `N/A` on Muon rows for all three answers (the question's Muon update has no second moment).

## Conversion rules

### 1. Residual-branch multiplier on the affine branch exits (used by two answers: R1 and R2)

R1 and R2 write each block as `x' = x + s·proj(y)` and `x'' = x' + s·fc2(gelu(fc1(ln_2(x'))))` with s = L^-1, every parameter
multiplier μ = 1. `proj` and `fc2` are affine maps, so `s·(W_B y + b_B) = (s W_B) y + (s b_B)`: the multiplier sits on the
output of one matrix and one bias vector, each entering the forward pass only there. Define the canonical tensors
W = s W_B and b = s b_B for `proj.{weight,bias}` and `fc2.{weight,bias}`. Then the network function is identical,
f_R(θ, W_B, b_B) = f_canonical(θ, s W_B, s b_B), for every input and every value of the other parameters θ.

- **Gradients.** ∂ℓ/∂W_B = s ∂ℓ/∂W and ∂ℓ/∂b_B = s ∂ℓ/∂b at every step (chain rule through a fixed linear map).
- **AdamW (the biases).** m_B = s m and v_B = s² v exactly (bias correction is a common scalar). The step is
  Δb_B = −η_B m̂_B / (√v̂_B + ε_B) = −η_B m̂ / (√v̂ + ε_B / s), so Δb = s Δb_B = −(s η_B) m̂ / (√v̂ + ε_B / s):
  **η = s η_B, ε = ε_B / s** (outside-root convention).
- **Decay.** b_B ← (1 − η_B λ_B) b_B maps to b ← (1 − η_B λ_B) b, so ηλ = η_B λ_B: **λ = λ_B / s**.
- **Muon (the weights).** The momentum is linear in the gradient, so M_B = s M and N_B = s N. The normalised input is
  N_B / (‖N_B‖_F + ε_B) = N / (‖N‖_F + ε_B / s), so the Newton–Schulz iterate, O and U (the shape is unchanged, so
  0.2·√max(fan_out, fan_in) is the same) are identical when **NS ε = ε_B / s**. ΔW = s ΔW_B = −(s η_B) U: **η = s η_B**;
  decay as above, **λ = λ_B / s**.
- **Init.** σ = s σ_B.
- **Everything else.** Because the function, and therefore the whole trajectory, is identical, the gradient of every other
  parameter (`ln_1`, `qkv`, `ln_2`, `fc1`, the stem, `ln_f`, `head`) is identical in the two gauges at every step; their
  hyperparameters, ε included, carry over unchanged. The L^-1 that the multiplier puts on the branch-interior gradients in
  R1's and R2's gauge is carried in the canonical gauge by the trained exit tensors themselves; R1's and R2's interior ε
  (n^-1 L^-1) and NS ε (L^-1) already contain it.
- **Exactness.** The map holds through training, not only at init, for AdamW with any betas and ε, decoupled decay and Muon
  with its NS ε. At L = 1 (s = 1) the two gauges coincide, so the reference constants are the same. A numerical check
  (a toy residual block with a Muon exit matrix and an AdamW exit bias, six steps, large ε so ε matters, s = 1/4) gives a
  maximum difference of exactly 0 between the two gauges for every tensor; leaving ε unrescaled gives a nonzero difference.

With s = L^-1 the rule is η × L^-1, ε × L, NS ε × L, λ × L, σ × L^-1. Applied to R1's and R2's rows (identical in both):

| rows | raw (σ, η, ε, λ) | canonical (σ, η, ε, λ) |
|---|---|---|
| `blocks.*.proj.weight`, `blocks.*.fc2.weight` (Muon) | n^-1/2, n^-1/2, NS: L^-1, n^1/2 | n^-1/2 L^-1, n^-1/2 L^-1, NS: 1, n^1/2 L |
| `blocks.*.proj.bias`, `blocks.*.fc2.bias` (AdamW) | n^-1/2, 1, n^-1 L^-1, 1 | n^-1/2 L^-1, L^-1, n^-1, L |

No other row of any answer needed conversion. R3 already uses the canonical gauge (μ = 1, no branch multiplier).

### 2. Equivalent notations unified

Exponent pairs (a, b) over ((n/64), L) written as monomials; "0 std, value 1" / "starts at 1" and an init `1` on a LayerNorm
gain → `const Θ(1)`; "0 std, value 0" / "starts at 0" and an init `0` → `0`; "keep all β fixed" / "momentum exponents (0,0)"
→ `1`. Muon-row ε entries of every answer are the Newton–Schulz normaliser ε, labelled `NS:`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | init σ of the random biases `blocks.*.qkv.bias`, `blocks.*.fc1.bias`, `head.bias` (3 cells) | n^-1/2 | n^-1/2 | 1 | Substantive (n exponent of a random bias init). R1 and R2 keep the source default (uniform with bound 1/√fan_in, fan_in ∝ n) and both say this exponent is a choice, not uniquely determined: zero or bounded order-one bias inits are also stable. R3 gives order-one entries (exponent 0) without a reason specific to these cells. |
| 2 | init σ of the branch-exit biases `blocks.*.proj.bias`, `blocks.*.fc2.bias` (2 cells) | n^-1/2 L^-1 | n^-1/2 L^-1 | L^-1 | Substantive, same question as #1 (the n exponent); the L^-1 agrees after conversion rule 1. R1 and R2 give the same reason as in #1. |

Every other cell (update assignment, every multiplier, learning rate, ε, NS ε, weight decay and β) agrees after conversion.
R1 and R2 agree with each other on every cell.

Qualifiers attached to agreeing cells (not DIFFs): R1 and R2 both say weight decay is left undetermined by stability and
feature learning, and that their λ column only keeps the per-step shrink ηλ fixed; R3's λ column also keeps ηλ fixed, without
that remark. R1 and R2 both note the key slice of `blocks.*.qkv.bias` has an exactly zero gradient (softmax cancels a shift
common to all keys), so the tensor's rule is set by its query and value slices; R3 gives one rule for the whole tensor without
that remark. R1 notes that with an exact polar map the NS ε would be irrelevant; all three give it for the finite iteration.

## AGREE counts (19 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable | N/A (all three) |
|---|---|---|---|---|---|
| Table 1 | update | 19 | 0 | 0 | 0 |
| Table 1 | σ | 14 | 5 | 0 | 0 |
| Table 1 | μ | 19 | 0 | 0 | 0 |
| Table 1 | η | 19 | 0 | 0 | 0 |
| Table 1 | ε | 19 | 0 | 0 | 0 |
| Table 1 | λ | 19 | 0 | 0 | 0 |
| Table 1 | 1-β1 | 19 | 0 | 0 | 0 |
| Table 1 | 1-β2 | 15 | 0 | 0 | 4 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Table 1 | `blocks.*.qkv.bias` | σ | n^-1/2 | n^-1/2 | 1 |
| Table 1 | `blocks.*.proj.bias` | σ | n^-1/2 L^-1 | n^-1/2 L^-1 | L^-1 |
| Table 1 | `blocks.*.fc1.bias` | σ | n^-1/2 | n^-1/2 | 1 |
| Table 1 | `blocks.*.fc2.bias` | σ | n^-1/2 L^-1 | n^-1/2 L^-1 | L^-1 |
| Table 1 | `head.bias` | σ | n^-1/2 | n^-1/2 | 1 |

## Full canonical cell tables

### Table 1: update (optimizer)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | AdamW | AdamW | AdamW | AGREE |
| `patch_embed.bias` | AdamW | AdamW | AdamW | AGREE |
| `pos_embed.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.ln_1.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.ln_1.bias` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.qkv.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.qkv.bias` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.proj.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.proj.bias` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.ln_2.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.ln_2.bias` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.fc1.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.fc1.bias` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.fc2.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.fc2.bias` | AdamW | AdamW | AdamW | AGREE |
| `ln_f.weight` | AdamW | AdamW | AdamW | AGREE |
| `ln_f.bias` | AdamW | AdamW | AdamW | AGREE |
| `head.weight` | AdamW | AdamW | AdamW | AGREE |
| `head.bias` | AdamW | AdamW | AdamW | AGREE |

### Table 1: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.ln_1.bias` | 0 | 0 | 0 | AGREE |
| `blocks.*.qkv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.qkv.bias` | n^-1/2 | n^-1/2 | 1 | DIFF |
| `blocks.*.proj.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.proj.bias` | n^-1/2 L^-1 | n^-1/2 L^-1 | L^-1 | DIFF |
| `blocks.*.ln_2.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.ln_2.bias` | 0 | 0 | 0 | AGREE |
| `blocks.*.fc1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.fc1.bias` | n^-1/2 | n^-1/2 | 1 | DIFF |
| `blocks.*.fc2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.fc2.bias` | n^-1/2 L^-1 | n^-1/2 L^-1 | L^-1 | DIFF |
| `ln_f.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `ln_f.bias` | 0 | 0 | 0 | AGREE |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.bias` | n^-1/2 | n^-1/2 | 1 | DIFF |

### Table 1: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.bias` | 1 | 1 | 1 | AGREE |
| `ln_f.weight` | 1 | 1 | 1 | AGREE |
| `ln_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Table 1: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.qkv.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.proj.bias` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.ln_2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.fc1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.fc2.bias` | L^-1 | L^-1 | L^-1 | AGREE |
| `ln_f.weight` | 1 | 1 | 1 | AGREE |
| `ln_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Table 1: ε (AdamW rows: Adam ε added to √v̂; Muon rows: `NS:` Newton–Schulz normaliser ε added to ‖N‖_F)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `patch_embed.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `pos_embed.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.ln_1.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.ln_1.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.qkv.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.qkv.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.proj.weight` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `blocks.*.proj.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.ln_2.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.ln_2.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.fc1.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.fc1.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.fc2.weight` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `blocks.*.fc2.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `ln_f.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `ln_f.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Table 1: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.qkv.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.weight` | n^1/2 L | n^1/2 L | n^1/2 L | AGREE |
| `blocks.*.proj.bias` | L | L | L | AGREE |
| `blocks.*.ln_2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.fc1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.weight` | n^1/2 L | n^1/2 L | n^1/2 L | AGREE |
| `blocks.*.fc2.bias` | L | L | L | AGREE |
| `ln_f.weight` | 1 | 1 | 1 | AGREE |
| `ln_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | n | n | n | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Table 1: 1-β1 (Muon rows: 1 − Muon momentum coefficient)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.bias` | 1 | 1 | 1 | AGREE |
| `ln_f.weight` | 1 | 1 | 1 | AGREE |
| `ln_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Table 1: 1-β2 (Muon rows: N/A, the Muon update has no second moment)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.weight` | N/A | N/A | N/A | N/A |
| `blocks.*.qkv.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.weight` | N/A | N/A | N/A | N/A |
| `blocks.*.proj.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.weight` | N/A | N/A | N/A | N/A |
| `blocks.*.fc1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.weight` | N/A | N/A | N/A | N/A |
| `blocks.*.fc2.bias` | 1 | 1 | 1 | AGREE |
| `ln_f.weight` | 1 | 1 | 1 | AGREE |
| `ln_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

