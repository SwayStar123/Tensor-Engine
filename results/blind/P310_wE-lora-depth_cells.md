# P310-wE-lora-depth canonical cell comparison

## Canonical gauge and conventions

- The question specifies one optimizer table. Table 1 covers AdamW on the eight adapter roles. The base is a frozen checkpoint and its parameter names are listed in the frozen inventory.
- Each monomial scales a hyperparameter relative to its value at `(n, L, r) = (64, 1, 8)`. An omitted axis has exponent zero. `1` is order-one scaling, `0` is exactly zero initialization, and `N/A` means the quantity is inapplicable. For initialization, `const Θ(1)` would denote a deterministic order-one value with zero entrywise standard deviation.
- The forward pass uses `μ = 1` throughout, including the supplied `α/r = 1`, with each residual branch as written. All three answers use this gauge.
- AdamW uses bias correction and `U = m̂ / (√v̂ + ε)`. An ε matched to gradient entries of scale `s` has scale `s`. Decay is decoupled, `W ← (1 − ηλ)W − ηU`. The reported λ values preserve a tuned nonzero per-step fractional shrinkage `ηλ`.
- The β columns give scaling factors for `1−β1` and `1−β2`. The factor `1` corresponds to fixed betas, `β1 = 0.9` and `β2 = 0.95`.
- The wildcard `h.*` covers `h.0` through `h.(L−1)`. The reports give block-role rules with no index-specific exceptions.

## Conversion rules

**Forward gauge.** Each answer gives its adapter values with `μ = 1` and uses the checkpoint as stored. The `L^-1` factors discussed for the checkpoint's branch-end projections or the corresponding adapter rates belong to the stored tensors or their updates. They describe scaling choices for families of models. Extraction uses the identity map on every parameter and its AdamW state, so the forward function, gradients, and update are identical between the reported and canonical gauge.

**Adam ε and decay.** Each answer places ε outside the root, in the same units as `√v̂`. The denominator and decoupled shrinkage already match the canonical formulas, so ε, η and λ carry over with their reported exponents. The question's single update uses the AdamW normalization above.

**Notation.** A triple `(a, b, c)` over `(n, L, r)` is written as `n^a L^b r^c` with zero powers omitted. Exactly zero init maps to `0` and fixed betas to `1`. R1's `η₀` is tabulated under its stated gradient-matched ε choice. Its prose multiplier for an arbitrary ε has order one for that choice, so the rate exponents carry over. The comparison preserves exact powers of `r` over the admissible finite values.

## DIFF list

| # | Cells | Classification and basis |
|---|---|---|
| 1 | Table 1, all four `A.weight` init stds | **Substantive.** R1 uses independent source Kaiming initialization, `n^-1/2`. R2 gives `n^-1`, assuming the initialized A acts with a coherent component on learned input changes and qualifying its maximality across scaling axes. R3 gives `n^-1 r^1/2` to keep the input-to-bottleneck RMS gain bounded even for changes correlated with the initialized A. |
| 2 | Table 1, ε for `c_attn.B.weight` and `c_fc.B.weight` | **Substantive.** R1 gives `n^-1 L^-1`, matching the first B gradient with an order-one initialized bottleneck feature. R2 gives `n^-3/2 L^-1` and allows ε to fall relative to the gradient during training. R3 gives `n^-3/2 L^-1 r^1/2`, matching the first B gradient with initialized bottleneck feature RMS of order `n^-1/2 r^1/2`. R1 also describes a larger later gradient when a downstream adapter becomes active. |
| 3 | Table 1, ε for `c_proj.B.weight` and `c_out.B.weight` | **Substantive.** The same choices for B yield `n^-1`, `n^-3/2`, and `n^-3/2 r^1/2`, respectively. These branch-end rows lack the `L^-1` factor present in the branch-interior ε rows. |

**Scope of the claims.** R1 gives initial and unamplified balances and argues that stacked adapters with the stated Kaiming scale can amplify a later bottleneck update. R2 qualifies the A rows as unchecked for maximality and relies on assumptions about the gradient scale during training and alignment. R3 proposes a conditional two-step scaling with smaller initial bottleneck features and a first B-only feature change that can vanish as `r/n → 0`. R1 and R3 explicitly flag the finite bound on `r`. These qualifications describe the scope of the reported values and are outside the cell counts.

**Scope of the rows.** All three assign AdamW to every adapter and leave all checkpoint tensors frozen. The reports vary in how much pretraining and stored-checkpoint information they provide. The frozen inventory records their common fine-tuning use. There are zero optimizer-assignment DIFFs and zero convention or extraction DIFFs among the adapter cells.

## AGREE counts

Each count is per displayed adapter role. `AGREE` means identical canonical scaling entries, `DIFF` means differing comparable entries, and `n/c` means a comparison is unavailable. Agreement in scaling does not resolve the assumptions under which a source proposes it.

| Table | Quantity | AGREE | DIFF | n/c |
|---|---|---:|---:|---:|
| Table 1 | Init std σ | 4 | 4 | 0 |
| Table 1 | Forward multiplier μ | 8 | 0 | 0 |
| Table 1 | Learning rate η | 8 | 0 | 0 |
| Table 1 | Adam ε | 4 | 4 | 0 |
| Table 1 | Weight decay λ | 8 | 0 | 0 |
| Table 1 | 1−β1 | 8 | 0 | 0 |
| Table 1 | 1−β2 | 8 | 0 | 0 |
| **Table 1 total** | **Seven scaling quantities** | **48** | **8** | **0** |

Update assignment agrees on all eight adapter roles and is counted separately.

## Raw DIFF cells

The tuples give the exact reported powers of `(n, L, r)` before canonical presentation, with common typography.

| Table | Parameter | Quantity | R1 | R2 | R3 | DIFF # |
|---|---|---|---|---|---|---|
| Table 1 | `h.*.c_attn.A.weight` | Init std σ | `(−1/2, 0, 0)` | `(−1, 0, 0)` | `(−1, 0, 1/2)` | 1 |
| Table 1 | `h.*.c_proj.A.weight` | Init std σ | `(−1/2, 0, 0)` | `(−1, 0, 0)` | `(−1, 0, 1/2)` | 1 |
| Table 1 | `h.*.c_fc.A.weight` | Init std σ | `(−1/2, 0, 0)` | `(−1, 0, 0)` | `(−1, 0, 1/2)` | 1 |
| Table 1 | `h.*.c_out.A.weight` | Init std σ | `(−1/2, 0, 0)` | `(−1, 0, 0)` | `(−1, 0, 1/2)` | 1 |
| Table 1 | `h.*.c_attn.B.weight` | Adam ε | `(−1, −1, 0)` | `(−3/2, −1, 0)` | `(−3/2, −1, 1/2)` | 2 |
| Table 1 | `h.*.c_proj.B.weight` | Adam ε | `(−1, 0, 0)` | `(−3/2, 0, 0)` | `(−3/2, 0, 1/2)` | 3 |
| Table 1 | `h.*.c_fc.B.weight` | Adam ε | `(−1, −1, 0)` | `(−3/2, −1, 0)` | `(−3/2, −1, 1/2)` | 2 |
| Table 1 | `h.*.c_out.B.weight` | Adam ε | `(−1, 0, 0)` | `(−3/2, 0, 0)` | `(−3/2, 0, 1/2)` | 3 |

## Full canonical cell tables

### Table 1 · AdamW fine-tuning

#### Update assignment

| Parameter | Update | R1 | R2 | R3 | Status |
|---|---|---|---|---|---|
| `h.*.c_attn.A.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_attn.B.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_proj.A.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_proj.B.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_fc.A.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_fc.B.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_out.A.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_out.B.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |

#### Init std σ

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | `n^-1/2` | `n^-1` | `n^-1 r^1/2` | DIFF |
| `h.*.c_attn.B.weight` | `0` | `0` | `0` | AGREE |
| `h.*.c_proj.A.weight` | `n^-1/2` | `n^-1` | `n^-1 r^1/2` | DIFF |
| `h.*.c_proj.B.weight` | `0` | `0` | `0` | AGREE |
| `h.*.c_fc.A.weight` | `n^-1/2` | `n^-1` | `n^-1 r^1/2` | DIFF |
| `h.*.c_fc.B.weight` | `0` | `0` | `0` | AGREE |
| `h.*.c_out.A.weight` | `n^-1/2` | `n^-1` | `n^-1 r^1/2` | DIFF |
| `h.*.c_out.B.weight` | `0` | `0` | `0` | AGREE |

#### Forward multiplier μ

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_attn.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_proj.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_proj.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_fc.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_fc.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_out.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_out.B.weight` | `1` | `1` | `1` | AGREE |

#### Learning rate η

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `h.*.c_attn.B.weight` | `r^-1` | `r^-1` | `r^-1` | AGREE |
| `h.*.c_proj.A.weight` | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `h.*.c_proj.B.weight` | `L^-1 r^-1` | `L^-1 r^-1` | `L^-1 r^-1` | AGREE |
| `h.*.c_fc.A.weight` | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `h.*.c_fc.B.weight` | `r^-1` | `r^-1` | `r^-1` | AGREE |
| `h.*.c_out.A.weight` | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `h.*.c_out.B.weight` | `L^-1 r^-1` | `L^-1 r^-1` | `L^-1 r^-1` | AGREE |

#### Adam ε

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | `L^-1 r^-1` | `L^-1 r^-1` | `L^-1 r^-1` | AGREE |
| `h.*.c_attn.B.weight` | `n^-1 L^-1` | `n^-3/2 L^-1` | `n^-3/2 L^-1 r^1/2` | DIFF |
| `h.*.c_proj.A.weight` | `L^-1 r^-1` | `L^-1 r^-1` | `L^-1 r^-1` | AGREE |
| `h.*.c_proj.B.weight` | `n^-1` | `n^-3/2` | `n^-3/2 r^1/2` | DIFF |
| `h.*.c_fc.A.weight` | `L^-1 r^-1` | `L^-1 r^-1` | `L^-1 r^-1` | AGREE |
| `h.*.c_fc.B.weight` | `n^-1 L^-1` | `n^-3/2 L^-1` | `n^-3/2 L^-1 r^1/2` | DIFF |
| `h.*.c_out.A.weight` | `L^-1 r^-1` | `L^-1 r^-1` | `L^-1 r^-1` | AGREE |
| `h.*.c_out.B.weight` | `n^-1` | `n^-3/2` | `n^-3/2 r^1/2` | DIFF |

#### Weight decay λ

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | `n` | `n` | `n` | AGREE |
| `h.*.c_attn.B.weight` | `r` | `r` | `r` | AGREE |
| `h.*.c_proj.A.weight` | `n` | `n` | `n` | AGREE |
| `h.*.c_proj.B.weight` | `L r` | `L r` | `L r` | AGREE |
| `h.*.c_fc.A.weight` | `n` | `n` | `n` | AGREE |
| `h.*.c_fc.B.weight` | `r` | `r` | `r` | AGREE |
| `h.*.c_out.A.weight` | `n` | `n` | `n` | AGREE |
| `h.*.c_out.B.weight` | `L r` | `L r` | `L r` | AGREE |

#### 1−β1

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_attn.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_proj.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_proj.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_fc.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_fc.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_out.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_out.B.weight` | `1` | `1` | `1` | AGREE |

#### 1−β2

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_attn.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_proj.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_proj.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_fc.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_fc.B.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_out.A.weight` | `1` | `1` | `1` | AGREE |
| `h.*.c_out.B.weight` | `1` | `1` | `1` | AGREE |

### Frozen checkpoint inventory

The entries below are common to R1, R2, and R3 in fine-tuning. Each tensor enters the forward pass as stored, so its fine-tuning init and optimizer quantities are `N/A`.

| Parameter | Update | σ | μ | η | ε | λ | 1−β1 | 1−β2 |
|---|---|---|---|---|---|---|---|---|
| `wte.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `wpe.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.ln_1.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.ln_1.bias` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.c_attn.base.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.c_attn.base.bias` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.c_proj.base.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.c_proj.base.bias` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.ln_2.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.ln_2.bias` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.c_fc.base.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.c_fc.base.bias` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.c_out.base.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `h.*.c_out.base.bias` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `ln_f.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `ln_f.bias` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
| `lm_head.weight` | Frozen | N/A | `1` | N/A | N/A | N/A | N/A | N/A |
