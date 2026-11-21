# P310-wE-llama-unit-muon canonical cell comparison

## Canonical gauge and conventions

- Table 1 is the question's mixed recipe. Seven matrices per block use Muon, and the other five parameter roles use AdamW. Each `blocks.*` row applies to every block index.
- Values are exact scaling powers in the model size `n` and block count `L`, relative to `n = 256, L = 1`. Omitted powers are zero. `1` means no scaling, `0` denotes zero init, and `const Θ(1)` denotes a deterministic order-one gain with exactly zero standard deviation.
- The forward pass uses the model source as written. Every parameter multiplier and both residual-branch factors are `1`. The effective initialization scale is carried by the stored parameter.
- AdamW uses `m̂ / (√v̂ + ε)`. Its ε is in per-coordinate gradient units. The prefix `NS:` means ε in the Newton–Schulz input `D / (‖D‖_F + ε)`, in Frobenius-norm units.
- Decoupled weight decay is `W ← (1 − ηλ)W − ηU`. Muon η multiplies the question's full update `U = 0.2·√max(fan_out, fan_in)·O`.
- The first momentum field is `1−β1` for AdamW and `1−β_M` for Muon. The value `1` records a fixed coefficient. In the second field, Muon has `N/A` because it has a single coefficient. These cells count as `n/c`. Each displayed parameter role contributes one cell per quantity.

## Conversion rules

### Absorb each forward factor at its projection

Let `W_s` be a stored source-gauge matrix, `W = c W_s` its canonical matrix, and `c > 0` the actual size-dependent multiplier including its reference constant. For an individual projection, `c(W_s x) = Wx`. This equality preserves the arguments of QK RMSNorm, RoPE, attention and SiLU exactly when the factor was on their input projection. For the two residual additions, the attention branch ends in the bias-free `wo` and the MLP branch ends in the bias-free `w2`. Each addition is of the form `x + a_L μ W_s h`, so `c = a_L μ` on that exit matrix preserves the entire sum with the skip term exactly. The same projection identity applies to the readout.

The loss at every batch is equal under the change of variables, and `G_s = c G` for the two coordinate systems. Apply the identities simultaneously to all rescaled matrices.

- **Initialization and learning rate.** The canonical standard deviation is `σ = c σ_s`, and `μ = 1`. With the update transforms below, `U_s = U`, so `η = c η_s` maps the parameter step exactly.
- **AdamW.** Adam starts with zero state. With the same fixed betas and bias correction, the first and second moments satisfy `m̂_s = c m̂` and `v̂_s = c² v̂`. Hence `m̂_s / (√v̂_s + ε_s) = m̂ / (√v̂ + ε_s/c)`. Use `ε = ε_s/c`. All three report outside-root ε, so the convention itself requires no change of powers.
- **Muon.** With the same momentum and zero initial state, the linear filter gives `M_s = c M` and `D_s = c D`. Thus `D_s / (‖D_s‖_F + ε_s) = D / (‖D‖_F + ε_s/c)`. Use `ε = ε_s/c` in Frobenius-norm units. The input to every fixed Newton–Schulz iteration is identical and the shape is unchanged, so the resulting `O` and `U` are identical. No ideal-polar approximation is required for this equality.
- **Decay.** The scalar multiplying the weight is preserved when `ηλ = η_s λ_s`. Since `η = c η_s`, use `λ = λ_s/c`.
- **Other parameters.** For any parameter with `c = 1`, the loss identity gives the same gradient in the two descriptions. Its optimizer state and hyperparameters, including ε, are unchanged. In particular, the exit matrix carries the branch factor in the gradient of each upstream parameter. Because the argument applies at each step, the mapped updates preserve the trajectory.

| Matrices | Factor `c` in R1 and R2 | Factor `c` in R3 |
| --- | --- | --- |
| `blocks.*.mixer.wq.weight`, `wk.weight`, `wv.weight` | `n^-1/2` | `n^-1/2` |
| `blocks.*.mlp.w1.weight`, `w3.weight` | `n^-1/2` | `n^-1/2` |
| `blocks.*.mixer.wo.weight`, `blocks.*.mlp.w2.weight` | `n^-1/2` × separate `L^-1` | `n^-1/2 L^-1` on the projection |
| `out.weight` | `n^-1` | `n^-1` |
| Embedding and three RMSNorm gain roles | `1` | `1` |

### Check the Muon shape factor

For `wq` and `wo` both fans equal `n`. For `wk` and `wv` the input fan is `n` and the output fan is at most `n`. For `w1`, `w2` and `w3` the larger fan is `11n/4`. The shape factor is thus exactly `0.2√n` on each attention projection and `0.2√(11n/4)` on each SwiGLU matrix, with scaling `n^1/2` and no power of `L`. Each answer's η already multiplies this same shaped update. The only learning-rate change is the stored-matrix change of variables above.

## DIFF list

| Class | Where | Reading |
| --- | --- | --- |
| **Extraction** | `blocks.*.mixer.wv.weight`, ε and λ | R1 prints three entries after η where the header has two fields. Left-to-right header alignment gives raw ε `NS: 1`, λ `n^-1/2 L^-1` and an unlabelled trailing `1`. The canonical cells use that alignment and are flagged DIFF. R1's prose puts every block matrix's ε at the stored Frobenius scale `n^-1/2 L^-1` and holds `ηλ` fixed, which gives raw λ `1` at the tabulated η. That prose reading maps to `NS: L^-1` and `n^1/2`, the values in R2 and R3. R1 gives no explicit correction to the row. |
| **Convention** | Both residual factors and the forward μ of `wo.weight` and `w2.weight` | R1 and R2 put `L^-1` on each branch output at the addition. R3 includes it in the corresponding exit projection. Each has the same net matrix factor, and all affected canonical cells agree. |
| **Scope of assumptions** | Rank in the Muon explanation | R1 and R2 discuss gradient and momentum rank bounds that are independent of `n` at fixed token and step counts. R3 states a premise that the gradient rank is at least as large as each fan and conditions the Muon response on input overlap and on significant singular directions surviving Newton–Schulz. The update assignment and shape factor agree across all three answers. This premise is recorded separately from the hyperparameter cells. |

The two canonical DIFF marks are extraction flags. Under the header-aligned reading, the comparison identifies zero unambiguous substantive cell disagreements.

## AGREE counts

| Table | Quantity | AGREE | DIFF | n/c |
| --- | --- | --- | --- | --- |
| 1 | Update assignment | 12 | 0 | 0 |
| 1 | Init σ | 12 | 0 | 0 |
| 1 | Forward multiplier μ | 12 | 0 | 0 |
| 1 | Learning rate η | 12 | 0 | 0 |
| 1 | Epsilon ε | 11 | 1 | 0 |
| 1 | Weight decay λ | 11 | 1 | 0 |
| 1 | 1−β1 / 1−β_M | 12 | 0 | 0 |
| 1 | 1−β2 | 5 | 0 | 7 |
| 1 | All hyperparameters | 75 | 2 | 7 |
| 1 | Including update assignments | 87 | 2 | 7 |

## Raw DIFF cells

These are source-gauge entries in common notation, before moving the multipliers into the stored tensors. The convention entries show the parameter-only μ.

| Table | Parameter | Quantity | R1 | R2 | R3 | Class |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `blocks.*.mixer.wv.weight` | Epsilon ε | `NS: 1` | `NS: n^-1/2 L^-1` | `NS: n^-1/2 L^-1` | Extraction |
| 1 | `blocks.*.mixer.wv.weight` | Weight decay λ | `n^-1/2 L^-1` | `1` | `1` | Extraction |
| 1 | `blocks.*.mixer.wo.weight` | Forward multiplier μ | `n^-1/2` | `n^-1/2` | `n^-1/2 L^-1` | Convention, resolved |
| 1 | `blocks.*.mlp.w2.weight` | Forward multiplier μ | `n^-1/2` | `n^-1/2` | `n^-1/2 L^-1` | Convention, resolved |

## Full canonical cell tables

### Table 1 — Muon and AdamW

#### Update assignment

| Parameter | Update in question | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.mixer.wk.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.mixer.wv.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.mixer.wo.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp.w3.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp.w2.weight` | Muon | Muon | Muon | Muon | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |

#### Init σ

| Parameter | Update in question | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wk.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wv.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wo.weight` | Muon | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w2.weight` | Muon | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `norm.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `out.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |

#### Forward multiplier μ

| Parameter | Update in question | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Muon | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `1` | `1` | `1` | AGREE |

#### Learning rate η

| Parameter | Update in question | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wk.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wv.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wo.weight` | Muon | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w2.weight` | Muon | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |

#### Epsilon ε

| Parameter | Update in question | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | `NS: L^-1` | `NS: L^-1` | `NS: L^-1` | AGREE |
| `blocks.*.mixer.wk.weight` | Muon | `NS: L^-1` | `NS: L^-1` | `NS: L^-1` | AGREE |
| `blocks.*.mixer.wv.weight` | Muon | `NS: n^1/2` | `NS: L^-1` | `NS: L^-1` | DIFF |
| `blocks.*.mixer.wo.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | `NS: L^-1` | `NS: L^-1` | `NS: L^-1` | AGREE |
| `blocks.*.mlp.w3.weight` | Muon | `NS: L^-1` | `NS: L^-1` | `NS: L^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `norm.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | AdamW | `1` | `1` | `1` | AGREE |

#### Weight decay λ

| Parameter | Update in question | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.mixer.wk.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.mixer.wv.weight` | Muon | `L^-1` | `n^1/2` | `n^1/2` | DIFF |
| `blocks.*.mixer.wo.weight` | Muon | `n^1/2 L` | `n^1/2 L` | `n^1/2 L` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.mlp.w2.weight` | Muon | `n^1/2 L` | `n^1/2 L` | `n^1/2 L` | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `n` | `n` | `n` | AGREE |

#### 1−β1 / 1−β_M

| Parameter | Update in question | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Muon | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `1` | `1` | `1` | AGREE |

#### 1−β2

| Parameter | Update in question | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.mixer.wk.weight` | Muon | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.mixer.wv.weight` | Muon | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.mixer.wo.weight` | Muon | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.mlp_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.mlp.w3.weight` | Muon | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.mlp.w2.weight` | Muon | `N/A` | `N/A` | `N/A` | n/c |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `1` | `1` | `1` | AGREE |
