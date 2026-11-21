# P310-wE-llama-sphere canonical cell comparison

## Canonical conventions

- Every forward multiplier μ is `1`, and the residual additions are exactly as written in the model. The axes are `n` and `L`, with reference `n = 256, L = 1`. Monomials give scaling relative to that reference, with omitted exponents equal to zero. A wildcard `blocks.*` covers all `L` blocks. Counts use one row per parameter role, giving `3 + 9L` named tensors in a depth-`L` model.
- Table 1 uses Adam with bias correction. Sphere updates normalize Adam's direction to the initial slice radius and then radially retract to that radius. The learning rate η is relative to the radius. Sphere assignments below refer to the PyTorch tensor layout.
- Adam uses `U = m̂ / (√v̂ + ε)`. An ε that tracks a gradient scale `s` scales as `s`. All three answers use this denominator convention.
- On gains, decoupled decay gives `W ← (1 − ηλ) W − ηU`. Constrained tensors have λ exactly `0`. Gain decay `1` means a tuned nonzero λ is held fixed, and a tuned zero remains zero.
- `1` denotes no scaling, including for `1−β1` and `1−β2` with the question's fixed betas. For init, `const Θ(1)` denotes a gain initialized deterministically to one, whose standard deviation is exactly zero. The random embedding init `1` has order-one standard deviation.

## Conversion rules

### Fold the branch multiplier into each exit matrix (R1 and R3)

Each attention branch ends at `blocks.*.mixer.wo.weight` and each SwiGLU branch ends at `blocks.*.mlp.w2.weight`. Both exit linears are bias-free. Write `W_b` for the exit matrix with an external multiplier `c = L^-1 > 0`, and set `W = c W_b` for the canonical matrix. Each branch output satisfies `c(W_b y) = W y` for every input `y`, and the identity addend stays the same.

- **Init and radii.** The init standard deviation becomes `σ = c σ_b`. The init norm of each constrained vector is `r = c r_b`, with the same column slices in both gauges.
- **Gradients and Adam ε.** Differentiating the identical forward function gives `g_b = c g` for this matrix. Corresponding moments satisfy `m̂_b = c m̂` and `v̂_b = c² v̂` at every step with zero or correspondingly rescaled initial moments and the same betas. Choosing `ε_b = c ε` gives `U_b = (c m̂)/(c √v̂ + c ε) = U`. Thus the canonical ε is `ε_b/c`.
- **Relative sphere step.** For the same slice of `U`, the normalized direction satisfies `d = c d_b`, including the zero-direction case. For `η = η_b`, the pre-retraction vector satisfies `z = c z_b`. The radial retraction therefore gives `r z/‖z‖₂ = c (r_b z_b/‖z_b‖₂)` wherever the step is defined. This is an equality of the finite steps. The relative η and zero decay carry over directly, as do both betas.
- **Every other tensor.** At matched parameter values, the forward function and its derivatives with respect to every other tensor are identical. This includes the block gains and branch interiors, whose gradients receive the same factor through the rescaled exit matrix. Their init, μ, η, ε, λ and betas carry over unchanged. With corresponding initial states, the same relation holds at each step.

For both exits, the raw `σ = n^-1/2` becomes `n^-1/2 L^-1`, and the raw `ε = n^-1 L^-1` becomes `n^-1`. The per-parameter μ is `1` throughout. R1 also gives these folded entries directly. R2 gives its entries in the canonical gauge.

### Notation and update assignments

Read the deterministic gains as `const Θ(1)`, exact zero decay as `0`, and fixed `1−β1` and `1−β2` as `1`. For update assignments, the tensor-specific orientation determines the slice when the description also gives a shared sphere label. The two branch exits depend on this extraction reading. Input-facing vectors of a linear weight are its PyTorch rows. Output-facing vectors of the two branch exits are their PyTorch columns, and an embedding vector is one PyTorch row of `tok.weight`.

## DIFF list

| # | Affected entries | Classification | Canonical result |
|---|---|---|---|
| 1 | Init σ and Adam ε of `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` (four cells), and the branch multiplier attached to each exit (two auxiliary entries) | Convention. R1 and R3 use an external factor `L^-1` in their main tables. R2 gives the corresponding depth factor in the exit init scales. | All four cells agree after the exact fold. Both auxiliary multipliers become `1`. |

There are zero substantive, scope or extraction DIFF cells under the update reading above. The ε entries compare gradient-scale choices. R1 and R3 also describe that sphere step size alone leaves ε underdetermined. R3 gives an alternate gain learning-rate rule conditional on holding ε fixed. The comparison uses the reported tables.

## AGREE counts

| Table | Quantity | AGREE | DIFF | n/c |
|---|---|---:|---:|---:|
| 1 | Update assignment | 12 | 0 | 0 |
| 1 | Init σ | 12 | 0 | 0 |
| 1 | Forward μ | 12 | 0 | 0 |
| 1 | Learning rate η | 12 | 0 | 0 |
| 1 | Adam ε | 12 | 0 | 0 |
| 1 | Weight decay λ | 12 | 0 | 0 |
| 1 | 1−β1 | 12 | 0 | 0 |
| 1 | 1−β2 | 12 | 0 | 0 |
| 1 | Total | 96 | 0 | 0 |

## Raw DIFF cells

Raw values are written in common notation before the branch fold. The two auxiliary entries describe the forward gauge and are outside the parameter-cell counts.

| Parameter | Quantity | R1 | R2 | R3 |
|---|---|---|---|---|
| `blocks.*.mixer.wo.weight` | Branch multiplier (auxiliary) | `L^-1` | `1` | `L^-1` |
| `blocks.*.mixer.wo.weight` | Init σ | `n^-1/2` | `n^-1/2 L^-1` | `n^-1/2` |
| `blocks.*.mixer.wo.weight` | Adam ε | `n^-1 L^-1` | `n^-1` | `n^-1 L^-1` |
| `blocks.*.mlp.w2.weight` | Branch multiplier (auxiliary) | `L^-1` | `1` | `L^-1` |
| `blocks.*.mlp.w2.weight` | Init σ | `n^-1/2` | `n^-1/2 L^-1` | `n^-1/2` |
| `blocks.*.mlp.w2.weight` | Adam ε | `n^-1 L^-1` | `n^-1` | `n^-1 L^-1` |

## Full canonical cell table

### Table 1. Fixed-radius Adam on weights and AdamW on RMSNorm gains

The Update column gives the question's assignment. The Update assignment entries compare the three reported choices. Every other entry compares one hyperparameter for the named tensor.

| Parameter | Update | Quantity | R1 | R2 | R3 | Status |
|---|---|---|---|---|---|---|
| `tok.weight` | Sphere (rows) | Update assignment | Sphere (rows) | Sphere (rows) | Sphere (rows) | AGREE |
| `tok.weight` | Sphere (rows) | Init σ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Sphere (rows) | Forward μ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Sphere (rows) | Learning rate η | `1` | `1` | `1` | AGREE |
| `tok.weight` | Sphere (rows) | Adam ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `tok.weight` | Sphere (rows) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `tok.weight` | Sphere (rows) | 1−β1 | `1` | `1` | `1` | AGREE |
| `tok.weight` | Sphere (rows) | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Update assignment | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Learning rate η | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Weight decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Sphere (rows) | Update assignment | Sphere (rows) | Sphere (rows) | Sphere (rows) | AGREE |
| `blocks.*.mixer.wq.weight` | Sphere (rows) | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wq.weight` | Sphere (rows) | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Sphere (rows) | Learning rate η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wq.weight` | Sphere (rows) | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mixer.wq.weight` | Sphere (rows) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `blocks.*.mixer.wq.weight` | Sphere (rows) | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Sphere (rows) | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Sphere (rows) | Update assignment | Sphere (rows) | Sphere (rows) | Sphere (rows) | AGREE |
| `blocks.*.mixer.wk.weight` | Sphere (rows) | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wk.weight` | Sphere (rows) | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Sphere (rows) | Learning rate η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wk.weight` | Sphere (rows) | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mixer.wk.weight` | Sphere (rows) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `blocks.*.mixer.wk.weight` | Sphere (rows) | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Sphere (rows) | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Sphere (rows) | Update assignment | Sphere (rows) | Sphere (rows) | Sphere (rows) | AGREE |
| `blocks.*.mixer.wv.weight` | Sphere (rows) | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wv.weight` | Sphere (rows) | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Sphere (rows) | Learning rate η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wv.weight` | Sphere (rows) | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mixer.wv.weight` | Sphere (rows) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `blocks.*.mixer.wv.weight` | Sphere (rows) | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Sphere (rows) | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Sphere (columns) | Update assignment | Sphere (columns) | Sphere (columns) | Sphere (columns) | AGREE |
| `blocks.*.mixer.wo.weight` | Sphere (columns) | Init σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mixer.wo.weight` | Sphere (columns) | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Sphere (columns) | Learning rate η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wo.weight` | Sphere (columns) | Adam ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mixer.wo.weight` | Sphere (columns) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `blocks.*.mixer.wo.weight` | Sphere (columns) | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Sphere (columns) | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | Update assignment | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | Learning rate η | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | Weight decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Sphere (rows) | Update assignment | Sphere (rows) | Sphere (rows) | Sphere (rows) | AGREE |
| `blocks.*.mlp.w1.weight` | Sphere (rows) | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w1.weight` | Sphere (rows) | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Sphere (rows) | Learning rate η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w1.weight` | Sphere (rows) | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mlp.w1.weight` | Sphere (rows) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `blocks.*.mlp.w1.weight` | Sphere (rows) | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Sphere (rows) | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Sphere (rows) | Update assignment | Sphere (rows) | Sphere (rows) | Sphere (rows) | AGREE |
| `blocks.*.mlp.w3.weight` | Sphere (rows) | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | Sphere (rows) | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Sphere (rows) | Learning rate η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | Sphere (rows) | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mlp.w3.weight` | Sphere (rows) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `blocks.*.mlp.w3.weight` | Sphere (rows) | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Sphere (rows) | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Sphere (columns) | Update assignment | Sphere (columns) | Sphere (columns) | Sphere (columns) | AGREE |
| `blocks.*.mlp.w2.weight` | Sphere (columns) | Init σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | Sphere (columns) | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Sphere (columns) | Learning rate η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w2.weight` | Sphere (columns) | Adam ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | Sphere (columns) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `blocks.*.mlp.w2.weight` | Sphere (columns) | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Sphere (columns) | 1−β2 | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | Update assignment | AdamW | AdamW | AdamW | AGREE |
| `norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | Learning rate η | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | Adam ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `norm.weight` | AdamW | Weight decay λ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `out.weight` | Sphere (rows) | Update assignment | Sphere (rows) | Sphere (rows) | Sphere (rows) | AGREE |
| `out.weight` | Sphere (rows) | Init σ | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | Sphere (rows) | Forward μ | `1` | `1` | `1` | AGREE |
| `out.weight` | Sphere (rows) | Learning rate η | `1` | `1` | `1` | AGREE |
| `out.weight` | Sphere (rows) | Adam ε | `1` | `1` | `1` | AGREE |
| `out.weight` | Sphere (rows) | Weight decay λ | `0` | `0` | `0` | AGREE |
| `out.weight` | Sphere (rows) | 1−β1 | `1` | `1` | `1` | AGREE |
| `out.weight` | Sphere (rows) | 1−β2 | `1` | `1` | `1` | AGREE |
