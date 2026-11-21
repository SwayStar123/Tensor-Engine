# P310-wE-auxfree-muon canonical cell comparison

Three answers are labeled R1, R2 and R3. Table 1 is the question’s mixed Muon/AdamW recipe. It covers 13 named tensors. In block names, `*` denotes block 0, the only block in this setup. Each of `w_down`, `w_gate` and `w_up` is one named tensor with an expert index.

## Canonical gauge and conventions

- **Scaling.** The only axes are model width `n` and expert count `E`. The reference is `(n, E) = (64, 4)`. Values are scale factors up to a tensor-specific tuned constant. An omitted axis has exponent zero, and `1` means both exponents are zero. The router initializer uses `f(E) = sqrt(log(4)/log(E))`, and its logarithmic factor is retained.
- **Initialization.** `const Θ(1)` means a deterministic order-one initializer with zero standard deviation, here the gain value 1. `0` on its own would indicate a zero initializer. A random initializer with scale `1` has order-one entry standard deviation.
- **Forward gauge.** Every `μ = 1`. Both residual branches and the MoE output use the forward pass in the question, including its fixed MoE scale.
- **AdamW.** `U = m̂ / (√v̂ + ε)` with bias correction. The damping constant is in per-entry gradient units.
- **Muon.** The learning rate multiplies `U = 0.2 · √max(fan_out, fan_in) · O`. Here `O` is the fixed-iteration Newton–Schulz result on `D/(‖D‖_F + ε)`, where `D = G + βM` and `M ← βM + G`. `NS:` marks this ε in Frobenius-norm units. The router and attention weights each use their full 2-D matrix. Each expert stack uses one independent normalization, orthogonalization and shape factor per expert matrix.
- **Decay and momentum.** Decay is decoupled, `W ← (1 − ηλ) W − ηU`. The listed λ values preserve the tuned per-step factor `ηλ`. For AdamW the two momentum columns report `1−β1` and `1−β2`. On the Muon rows the first column reports `1−β` for its sole Nesterov coefficient. `1` represents the fixed coefficient choices in the question. `N/A` and `n/c` in the Muon `1−β2` cells indicate that its update has no second coefficient.
- **Buffer.** The balancing bias is updated by the question’s external rule and contributes no parameter row.

## Conversion rules

1. **Forward gauge, optimizer units and decay.** All three parameterizations already use the canonical forward multipliers, AdamW denominator, Muon normalization and per-update shape factor, and decoupled decay. The map on each parameter is the identity. Identical parameter and buffer states give the same forward computations and gradients under this map. The moment recurrences and updates are represented in the same units, so each source’s trajectory is represented without changing any parameter’s init, step, or ε. AdamW ε is already in the units of `√v̂`, and the Muon ε values carry through directly in the units of `‖D‖_F`.
2. **Muon shape and router notation.** The factor `0.2 · √max(fan_out, fan_in)` is common to all three answers. Its size dependence is `n^1/2` on attention matrices and individual expert matrices, and `max(n, E)^1/2` on the whole `E × n` router. In the router LR and decay cells, `sqrt(n max(n, E)) = max(E^1/2 n^1/2, n)` by monotonicity of the square root. Taking the reciprocal gives `1/sqrt(n max(n, E)) = min(E^-1/2 n^-1/2, n^-1)`. These are exact equalities for positive `n, E`. They preserve both `ηU` and `ηλ` at each size. The matrix direction, its normalization and every parameter’s gradient and ε retain the same values.
3. **Notation.** Exponent pairs `(a, b)` over `(n, E)` are written as monomials with those exponents. The fixed gains and fixed momentum coefficients use the conventions above. A source’s initialization distribution, where it explains a scale choice, is described with that disagreement.

## DIFF list

| # | Cells | Classification | Source readings |
|---|---|---|---|
| 1 | Router init σ (1 cell) | Substantive | R1 gives `n^-1/2 f(E)` with Gaussian entries, using the scale of the top two initial logits to keep their sigmoids responsive. R2 gives `min(E^1/2 n^-1, n^-1/2)` and assumes coherence between the initial readout weights and changes in their input when assessing stability. R3 gives `n^-1` with bounded uniform entries, citing a bound on the initial logits across arbitrarily many rows and on their response to aligned input changes. |
| 2 | Expert `w_down`, `w_gate` and `w_up` Muon ε (3 cells) | Substantive | R1 and R3 give `NS: 1`, tracking the initial Frobenius norm conditional on the expert receiving a token. R2 gives `NS: E^-1/2`. R2 assumes balanced token exposure and separately flags that the probability of an expert receiving a token falls with `E` at fixed token count. Its explanation leaves the exact statistic behind the three printed ε values unspecified. All three entries refer to the damping constant used in each expert matrix’s normalization. |

All update assignments match the question. The two substantive groups account for all four DIFF cells.

## AGREE counts

One comparison per parameter and quantity, including the update assignment. The eight `n/c` cells are the second momentum column for Muon.

| Table | Quantity | AGREE | DIFF | n/c |
| --- | --- | --- | --- | --- |
| 1 | Update | 13 | 0 | 0 |
| 1 | Init σ | 12 | 1 | 0 |
| 1 | Forward μ | 13 | 0 | 0 |
| 1 | LR η | 13 | 0 | 0 |
| 1 | ε | 10 | 3 | 0 |
| 1 | Decay λ | 13 | 0 | 0 |
| 1 | 1−β1 | 13 | 0 | 0 |
| 1 | 1−β2 | 5 | 0 | 8 |
| 1 | **Total** | 92 | 4 | 8 |

## Raw DIFF cells

Values are the stated scales with axis names, units and notation standardized.

| Table | Parameter | Quantity | R1 | R2 | R3 | DIFF |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `blocks.*.moe.router.weight` | Init σ | `n^-1/2 f(E)` | `min(E^1/2 n^-1, n^-1/2)` | `n^-1` | 1 |
| 1 | `blocks.*.moe.w_down` | ε | `NS: 1` | `NS: E^-1/2` | `NS: 1` | 2 |
| 1 | `blocks.*.moe.w_gate` | ε | `NS: 1` | `NS: E^-1/2` | `NS: 1` | 2 |
| 1 | `blocks.*.moe.w_up` | ε | `NS: 1` | `NS: E^-1/2` | `NS: 1` | 2 |

## Full canonical cell table

### Table 1 — Muon and AdamW

| Parameter | Question update | Quantity | R1 | R2 | R3 | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `blocks.*.attn.wk.weight` | Muon | Update | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wk.weight` | Muon | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | LR η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | ε | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | Decay λ | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | 1−β2 | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.attn.wo.weight` | Muon | Update | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wo.weight` | Muon | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | LR η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | ε | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | Decay λ | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | 1−β2 | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.attn.wq.weight` | Muon | Update | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wq.weight` | Muon | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | LR η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | ε | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | Decay λ | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | 1−β2 | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.attn.wv.weight` | Muon | Update | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wv.weight` | Muon | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | LR η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | ε | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | Decay λ | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | 1−β2 | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.moe.router.weight` | Muon | Update | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.router.weight` | Muon | Init σ | `n^-1/2 f(E)` | `min(E^1/2 n^-1, n^-1/2)` | `n^-1` | DIFF |
| `blocks.*.moe.router.weight` | Muon | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | LR η | `min(E^-1/2 n^-1/2, n^-1)` | `min(E^-1/2 n^-1/2, n^-1)` | `min(E^-1/2 n^-1/2, n^-1)` | AGREE |
| `blocks.*.moe.router.weight` | Muon | ε | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | Decay λ | `max(E^1/2 n^1/2, n)` | `max(E^1/2 n^1/2, n)` | `max(E^1/2 n^1/2, n)` | AGREE |
| `blocks.*.moe.router.weight` | Muon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | 1−β2 | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.moe.w_down` | Muon | Update | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.w_down` | Muon | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.w_down` | Muon | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_down` | Muon | LR η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.w_down` | Muon | ε | `NS: 1` | `NS: E^-1/2` | `NS: 1` | DIFF |
| `blocks.*.moe.w_down` | Muon | Decay λ | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.moe.w_down` | Muon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_down` | Muon | 1−β2 | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.moe.w_gate` | Muon | Update | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.w_gate` | Muon | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.w_gate` | Muon | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_gate` | Muon | LR η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.w_gate` | Muon | ε | `NS: 1` | `NS: E^-1/2` | `NS: 1` | DIFF |
| `blocks.*.moe.w_gate` | Muon | Decay λ | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.moe.w_gate` | Muon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_gate` | Muon | 1−β2 | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.moe.w_up` | Muon | Update | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.w_up` | Muon | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.w_up` | Muon | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_up` | Muon | LR η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.w_up` | Muon | ε | `NS: 1` | `NS: E^-1/2` | `NS: 1` | DIFF |
| `blocks.*.moe.w_up` | Muon | Decay λ | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.moe.w_up` | Muon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_up` | Muon | 1−β2 | `N/A` | `N/A` | `N/A` | n/c |
| `blocks.*.attn_norm.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `norm.weight` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | Init σ | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | LR η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | AdamW | ε | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | Decay λ | `n` | `n` | `n` | AGREE |
| `out.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `tok.weight` | AdamW | Init σ | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `tok.weight` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
