# P310 Llama · Adafactor scaling comparison

## Canonical gauge and conventions

- The scaling axes are model width `n` and block count `L`, relative to `n = 256`, `L = 1`. Each monomial gives the scaling of a tuned value. An omitted axis has exponent zero. `1` means no size scaling, `0` means zero initialization, and `const Θ(1)` means a deterministic order-one initialization with standard deviation exactly zero. Each `blocks.*` role applies at every block index.
- The forward pass is the model as written, with every per-parameter multiplier μ equal to 1 and both residual additions unscaled.
- Table 1 uses factored Adafactor with momentum and clipping at RMS threshold 1. Clipping is stipulated inactive. Table 2 uses unfactored Adafactor with momentum and no clipping. The update in each table applies to every parameter. The **Update** column gives the assignment shared by R1, R2 and R3.
- In both tables, ε₁ is added entrywise to `G²` before the second-moment calculation. A floor that tracks a gradient entry scale `s` scales as `s²`. All three answers use these units. The absolute learning rate η multiplies the update as defined in the question. Decay is decoupled, `W ← (1 − ηλ) W − η U`.
- The last two quantities scale `1−β₁` and `1−β₂`. A value of `1` holds the corresponding β fixed at its reference value, 0.9 or 0.95 respectively.

## Conversion rules

### Absorb the multiplier on each branch output

R2 and R3 put a factor `ρ = L^-1` on each attention and SwiGLU output just before it is added to the residual stream. R1 gives the weights directly in the canonical gauge. The outputs being multiplied are precisely those of the bias-free matrices `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`. For either exit, let `W_s` be its weight in the gauge with the factor. For any input feature vector `h` to that last projection, `x + ρ(W_s h) = x + W h` with `W = ρ W_s`. Applying this map to both exits in every block preserves the full forward function. The factor is constant during training at each `n, L`.

- **Gradient and floor.** The corresponding raw gradients obey `G_s = ρ G`. Set `ε₁ = ε₁,s / ρ²`, so that `G_s² + ε₁,s = ρ² (G² + ε₁)` entrywise. Thus ε₁ transforms in squared-gradient units.
- **Moments and clipping.** From matching zero initial states, the first moment in the multiplier gauge is ρ times the canonical one. In Table 1, its row and column accumulators are each ρ² times the canonical ones. In `V = r cᵀ / Σr`, the numerator scales by ρ⁴ and the denominator by ρ², giving `V_s = ρ² V`. In Table 2 the same relation follows directly from the entrywise EMA. Fixed β and the same step index give identical bias-correction factors. The ratio `M̂/√V̂` is therefore equal in both gauges, and its RMS and clipping factor are equal where clipping is used.
- **Initialization, step and decay.** Scaling the initial draw gives `σ = ρ σ_s`. The normalized update is equal, so multiplying the update equation for `W_s` by ρ gives `η = ρ η_s`. The shrinkage factor is identical if `ηλ = η_s λ_s`, hence `λ = λ_s / ρ`.
- **Every other parameter.** Its gradient is identical at corresponding weights because the two forward functions are equal for every value of that parameter. Its init, μ, η, ε₁, λ and β carry over directly, including for branch-interior weights and gains. The depth factor in their raw gradients is already represented by the rescaled exit weight. With corresponding initial draws and optimizer states, the map preserves the training trajectory step by step.

For each of the two exits in each table, R2 and R3 therefore multiply σ and η by `L^-1`, ε₁ by `L^2` and λ by `L`. The explicit branch factor becomes 1 and the per-parameter μ remains 1. For either exit the canonical tuple `(σ, η, ε₁, λ)` is `(n^-1/2 L^-1, n^-1 L^-1, n^-2, n L)`.

### RMSNorm initialization notation

The three RMSNorm gains initialize deterministically to one. Describing the scale of that value, the zero standard deviation, or the all-ones initializer gives the same initialization. The canonical cells use `const Θ(1)`. The embedding's order-one initialization is random and is recorded as `1`.

## DIFF list

| Classification | Raw differences | Canonical outcome |
| --- | --- | --- |
| Convention | In both tables, R2 and R3 place `L^-1` on both branch exits. The raw σ, η, ε₁ and λ for those exits differ from R1. There are 8 affected scaling cells per table. | All agree after the exit-weight conversion. |
| Extraction | The three RMSNorm gains in each table describe deterministic one initialization using the initialized value, its scale, or the standard deviation. | All 3 init cells per table agree as `const Θ(1)`. |
| Scope | All three assign the question's specified update to all 12 parameter roles in each table. | 0 scope differences. |
| Substantive | Comparison in the canonical gauge. | 0 substantive differences and 0 incomparable cells. |

## AGREE counts

Counts are by parameter role, with each wildcard counted once. Each table has 84 scaling cells and 12 update assignments.

| Table | Quantity | AGREE | DIFF | n/c |
| --- | --- | --- | --- | --- |
| 1 | σ | 12 | 0 | 0 |
| 1 | μ | 12 | 0 | 0 |
| 1 | η | 12 | 0 | 0 |
| 1 | ε₁ | 12 | 0 | 0 |
| 1 | λ | 12 | 0 | 0 |
| 1 | 1−β₁ | 12 | 0 | 0 |
| 1 | 1−β₂ | 12 | 0 | 0 |
| 1 | Update assignment | 12 | 0 | 0 |
| 2 | σ | 12 | 0 | 0 |
| 2 | μ | 12 | 0 | 0 |
| 2 | η | 12 | 0 | 0 |
| 2 | ε₁ | 12 | 0 | 0 |
| 2 | λ | 12 | 0 | 0 |
| 2 | 1−β₁ | 12 | 0 | 0 |
| 2 | 1−β₂ | 12 | 0 | 0 |
| 2 | Update assignment | 12 | 0 | 0 |

## Raw DIFF cells

These entries show the reported values before conversion, with exponents written as monomials. Branch-factor comparisons are recorded separately from the seven counted scaling quantities.

| Table | Parameter | Quantity | R1 | R2 | R3 | Classification |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `blocks.*.attn_norm.weight` | σ | init scale `1` | std `0` (gain set to one) | deterministic ones | Extraction |
| 1 | `blocks.*.mixer.wo.weight` | Branch factor ρ | `1` | `L^-1` | `L^-1` | Convention |
| 1 | `blocks.*.mixer.wo.weight` | σ | `n^-1/2 L^-1` | `n^-1/2` | `n^-1/2` | Convention |
| 1 | `blocks.*.mixer.wo.weight` | η | `n^-1 L^-1` | `n^-1` | `n^-1` | Convention |
| 1 | `blocks.*.mixer.wo.weight` | ε₁ | `n^-2` | `n^-2 L^-2` | `n^-2 L^-2` | Convention |
| 1 | `blocks.*.mixer.wo.weight` | λ | `n L` | `n` | `n` | Convention |
| 1 | `blocks.*.mlp_norm.weight` | σ | init scale `1` | std `0` (gain set to one) | deterministic ones | Extraction |
| 1 | `blocks.*.mlp.w2.weight` | Branch factor ρ | `1` | `L^-1` | `L^-1` | Convention |
| 1 | `blocks.*.mlp.w2.weight` | σ | `n^-1/2 L^-1` | `n^-1/2` | `n^-1/2` | Convention |
| 1 | `blocks.*.mlp.w2.weight` | η | `n^-1 L^-1` | `n^-1` | `n^-1` | Convention |
| 1 | `blocks.*.mlp.w2.weight` | ε₁ | `n^-2` | `n^-2 L^-2` | `n^-2 L^-2` | Convention |
| 1 | `blocks.*.mlp.w2.weight` | λ | `n L` | `n` | `n` | Convention |
| 1 | `norm.weight` | σ | init scale `1` | std `0` (gain set to one) | deterministic ones | Extraction |
| 2 | `blocks.*.attn_norm.weight` | σ | init scale `1` | std `0` (gain set to one) | deterministic ones | Extraction |
| 2 | `blocks.*.mixer.wo.weight` | Branch factor ρ | `1` | `L^-1` | `L^-1` | Convention |
| 2 | `blocks.*.mixer.wo.weight` | σ | `n^-1/2 L^-1` | `n^-1/2` | `n^-1/2` | Convention |
| 2 | `blocks.*.mixer.wo.weight` | η | `n^-1 L^-1` | `n^-1` | `n^-1` | Convention |
| 2 | `blocks.*.mixer.wo.weight` | ε₁ | `n^-2` | `n^-2 L^-2` | `n^-2 L^-2` | Convention |
| 2 | `blocks.*.mixer.wo.weight` | λ | `n L` | `n` | `n` | Convention |
| 2 | `blocks.*.mlp_norm.weight` | σ | init scale `1` | std `0` (gain set to one) | deterministic ones | Extraction |
| 2 | `blocks.*.mlp.w2.weight` | Branch factor ρ | `1` | `L^-1` | `L^-1` | Convention |
| 2 | `blocks.*.mlp.w2.weight` | σ | `n^-1/2 L^-1` | `n^-1/2` | `n^-1/2` | Convention |
| 2 | `blocks.*.mlp.w2.weight` | η | `n^-1 L^-1` | `n^-1` | `n^-1` | Convention |
| 2 | `blocks.*.mlp.w2.weight` | ε₁ | `n^-2` | `n^-2 L^-2` | `n^-2 L^-2` | Convention |
| 2 | `blocks.*.mlp.w2.weight` | λ | `n L` | `n` | `n` | Convention |
| 2 | `norm.weight` | σ | init scale `1` | std `0` (gain set to one) | deterministic ones | Extraction |

## Full canonical cell tables

### Table 1 · Factored Adafactor with momentum and inactive clipping

| Parameter | Update | Quantity | R1 | R2 | R3 | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `tok.weight` | Factored | σ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Factored | η | `1` | `1` | `1` | AGREE |
| `tok.weight` | Factored | ε₁ | `n^-2` | `n^-2` | `n^-2` | AGREE |
| `tok.weight` | Factored | λ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Factored | σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.attn_norm.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Factored | η | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Factored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.attn_norm.weight` | Factored | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Factored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wq.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Factored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mixer.wq.weight` | Factored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mixer.wq.weight` | Factored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mixer.wq.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Factored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wk.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Factored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mixer.wk.weight` | Factored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mixer.wk.weight` | Factored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mixer.wk.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Factored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wv.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Factored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mixer.wv.weight` | Factored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mixer.wv.weight` | Factored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mixer.wv.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Factored | σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mixer.wo.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Factored | η | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mixer.wo.weight` | Factored | ε₁ | `n^-2` | `n^-2` | `n^-2` | AGREE |
| `blocks.*.mixer.wo.weight` | Factored | λ | `n L` | `n L` | `n L` | AGREE |
| `blocks.*.mixer.wo.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Factored | σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.mlp_norm.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Factored | η | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Factored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mlp_norm.weight` | Factored | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Factored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w1.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Factored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mlp.w1.weight` | Factored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mlp.w1.weight` | Factored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mlp.w1.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Factored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Factored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mlp.w3.weight` | Factored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mlp.w3.weight` | Factored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mlp.w3.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Factored | σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Factored | η | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | Factored | ε₁ | `n^-2` | `n^-2` | `n^-2` | AGREE |
| `blocks.*.mlp.w2.weight` | Factored | λ | `n L` | `n L` | `n L` | AGREE |
| `blocks.*.mlp.w2.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `norm.weight` | Factored | σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `norm.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `norm.weight` | Factored | η | `1` | `1` | `1` | AGREE |
| `norm.weight` | Factored | ε₁ | `n^-2` | `n^-2` | `n^-2` | AGREE |
| `norm.weight` | Factored | λ | `1` | `1` | `1` | AGREE |
| `norm.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `norm.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `out.weight` | Factored | σ | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | Factored | μ | `1` | `1` | `1` | AGREE |
| `out.weight` | Factored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | Factored | ε₁ | `1` | `1` | `1` | AGREE |
| `out.weight` | Factored | λ | `n` | `n` | `n` | AGREE |
| `out.weight` | Factored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `out.weight` | Factored | 1−β₂ | `1` | `1` | `1` | AGREE |

### Table 2 · Unfactored Adafactor with momentum and no clipping

| Parameter | Update | Quantity | R1 | R2 | R3 | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `tok.weight` | Unfactored | σ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Unfactored | η | `1` | `1` | `1` | AGREE |
| `tok.weight` | Unfactored | ε₁ | `n^-2` | `n^-2` | `n^-2` | AGREE |
| `tok.weight` | Unfactored | λ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `tok.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Unfactored | σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.attn_norm.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Unfactored | η | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Unfactored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.attn_norm.weight` | Unfactored | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Unfactored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wq.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Unfactored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mixer.wq.weight` | Unfactored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mixer.wq.weight` | Unfactored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mixer.wq.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Unfactored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wk.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Unfactored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mixer.wk.weight` | Unfactored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mixer.wk.weight` | Unfactored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mixer.wk.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Unfactored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wv.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Unfactored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mixer.wv.weight` | Unfactored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mixer.wv.weight` | Unfactored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mixer.wv.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Unfactored | σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mixer.wo.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Unfactored | η | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mixer.wo.weight` | Unfactored | ε₁ | `n^-2` | `n^-2` | `n^-2` | AGREE |
| `blocks.*.mixer.wo.weight` | Unfactored | λ | `n L` | `n L` | `n L` | AGREE |
| `blocks.*.mixer.wo.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Unfactored | σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.mlp_norm.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Unfactored | η | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Unfactored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mlp_norm.weight` | Unfactored | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Unfactored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w1.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Unfactored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mlp.w1.weight` | Unfactored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mlp.w1.weight` | Unfactored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mlp.w1.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Unfactored | σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Unfactored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.mlp.w3.weight` | Unfactored | ε₁ | `n^-2 L^-2` | `n^-2 L^-2` | `n^-2 L^-2` | AGREE |
| `blocks.*.mlp.w3.weight` | Unfactored | λ | `n` | `n` | `n` | AGREE |
| `blocks.*.mlp.w3.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Unfactored | σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Unfactored | η | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | Unfactored | ε₁ | `n^-2` | `n^-2` | `n^-2` | AGREE |
| `blocks.*.mlp.w2.weight` | Unfactored | λ | `n L` | `n L` | `n L` | AGREE |
| `blocks.*.mlp.w2.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `norm.weight` | Unfactored | σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `norm.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `norm.weight` | Unfactored | η | `1` | `1` | `1` | AGREE |
| `norm.weight` | Unfactored | ε₁ | `n^-2` | `n^-2` | `n^-2` | AGREE |
| `norm.weight` | Unfactored | λ | `1` | `1` | `1` | AGREE |
| `norm.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `norm.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
| `out.weight` | Unfactored | σ | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | Unfactored | μ | `1` | `1` | `1` | AGREE |
| `out.weight` | Unfactored | η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | Unfactored | ε₁ | `1` | `1` | `1` | AGREE |
| `out.weight` | Unfactored | λ | `n` | `n` | `n` | AGREE |
| `out.weight` | Unfactored | 1−β₁ | `1` | `1` | `1` | AGREE |
| `out.weight` | Unfactored | 1−β₂ | `1` | `1` | `1` | AGREE |
