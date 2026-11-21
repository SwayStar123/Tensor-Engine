# P310 Llama and Lion canonical cell comparison

## Canonical conventions

- The only optimizer in the question is **Table 1, Lion**. R1, R2 and R3 each use Lion on all 12 parameter roles. The wildcard `blocks.*` denotes every block index.
- The forward pass uses the model as written, with `μ = 1` on every parameter and no extra residual multiplier.
- Monomials use the axes `n, L, B, D` relative to the question's reference. An omitted axis has exponent zero. `1` means no scaling, `0` denotes zero init, and `const Θ(1)` denotes deterministic order-one initialization with exactly zero standard deviation. The three RMSNorm gains start at one.
- The Lion update is `U = sign(β₁ m + (1 − β₁) G)`, with `m ← β₂ m + (1 − β₂) G` after computing `U`. Decay is decoupled, `W ← (1 − ηλ) W − η U`. The β columns report the scaling of the gaps `1−β₁` and `1−β₂`. The betas are fixed at the question's coefficients, `β₁ = 0.9` and `β₂ = 0.99`. Lion ε is `N/A`.
- The main tables compare the reported monomials. The `B, D` powers for `η` are shared with the long-run, noise-dominated RMS net-displacement case described by R1 and R2. Their `λ` powers are for fixed retention from decay over the run. Finite-run prescriptions are recorded below.

## Conversion rules

### Absorbing the residual multiplier into the last linear weight

R1 puts `ρ = L^-1` on each completed attention and SwiGLU branch immediately before adding it to the residual stream. Each branch ends with a single bias-free linear map, `wo.weight` or `w2.weight`. If `h` is its input and `W_s` its stored matrix, then `x + ρ W_s h = x + W_c h` for `W_c = ρ W_s`. This equality holds for all inputs and weights, including when both branch maps are changed simultaneously. The identity path and all the nonlinear operations within the branches are preserved.

- **Gradients and Lion state.** By the chain rule, `G_s = ρ G_c`. With corresponding initial states `m_s = ρ m_c` (including when both are zero), the EMA recurrence preserves this relation and the Lion decision variables obey `c_s = ρ c_c`. Since `ρ > 0`, `sign(c_s) = sign(c_c)` at every step. The change of gradient units scales both the mean and the noise standard deviation by the same factor, preserving their ratio and the `B, D` factors.
- **Initialization and optimizer step.** `σ_c = ρ σ_s`. Multiplying the full source update by `ρ` gives `W_c^+ = (1 − η_s λ_s) W_c − ρ η_s U`. Thus `η_c = ρ η_s` and `λ_c = λ_s/ρ` preserve the exact step and `ηλ`. The map preserves both beta coefficients. Lion has no ε to transform. In the outside-root Adam convention, the same change of gradient units would give `ε_c = ε_s/ρ` on the rescaled matrices, since `m̂_s = ρ m̂_c` and `√v̂_s = ρ √v̂_c`. That convention does not enter the Lion cells.
- **Other parameters.** Forward outputs and the loss agree at corresponding weights. Gradients with respect to every parameter outside these two matrix roles agree, since its coordinate is identical in the two functions. Its optimizer state and hyperparameters carry over unchanged. This gives the same trajectory under the map, with the same per-step decay and the same retained fraction over the run.

Applied to R1 on each of `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`:

| Quantity | Before | Canonical |
|---|---|---|
| Extra branch multiplier | L^-1 | 1 |
| Init std σ | n^-1/2 | n^-1/2 L^-1 |
| Learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 |
| Decay λ | n B^1/2 D^-1/2 | n L B^1/2 D^-1/2 |

R1's per-parameter `μ` is already one. R2 and R3 already use the canonical matrix coordinates.

### Equivalent notation

An exponent tuple in the order `n, L, B, D` becomes its monomial. A unit-initialized deterministic gain becomes `const Θ(1)` whether it was described by its value or by its zero standard deviation. A random order-one initialization becomes `1`. Fixed beta gaps become `1` in each beta column.

## DIFF list

| Classification | Cells affected | Observed difference |
|---|---|---|
| Convention, resolved | σ, η and λ of `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` | R1 gives these values with an explicit `L^-1` branch factor. The exact matrix map above gives the same canonical powers as R2 and R3. |
| Extraction, resolved | σ of `blocks.*.attn_norm.weight`, `blocks.*.mlp_norm.weight` and `norm.weight` | A unit gain with zero std and an order-one deterministic gain give the same cell. |
| Scope, finite-run learning rate | η of all 12 parameter roles | R1 and R2 give the same exact finite-run RMS rule below and discuss nearly constant signs and cumulative Lion step length. R3 supplies the reported power law. |
| Scope, finite-run decay | λ of all 12 parameter roles | R1 and R2 give the same exact fixed-retention rule below and leave decay undetermined when the transfer target for decay is unspecified. R3 supplies the reported power law, which agrees with the fixed-retention powers in the main table. |

All reported monomials agree after conversion. The two scope entries concern additional prescriptions for the same cells and are tracked separately from the main power counts.

### Finite-run prescriptions

R1 and R2 use the following common rule for the optimizer-driven part of RMS net displacement. Let `S = D/(32 B)` be the number of steps, `S₀ = 4096`, and `r = A √B/σ_seq`, where `A` is the mean gradient and `σ_seq` is the per-sequence gradient-noise standard deviation. The question's scaling gives `r = a √(B/D)` at fixed `a = A √D/σ_seq` for each entry. Use the Lion recurrence above starting at `m₀ = 0` with scalar standardized gradients `G_t = r + Z_t` for independent standard normal `Z_t`. If `p` is the retained fraction under decay alone, define

```text
H(B,D;p) = [E[(∑_{t=1}^S p^((S−t)/S) sign(c_t))²]]^-1/2
```

The two answers give the same normalized `B, D` factor `H(B,D;p) / H(8,2^20;p)` for `η`, multiplied by the `n, L` factor from the canonical cell relative to `n = 256, L = 1`. With `p = (1 − η_ref λ_ref)^4096`, both use `λ = (1 − p^(1/S))/η`. For zero reference decay, `p = 1` and `λ = 0`. Without a specified retention target, both describe `λ` as undetermined by the feature-learning and noise criteria alone.

Nearly constant signs give `η ∝ B D^-1` for net movement at fixed `n, L`. The same powers apply to cumulative Lion step length, since the sign updates have length `Sη` per active entry. In these cases the leading `B, D` powers of nonzero `λ` under fixed retention are both zero. R2 also gives `1/(S abs(u))` for the separate mean-drift target under stationarity and zero decay, with `u` the stationary mean of the Lion sign and `u ≠ 0`.

## AGREE counts

Table 1, Lion. Counts are per parameter role and quantity. Agreement on ε denotes shared applicability status. The update assignment agrees for all 12 roles.

| Quantity | AGREE | DIFF | n/c |
|---|---:|---:|---:|
| Init std σ | 12 | 0 | 0 |
| Forward multiplier μ | 12 | 0 | 0 |
| Learning rate η | 12 | 0 | 0 |
| ε | 12 | 0 | 0 |
| Decay λ | 12 | 0 | 0 |
| 1−β₁ | 12 | 0 | 0 |
| 1−β₂ | 12 | 0 | 0 |
| **Total** | **84** | **0** | **0** |

Additional finite-run coverage is `n/c` for the 12 η and 12 λ cells, since only two answers provide the additional prescriptions.

## Raw DIFF cells

The main tables have zero DIFF cells. The entries below give the additional scope differences for every role named in Table 1.

| Table | Parameter | Quantity | R1 | R2 | R3 | Classification |
|---|---|---|---|---|---|---|
| Lion | Every parameter role (12) | η, finite-run `B, D` factor | `H(B,D;p) / H(8,2^20;p)` | `H(B,D;p) / H(8,2^20;p)` | No finite-run factor given | Scope / n/c |
| Lion | Every parameter role (12) | λ, exact decay | `(1 − p^(1/S))/η` for fixed `p`. Undetermined without a target. | `(1 − p^(1/S))/η` for fixed `p`. Undetermined without a target. | No exact finite-run rule given | Scope / n/c |

## Full canonical cell table

### Table 1. Lion

| Parameter | Update | Quantity | R1 | R2 | R3 | Status |
|---|---|---|---|---|---|---|
| `tok.weight` | Lion | Init std σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | Lion | Learning rate η | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `tok.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | Lion | Decay λ | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `tok.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `tok.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | Lion | Init std σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.attn_norm.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | Lion | Learning rate η | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.attn_norm.weight` | Lion | Decay λ | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.attn_norm.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | Lion | Init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wq.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | Lion | Learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wq.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wq.weight` | Lion | Decay λ | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wq.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | Lion | Init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | Lion | Learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wk.weight` | Lion | Decay λ | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | Lion | Init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | Lion | Learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wv.weight` | Lion | Decay λ | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | Lion | Init std σ | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | Lion | Learning rate η | n^-1 L^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wo.weight` | Lion | Decay λ | n L B^1/2 D^-1/2 | n L B^1/2 D^-1/2 | n L B^1/2 D^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | Lion | Init std σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp_norm.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | Lion | Learning rate η | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp_norm.weight` | Lion | Decay λ | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | Lion | Init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w1.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | Lion | Learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w1.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w1.weight` | Lion | Decay λ | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w1.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | Lion | Init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | Lion | Learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w3.weight` | Lion | Decay λ | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | Lion | Init std σ | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | Lion | Learning rate η | n^-1 L^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w2.weight` | Lion | Decay λ | n L B^1/2 D^-1/2 | n L B^1/2 D^-1/2 | n L B^1/2 D^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `norm.weight` | Lion | Init std σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `norm.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `norm.weight` | Lion | Learning rate η | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `norm.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `norm.weight` | Lion | Decay λ | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `norm.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `norm.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
| `out.weight` | Lion | Init std σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | Lion | Forward multiplier μ | 1 | 1 | 1 | AGREE |
| `out.weight` | Lion | Learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `out.weight` | Lion | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | Lion | Decay λ | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `out.weight` | Lion | 1−β₁ | 1 | 1 | 1 | AGREE |
| `out.weight` | Lion | 1−β₂ | 1 | 1 | 1 | AGREE |
