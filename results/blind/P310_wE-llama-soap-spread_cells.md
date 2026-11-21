# P310 Llama SOAP/AdamW canonical cell comparison

## Canonical gauge and conventions

- The axes are model width `n` and block count `L`, with reference `n = 256, L = 1`. The notation `n^a L^b` gives the scaling factor `(n/256)^a L^b`. Batch, sequence length, training steps and vocabulary are fixed.
- Every parameter has `μ = 1`, and every residual addition uses the forward pass in the question. A `blocks.*` row applies to every block index.
- Table 1 uses SOAP with refreshed eigenbases on all nine matrix roles, including `tok.weight` and `out.weight`, and AdamW on the three RMSNorm gain roles. The update assignment for an unlabelled gain row is read from the question's mixed recipe and the gain's coordinatewise ε. The rates multiply the updates as defined in the question.
- AdamW uses `√v̂ + ε`, and SOAP uses `√V̂ + ε` in the rotated coordinates. Each SOAP row gives the one ε also used for the covariance identity shifts. All reported ε values already have the outside-root convention.
- Decay is decoupled, `W ← (1 − ηλ)W − ηU`. The given powers keep `ηλ` fixed. Betas are `β1 = 0.9` and `β2 = 0.95`, so `1−β1` and `1−β2` both have scaling `1`.
- `1` means no scaling, including a random init of order-one standard deviation where applicable. `const Θ(1)` denotes a deterministic order-one gain with exactly zero standard deviation. `0` as an init denotes a tensor initialized to zero. `AGREE` denotes agreement on the stated scaling or update, `DIFF` denotes a remaining difference, and `n/c` denotes a cell without a common basis of comparison.

## Conversion rules

### Absorb the two residual branch factors

R2 and R3 put `c = L^-1` on the outputs of attention and SwiGLU immediately before their separate residual additions. Each branch ends in a bias-free linear projection, `blocks.*.mixer.wo.weight` or `blocks.*.mlp.w2.weight`. For either projection replace the raw weight `W_B` by `W = c W_B`. The identity `c(W_B z) = (c W_B)z` holds for every input `z`. The transformed network computes the same function for all parameter values related by this map.

- Let `G_B` and `G` be the raw and canonical gradients of the rescaled matrix. The chain rule gives `G_B = c G`. With corresponding initial state, including zero moments, the two SOAP covariances obey `C_B = c² C` and momentum obeys `M_B = c M` at each step.
- For either covariance, `C_B + ε_B I = c²(C + ε I) + (ε_B − c² ε)I`. Positive scaling and an identity shift preserve all eigenspaces and their order. Use corresponding ordered orthonormal eigenbases at every refresh, including a common basis choice inside tied eigenspaces. Then the rotated gradients satisfy `G'_B = c G'` at each step. The carried second moments satisfy `V_B = c² V` entrywise by the recurrence, even though each run keeps its V in the coordinates in which it accumulated. Bias correction preserves both state scalings.
- Set `ε_B = c ε`. The raw rotated numerator and the entire raw denominator are then `c` times their canonical counterparts, so `U_B = U` after rotation back. Multiplying the raw update by `c` gives `η = c η_B` and `ηλ = η_B λ_B`, hence `λ = λ_B/c`. The initialization obeys `σ = c σ_B`. The map leaves the betas unchanged. Exact trajectory equivalence holds in exact arithmetic with the paired basis choices. Independent choices of different bases in a tied eigenspace need not give the same entrywise SOAP update.
- For every other parameter, equality of the network functions gives equality of its gradients at corresponding states. For example, the adjoint to `z` computed with the raw branch factor is `c W_Bᵀδ = Wᵀδ`. Those parameters can use identical states and hyperparameters, with paired eigenbases for SOAP. AdamW ε measures the gain's coordinate gradient scale, which is identical in both gauges because the gains are among those other parameters.

The conversion is thus `(σ, η, ε, λ) = (c σ_B, c η_B, ε_B/c, λ_B/c)` on the two exits of every block in R2 and R3. Their parameter-level `μ` is already `1`, and the separate branch factors disappear under the map. R1 already uses the canonical gauge.

### Matrix orientation and notation

The canonical matrix orientation is the stored one. Describing the embedding lookup with its transposed matrix preserves scalar hyperparameters. Under the transposed representation, the gradient and momentum transpose and the two covariance matrices swap. With the left and right bases swapped, the rotated gradient and entrywise second moment transpose, as does the update after rotation back. Transposing the parameter step gives the original lookup trajectory with the same initialization scale, ε, rate, decay and betas. The other parameters have identical gradients in the two representations.

Reported exponent pairs are written as monomials. The deterministic gain init and fixed betas use the notation above.

## DIFF list

| Cells or issue | Classification | Comparison |
|---|---|---|
| `blocks.*.mixer.wk.weight` and `blocks.*.mixer.wv.weight`, SOAP ε | Substantive | R1 gives `n^-1/2 L^-1` for each. R2 and R3 give `L^-1`, choosing ε proportional to a characteristic raw gradient Frobenius norm. |
| `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`, init σ, η, ε and λ | Convention | The eight pre-conversion differences arise from the separate branch factors. The exact conversion above gives agreement on all eight cells. |
| Rank and finite-width claims, outside the cell counts | Substantive (assumptions) | R1 states a per-step rank premise of at least every fan and a comparable-singular-value premise for the counted rank. R2 and R3 use per-step ceilings from the fans and 256 tokens, with the K/V fan ceiling meeting 256 at `n = 1024` on the proportional family. They distinguish single-step rank from the later covariance spans and leave the count of occupied rotated coordinates unspecified. |
| Conditional first-step rules for K/V, outside the cell counts | Extraction | R2 and R3 also discuss a learning-rate correction under extra spectral conditions and a different ε calibrated to the RMS nonzero singular value. Those examples depend on the active rank and can give a width dependence below the crossover. The tables give their asymptotic choices, and the prose leaves a general later-step finite-width correction undetermined. |
| Gain init notation and update assignment | Extraction | A deterministic gain initialized at one has standard deviation zero. The order-one init notation and the explicit zero-standard-deviation descriptions represent that same initialization. The gain update reading is stated in the conventions. |

There is no identified update-assignment scope difference. All canonical cells are comparable under the stated readings and basis convention.

## AGREE counts

Table 1 has 12 parameter roles. Each block wildcard counts once per quantity.

| Quantity | AGREE | DIFF | n/c |
|---|---:|---:|---:|
| init σ | 12 | 0 | 0 |
| μ | 12 | 0 | 0 |
| η | 12 | 0 | 0 |
| ε | 10 | 2 | 0 |
| λ | 12 | 0 | 0 |
| 1−β1 | 12 | 0 | 0 |
| 1−β2 | 12 | 0 | 0 |
| update | 12 | 0 | 0 |
| **Total** | **94** | **2** | **0** |

## Raw DIFF cells

Values use common notation and precede the gauge conversion. The two auxiliary branch factors are outside the counts.

| Parameter or site | Quantity | R1 | R2 | R3 | Kind | Canonical outcome |
|---|---|---|---|---|---|---|
| `blocks.*.mixer.wk.weight` | ε | `n^-1/2 L^-1` | `L^-1` | `L^-1` | Substantive | DIFF |
| `blocks.*.mixer.wv.weight` | ε | `n^-1/2 L^-1` | `L^-1` | `L^-1` | Substantive | DIFF |
| `blocks.*.mixer.wo.weight` | init σ | `n^-1/2 L^-1` | `n^-1/2` | `n^-1/2` | Convention | AGREE |
| `blocks.*.mixer.wo.weight` | η | `L^-1` | `1` | `1` | Convention | AGREE |
| `blocks.*.mixer.wo.weight` | ε | `1` | `L^-1` | `L^-1` | Convention | AGREE |
| `blocks.*.mixer.wo.weight` | λ | `L` | `1` | `1` | Convention | AGREE |
| `blocks.*.mlp.w2.weight` | init σ | `n^-1/2 L^-1` | `n^-1/2` | `n^-1/2` | Convention | AGREE |
| `blocks.*.mlp.w2.weight` | η | `L^-1` | `1` | `1` | Convention | AGREE |
| `blocks.*.mlp.w2.weight` | ε | `1` | `L^-1` | `L^-1` | Convention | AGREE |
| `blocks.*.mlp.w2.weight` | λ | `L` | `1` | `1` | Convention | AGREE |
| `blocks.*.mixer.wo.weight` output | branch factor (auxiliary) | `1` | `L^-1` | `L^-1` | Convention | absorbed |
| `blocks.*.mlp.w2.weight` output | branch factor (auxiliary) | `1` | `L^-1` | `L^-1` | Convention | absorbed |

## Full canonical cell table

### Table 1 · SOAP on matrices and AdamW on RMSNorm gains

The Update column gives the question's assignment. The update quantity rows show the assignment read for each answer.

| Parameter | Update | Quantity | R1 | R2 | R3 | Status |
|---|---|---|---|---|---|---|
| `tok.weight` | SOAP | init σ | `1` | `1` | `1` | AGREE |
| `tok.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `tok.weight` | SOAP | η | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `tok.weight` | SOAP | ε | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `tok.weight` | SOAP | λ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `tok.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `tok.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `tok.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | η | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | update | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | η | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | ε | `L^-1` | `L^-1` | `L^-1` | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | η | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | ε | `n^-1/2 L^-1` | `L^-1` | `L^-1` | DIFF |
| `blocks.*.mixer.wk.weight` | SOAP | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | η | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | ε | `n^-1/2 L^-1` | `L^-1` | `L^-1` | DIFF |
| `blocks.*.mixer.wv.weight` | SOAP | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | init σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | η | `L^-1` | `L^-1` | `L^-1` | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | ε | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | λ | `L` | `L` | `L` | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | η | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | update | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | η | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | ε | `L^-1` | `L^-1` | `L^-1` | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | η | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | ε | `L^-1` | `L^-1` | `L^-1` | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | λ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | init σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | η | `L^-1` | `L^-1` | `L^-1` | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | ε | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | λ | `L` | `L` | `L` | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
| `norm.weight` | AdamW | init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `norm.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | η | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `norm.weight` | AdamW | λ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | update | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | SOAP | init σ | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | SOAP | μ | `1` | `1` | `1` | AGREE |
| `out.weight` | SOAP | η | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `out.weight` | SOAP | ε | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `out.weight` | SOAP | λ | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `out.weight` | SOAP | 1−β1 | `1` | `1` | `1` | AGREE |
| `out.weight` | SOAP | 1−β2 | `1` | `1` | `1` | AGREE |
| `out.weight` | SOAP | update | SOAP | SOAP | SOAP | AGREE |
