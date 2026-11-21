# P180 w4 (Llama, hypersphere training): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (Llama-style decoder, width n, depth L, hypersphere training with three
updates). Every value is the scaling of a quantity relative to its tuned reference value (n = 256, L = 1), written as a
monomial in n and L: `1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic order-one init (std exactly 0),
`N/A` = the quantity does not exist for that update. Rows are the model's `named_parameters()`; `blocks.*` = every block
index (no answer distinguishes an index). The question defines one optimizer setting, so there is one table.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **Updates (the question's assignment):** (a) Muon on the sphere for the seven block matrices (`wq`, `wk`, `wv`, `wo`,
  `w1`, `w3`, `w2`); (b) Adam on the sphere for `out.weight`; (c) AdamW for `tok.weight` and the three RMSNorm gain
  families. On (a) and (b) η is the relative step of `W ← W − η‖W₀‖_F·U/‖U‖_F`, followed by retraction to radius ‖W₀‖_F.
- **ε:** on (b) and (c), Adam's ε added to √v̂ (`m̂ / (√v̂ + ε)`); an ε tracking a gradient of entry scale s scales as s. On
  (a), the ε of the normalisation `N / (‖N‖_F + ε)`, written `NS:`; it tracks the Frobenius norm of the Nesterov direction.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`, on (c) only. (a) and (b) take none (fixed radius): `N/A`.
- **β:** 1−β1 is 1−(momentum β) on (a), 1−β1 on (b), (c); 1−β2 exists on (b), (c) only (`N/A` on (a)). `1` = fixed.

## Conversion rules

### 1. Residual-branch multiplier 1/L on the branch exits (used by R1 and R3)

R1 and R3 both write each block as `x ← x + L^-1 · wo(y)` and `x ← x + L^-1 · w2(h)`, with every table entry (including
`wo` and `w2`) given in that gauge and `wo`, `w2` keeping the source fan-in init. In the source, `Attention.forward`
returns `self.wo(...)` and `SwiGLU.forward` returns `self.w2(...)`, and each is added directly to the residual stream, so
the multiplier sits on the output of a single matrix. Define the canonical matrix W = c·W_B with c = L^-1 (W_B the
matrix in the multiplier gauge). The network function is identical: f_B(θ, W_B) = f_canonical(θ, c·W_B).

- **Gradients.** ∂ℓ/∂W_B = c·∂ℓ/∂W, so the canonical gradient is G = L·G_B at every step. Nesterov momentum is linear:
  M = L·M_B, N = L·N_B.
- **Normalisation ε.** N/(‖N‖_F + ε) = N_B/(‖N_B‖_F + ε/L). It equals the multiplier-gauge N_B/(‖N_B‖_F + ε_B) iff
  **ε = L·ε_B**. The Newton–Schulz input is then the same matrix in both gauges, so O and ‖O‖_F are identical.
- **Step.** ‖W₀‖_F = c‖W_B,0‖_F, so W − η‖W₀‖_F O/‖O‖_F = c(W_B − η‖W_B,0‖_F O/‖O‖_F), and the retraction
  ‖W₀‖_F·W/‖W‖_F = c·‖W_B,0‖_F·W_B/‖W_B‖_F. The trajectory is W = c·W_B exactly with **the same η** (the relative step
  is invariant under a constant rescaling of the matrix, unlike an absolute step).
- **Init.** σ = c·σ_B = L^-1·σ_B. At L = 1, c = 1, so the reference values coincide and only the L exponent moves.
- **Weight decay.** None on these matrices in either gauge; unchanged (`N/A`).
- **Everything else.** The function, and hence the whole trajectory, is identical, so every other parameter's gradient
  (block interiors, gains, embedding, readout) is identical in the two gauges at every step; their η, ε, λ, β and init
  carry over unchanged. The L^-1 the multiplier puts on the interior adjoint in R1/R3's gauge is, in the canonical gauge,
  carried by the init of the exit matrix itself; their interior ε values (L^-1 in the gain and `wq`, `wk`, `wv`, `w1`,
  `w3` rows) already contain it and are not changed.
- **Exactness.** Exact through training for the sphere-Muon update with the ε rescaling above; it relies only on the
  multiplier being on a single matrix's output. No other entry of R1's or R3's table needed conversion.

Applied to `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` in R1 and in R3: raw (σ n^-1/2, μ L^-1 on the branch,
η n^-1/2, NS ε L^-1) → canonical (**σ n^-1/2 L^-1, μ 1, η n^-1/2, NS ε 1**).

R2 uses μ = 1 and no branch multiplier: no conversion.

### 2. ε convention

All three answers give Adam ε at the gradient-entry scale (added to √v̂): e.g. ε = 1 for the readout, whose gradient
entries are Θ(1), and n^-1 for the embedding, whose active-row gradient entries are Θ(1/n). No conversion. All three give
the normalisation ε of (a) in Frobenius-norm units (it tracks ‖N‖_F); no conversion. R1 and R3 add that for an exact polar
factor this ε is irrelevant and that their value is for the finite Newton–Schulz iteration; R2 gives a value only.

### 3. Equivalent notations unified

Exponent pairs (a, b) = factor (n/256)^a L^b written as monomials; "ones", "1 fixed" and an init `1` on a constant-init
gain → `const Θ(1)`; an init `1` on the (random) embedding → `1` (order-one entries); "none", "None" and `-` for decay on
sphere parameters → `N/A`; "(0,0) if retained" for decay → `1`; "(0,0)" / "0.95 fixed" / "0.9, 0.95 fixed" for betas →
`1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | η of `blocks.*.mixer.wk.weight` and `blocks.*.mixer.wv.weight` (2 cells) | n^-1/2 | 1 | n^-1/2 | Substantive: the rank of the key/value gradient (output dimension n/4). R1 and R3 treat all seven block matrices alike: each step's gradient is a sum of at most 8·32 = 256 outer products and the step count is fixed, so the Muon direction has bounded rank, O/‖O‖_F has an order-one action on an aligned input of norm √n, and the relative step must be n^-1/2. R2 gives n^-1/2 for the other five matrices but 1 for `wk`, `wv`; its per-parameter update list marks the `wk`/`wv` gradient as full rank and the other five as bounded rank, and its assumption list says the rank is read as min(rows per step, fan_in, fan_out) at the reference size (where `wk`/`wv` have 64 output rows, fewer than the 256 token rows per step). R1 adds that rank, singular values and data projections can change between the reference and a wider model, giving a finite-width correction that is not a universal monomial in n, L. |

Every other cell, including every update assignment, init, multiplier, ε (Adam and normalisation), weight decay and β,
agrees after conversion. R1 and R3 agree with each other on every cell.

## AGREE counts (12 parameter rows per quantity, one table)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Hypersphere | update | 12 | 0 | 0 |
| Hypersphere | init std σ | 12 | 0 | 0 |
| Hypersphere | forward multiplier μ | 12 | 0 | 0 |
| Hypersphere | learning rate η | 10 | 2 | 0 |
| Hypersphere | ε | 12 | 0 | 0 |
| Hypersphere | weight decay λ | 12 | 0 | 0 |
| Hypersphere | 1-β1 | 12 | 0 | 0 |
| Hypersphere | 1-β2 | 12 | 0 | 0 |

(λ: 8 of the 12 agreeing cells are `N/A`; 1-β2: 7 are `N/A`.)

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Hypersphere | `blocks.*.mixer.wk.weight` | learning rate η | n^-1/2 | 1 | n^-1/2 |
| Hypersphere | `blocks.*.mixer.wv.weight` | learning rate η | n^-1/2 | 1 | n^-1/2 |

## Full canonical cell tables

### Hypersphere: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | (c) AdamW | (c) AdamW | (c) AdamW | AGREE |
| `blocks.*.attn_norm.weight` | (c) AdamW | (c) AdamW | (c) AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | (a) sphere Muon | (a) sphere Muon | (a) sphere Muon | AGREE |
| `blocks.*.mixer.wk.weight` | (a) sphere Muon | (a) sphere Muon | (a) sphere Muon | AGREE |
| `blocks.*.mixer.wv.weight` | (a) sphere Muon | (a) sphere Muon | (a) sphere Muon | AGREE |
| `blocks.*.mixer.wo.weight` | (a) sphere Muon | (a) sphere Muon | (a) sphere Muon | AGREE |
| `blocks.*.mlp_norm.weight` | (c) AdamW | (c) AdamW | (c) AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | (a) sphere Muon | (a) sphere Muon | (a) sphere Muon | AGREE |
| `blocks.*.mlp.w3.weight` | (a) sphere Muon | (a) sphere Muon | (a) sphere Muon | AGREE |
| `blocks.*.mlp.w2.weight` | (a) sphere Muon | (a) sphere Muon | (a) sphere Muon | AGREE |
| `norm.weight` | (c) AdamW | (c) AdamW | (c) AdamW | AGREE |
| `out.weight` | (b) sphere Adam | (b) sphere Adam | (b) sphere Adam | AGREE |

### Hypersphere: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Hypersphere: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Hypersphere: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | 1 | n^-1/2 | DIFF |
| `blocks.*.mixer.wv.weight` | n^-1/2 | 1 | n^-1/2 | DIFF |
| `blocks.*.mixer.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Hypersphere: ε (Adam: added to √v̂; `NS:` normalisation ε added to ‖N‖_F)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Hypersphere: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wk.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wo.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w3.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w2.weight` | N/A | N/A | N/A | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Hypersphere: 1-β1 (1 − momentum β on (a))

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Hypersphere: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wk.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wo.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w3.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w2.weight` | N/A | N/A | N/A | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |
