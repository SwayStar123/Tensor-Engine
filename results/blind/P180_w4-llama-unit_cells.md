# P180 w4-llama-unit (Llama, AdamW, unit-scaling gauge): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value at (n, L) = (256, 1),
written as a monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic order-one init, whose std is
exactly 0). Rows are the model's `named_parameters()`, `blocks.*` meaning every block index (no answer distinguishes an index).
The question has one optimizer (AdamW on every parameter), so there is one table. All three answers put every parameter on
AdamW as the question assigns.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source. The
  question asks for the unit-scaling gauge; all three answers were given in it and were mapped to the canonical gauge by the
  exact reparametrisation in rule 2. The same cells in the question's gauge are in the appendix (they agree there as well).
- **Adam ε:** the question's convention, `m̂ / (√v̂ + ε)`. If a parameter's gradient entries have scale s, an ε tracking it
  scales as s. All three answers use this convention; no ε convention conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`, as the question. All three answers hold ηλ fixed.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas. All three answers keep β1 = 0.9, β2 = 0.95 fixed for every tensor.

## Conversion rules

### 1. Residual-branch multiplier folded into the branch's exit matrix (used by R1 and R2)

R1 and R2 write each block as `x' = x + L^-1 · mixer(attn_norm(x))`, `x'' = x' + L^-1 · mlp(mlp_norm(x'))`, with the exit
matrices used as `μ_B W_o y` and `μ_B W_2 h`, μ_B = c · n^-1/2. Both branches end in a single matrix: `mixer(...)` returns
`wo(...)` and `mlp(...)` returns `w2(...)`. Hence `L^-1 · μ_B W y = (L^-1 μ_B) W y` exactly: the branch multiplier is the
forward multiplier of that one stored matrix, μ = c · n^-1/2 L^-1, with the stored W, its init, its gradient and its Adam state
untouched. So σ, η, ε, λ of `wo` and `w2` carry over unchanged; only μ gains the factor L^-1. Every other parameter sees the
identical function and trajectory, so nothing else changes. R1's and R2's ε for `wo`/`w2` (n^-3/2 L^-1) already contains the
L^-1 that the branch multiplier puts on those matrices' gradients. R3 writes the multiplier on `wo`/`w2` directly
(μ = n^-1/2 L^-1), which is this rule's output. The map is exact at every step, for any betas and any ε.

### 2. Unit-scaling gauge → canonical gauge (applied to all three answers)

In the unit-scaling gauge a parameter W is stored with init σ and used as μ·W (`μ W x`, `μ E[idx]`, `μ g ⊙ x̂`), every use of
W carrying the same μ. Define the canonical parameter W' = μ W, used directly. The network function is identical:
f_unit(W) = f_canonical(μ W).

- **Gradients.** ∂L/∂W' = μ^-1 ∂L/∂W, so Adam's moments satisfy m' = μ^-1 m and v' = μ^-2 v exactly at every step (linear /
  quadratic in the gradient; bias correction is a scalar common to both), hence m̂' = μ^-1 m̂, √v̂' = μ^-1 √v̂.
- **Adam step.** ΔW = −η m̂ / (√v̂ + ε), so ΔW' = μ ΔW = −(μ η) m̂' / (√v̂' + ε / μ): **η' = μ η, ε' = ε / μ** (ε tracks the
  gradient, which is divided by μ).
- **Decay.** W ← (1 − ηλ) W maps to W' ← (1 − ηλ) W', so η'λ' = ηλ: **λ' = λ / μ**.
- **Init.** **σ' = μ σ**; a deterministic gain 1 becomes the deterministic constant μ (here μ = 1 for every gain, so it stays
  `const Θ(1)`).
- **Everything else.** The trajectory is identical, so every other parameter's gradients and hyperparameters are unchanged.
- **Exactness.** Exact through training for AdamW with ε added to √v̂ (with the ε rescaling above), decoupled decay and any
  betas, because each μ multiplies the parameter at every place it is used (one linear use for each matrix and the embedding,
  one elementwise product for each gain).

The three answers agree on every μ (after rule 1), so the map is the same for each:

| parameters | μ (unit gauge) | σ' | η' | ε' | λ' |
|---|---|---|---|---|---|
| `tok.weight`, the three RMSNorm gain roles | 1 | σ | η | ε | λ |
| `wq`, `wk`, `wv`, `w1`, `w3` | n^-1/2 | σ · n^-1/2 | η · n^-1/2 | ε · n^1/2 | λ · n^1/2 |
| `wo`, `w2` | n^-1/2 L^-1 | σ · n^-1/2 L^-1 | η · n^-1/2 L^-1 | ε · n^1/2 L | λ · n^1/2 L |
| `out.weight` | n^-1 | σ · n^-1 | η · n^-1 | ε · n | λ · n |

Applied: hidden matrices (σ 1, η n^-1/2, ε n^-3/2 L^-1, λ n^1/2) → (σ n^-1/2, η n^-1, ε n^-1 L^-1, λ n); exit matrices
(σ 1, η n^-1/2, ε n^-3/2 L^-1, λ n^1/2) → (σ n^-1/2 L^-1, η n^-1 L^-1, ε n^-1, λ n L); readout (σ 1, η 1, ε n^-1, λ 1) →
(σ n^-1, η n^-1, ε 1, λ n).

### 3. Equivalent notations unified

Exponent pairs (n, L) written as monomials; "Ones, std 0", "Gain = 1" and an init reported as `1` for an RMSNorm gain →
`const Θ(1)`; an init reported as `1` or (0, 0) for a random matrix or the embedding → `1` (unit-variance entries); "β fixed"
→ `1`. Constant factors (11/4 in the SwiGLU fan-in, a per-map reference constant, 1/L versus 1/(2L)) carry no exponent.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

None. Every cell agrees after conversion.

Qualifications given in prose (not cells, listed for all three answers alike):

- ε: R1 and R2 say the table's ε (fixed ratio to the gradient scale) preserves the tuned damping, and that stability and update
  size alone leave ε open (R1: a negligible ε = o(s) is also allowed; R2: a fixed ε needs a non-monomial lr,
  η ≍ n^-1/2 (1 + ε n^3/2 L) in the unit gauge). R3 gives the value without a stated alternative.
- λ: R1 and R2 say the table's λ (fixed ηλ) preserves the tuned per-step decay, and that feature learning alone also allows
  weaker or zero decay. R3 gives the value without a stated alternative.
- Depth: R1 and R2 choose a 1/L branch multiplier so that each branch's own features move by Θ(1); both note that L^-1/2 (R1:
  any L^-α, 1/2 ≤ α < 1) keeps only the aggregate update order one, with a vanishing per-branch feature update. R3's exit
  multiplier has the same L^-1, without a stated alternative.

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | update | 12 | 0 | 0 |
| AdamW | init std σ | 12 | 0 | 0 |
| AdamW | forward multiplier μ | 12 | 0 | 0 |
| AdamW | learning rate η | 12 | 0 | 0 |
| AdamW | Adam ε (added to √v̂) | 12 | 0 | 0 |
| AdamW | weight decay λ | 12 | 0 | 0 |
| AdamW | 1-β1 | 12 | 0 | 0 |
| AdamW | 1-β2 | 12 | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| (none) | | | | | |

## Full canonical cell tables

The update is AdamW for every row in all three answers (12/12 AGREE); not tabulated further.

### AdamW: init std σ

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

### AdamW: forward multiplier μ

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

### AdamW: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### AdamW: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wk.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wv.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wo.weight` | n L | n L | n L | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n | n | n | AGREE |
| `blocks.*.mlp.w3.weight` | n | n | n | AGREE |
| `blocks.*.mlp.w2.weight` | n L | n L | n L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### AdamW: 1-β1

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

### AdamW: 1-β2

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

## Appendix: the same cells in the question's unit-scaling gauge

After rule 1 only (branch multiplier folded into the exit matrix's μ). R1 = R2 = R3 on every cell; β fixed throughout.

| parameter | σ (stored) | μ | η | ε | λ |
|---|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | n^-1 | 1 |
| `blocks.*.attn_norm.weight`, `blocks.*.mlp_norm.weight` | const Θ(1) | 1 | 1 | n^-1 L^-1 | 1 |
| `blocks.*.mixer.wq/wk/wv.weight`, `blocks.*.mlp.w1/w3.weight` | 1 | n^-1/2 | n^-1/2 | n^-3/2 L^-1 | n^1/2 |
| `blocks.*.mixer.wo.weight`, `blocks.*.mlp.w2.weight` | 1 | n^-1/2 L^-1 | n^-1/2 | n^-3/2 L^-1 | n^1/2 |
| `norm.weight` | const Θ(1) | 1 | 1 | n^-1 | 1 |
| `out.weight` | 1 | n^-1 | 1 | n^-1 | 1 |
