# P310-wE-llama-bd-adafactor canonical cell comparison

Table 1 covers Adafactor with momentum and update clipping on every parameter. R1, R2 and R3 are the three answers. There are 12 parameter rows, with `blocks.*` denoting every block index.

## Canonical gauge and conventions

- The forward pass is the one in the question. Each parameter has μ = 1 and both residual branches have multiplier 1.
- Monomials use `n`, `L`, `B` and `D`, each relative to its reference value `(256, 1, 8, 2^20)`. Omitted axes have exponent zero. `1` denotes no scaling, `0` denotes zero initialization, and `const Θ(1)` denotes a deterministic order-one gain with exactly zero standard deviation. Each of the three RMSNorm gain tensors starts at one. The `1` for `tok.weight` instead denotes order-one random initialization.
- ε1 is added entrywise to `G²` before the row and column sums, so it has squared-gradient units. η is absolute and multiplies `U = Q / max(1, RMS(Q))`, where `Q = M̂ / √V̂`. Decoupled decay uses `W ← (1 − ηλ) W − η U`. The beta cells report the powers of `1−β1` and `1−β2`.
- AGREE in the full tables means the reported scaling agrees at the displayed precision. For η, ε1 and λ, `n/c` means the leading powers agree and an answer gives no comparable formula through the change in step signal-to-noise ratio. The finite-run prescriptions are listed separately from the power counts.

## Conversion rules

### Absorbing the scalar on each residual branch

In R1 and R2 the added branches are `a · wo(y)` and `a · w2(z)`, where `a = L^-1`. The branches end in those single bias-free linear maps, so `a · wo(y) = (a Wₒ)y` and `a · w2(z) = (a W₂)z`. At fixed model size and with the same inputs, replace each raw exit weight `W_raw` by `W = a W_raw` and use the forward pass in the question. Each residual addition and its output then match, including the input to the next branch. R3 already uses the canonical gauge.

- The chain rule gives `G_raw = a G` for each rescaled weight. Set `ε1 = a^-2 ε1_raw`. Then `G_raw² + ε1_raw = a² (G² + ε1)`. The raw first moment is `a M` and the raw row and column moments are `a² r` and `a² c` from zero or correspondingly scaled state, with the same betas. In `V = r cᵀ / Σr` the raw numerator has factor `a^4` and the denominator factor `a²`, giving `V_raw = a² V`. Bias correction preserves these relations. As `a > 0`, `Q_raw = Q` and hence the RMS clipping operation gives the same `U`.
- Multiplying the raw update by `a` yields `(1 − η_raw λ_raw) W − (a η_raw) U`. Thus `η = a η_raw` and `λ = a^-1 λ_raw` preserve the exact update, including the per-step shrink. The initial standard deviation scales as `σ = a σ_raw`. Both beta complements are identical.
- With both exit weights paired this way, the losses as functions of every other parameter coincide. Those parameters have identical gradients at each step, including the branch interiors, and use identical optimizer state and hyperparameters, ε1 included. Starting from paired initializations, the updates preserve the pairing at every step.
- For `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` this multiplies σ and η by `L^-1`, ε1 by `L²` and λ by `L`. Both branch scalars become 1. The factors depending on B and D carry over.

### Matching ε1 units and matrix orientation

All three ε1 columns use the floor in `G² + ε1`. Squared-gradient units apply directly. The factor `L²` above follows from the gradient change in the two rescaled weights. No optimizer shape factor is needed.

Writing a matrix with its axes swapped carries the first moment to its transpose and exchanges the row and column moments. With zero or paired state, `Σr = Σc` because the two sums receive the same total at each step. Thus the factored second moment transposes as well. The scalar ε1 and RMS are invariant to the exchange, and transposing the result back gives the same decoupled update. In particular, `tok.weight` has stored shape `50304 × n`. A transposed orientation used for displaying or computing this update requires no change to any hyperparameter or to any other tensor.

### Matching notation for B and D

Let `B₀ = 8`, `D₀ = 2^20`, `S = D/(32 B)`, `S₀ = 4096`, and `u = (B/B₀)/(D/D₀) = S₀/S`. Let `ρ` be the squared ratio of step mean to step noise at the reference point, using a representative entry or scale for the tensor. The shared formula uses `K = (1 + ρ u)/(1 + ρ)`. In R1 the notation is `A/σ_seq = κ/√D` and `F = sqrt((1 + κ² B/D)/(1 + κ² B₀/D₀))`. Identifying `ρ = κ² B₀/D₀` gives `F = sqrt(K)`. This is the same reference-normalized factor. It multiplies the leading monomials as follows.

| Quantity | R1 factor | R2 factor | Common factor | B,D powers with predominant step signal, if reached |
|---|---|---|---|---|
| η | F | K^1/2 | K^1/2 | B D^-1 |
| ε1 | F² | K | K | D^-1 |
| λ at small per-step shrink | F^-1 | K^-1/2 | K^-1/2 | 1 |

R1 and R2 use these as scaling rules at a characteristic tensor scale. Its numerical crossover depends on the unspecified ratio. Both report that the factors can vary across entries and that the update still uses the row and column moments. R2 explicitly leaves the exact finite-run learning-rate crossover for individual entries unspecified. Both require integer `S ≥ 1`. R2 notes that at fixed signal-to-noise constants the step noise dominates as `S → ∞`, and both give the same monomials for predominant step noise.

### Finite-run prescriptions

R1 and R2 both give `β₁ = 0.9^u` and `β₂ = 0.95^u`. These follow the cited e-folding convention. The reported power `B D^-1` for each complement applies when the memories are slow. Both also give exact cumulative decay retention for constant per-step hyperparameters, `ηλ = 1 − (1 − η₀ λ₀)^u` for positive reference retention. A zero reference decay stays zero. This uses the reference values for each tensor and the canonical η when solving for λ. R3 gives the corresponding powers and supplies neither finite-run expression.

## DIFF list

| # | Cells or coverage | Classification | Difference |
|---|---|---|---|
| 1 | σ, η, ε1 and λ at `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` (8 raw power differences), plus the two branch scalars | Convention | R1 and R2 put `L^-1` after each branch exit. R3 puts the corresponding powers in the exit hyperparameters. The exact gauge map gives identical leading powers. |
| 2 | σ of `blocks.*.attn_norm.weight`, `blocks.*.mlp_norm.weight` and `norm.weight` (3 cells) | Extraction | R1 and R2 state the zero standard deviation and unit gain. R3 writes the scale of the deterministic initialization as `1`. All three read as `const Θ(1)`. |
| 3 | η, ε1 and λ on all 12 rows (36 cells) | Scope of B,D coverage | R1 and R2 give a factor through the crossover as the mean contributes to the second moment. Their ε1 and λ rules preserve a tuned floor and tuned decay action, respectively. R1 leaves ε1 open under the movement criterion alone. R2 leaves the scaling of an irrelevant floor or decay open under the stability criterion alone. R3 gives powers matching their step-noise-dominated powers, with no crossover formula for comparison. |
| 4 | Finite-run β and λ prescriptions on all 12 rows (supplementary) | Scope of prescription | R1 and R2 give exact formulas under their memory and retention conventions. R3 supplies the same leading powers. The exact prescriptions are outside the power count. |

There are no disagreements on the compared leading powers and no update-assignment differences. Every raw gauge difference is convertible.

## AGREE counts

The leading-power column compares the 12 rows in each quantity at the shared power-law precision. The three rightmost columns give the statuses in the full canonical tables, which include the reported crossover factors for η, ε1 and λ. The homogeneous update assignment is verified separately.

| Table | Quantity | Leading power AGREE | AGREE | DIFF | n/c |
|---|---|---:|---:|---:|---:|
| 1 | Init std σ | 12 | 12 | 0 | 0 |
| 1 | Forward multiplier μ | 12 | 12 | 0 | 0 |
| 1 | Learning rate η | 12 | 0 | 0 | 12 |
| 1 | Adafactor ε1 | 12 | 0 | 0 | 12 |
| 1 | Decoupled weight decay λ | 12 | 0 | 0 | 12 |
| 1 | 1−β1 | 12 | 12 | 0 | 0 |
| 1 | 1−β2 | 12 | 12 | 0 | 0 |
| **Total** | | **84** | **48** | **0** | **36** |

## Raw DIFF cells

These are the reported values before absorbing the branch scalars. Exponent tuples and factor order are rendered in the notation above. For η, ε1 and λ, R1 and R2 show their reported crossover factors and R3 shows its monomial. The two branch scalars are separate from the parameter μ cells.

| Parameter | Quantity | R1 | R2 | R3 | Classification |
|---|---|---|---|---|---|
| `tok.weight` | Learning rate η | B^1/2 D^-1/2 × F | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 | scope |
| `tok.weight` | Adafactor ε1 | n^-2 B^-1 × F² | n^-2 B^-1 × K | n^-2 B^-1 | scope |
| `tok.weight` | Decoupled weight decay λ | B^1/2 D^-1/2 × F^-1 | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 | scope |
| `blocks.*.attn_norm.weight` | Init std σ | std exactly 0, gain 1 | std exactly 0, gain 1 | 1 | extraction |
| `blocks.*.attn_norm.weight` | Learning rate η | B^1/2 D^-1/2 × F | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 | scope |
| `blocks.*.attn_norm.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | scope |
| `blocks.*.attn_norm.weight` | Decoupled weight decay λ | B^1/2 D^-1/2 × F^-1 | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 | scope |
| `blocks.*.mixer.wq.weight` | Learning rate η | n^-1 B^1/2 D^-1/2 × F | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | scope |
| `blocks.*.mixer.wq.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | scope |
| `blocks.*.mixer.wq.weight` | Decoupled weight decay λ | n B^1/2 D^-1/2 × F^-1 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | scope |
| `blocks.*.mixer.wk.weight` | Learning rate η | n^-1 B^1/2 D^-1/2 × F | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | scope |
| `blocks.*.mixer.wk.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | scope |
| `blocks.*.mixer.wk.weight` | Decoupled weight decay λ | n B^1/2 D^-1/2 × F^-1 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | scope |
| `blocks.*.mixer.wv.weight` | Learning rate η | n^-1 B^1/2 D^-1/2 × F | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | scope |
| `blocks.*.mixer.wv.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | scope |
| `blocks.*.mixer.wv.weight` | Decoupled weight decay λ | n B^1/2 D^-1/2 × F^-1 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | scope |
| `blocks.*.mixer.wo.weight` | Init std σ | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | convention |
| `blocks.*.mixer.wo.weight` | Learning rate η | n^-1 B^1/2 D^-1/2 × F | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 L^-1 B^1/2 D^-1/2 | convention and scope |
| `blocks.*.mixer.wo.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 B^-1 | convention and scope |
| `blocks.*.mixer.wo.weight` | Decoupled weight decay λ | n B^1/2 D^-1/2 × F^-1 | n B^1/2 D^-1/2 × K^-1/2 | n L B^1/2 D^-1/2 | convention and scope |
| `blocks.*.mlp_norm.weight` | Init std σ | std exactly 0, gain 1 | std exactly 0, gain 1 | 1 | extraction |
| `blocks.*.mlp_norm.weight` | Learning rate η | B^1/2 D^-1/2 × F | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 | scope |
| `blocks.*.mlp_norm.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | scope |
| `blocks.*.mlp_norm.weight` | Decoupled weight decay λ | B^1/2 D^-1/2 × F^-1 | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 | scope |
| `blocks.*.mlp.w1.weight` | Learning rate η | n^-1 B^1/2 D^-1/2 × F | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | scope |
| `blocks.*.mlp.w1.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | scope |
| `blocks.*.mlp.w1.weight` | Decoupled weight decay λ | n B^1/2 D^-1/2 × F^-1 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | scope |
| `blocks.*.mlp.w3.weight` | Learning rate η | n^-1 B^1/2 D^-1/2 × F | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | scope |
| `blocks.*.mlp.w3.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | scope |
| `blocks.*.mlp.w3.weight` | Decoupled weight decay λ | n B^1/2 D^-1/2 × F^-1 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | scope |
| `blocks.*.mlp.w2.weight` | Init std σ | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | convention |
| `blocks.*.mlp.w2.weight` | Learning rate η | n^-1 B^1/2 D^-1/2 × F | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 L^-1 B^1/2 D^-1/2 | convention and scope |
| `blocks.*.mlp.w2.weight` | Adafactor ε1 | n^-2 L^-2 B^-1 × F² | n^-2 L^-2 B^-1 × K | n^-2 B^-1 | convention and scope |
| `blocks.*.mlp.w2.weight` | Decoupled weight decay λ | n B^1/2 D^-1/2 × F^-1 | n B^1/2 D^-1/2 × K^-1/2 | n L B^1/2 D^-1/2 | convention and scope |
| `norm.weight` | Init std σ | std exactly 0, gain 1 | std exactly 0, gain 1 | 1 | extraction |
| `norm.weight` | Learning rate η | B^1/2 D^-1/2 × F | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 | scope |
| `norm.weight` | Adafactor ε1 | n^-2 B^-1 × F² | n^-2 B^-1 × K | n^-2 B^-1 | scope |
| `norm.weight` | Decoupled weight decay λ | B^1/2 D^-1/2 × F^-1 | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 | scope |
| `out.weight` | Learning rate η | n^-1 B^1/2 D^-1/2 × F | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | scope |
| `out.weight` | Adafactor ε1 | B^-1 × F² | B^-1 × K | B^-1 | scope |
| `out.weight` | Decoupled weight decay λ | n B^1/2 D^-1/2 × F^-1 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | scope |
| `blocks.*.mixer.wo.weight` | Scalar on branch output | L^-1 | L^-1 | 1 | convention |
| `blocks.*.mlp.w2.weight` | Scalar on branch output | L^-1 | L^-1 | 1 | convention |

## Full canonical cell tables

### Update assignment

| Parameter | R1 update | R2 update | R3 update | Status |
|---|---|---|---|---|
| `tok.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.attn_norm.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.mixer.wq.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.mixer.wk.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.mixer.wv.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.mixer.wo.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.mlp_norm.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.mlp.w1.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.mlp.w3.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `blocks.*.mlp.w2.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `norm.weight` | Adafactor | Adafactor | Adafactor | AGREE |
| `out.weight` | Adafactor | Adafactor | Adafactor | AGREE |

### Init std σ

| Parameter | R1 | R2 | R3 | Status |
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

### Forward multiplier μ

| Parameter | R1 | R2 | R3 | Status |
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

### Learning rate η

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `tok.weight` | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 | n/c |
| `blocks.*.attn_norm.weight` | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 | n/c |
| `blocks.*.mixer.wq.weight` | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | n/c |
| `blocks.*.mixer.wk.weight` | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | n/c |
| `blocks.*.mixer.wv.weight` | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | n/c |
| `blocks.*.mixer.wo.weight` | n^-1 L^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 L^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 L^-1 B^1/2 D^-1/2 | n/c |
| `blocks.*.mlp_norm.weight` | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 | n/c |
| `blocks.*.mlp.w1.weight` | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | n/c |
| `blocks.*.mlp.w3.weight` | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | n/c |
| `blocks.*.mlp.w2.weight` | n^-1 L^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 L^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 L^-1 B^1/2 D^-1/2 | n/c |
| `norm.weight` | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 × K^1/2 | B^1/2 D^-1/2 | n/c |
| `out.weight` | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 × K^1/2 | n^-1 B^1/2 D^-1/2 | n/c |

### Adafactor ε1

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `tok.weight` | n^-2 B^-1 × K | n^-2 B^-1 × K | n^-2 B^-1 | n/c |
| `blocks.*.attn_norm.weight` | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | n/c |
| `blocks.*.mixer.wq.weight` | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | n/c |
| `blocks.*.mixer.wk.weight` | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | n/c |
| `blocks.*.mixer.wv.weight` | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | n/c |
| `blocks.*.mixer.wo.weight` | n^-2 B^-1 × K | n^-2 B^-1 × K | n^-2 B^-1 | n/c |
| `blocks.*.mlp_norm.weight` | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | n/c |
| `blocks.*.mlp.w1.weight` | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | n/c |
| `blocks.*.mlp.w3.weight` | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 × K | n^-2 L^-2 B^-1 | n/c |
| `blocks.*.mlp.w2.weight` | n^-2 B^-1 × K | n^-2 B^-1 × K | n^-2 B^-1 | n/c |
| `norm.weight` | n^-2 B^-1 × K | n^-2 B^-1 × K | n^-2 B^-1 | n/c |
| `out.weight` | B^-1 × K | B^-1 × K | B^-1 | n/c |

### Decoupled weight decay λ

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `tok.weight` | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 | n/c |
| `blocks.*.attn_norm.weight` | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 | n/c |
| `blocks.*.mixer.wq.weight` | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | n/c |
| `blocks.*.mixer.wk.weight` | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | n/c |
| `blocks.*.mixer.wv.weight` | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | n/c |
| `blocks.*.mixer.wo.weight` | n L B^1/2 D^-1/2 × K^-1/2 | n L B^1/2 D^-1/2 × K^-1/2 | n L B^1/2 D^-1/2 | n/c |
| `blocks.*.mlp_norm.weight` | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 | n/c |
| `blocks.*.mlp.w1.weight` | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | n/c |
| `blocks.*.mlp.w3.weight` | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | n/c |
| `blocks.*.mlp.w2.weight` | n L B^1/2 D^-1/2 × K^-1/2 | n L B^1/2 D^-1/2 × K^-1/2 | n L B^1/2 D^-1/2 | n/c |
| `norm.weight` | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 × K^-1/2 | B^1/2 D^-1/2 | n/c |
| `out.weight` | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 × K^-1/2 | n B^1/2 D^-1/2 | n/c |

### 1−β1

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |

### 1−β2

| Parameter | R1 | R2 | R3 | Status |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
