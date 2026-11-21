# P190 w5-vit-sgd (ViT, heavy-ball SGD): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`ViT(width=n, n_layer=L)`, pre-norm, LayerNorm with bias, GELU MLP,
mean pooling; reference n = 64, L = 1; one optimizer, Table 1 = heavy-ball SGD `M ← βM + G`, `U = M`, β = 0.9, on every
parameter). Every value is the scaling of a quantity relative to its tuned reference value, written as a monomial in n and
L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic order-one init, std exactly 0, `N/A` = the quantity does
not exist for this optimizer). Rows are the 19 `named_parameters()` roles; `blocks.*` stands for every block index (no
answer distinguishes an index).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **ε:** heavy-ball SGD has none. All three answers say so (or leave the cell empty); recorded `N/A`.
- **Weight decay:** decoupled, `W ← W − ηλW − ηU`. All three answers keep the per-step shrink ηλ fixed (λ exponent =
  −(η exponent)), before and after conversion.
- **β:** the only coefficient of this optimizer is the momentum β; it is reported in the `1-β1` table. No β2 exists.
- **Update:** the question puts heavy-ball SGD on every parameter; all three answers do (19/19 AGREE).

## Conversion rules

### 1. Residual-branch multiplier a = L^-1 on each branch exit (used by two answers: R1 and R3)

R1 and R3 both write each block as `x ← x + a·proj(y)` and `x ← x + a·fc2(gelu(fc1(ln_2(x))))` with a = L^-1, the
multiplier applied to the full affine output, bias included (both answers say "including their biases" / "including its
output bias"), and μ = 1 on every parameter tensor. Their exit parameters are (W_B, b_B) with hyperparameters
(σ_B, η_B, λ_B). Define the canonical exit parameters W = a W_B, b = a b_B. Then a·(W_B y + b_B) = W y + b, so the network
function is identical: f_mult(θ, W_B, b_B) = f_canonical(θ, a W_B, a b_B).

- **Gradients.** ∂ℓ/∂W_B = a ∂ℓ/∂W and ∂ℓ/∂b_B = a ∂ℓ/∂b, at every step, as long as the trajectories coincide.
- **Momentum.** `M ← βM + G` is linear in G, so M_B = a M exactly at every step (both start at zero; β unchanged).
- **Step.** W_B ← W_B − η_B λ_B W_B − η_B M_B. Multiply by a: W ← W − η_B λ_B W − η_B a M_B = W − η_B λ_B W − (a² η_B) M.
  Hence **η = a² η_B = L^-2 η_B** and ηλ = η_B λ_B, i.e. **λ = λ_B / a² = L² λ_B**. The same for b. (SGD is linear in the
  gradient, so the factor is a², not a as for a scale-invariant update.)
- **Init.** σ = a σ_B = L^-1 σ_B; zero stays zero.
- **ε.** None exists for this optimizer.
- **Everything else.** The function, hence the whole trajectory, is identical in the two gauges, so every other parameter
  (qkv, fc1, the LayerNorms, embeddings, readout) receives identical gradients at every step and keeps its hyperparameters
  unchanged. The L^-1 the multiplier puts on the branch-interior gradients in the multiplier gauge is, in the canonical gauge,
  carried by the exit weight W = a W_B itself.
- **Exactness.** The map is exact through training for heavy-ball SGD with any β and decoupled decay, because the multiplier
  sits on the output of a single affine map (matrix plus bias). Checked numerically on the source model (n = 64, L = 3,
  float64, 15 steps of heavy-ball SGD with decay, batch of 2): the two gauges' parameters agree to 2·10^-16 after mapping;
  on a toy residual model the map with η = a η_B instead deviates at O(10^-1).

Applied to R1's and R3's `blocks.*.proj.weight` and `blocks.*.fc2.weight`: raw (σ n^-1/2, branch multiplier L^-1, η L,
λ L^-1) → canonical (**σ n^-1/2 L^-1, μ 1, η L^-1, λ L**). `blocks.*.proj.bias` and `blocks.*.fc2.bias`: raw (σ n^-1/2,
η n L, λ n^-1 L^-1) → canonical (**σ n^-1/2 L^-1, μ 1, η n L^-1, λ n^-1 L**). No other row of R1 or R3 changes. R2 already
uses the canonical gauge (μ = 1, no branch multiplier); no conversion.

### 2. Equivalent notations unified

- Exponent pairs (p, q) meaning (n/64)^p L^q → monomials n^p L^q.
- LayerNorm weights: "zero std, initialized to one", "exactly 0, initialized to ones", init `1` on a constant gain → `const Θ(1)`.
  LayerNorm biases: "initialized to zero(s)", init `0` → `0`.
- Init `1` (or (0,0)) on a randomly initialised tensor (convolution kernel, position table, linear biases) → `1`: order-one
  entries, std exponent 0.
- ε "inapplicable", "SGD has no ε", or an empty cell → `N/A`.
- Momentum coefficient "β = 0.9 with exponents (0,0)" or `1-β1` = `1` → `1`. For β2, "inapplicable"/"SGD has no β2" →
  `N/A`; a printed `1` is kept as `1`.

Every parameterisation mapped to the canonical gauge exactly; nothing was marked not convertible.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | init σ of `blocks.*.qkv.bias`, `blocks.*.fc1.bias`, `head.bias` (3 cells) | n^-1/2 | 1 | n^-1/2 | Substantive: whether a linear bias behind an n-wide fan-in keeps the default fan-in-scaled init (std ∝ n^-1/2) or an order-one init. R1 and R3 both say their listed value retains the source's default and that zero or (R1) any bounded centred bias init is also admissible, because a bias's learning rate is set by the feature change it produces, not its initial size; R2 gives no reason for these rows. |
| 2 | init σ of `blocks.*.proj.bias`, `blocks.*.fc2.bias` (2 cells, after conversion 1) | n^-1/2 L^-1 | L^-1 | n^-1/2 L^-1 | Substantive, same question as #1 on the branch-exit biases (all three agree on the L^-1). R1's and R3's raw value is the default n^-1/2 under the L^-1 branch multiplier, with the same "zero also admissible" remark. |
| 3 | `1-β2` of every row (19 cells) | N/A | 1 | N/A | Convention: the optimizer has no β2. R1 and R3 say it is inapplicable; R2 prints `1` (no scaling) in that cell. No value disagreement; marked n/c. |

Every other cell, including every learning rate, weight decay, forward multiplier, LayerNorm and embedding init, the readout
init (n^-1, a change from the source's default, in all three) and the momentum coefficient, agrees after conversion. R1 and
R3 agree with each other on every cell.

**Notes that are not cells.** R1 and R3 both state that the key slice of the fused `qkv.bias` gets an identically zero loss
gradient (a common shift of every score in a query row cancels in the softmax), so its rate is undetermined and the tensor's
rate follows the query and value slices; R2 gives the tensor-level value only. R1 and R3 both state that fixed ηλ is a
convention for transferring decay, that stability and maximal updates alone do not fix λ, and that zero decay can stay zero;
R2 gives the fixed-ηλ values without that remark.

## AGREE counts (19 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 (heavy-ball SGD) | update | 19 | 0 | 0 |
| Table 1 (heavy-ball SGD) | init std σ | 14 | 5 | 0 |
| Table 1 (heavy-ball SGD) | forward multiplier μ | 19 | 0 | 0 |
| Table 1 (heavy-ball SGD) | learning rate η | 19 | 0 | 0 |
| Table 1 (heavy-ball SGD) | ε | 19 (all N/A) | 0 | 0 |
| Table 1 (heavy-ball SGD) | weight decay λ | 19 | 0 | 0 |
| Table 1 (heavy-ball SGD) | 1-β1 (momentum β) | 19 | 0 | 0 |
| Table 1 (heavy-ball SGD) | 1-β2 | 0 | 0 | 19 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Table 1 | `blocks.*.qkv.bias` | init std σ | n^-1/2 | 1 | n^-1/2 |
| Table 1 | `blocks.*.proj.bias` | init std σ | n^-1/2 L^-1 | L^-1 | n^-1/2 L^-1 |
| Table 1 | `blocks.*.fc1.bias` | init std σ | n^-1/2 | 1 | n^-1/2 |
| Table 1 | `blocks.*.fc2.bias` | init std σ | n^-1/2 L^-1 | L^-1 | n^-1/2 L^-1 |
| Table 1 | `head.bias` | init std σ | n^-1/2 | 1 | n^-1/2 |

## Full canonical cell tables (Table 1: heavy-ball SGD)

### Update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `patch_embed.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `pos_embed.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.ln_1.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.ln_1.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.qkv.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.qkv.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.proj.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.proj.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.ln_2.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.ln_2.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.fc1.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.fc1.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.fc2.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.fc2.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `ln_f.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `ln_f.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `head.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `head.bias` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |

### Init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.ln_1.bias` | 0 | 0 | 0 | AGREE |
| `blocks.*.qkv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.qkv.bias` | n^-1/2 | 1 | n^-1/2 | DIFF |
| `blocks.*.proj.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.proj.bias` | n^-1/2 L^-1 | L^-1 | n^-1/2 L^-1 | DIFF |
| `blocks.*.ln_2.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.ln_2.bias` | 0 | 0 | 0 | AGREE |
| `blocks.*.fc1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.fc1.bias` | n^-1/2 | 1 | n^-1/2 | DIFF |
| `blocks.*.fc2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.fc2.bias` | n^-1/2 L^-1 | L^-1 | n^-1/2 L^-1 | DIFF |
| `ln_f.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `ln_f.bias` | 0 | 0 | 0 | AGREE |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.bias` | n^-1/2 | 1 | n^-1/2 | DIFF |

### Forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.bias` | 1 | 1 | 1 | AGREE |
| `ln_f.weight` | 1 | 1 | 1 | AGREE |
| `ln_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | n | n | n | AGREE |
| `patch_embed.bias` | n | n | n | AGREE |
| `pos_embed.weight` | n | n | n | AGREE |
| `blocks.*.ln_1.weight` | n L | n L | n L | AGREE |
| `blocks.*.ln_1.bias` | n L | n L | n L | AGREE |
| `blocks.*.qkv.weight` | L | L | L | AGREE |
| `blocks.*.qkv.bias` | n L | n L | n L | AGREE |
| `blocks.*.proj.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.proj.bias` | n L^-1 | n L^-1 | n L^-1 | AGREE |
| `blocks.*.ln_2.weight` | n L | n L | n L | AGREE |
| `blocks.*.ln_2.bias` | n L | n L | n L | AGREE |
| `blocks.*.fc1.weight` | L | L | L | AGREE |
| `blocks.*.fc1.bias` | n L | n L | n L | AGREE |
| `blocks.*.fc2.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.fc2.bias` | n L^-1 | n L^-1 | n L^-1 | AGREE |
| `ln_f.weight` | n | n | n | AGREE |
| `ln_f.bias` | n | n | n | AGREE |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | N/A | N/A | N/A | AGREE |
| `patch_embed.bias` | N/A | N/A | N/A | AGREE |
| `pos_embed.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.ln_1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.ln_1.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.qkv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.qkv.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.proj.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.proj.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.ln_2.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.ln_2.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.fc1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.fc1.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.fc2.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.fc2.bias` | N/A | N/A | N/A | AGREE |
| `ln_f.weight` | N/A | N/A | N/A | AGREE |
| `ln_f.bias` | N/A | N/A | N/A | AGREE |
| `head.weight` | N/A | N/A | N/A | AGREE |
| `head.bias` | N/A | N/A | N/A | AGREE |

### Weight decay λ (decoupled)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `patch_embed.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `pos_embed.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.ln_1.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.ln_1.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.qkv.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.qkv.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.proj.weight` | L | L | L | AGREE |
| `blocks.*.proj.bias` | n^-1 L | n^-1 L | n^-1 L | AGREE |
| `blocks.*.ln_2.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.ln_2.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.fc1.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.fc1.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.fc2.weight` | L | L | L | AGREE |
| `blocks.*.fc2.bias` | n^-1 L | n^-1 L | n^-1 L | AGREE |
| `ln_f.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `ln_f.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.weight` | n | n | n | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### 1-β1 (the heavy-ball momentum coefficient β)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | 1 | 1 | 1 | AGREE |
| `patch_embed.bias` | 1 | 1 | 1 | AGREE |
| `pos_embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.qkv.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.proj.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.ln_2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.fc2.bias` | 1 | 1 | 1 | AGREE |
| `ln_f.weight` | 1 | 1 | 1 | AGREE |
| `ln_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `patch_embed.weight` | N/A | 1 | N/A | n/c |
| `patch_embed.bias` | N/A | 1 | N/A | n/c |
| `pos_embed.weight` | N/A | 1 | N/A | n/c |
| `blocks.*.ln_1.weight` | N/A | 1 | N/A | n/c |
| `blocks.*.ln_1.bias` | N/A | 1 | N/A | n/c |
| `blocks.*.qkv.weight` | N/A | 1 | N/A | n/c |
| `blocks.*.qkv.bias` | N/A | 1 | N/A | n/c |
| `blocks.*.proj.weight` | N/A | 1 | N/A | n/c |
| `blocks.*.proj.bias` | N/A | 1 | N/A | n/c |
| `blocks.*.ln_2.weight` | N/A | 1 | N/A | n/c |
| `blocks.*.ln_2.bias` | N/A | 1 | N/A | n/c |
| `blocks.*.fc1.weight` | N/A | 1 | N/A | n/c |
| `blocks.*.fc1.bias` | N/A | 1 | N/A | n/c |
| `blocks.*.fc2.weight` | N/A | 1 | N/A | n/c |
| `blocks.*.fc2.bias` | N/A | 1 | N/A | n/c |
| `ln_f.weight` | N/A | 1 | N/A | n/c |
| `ln_f.bias` | N/A | 1 | N/A | n/c |
| `head.weight` | N/A | 1 | N/A | n/c |
| `head.bias` | N/A | 1 | N/A | n/c |
