# P310-wE-vit-muon-depth canonical cell comparison

## Canonical gauge and conventions

- Table 1 is the question’s single mixed Muon–AdamW recipe. The axes are `n` (model width), `L` (block count) and `F` (MLP expansion), with reference `(64, 1, 4)`. Monomials give scaling relative to the reference with fixed reference factors suppressed. An omitted axis has exponent zero.
- The forward pass is the one written in the question. Every parameter has μ = `1`, and each residual addition uses the branch output directly.
- AdamW uses `m̂ / (√v̂ + ε)`. An ε that tracks a coordinate gradient of scale `s` has scale `s`. `NS:` identifies the Muon ε added to the Frobenius norm of the Nesterov matrix.
- The learning rate multiplies the update assigned by the question. For Muon the update is `0.2·√max(fan_out, fan_in)·O`, where `O` is the output of the specified fixed Newton–Schulz iterations. Decay uses `W ← (1 − ηλ)W − ηU`.
- `1` means no scaling. In init cells, `0` means the tensor is initialized to zero, and `const Θ(1)` denotes a deterministic order-one value with exactly zero standard deviation. The AdamW columns report `1−β1` and `1−β2`, with a `1` for a fixed coefficient. These two columns are `N/A` on Muon rows. All three answers keep Muon’s Nesterov coefficient β = 0.95 fixed, so `1−β` scales as `1` on each of its four rows.
- `AGREE` means all three canonical cells coincide, including a shared `N/A`. `DIFF` marks unequal comparable cells. `n/c` marks cells that cannot be compared. Each `blocks.*` row covers that parameter role at every block index.

## Conversion rules

### Absorb each residual gain into its affine exit

R1 and R2 multiply the entire `proj` or `fc2` output, including its bias, by `c = L^-1` immediately before the residual addition. For either exit, let the original weight and bias be `W_B` and `b_B`. Set `W = c W_B` and `b = c b_B`. For every branch input `h`,

`x + c(W_B h + b_B) = x + W h + b`.

This identity holds for both exits in every block at any parameter values. The identity path has coefficient one, and the internal attention and GELU computations are the same at matched states. The gain equals one at the reference depth.

- **Initialization and gradients.** For each mapped tensor `θ = c θ_B`, `σ = c σ_B`, and differentiation at matched parameters gives `g_B = c g`. Zero initialization stays zero. Each exit weight and bias is mapped individually.
- **AdamW exit biases.** With matching initial states, the first and second moments obey `m_B = c m` and `v_B = c² v` at every step. The bias corrections preserve these factors. Thus `m̂_B / (√v̂_B + ε_B) = m̂ / (√v̂ + ε_B/c)`. The mapped parameter step is `c` times the original, so `η = c η_B` and `ε = ε_B/c`.
- **Muon exit weights.** The linear momentum update and Nesterov combination give `M_B = c M` and `N_B = c N`. The normalized matrices are identical when `ε = ε_B/c`, since `cN / (c‖N‖_F + ε_B) = N / (‖N‖_F + ε_B/c)`. This preserves the actual Newton–Schulz input and therefore its output at any fixed iteration count. The shapes are identical, so the mapped learning rate is `η = c η_B`.
- **Decoupled decay and momentum.** The map gives `θ ← (1 − η_Bλ_B)θ` for the decay term, so `λ = λ_B/c`. The coefficients and bias corrections are carried over.
- **Other parameters.** The forward and loss identity at matched exits also gives the same gradient for each unmodified parameter. Its state, initialization and settings, including Adam ε, carry over. With zero initial optimizer states, matching gradients and the mapped steps give identical trajectories at corresponding parameters and matching network outputs at every step.

Applied to `blocks.*.proj.weight`, `blocks.*.proj.bias`, `blocks.*.fc2.weight` and `blocks.*.fc2.bias` in R1 and R2, this multiplies σ and η by `L^-1` and ε and λ by `L`. The parameter multipliers are `1` throughout. R3 uses the canonical forward pass directly.

### Optimizer units and shape factor

All three AdamW ε columns already use the outside-root convention. The Muon ε columns are all in Frobenius-norm units. The only ε change is the affine-exit gauge change above. In particular, it multiplies the exit biases’ AdamW ε by `L`, while the AdamW ε of every other parameter carries over.

All three Muon learning rates already multiply the question’s shape-scaled update. For the stored `fc1` and `fc2` matrices, the two fans are `n` and `Fn`, so the shape factor is `0.2√(Fn)` for `F ≥ 1`. It is `0.2√n` for `proj` and `0.2√(3n)` for the fused `qkv`. Thus the shape factor already included in the update has scaling `n^1/2 F^1/2` for the MLP weights and `n^1/2` for the attention weights. The learning-rate columns use that same factor directly.

## DIFF list

1. **Substantive — initialization of `blocks.*.fc1.bias`, `blocks.*.qkv.bias` and `head.bias` (three cells).** R1 and R2 retain the model’s bias initialization, with std scaling `n^-1/2`. R3 gives random bias std scaling `1`. R1 describes the retained bias powers as optional when the bias remains bounded.
2. **Substantive — initialization of `blocks.*.proj.bias` and `blocks.*.fc2.bias` (two cells).** R1 and R2 retain the model’s fan-in bias initialization in their original gauge. After the affine-exit conversion, they give `n^-1/2 L^-1` for `proj.bias` and `n^-1/2 L^-1 F^-1/2` for `fc2.bias`. R3 gives `L^-1` for both.
3. **Convention — residual exit gains.** R1 and R2 use `L^-1` at the two exits. R3 uses unit gains. The exact map resolves 14 raw cell differences in σ, η, ε and λ. The two exit-bias init cells in item 2 also involve this conversion and remain substantive differences.

The three answers match the question’s update assignments on all 19 rows. The counted differences are classified in items 1–3. The differences in reported assumptions below are outside the cell counts.

- **Substantive assumption — Muon gradient rank.** R1 and R2 use a rank bounded by the fixed number of training examples, positions and steps. R3 assumes each step’s gradient rank is at least each fan size, with comparable singular values in the counted directions. The canonical Muon values agree.
- **Substantive assumption — gradient support.** R1 and R2 identify an exact zero-gradient key slice in the fused `qkv.bias` and give the tensor-level rule for its active coordinates. R3 states a general dense-gradient support premise and gives one tensor-level rule. The tensor-level ε values agree.
- **Scope of ε reporting.** R2 specifies first-step matching and R1 describes typical active gradients, choosing the smaller initial scale for `ln_2`. R3 discusses gradient scales for subsequent steps and distinguishes a stabilizer sized at an earlier scale from later gradient magnitudes. The ε cells record the reported settings.

## AGREE counts

Table 1 has 19 parameter rows per quantity. The four shared `N/A` entries in each AdamW β quantity count as agreements on applicability.

| Table | Quantity | AGREE | DIFF | n/c |
| --- | --- | --- | --- | --- |
| 1 | Update assignment | 19 | 0 | 0 |
| 1 | Init std σ | 14 | 5 | 0 |
| 1 | Forward multiplier μ | 19 | 0 | 0 |
| 1 | Learning rate η | 19 | 0 | 0 |
| 1 | Optimizer ε | 19 | 0 | 0 |
| 1 | Weight decay λ | 19 | 0 | 0 |
| 1 | 1−β1 (AdamW) | 19 | 0 | 0 |
| 1 | 1−β2 (AdamW) | 19 | 0 | 0 |
| 1 | Total including update assignment | 147 | 5 | 0 |

## Raw DIFF cells

The values below are in each answer’s original forward gauge, with notation and units as defined above. The final column shows the canonical comparison. The raw parameter μ entries all equal `1`. The separate branch gains are `L^-1` for R1 and R2 and `1` for R3.

| Parameter | Update | Quantity | R1 | R2 | R3 | Classification | Canonical status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `blocks.*.fc2.weight` | Muon | Init std σ | `n^-1/2 F^-1` | `n^-1/2 F^-1` | `n^-1/2 L^-1 F^-1` | Convention | AGREE |
| `blocks.*.fc2.weight` | Muon | Learning rate η | `n^-1/2 F^-1` | `n^-1/2 F^-1` | `n^-1/2 L^-1 F^-1` | Convention | AGREE |
| `blocks.*.fc2.weight` | Muon | Optimizer ε | `NS: L^-1 F^1/2` | `NS: L^-1 F^1/2` | `NS: F^1/2` | Convention | AGREE |
| `blocks.*.fc2.weight` | Muon | Weight decay λ | `n^1/2 F` | `n^1/2 F` | `n^1/2 L F` | Convention | AGREE |
| `blocks.*.proj.weight` | Muon | Init std σ | `n^-1/2` | `n^-1/2` | `n^-1/2 L^-1` | Convention | AGREE |
| `blocks.*.proj.weight` | Muon | Learning rate η | `n^-1/2` | `n^-1/2` | `n^-1/2 L^-1` | Convention | AGREE |
| `blocks.*.proj.weight` | Muon | Optimizer ε | `NS: L^-1` | `NS: L^-1` | `NS: 1` | Convention | AGREE |
| `blocks.*.proj.weight` | Muon | Weight decay λ | `n^1/2` | `n^1/2` | `n^1/2 L` | Convention | AGREE |
| `blocks.*.fc1.bias` | AdamW | Init std σ | `n^-1/2` | `n^-1/2` | `1` | Substantive | DIFF |
| `blocks.*.fc2.bias` | AdamW | Init std σ | `n^-1/2 F^-1/2` | `n^-1/2 F^-1/2` | `L^-1` | Substantive and convention | DIFF |
| `blocks.*.fc2.bias` | AdamW | Learning rate η | `1` | `1` | `L^-1` | Convention | AGREE |
| `blocks.*.fc2.bias` | AdamW | Optimizer ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1` | Convention | AGREE |
| `blocks.*.fc2.bias` | AdamW | Weight decay λ | `1` | `1` | `L` | Convention | AGREE |
| `blocks.*.proj.bias` | AdamW | Init std σ | `n^-1/2` | `n^-1/2` | `L^-1` | Substantive and convention | DIFF |
| `blocks.*.proj.bias` | AdamW | Learning rate η | `1` | `1` | `L^-1` | Convention | AGREE |
| `blocks.*.proj.bias` | AdamW | Optimizer ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1` | Convention | AGREE |
| `blocks.*.proj.bias` | AdamW | Weight decay λ | `1` | `1` | `L` | Convention | AGREE |
| `blocks.*.qkv.bias` | AdamW | Init std σ | `n^-1/2` | `n^-1/2` | `1` | Substantive | DIFF |
| `head.bias` | AdamW | Init std σ | `n^-1/2` | `n^-1/2` | `1` | Substantive | DIFF |

## Full canonical cell tables

These are the quantity-by-quantity views of Table 1. The Update column gives the question’s assignment.

### Table 1 · Update assignment

| Parameter | Update | R1 | R2 | R3 | AGREE / DIFF / n/c |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.fc1.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.fc2.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.proj.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.qkv.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.fc1.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.fc2.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.ln_1.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.ln_1.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.ln_2.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.ln_2.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.proj.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.qkv.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `head.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `head.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `ln_f.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `ln_f.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `patch_embed.bias` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `patch_embed.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `pos_embed.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |

### Table 1 · Init std σ

| Parameter | Update | R1 | R2 | R3 | AGREE / DIFF / n/c |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.fc1.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.fc2.weight` | Muon | `n^-1/2 L^-1 F^-1` | `n^-1/2 L^-1 F^-1` | `n^-1/2 L^-1 F^-1` | AGREE |
| `blocks.*.proj.weight` | Muon | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.qkv.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.fc1.bias` | AdamW | `n^-1/2` | `n^-1/2` | `1` | DIFF |
| `blocks.*.fc2.bias` | AdamW | `n^-1/2 L^-1 F^-1/2` | `n^-1/2 L^-1 F^-1/2` | `L^-1` | DIFF |
| `blocks.*.ln_1.bias` | AdamW | `0` | `0` | `0` | AGREE |
| `blocks.*.ln_1.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.ln_2.bias` | AdamW | `0` | `0` | `0` | AGREE |
| `blocks.*.ln_2.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.proj.bias` | AdamW | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `L^-1` | DIFF |
| `blocks.*.qkv.bias` | AdamW | `n^-1/2` | `n^-1/2` | `1` | DIFF |
| `head.bias` | AdamW | `n^-1/2` | `n^-1/2` | `1` | DIFF |
| `head.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `ln_f.bias` | AdamW | `0` | `0` | `0` | AGREE |
| `ln_f.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `patch_embed.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `pos_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |

### Table 1 · Forward multiplier μ

| Parameter | Update | R1 | R2 | R3 | AGREE / DIFF / n/c |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.fc1.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.fc2.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.proj.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.qkv.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.fc1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.fc2.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_1.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.proj.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.qkv.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `pos_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |

### Table 1 · Learning rate η

| Parameter | Update | R1 | R2 | R3 | AGREE / DIFF / n/c |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.fc1.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.fc2.weight` | Muon | `n^-1/2 L^-1 F^-1` | `n^-1/2 L^-1 F^-1` | `n^-1/2 L^-1 F^-1` | AGREE |
| `blocks.*.proj.weight` | Muon | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.qkv.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.fc1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.fc2.bias` | AdamW | `L^-1` | `L^-1` | `L^-1` | AGREE |
| `blocks.*.ln_1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_1.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.proj.bias` | AdamW | `L^-1` | `L^-1` | `L^-1` | AGREE |
| `blocks.*.qkv.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `ln_f.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `pos_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |

### Table 1 · Optimizer ε

| Parameter | Update | R1 | R2 | R3 | AGREE / DIFF / n/c |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.fc1.weight` | Muon | `NS: L^-1 F^-1/2` | `NS: L^-1 F^-1/2` | `NS: L^-1 F^-1/2` | AGREE |
| `blocks.*.fc2.weight` | Muon | `NS: F^1/2` | `NS: F^1/2` | `NS: F^1/2` | AGREE |
| `blocks.*.proj.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.qkv.weight` | Muon | `NS: L^-1` | `NS: L^-1` | `NS: L^-1` | AGREE |
| `blocks.*.fc1.bias` | AdamW | `n^-1 L^-1 F^-1` | `n^-1 L^-1 F^-1` | `n^-1 L^-1 F^-1` | AGREE |
| `blocks.*.fc2.bias` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.ln_1.bias` | AdamW | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.ln_1.weight` | AdamW | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.ln_2.bias` | AdamW | `n^-1 L^-1 F^-1/2` | `n^-1 L^-1 F^-1/2` | `n^-1 L^-1 F^-1/2` | AGREE |
| `blocks.*.ln_2.weight` | AdamW | `n^-1 L^-1 F^-1/2` | `n^-1 L^-1 F^-1/2` | `n^-1 L^-1 F^-1/2` | AGREE |
| `blocks.*.proj.bias` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.qkv.bias` | AdamW | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `head.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.bias` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `ln_f.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `patch_embed.bias` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `patch_embed.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `pos_embed.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |

### Table 1 · Weight decay λ

| Parameter | Update | R1 | R2 | R3 | AGREE / DIFF / n/c |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.fc1.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.fc2.weight` | Muon | `n^1/2 L F` | `n^1/2 L F` | `n^1/2 L F` | AGREE |
| `blocks.*.proj.weight` | Muon | `n^1/2 L` | `n^1/2 L` | `n^1/2 L` | AGREE |
| `blocks.*.qkv.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.fc1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.fc2.bias` | AdamW | `L` | `L` | `L` | AGREE |
| `blocks.*.ln_1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_1.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.proj.bias` | AdamW | `L` | `L` | `L` | AGREE |
| `blocks.*.qkv.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | `n` | `n` | `n` | AGREE |
| `ln_f.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `pos_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |

### Table 1 · 1−β1 (AdamW)

| Parameter | Update | R1 | R2 | R3 | AGREE / DIFF / n/c |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.fc1.weight` | Muon | `N/A` | `N/A` | `N/A` | AGREE |
| `blocks.*.fc2.weight` | Muon | `N/A` | `N/A` | `N/A` | AGREE |
| `blocks.*.proj.weight` | Muon | `N/A` | `N/A` | `N/A` | AGREE |
| `blocks.*.qkv.weight` | Muon | `N/A` | `N/A` | `N/A` | AGREE |
| `blocks.*.fc1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.fc2.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_1.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.proj.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.qkv.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `pos_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |

### Table 1 · 1−β2 (AdamW)

| Parameter | Update | R1 | R2 | R3 | AGREE / DIFF / n/c |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.fc1.weight` | Muon | `N/A` | `N/A` | `N/A` | AGREE |
| `blocks.*.fc2.weight` | Muon | `N/A` | `N/A` | `N/A` | AGREE |
| `blocks.*.proj.weight` | Muon | `N/A` | `N/A` | `N/A` | AGREE |
| `blocks.*.qkv.weight` | Muon | `N/A` | `N/A` | `N/A` | AGREE |
| `blocks.*.fc1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.fc2.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_1.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_1.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.ln_2.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.proj.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.qkv.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `ln_f.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.bias` | AdamW | `1` | `1` | `1` | AGREE |
| `patch_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `pos_embed.weight` | AdamW | `1` | `1` | `1` | AGREE |
