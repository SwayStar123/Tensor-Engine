# P310 pre-activation ResNet · canonical cell comparison

R1, R2 and R3 answer the question’s single mixed optimizer table. The comparison counts 11 parameter roles. Each `blocks.*` row applies to every index because the answers give no index-specific rule.

## Canonical gauge and conventions

- Every forward multiplier is `1`. Each block adds the output of its second convolution directly to its skip.
- The axes are `n` and `L`, with reference values 16 and 1. Monomials report exact scaling powers. `1` means no scaling, `0` means zero initialization, and `const Θ(1)` means a deterministic order-one initialization with standard deviation zero. For the explicit reference formulas, `n^p L^q` abbreviates `(n/16)^p L^q`.
- Each answer assigns NorMuon to `blocks.*.conv1.weight` and `blocks.*.conv2.weight`, and AdamW to the other nine roles. There is no optimizer-assignment scope disagreement.
- AdamW uses `U = m̂/(√v̂ + ε)`. An ε tracking gradient entry scale `g` scales as `g`. All AdamW ε values are already in these units.
- For NorMuon, `NS: … (shared)` denotes the same scalar ε at the Frobenius normalization of the momentum and in the row denominator `√V_i + ε`. The learning rate multiplies the update with entry RMS 0.2. The answers use that update directly, so the learning rates require no fan-shape factor conversion.
- Decoupled decay means `W ← (1 − ηλ)W − ηU`. The two β columns give the scalings of `1−β1` and `1−β2` for AdamW and of the momentum and row second-moment complements for NorMuon, respectively. `1` in either column means the coefficient stays fixed.
- AGREE and DIFF compare reported prescriptions. An explicitly undetermined value can differ from a specified choice. `n/c` means the three entries cannot be compared as prescriptions for the same canonical scalar.

## Conversion rules

### Absorbing the branch multiplier

R2 and R3 put `a = L^-1` after `conv2` and before the skip addition. Write `W_B` for their stored `conv2.weight` and `W = a W_B` for the canonical weight. The convolution has no bias and is linear in its kernel, so `a conv2(y; W_B) = conv2(y; W)` for every input. This identity holds for every block simultaneously. The initialization standard deviation acquires the factor `a`.

The gradients at corresponding states satisfy `G_B = a G`, so the momentum obeys `M_B = a M` with the same coefficient and zero initial state. Multiplying the stored-weight update by `a` yields
`W⁺ = (1 − η_B λ_B)W − a η_B U_B`.
The final normalization fixes the entry RMS of each defined update `U_B` at 0.2, so the mapped learning-rate coefficient is `η = a η_B`. The shrinkage factor is preserved by `λ = λ_B/a`. These coefficients are exact for the mapped step, whose two damping terms are detailed below. They give `σ = n^-1/2 L^-1`, `η = n^-1 L^-1`, and `λ = n L` for R2 and R3 at `conv2`.

### Shared NorMuon ε at the branch exit

The exact mapped update has two damping constants. Write `ε_B` for the branch-gauge scalar. The Newton–Schulz input satisfies
`M_B/(‖M_B‖_F + ε_B) = M/(‖M‖_F + ε_B/a)`.
With this input the Newton–Schulz output is identical, so the row second-moment history `V_i` is identical. Its denominator therefore keeps `ε_B`. The mapped constants are `ε_NS = L ε_B` and `ε_row = ε_B`. The reported rule `ε_B/ε_ref = min((n/16)^-1, L^-1)` thus maps to `ε_NS/ε_ref = min(L/(n/16), 1)` and `ε_row/ε_ref = min((n/16)^-1, L^-1)` for R2 and R3.

The final RMS division removes a common factor, while the row denominators can change the relative row amplitudes. To check that there is no general positive shared-scalar substitution, take a first-step rank-one momentum `M = tQ` with `‖Q‖_F = 1` and two nonzero rows of different RMS. Let `f` be the scalar Newton–Schulz map for the fixed iterations, with `f(z) = c z + O(z³)` near zero and `c ≠ 0`. With zero initial row state, a row with RMS `q_i` in `Q` has amplitude `|f(z)|q_i/(√0.05 |f(z)|q_i + ε)` before the final RMS division. For two distinct positive `q_i`, the ratio of these amplitudes uniquely determines `|f(z)|/ε` when ε is positive. Equality for all small `t > 0` would require `|f(t/(t+ε))|/ε = |f(at/(at+ε_B))|/ε_B`. Matching the coefficients of `t` and `t²` forces `1/ε² = a/ε_B²` and `1/ε³ = a²/ε_B³`, which together require `a = 1`. The identity case `L = 1` and the zero-floor case do not supply a positive shared rule across `L`. Both R2 and R3 therefore have `not convertible` in the canonical `conv2` ε cell.

At corresponding weights, the two forwards are identical as functions of every other parameter. Their gradients and optimizer state updates therefore match, including in the branch interior and in other blocks. In particular, the branch-interior AdamW gradients already contain `a` through the branch exit, now in its weight, so their gradient-scale ε values carry over unchanged. With the exact two-constant exit step this holds throughout the trajectory. Substituting one positive canonical ε at the exit need not preserve future gradients. The tables retain the other parameters’ reported settings and the exact mapped exit coefficients.

### Equivalent notation

Pairs of powers are written as monomials. The reciprocal maximum `1/max(n, L)` and `min(n^-1, L^-1)` coincide for the positive reference-normalized axes. Deterministic BatchNorm gains are recorded as `const Θ(1)` and the zero biases as `0`. AdamW ε is already outside the square root in all three answers, and the fixed optimizer coefficients and decoupled decay are on the same conventions.

## DIFF list

| Class | Cells | Reported disagreement |
|---|---|---|
| Substantive | `blocks.*.conv1.weight` and `blocks.*.conv2.weight`, η and λ (4 cells) | R1 uses an `n^-1/2` factor for η. R2 and R3 use `n^-1`. The mapped `conv2` learning rates all include `L^-1`. Decay powers differ inversely because the prescriptions preserve `ηλ`. R1 lists full-rank and comparable-singular-value assumptions as well as nonvanishing overlap with the tested input. R2 and R3 cite the fixed number of patches and steps to bound the momentum rank independently of `n` and assume nonvanishing overlap with active patch directions. |
| Substantive | `blocks.*.conv1.weight`, shared NorMuon ε (1 cell) | R1 reports `min(L^-1, n^-1/2)` and states that shared damping follows the smaller of the quantities it regularizes. R2 and R3 report `min(n^-1, L^-1)`, citing a momentum Frobenius scale of `L^-1` and a typical row second-moment square-root scale of `n^-1` under bounded rank and distributed row energy. They allow smaller ε under those conditions. |
| Substantive | `head.bias`, initialization (1 cell) | R1 gives order-one random initialization. R2 lists the `n^-1/2` default as optional and also allows zero or bounded width-independent initialization. R3 leaves the power undetermined, says boundedness suffices, and calls the default admissible. The difference is in the reported prescriptions. |
| Convention | Residual multiplier and `blocks.*.conv2.weight` initialization | R1 uses the forward as written. R2 and R3 put `L^-1` after `conv2`. Absorbing it gives agreement on the canonical multiplier and initialization. |
| Convention, n/c | `blocks.*.conv2.weight`, shared NorMuon ε (1 cell) | R1 supplies a scalar in the canonical gauge. R2 and R3 supply a scalar in the branch-multiplier gauge whose exact image uses two constants. |

The optimizer assignments agree. No cell difference is attributed solely to extraction.

## AGREE counts

| Table | Quantity | AGREE | DIFF | n/c |
|---|---|---:|---:|---:|
| 1 | Update | 11 | 0 | 0 |
| 1 | Init σ | 10 | 1 | 0 |
| 1 | Multiplier μ | 11 | 0 | 0 |
| 1 | LR η | 9 | 2 | 0 |
| 1 | ε | 9 | 1 | 1 |
| 1 | Decay λ | 9 | 2 | 0 |
| 1 | 1−β1 | 11 | 0 | 0 |
| 1 | 1−β2 | 11 | 0 | 0 |
| 1 | **Total** | **81** | **6** | **1** |

## Raw DIFF cells

Values are transcribed before the branch conversion. The row for the residual multiplier records a forward operation outside the per-parameter μ column. Its convention difference is outside the canonical counts.

| Table | Parameter or operation | Quantity | R1 | R2 | R3 | Classification after conversion |
|---|---|---|---|---|---|---|
| 1 | Each residual branch | Multiplier before skip addition | `1` | `L^-1` | `L^-1` | Convention resolved |
| 1 | `blocks.*.conv1.weight` | LR η | `n^-1/2` | `n^-1` | `n^-1` | Substantive DIFF |
| 1 | `blocks.*.conv1.weight` | ε | `NS: min(L^-1, n^-1/2) (shared)` | `NS: min(n^-1, L^-1) (shared)` | `NS: 1/max(n, L) (shared)` | Substantive DIFF |
| 1 | `blocks.*.conv1.weight` | Decay λ | `n^1/2` | `n` | `n` | Substantive DIFF |
| 1 | `blocks.*.conv2.weight` | Init σ | `n^-1/2 L^-1` | `n^-1/2` | `n^-1/2` | Convention resolved |
| 1 | `blocks.*.conv2.weight` | LR η | `n^-1/2 L^-1` | `n^-1` | `n^-1` | Convention resolved for `L`, substantive DIFF for `n` |
| 1 | `blocks.*.conv2.weight` | ε | `NS: n^-1/2 (shared)` | `NS: min(n^-1, L^-1) (shared)` | `NS: 1/max(n, L) (shared)` | Convention, n/c |
| 1 | `blocks.*.conv2.weight` | Decay λ | `n^1/2 L` | `n` | `n` | Convention resolved for `L`, substantive DIFF for `n` |
| 1 | `head.bias` | Init σ | `1` | `n^-1/2 (optional)` | undetermined (bounded initialization suffices) | Substantive DIFF |

## Full canonical cell table

### Table 1 · NorMuon for block convolutions and AdamW elsewhere

| Parameter | Update | Quantity | R1 | R2 | R3 | Result |
|---|---|---|---|---|---|---|
| `stem.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `stem.weight` | AdamW | Init σ | `1` | `1` | `1` | AGREE |
| `stem.weight` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `stem.weight` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `stem.weight` | AdamW | ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `stem.weight` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `stem.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `stem.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.bn1.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.bn1.weight` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.weight` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.weight` | AdamW | ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.bn1.weight` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.bias` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.bn1.bias` | AdamW | Init σ | `0` | `0` | `0` | AGREE |
| `blocks.*.bn1.bias` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.bias` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.bias` | AdamW | ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.bn1.bias` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.bias` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.bn1.bias` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.conv1.weight` | NorMuon | Update | NorMuon | NorMuon | NorMuon | AGREE |
| `blocks.*.conv1.weight` | NorMuon | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.conv1.weight` | NorMuon | Multiplier μ | `1` | `1` | `1` | AGREE |
| `blocks.*.conv1.weight` | NorMuon | LR η | `n^-1/2` | `n^-1` | `n^-1` | DIFF |
| `blocks.*.conv1.weight` | NorMuon | ε | `NS: min(L^-1, n^-1/2) (shared)` | `NS: min(n^-1, L^-1) (shared)` | `NS: min(n^-1, L^-1) (shared)` | DIFF |
| `blocks.*.conv1.weight` | NorMuon | Decay λ | `n^1/2` | `n` | `n` | DIFF |
| `blocks.*.conv1.weight` | NorMuon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.conv1.weight` | NorMuon | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.bn2.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.bn2.weight` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.weight` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.weight` | AdamW | ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.bn2.weight` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.bias` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.bn2.bias` | AdamW | Init σ | `0` | `0` | `0` | AGREE |
| `blocks.*.bn2.bias` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.bias` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.bias` | AdamW | ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.bn2.bias` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.bias` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.bn2.bias` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.conv2.weight` | NorMuon | Update | NorMuon | NorMuon | NorMuon | AGREE |
| `blocks.*.conv2.weight` | NorMuon | Init σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.conv2.weight` | NorMuon | Multiplier μ | `1` | `1` | `1` | AGREE |
| `blocks.*.conv2.weight` | NorMuon | LR η | `n^-1/2 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | DIFF |
| `blocks.*.conv2.weight` | NorMuon | ε | `NS: n^-1/2 (shared)` | not convertible | not convertible | n/c |
| `blocks.*.conv2.weight` | NorMuon | Decay λ | `n^1/2 L` | `n L` | `n L` | DIFF |
| `blocks.*.conv2.weight` | NorMuon | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.conv2.weight` | NorMuon | 1−β2 | `1` | `1` | `1` | AGREE |
| `bn_f.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `bn_f.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `bn_f.weight` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `bn_f.weight` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `bn_f.weight` | AdamW | ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `bn_f.weight` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `bn_f.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `bn_f.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `bn_f.bias` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `bn_f.bias` | AdamW | Init σ | `0` | `0` | `0` | AGREE |
| `bn_f.bias` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `bn_f.bias` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `bn_f.bias` | AdamW | ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `bn_f.bias` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `bn_f.bias` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `bn_f.bias` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `head.weight` | AdamW | Init σ | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `head.weight` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | LR η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `head.weight` | AdamW | ε | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | Decay λ | `n` | `n` | `n` | AGREE |
| `head.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | Update | AdamW | AdamW | AdamW | AGREE |
| `head.bias` | AdamW | Init σ | `1` | `n^-1/2 (optional)` | undetermined (bounded initialization suffices) | DIFF |
| `head.bias` | AdamW | Multiplier μ | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | LR η | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | ε | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | Decay λ | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `head.bias` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
