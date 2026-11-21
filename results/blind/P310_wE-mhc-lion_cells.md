# P310 · mHC Lion scaling cell comparison

R1, R2 and R3 are the three responses. The axes are model width `n` and block count `L`, with reference values `n = 64` and `L = 1`. Each row counts once. `blocks.i.attn` covers `1 ≤ i < L`, and `blocks.*.mlp` covers `0 ≤ i < L`. The first attention sublayer is shown separately because R2 singles it out in its forward rule.

## Canonical conventions

- **Forward.** Use the source as written, with `μ = 1` per parameter, unit weight on the residual write, and fixed numerical Sinkhorn `ε = 10⁻⁶`. The source computes `Y = Bᵀ X + C F` for each sublayer, where `B` mixes streams, `C` supplies the write coefficients and `F` is the body output.
- **Table 1.** Every parameter uses Lion. The update is the entrywise sign of `β₁ m + (1 − β₁) G`, followed by `m ← β₂ m + (1 − β₂) G`. All three responses use this assignment. The question has one optimizer table. R2's second table describes its forward rule.
- **Decay and β.** Decay is decoupled, `W ← (1 − ηλ) W − η U`. The reported powers keep a tuned nonzero `ηλ` fixed. The `1−β₁` and `1−β₂` columns use `1` for fixed betas. The question sets `β₁ = 0.9` and `β₂ = 0.99`.
- **Notation.** `n^a L^b` gives exact scaling powers. An omitted factor has exponent zero except where only a fixed-depth width power is available. `1` gives size-independent scaling, `0` means an all-zero initializer, and `const Θ(1)` gives a deterministic order-one initializer with zero sampling standard deviation. `N/A` is the optimizer ε for Lion. The Sinkhorn and RMSNorm constants belong to the forward pass.
- **Comparison.** `AGREE` marks matching settings, including shared `N/A`. `DIFF` marks distinct comparable settings. `n/c` marks a missing or nonconvertible joint width–depth prescription. Fixed-depth width powers are shown even in `n/c` rows. The width powers can be compared at reference depth `L = 1`, where the three forward formulas coincide. Initializer choices are compared as settings, including the distinction between zero and a fixed nonzero tensor. Agreement on individual settings does not establish equivalence of the full recipes.

## Conversion rules and equivalence checks

### 1. Parameter units and optimizer

Exponent pairs `(a,b)` are written as `n^a L^b`. Deterministic gains, gates and biases use their initialization settings, since a deterministic draw has exactly zero sampling standard deviation. Fixed memory coefficients become `1` in both β columns, and the absence of Lion ε becomes `N/A`. The three responses use the same definition of the Lion step and the same decay units, so these are notation conversions. There is no optimizer ε to rescale.

### 2. R2’s whole-sublayer interpolation

R2 uses `Y` at `blocks.0.attn`. At every later sublayer it uses `X + s(Y − X)` with `s = L^-1`, equivalent to `[(1 − s)I + sBᵀ] X + sCF`. Its per-parameter multipliers are still `1`.

**Write-only equivalence.** With the interpolated mixer retained, the factor `s` on the write can be absorbed into the bias-free exit matrix `W′`, either `wo.weight` or `w2.weight`, by setting `W = s W′`. The forward function in this intermediate representation is identical. The chain rule gives `G′ = s G` and Lion's momentum recursion gives `m′ = s m` from zero or consistently scaled initial state. Positivity of `s` makes the sign update identical. Hence `σ = s σ′`, `η = s η′` and `λ = λ′/s`, preserving `ηλ`. The betas stay fixed and Lion has no ε. Every other parameter sees the same function and gradients in this write-only map, so its hyperparameters and optimizer state carry over unchanged. For later exits the implied powers in this intermediate representation are `σ = n^-1/2 L^-1`, `η = n^-1 L^-1` and `λ = n L`. The first attention exit has `s = 1`.

**Mixer obstruction.** At fixed positive numerical `ε`, every column sum of `B` is at most `q = 4/(4 + ε) < 1`. Immediately before the final column normalization, every entry is at most one, so a column of sum `u ≤ 4` leaves with sum `u/(u + ε)`. The interpolated mixer has corresponding sums at least `1 − s`, which exceeds `q` for sufficiently large `L`. Rescaling an exit matrix changes only the write, and reparameterizing the mixing logits at fixed `ε` cannot produce these mixer sums. The write-only equivalence therefore does not yield a conversion of the R2 recipe to the source forward pass. In the full cell tables, `not convertible (interpolation)` refers to the joint-depth prescriptions under this changed map.

### 3. R3’s numerical Sinkhorn ε assumption

R3's parameter settings use `μ = 1` and no extra branch multiplier. Its depth assumptions keep numerical Sinkhorn `ε` times the number of sublayers fixed, which gives `ε ∝ L^-1`. This is a forward-pass scope change. For example, with uniform logits, the column sums of the fixed-round normalization tend to one as `ε → 0`, by continuity at `ε = 0`. For sufficiently large `L` these sums exceed the fixed-ε bound `q` above. A change of mixing logits at fixed ε cannot in general absorb this change. The reported joint powers are preserved in the raw cells. In the full cell tables, `not convertible (Sinkhorn ε)` refers to these powers under R3's depth assumption.

## DIFF list

| # | Cells or setting | Classification | What the responses say |
|---|---|---|---|
| 1 | Init of `blocks.0.attn.hc.base_post`, `blocks.i.attn.hc.base_post` and `blocks.*.mlp.hc.base_post` | Substantive · 3 DIFF cells | R1 and R3 list zero init. R2 chooses a fixed unequal vector, for example `(-1, -1/3, 1/3, 1)`, to seed stream differences. R1 discusses an asymmetric write bias as an optional choice. The difference is in the initialized values. All these initializers have zero sampling std. |
| 2 | Whole-sublayer increment after `blocks.0.attn` | Scope · forward rule | R2 scales both `(Bᵀ − I) X` and `CF` by `L^-1` to limit transport loss and retain the seeded stream differences. R1 uses the source forward rule for width transfer and gives no joint-depth branch multiplier. R3 lists no extra multiplier. This scope item is separate from per-parameter `μ`. |
| 3 | Numerical Sinkhorn ε | Scope · forward setting | The question, R1's fixed-ε analysis and R2's forward recipe keep `ε = 10⁻⁶`. R3 uses `ε ∝ L^-1` in its depth assumptions to keep the cumulative effect of the numerical floor bounded. Lion ε remains `N/A` for all three. |
| 4 | Random init, η and λ depth powers, including `attn.body.wo.weight` and `mlp.body.w2.weight` | Scope · 99 n/c cells | R1 gives the width powers and leaves the depth powers undetermined, citing contraction of the explicit skip at fixed numerical ε. R2 reports depth power zero in its interpolated recipe, with a coherent sum of learned writes. R3 reports depth power zero except at the exits, where it gives `L^-1` for init and η and `L` for λ, under its numerical ε and coherent depth-sum assumptions. For exits after the first attention sublayer, R2's write-only equivalence gives the same powers as R3. The mixer scope differences still apply. |

The width powers agree wherever all three responses supply a numerical exponent.

## AGREE counts

Counts use the 41 displayed parameter rows per quantity. The update assignment is included as a separate check. Forward scope settings outside the parameter tables are excluded from the counts.

| Table | Quantity | AGREE | DIFF | n/c |
|---|---|---|---|---|
| 1 · Lion | Init std σ or deterministic init | 21 | 3 | 17 |
| 1 · Lion | Forward multiplier μ | 41 | 0 | 0 |
| 1 · Lion | Learning rate η | 0 | 0 | 41 |
| 1 · Lion | Optimizer ε | 41 | 0 | 0 |
| 1 · Lion | Weight decay λ | 0 | 0 | 41 |
| 1 · Lion | 1−β1 | 41 | 0 | 0 |
| 1 · Lion | 1−β2 | 41 | 0 | 0 |
| 1 · Lion | Update | 41 | 0 | 0 |
| **Total** | | **226** | **3** | **99** |

## Raw DIFF cells

Values are shown in common notation before any forward-gauge conversion. This list includes the cells marked `n/c`. `L undetermined` means that R1 supplies only the fixed-depth width power, for the reason in DIFF item 4.

| Table | Parameter | Quantity | R1 | R2 | R3 | Result |
|---|---|---|---|---|---|---|
| 1 · Lion | `embed.weight` | Init std σ or deterministic init | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `embed.weight` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `embed.weight` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.fn.weight` | Init std σ or deterministic init | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.fn.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.fn.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.0.attn.hc.alpha_pre` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.alpha_pre` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.base_pre` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.base_pre` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.alpha_post` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.alpha_post` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.base_post` | Init std σ or deterministic init | 0 | const Θ(1) (fixed unequal entries) | 0 | DIFF |
| 1 · Lion | `blocks.0.attn.hc.base_post` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.base_post` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.alpha_res` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.alpha_res` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.base_res` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.hc.base_res` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.norm.weight` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.norm.weight` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.0.attn.body.wq.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 | n/c |
| 1 · Lion | `blocks.0.attn.body.wq.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.0.attn.body.wq.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.0.attn.body.wk.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 | n/c |
| 1 · Lion | `blocks.0.attn.body.wk.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.0.attn.body.wk.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.0.attn.body.wv.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 | n/c |
| 1 · Lion | `blocks.0.attn.body.wv.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.0.attn.body.wv.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.0.attn.body.wo.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 L^-1 | n/c |
| 1 · Lion | `blocks.0.attn.body.wo.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 L^-1 | n/c |
| 1 · Lion | `blocks.0.attn.body.wo.weight` | Weight decay λ | n, L undetermined | n | n L | n/c |
| 1 · Lion | `blocks.i.attn.hc.fn.weight` | Init std σ or deterministic init | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.fn.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.fn.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.i.attn.hc.alpha_pre` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.alpha_pre` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.base_pre` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.base_pre` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.alpha_post` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.alpha_post` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.base_post` | Init std σ or deterministic init | 0 | const Θ(1) (fixed unequal entries) | 0 | DIFF |
| 1 · Lion | `blocks.i.attn.hc.base_post` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.base_post` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.alpha_res` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.alpha_res` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.base_res` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.hc.base_res` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.norm.weight` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.norm.weight` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.i.attn.body.wq.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 | n/c |
| 1 · Lion | `blocks.i.attn.body.wq.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.i.attn.body.wq.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.i.attn.body.wk.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 | n/c |
| 1 · Lion | `blocks.i.attn.body.wk.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.i.attn.body.wk.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.i.attn.body.wv.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 | n/c |
| 1 · Lion | `blocks.i.attn.body.wv.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.i.attn.body.wv.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.i.attn.body.wo.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 L^-1 | n/c |
| 1 · Lion | `blocks.i.attn.body.wo.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 L^-1 | n/c |
| 1 · Lion | `blocks.i.attn.body.wo.weight` | Weight decay λ | n, L undetermined | n | n L | n/c |
| 1 · Lion | `blocks.*.mlp.hc.fn.weight` | Init std σ or deterministic init | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.fn.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.fn.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.*.mlp.hc.alpha_pre` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.alpha_pre` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.base_pre` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.base_pre` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.alpha_post` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.alpha_post` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.base_post` | Init std σ or deterministic init | 0 | const Θ(1) (fixed unequal entries) | 0 | DIFF |
| 1 · Lion | `blocks.*.mlp.hc.base_post` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.base_post` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.alpha_res` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.alpha_res` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.base_res` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.hc.base_res` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.norm.weight` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.norm.weight` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `blocks.*.mlp.body.w1.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 | n/c |
| 1 · Lion | `blocks.*.mlp.body.w1.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.*.mlp.body.w1.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.*.mlp.body.w3.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 | n/c |
| 1 · Lion | `blocks.*.mlp.body.w3.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `blocks.*.mlp.body.w3.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `blocks.*.mlp.body.w2.weight` | Init std σ or deterministic init | n^-1/2, L undetermined | n^-1/2 | n^-1/2 L^-1 | n/c |
| 1 · Lion | `blocks.*.mlp.body.w2.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 L^-1 | n/c |
| 1 · Lion | `blocks.*.mlp.body.w2.weight` | Weight decay λ | n, L undetermined | n | n L | n/c |
| 1 · Lion | `collapse.fn.weight` | Init std σ or deterministic init | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `collapse.fn.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `collapse.fn.weight` | Weight decay λ | n, L undetermined | n | n | n/c |
| 1 · Lion | `collapse.alpha` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `collapse.alpha` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `collapse.base` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `collapse.base` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `norm.weight` | Learning rate η | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `norm.weight` | Weight decay λ | 1, L undetermined | 1 | 1 | n/c |
| 1 · Lion | `head.weight` | Init std σ or deterministic init | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `head.weight` | Learning rate η | n^-1, L undetermined | n^-1 | n^-1 | n/c |
| 1 · Lion | `head.weight` | Weight decay λ | n, L undetermined | n | n | n/c |

Forward scope items are recorded separately because neither setting is a trainable parameter or a Lion hyperparameter.

| Setting | R1 | R2 | R3 | Classification |
|---|---|---|---|---|
| Attention at `blocks.i.attn` and all MLP sublayers | `Y` in the source and fixed-depth analysis | `X + L^-1(Y − X)` | `Y` | Scope |
| Numerical Sinkhorn ε, all sublayers | Fixed at `10⁻⁶` | Fixed at `10⁻⁶` | Proportional to `L^-1` in the depth assumptions | Scope |

## Full canonical cell tables

The reasons for `not convertible (interpolation)` and `not convertible (Sinkhorn ε)` are given in Conversion rules 2 and 3. These entries retain the width power. The raw cells give the reported depth powers for the two recipes.

### Table 1 · Lion · Init std σ or deterministic init

| Parameter | R1 | R2 | R3 | Result |
|---|---|---|---|---|
| `embed.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.fn.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.alpha_pre` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.0.attn.hc.base_pre` | 0 | 0 | 0 | AGREE |
| `blocks.0.attn.hc.alpha_post` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.0.attn.hc.base_post` | 0 | const Θ(1) (fixed unequal entries) | 0 | DIFF |
| `blocks.0.attn.hc.alpha_res` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.0.attn.hc.base_res` | 0 | 0 | 0 | AGREE |
| `blocks.0.attn.norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.0.attn.body.wq.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wk.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wv.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wo.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.fn.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.alpha_pre` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.i.attn.hc.base_pre` | 0 | 0 | 0 | AGREE |
| `blocks.i.attn.hc.alpha_post` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.i.attn.hc.base_post` | 0 | const Θ(1) (fixed unequal entries) | 0 | DIFF |
| `blocks.i.attn.hc.alpha_res` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.i.attn.hc.base_res` | 0 | 0 | 0 | AGREE |
| `blocks.i.attn.norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.i.attn.body.wq.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wk.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wv.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wo.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.fn.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.alpha_pre` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.hc.base_pre` | 0 | 0 | 0 | AGREE |
| `blocks.*.mlp.hc.alpha_post` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.hc.base_post` | 0 | const Θ(1) (fixed unequal entries) | 0 | DIFF |
| `blocks.*.mlp.hc.alpha_res` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.hc.base_res` | 0 | 0 | 0 | AGREE |
| `blocks.*.mlp.norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.body.w1.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.body.w3.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.body.w2.weight` | n^-1/2 (L undetermined) | n^-1/2 (L not convertible (interpolation)) | n^-1/2 (L not convertible (Sinkhorn ε)) | n/c |
| `collapse.fn.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `collapse.alpha` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `collapse.base` | 0 | 0 | 0 | AGREE |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `head.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |

### Table 1 · Lion · Forward multiplier μ

| Parameter | R1 | R2 | R3 | Result |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | AGREE |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE |
| `collapse.alpha` | 1 | 1 | 1 | AGREE |
| `collapse.base` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |

### Table 1 · Lion · Learning rate η

| Parameter | R1 | R2 | R3 | Result |
|---|---|---|---|---|
| `embed.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.fn.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.alpha_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.base_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.alpha_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.base_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.alpha_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.base_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.norm.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wq.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wk.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wv.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wo.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.fn.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.alpha_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.base_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.alpha_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.base_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.alpha_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.base_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.norm.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wq.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wk.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wv.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wo.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.fn.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.alpha_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.base_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.alpha_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.base_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.alpha_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.base_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.norm.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.body.w1.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.body.w3.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.body.w2.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `collapse.fn.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |
| `collapse.alpha` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `collapse.base` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `norm.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `head.weight` | n^-1 (L undetermined) | n^-1 (L not convertible (interpolation)) | n^-1 (L not convertible (Sinkhorn ε)) | n/c |

### Table 1 · Lion · Optimizer ε

| Parameter | R1 | R2 | R3 | Result |
|---|---|---|---|---|
| `embed.weight` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.hc.fn.weight` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.hc.alpha_pre` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.hc.base_pre` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.hc.alpha_post` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.hc.base_post` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.hc.alpha_res` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.hc.base_res` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.body.wq.weight` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.body.wk.weight` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.body.wv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.0.attn.body.wo.weight` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.hc.fn.weight` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.hc.alpha_pre` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.hc.base_pre` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.hc.alpha_post` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.hc.base_post` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.hc.alpha_res` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.hc.base_res` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.body.wq.weight` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.body.wk.weight` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.body.wv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.i.attn.body.wo.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.hc.fn.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.hc.base_pre` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.hc.alpha_post` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.hc.base_post` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.hc.alpha_res` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.hc.base_res` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.body.w1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.body.w3.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.body.w2.weight` | N/A | N/A | N/A | AGREE |
| `collapse.fn.weight` | N/A | N/A | N/A | AGREE |
| `collapse.alpha` | N/A | N/A | N/A | AGREE |
| `collapse.base` | N/A | N/A | N/A | AGREE |
| `norm.weight` | N/A | N/A | N/A | AGREE |
| `head.weight` | N/A | N/A | N/A | AGREE |

### Table 1 · Lion · Weight decay λ

| Parameter | R1 | R2 | R3 | Result |
|---|---|---|---|---|
| `embed.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.fn.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.alpha_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.base_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.alpha_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.base_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.alpha_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.hc.base_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.norm.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wq.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wk.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wv.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.0.attn.body.wo.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.fn.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.alpha_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.base_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.alpha_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.base_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.alpha_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.hc.base_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.norm.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wq.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wk.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wv.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.i.attn.body.wo.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.fn.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.alpha_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.base_pre` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.alpha_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.base_post` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.alpha_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.hc.base_res` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.norm.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.body.w1.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.body.w3.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `blocks.*.mlp.body.w2.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `collapse.fn.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |
| `collapse.alpha` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `collapse.base` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `norm.weight` | 1 (L undetermined) | 1 (L not convertible (interpolation)) | 1 (L not convertible (Sinkhorn ε)) | n/c |
| `head.weight` | n (L undetermined) | n (L not convertible (interpolation)) | n (L not convertible (Sinkhorn ε)) | n/c |

### Table 1 · Lion · 1−β1

| Parameter | R1 | R2 | R3 | Result |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | AGREE |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE |
| `collapse.alpha` | 1 | 1 | 1 | AGREE |
| `collapse.base` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |

### Table 1 · Lion · 1−β2

| Parameter | R1 | R2 | R3 | Result |
|---|---|---|---|---|
| `embed.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.i.attn.body.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.fn.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_pre` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_post` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.alpha_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.hc.base_res` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.body.w2.weight` | 1 | 1 | 1 | AGREE |
| `collapse.fn.weight` | 1 | 1 | 1 | AGREE |
| `collapse.alpha` | 1 | 1 | 1 | AGREE |
| `collapse.base` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |

### Table 1 · Lion · Update

| Parameter | R1 | R2 | R3 | Result |
|---|---|---|---|---|
| `embed.weight` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.hc.fn.weight` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.hc.alpha_pre` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.hc.base_pre` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.hc.alpha_post` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.hc.base_post` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.hc.alpha_res` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.hc.base_res` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.norm.weight` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.body.wq.weight` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.body.wk.weight` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.body.wv.weight` | Lion | Lion | Lion | AGREE |
| `blocks.0.attn.body.wo.weight` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.hc.fn.weight` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.hc.alpha_pre` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.hc.base_pre` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.hc.alpha_post` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.hc.base_post` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.hc.alpha_res` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.hc.base_res` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.norm.weight` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.body.wq.weight` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.body.wk.weight` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.body.wv.weight` | Lion | Lion | Lion | AGREE |
| `blocks.i.attn.body.wo.weight` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.hc.fn.weight` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.hc.base_pre` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.hc.alpha_post` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.hc.base_post` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.hc.alpha_res` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.hc.base_res` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.norm.weight` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.body.w1.weight` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.body.w3.weight` | Lion | Lion | Lion | AGREE |
| `blocks.*.mlp.body.w2.weight` | Lion | Lion | Lion | AGREE |
| `collapse.fn.weight` | Lion | Lion | Lion | AGREE |
| `collapse.alpha` | Lion | Lion | Lion | AGREE |
| `collapse.base` | Lion | Lion | Lion | AGREE |
| `norm.weight` | Lion | Lion | Lion | AGREE |
| `head.weight` | Lion | Lion | Lion | AGREE |
