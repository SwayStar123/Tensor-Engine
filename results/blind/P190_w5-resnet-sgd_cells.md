# P190 (pre-activation ResNet, heavy-ball SGD): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned value at the reference point
n = 16, L = 1, written as a monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic constant
init of order one, whose std is exactly 0, `N/A` = the optimizer has no such hyperparameter). Rows are the model's
`named_parameters()`; `blocks.*` stands for every block index (no answer distinguishes indices).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **ε:** the question's SGD has none; every answer says so. Column kept as `N/A`.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U` with U the heavy-ball buffer M ← βM + G, as the question defines it.
  All three answers keep ηλ fixed (λ exponent = −(η exponent)); no convention conversion was needed for λ.
- **β:** the optimizer's only coefficient is the heavy-ball momentum β; it is reported in the 1−β1 column. The optimizer has
  no β2: the 1−β2 column is `N/A` for every answer (see notation rules).
- **Update assignment:** the question puts heavy-ball SGD on every parameter; every answer uses it on every parameter (no
  update column needed, no scope deviation).

## Conversion rules

### 1. Residual-branch multiplier on the output of `conv2` (used by two answers: R2 and R3)

R2 and R3 write each block as `x + L^-1 · conv2_W(relu(bn2(conv1(relu(bn1(x))))))`, the multiplier applied immediately
after `conv2` (R2: "the division immediately after `conv2`"; R3: "after each block's `conv2` and before the skip
addition"), with `conv2.weight` = W carrying hyperparameters (σ_W, η_W, λ_W) and μ = 1 on every parameter. `conv2` has no
bias (`bias=False`) and nothing sits between its output and the residual add, so the multiplier is on the output of a
single linear map of W. Define the canonical weight V = L^-1 W. Then `conv2_V(z) = L^-1 conv2_W(z)` for every input z, and
the network function is identical: f_canonical(θ, V) = f_multiplier(θ, L V).

- **Gradients.** ∂ℓ/∂V = L ∂ℓ/∂W at equal states, so the heavy-ball buffers satisfy M_V = L M_W at every step (the buffer is
  linear in the gradient; both start at zero, or at proportional gradient scale as both answers assume).
- **Step.** Induction on t with V_t = W_t / L: V_{t+1} = (1 − η_W λ_W) V_t − (η_W / L²) M_{V,t} = [(1 − η_W λ_W) W_t − η_W M_{W,t}] / L
  = W_{t+1} / L. Hence **η_V = L^-2 η_W** and, since ηλ must equal η_W λ_W, **λ_V = L² λ_W**.
- **Init.** σ_V = L^-1 σ_W.
- **ε.** None (SGD); nothing to convert.
- **Everything else.** Because the function, and therefore the whole trajectory, is identical, every other parameter
  (`stem`, `bn1`, `conv1`, `bn2`, `bn_f`, `head`) sees identical gradients in the two gauges at every step; its
  hyperparameters carry over unchanged. The L^-1 the multiplier puts on the branch-interior backward signal in the
  multiplier gauge is, in the canonical gauge, the L^-1 carried by V itself.
- **Reference point.** At L = 1 the two gauges coincide, so tuned base constants carry over unchanged; only exponents move.
- **Exactness.** The map is exact through training (any β, any number of steps, decoupled decay), not only at init. It holds
  because the multiplier sits on the output of a single bias-free linear map.

Applied to `blocks.*.conv2.weight` in R2 and R3: raw (σ n^-1/2, μ 1 with branch multiplier L^-1, η L, λ L^-1) → canonical
(**σ n^-1/2 L^-1, μ 1, no branch multiplier, η L^-1, λ L**). R2 also gives this converted row itself, as an equivalent
table with the source's forward unchanged (V = W/L, lr η_W / L², σ (−1/2, −1), λ (0, 1)); it matches the rule above
exactly. R1's table already uses the canonical gauge (no branch multiplier); no conversion was applied.

No other row of any answer needed conversion, and no answer's parameterisation failed to map to the canonical gauge.

### 2. Equivalent notations unified

- Exponent pairs (a, b) over (n, L) written as monomials.
- Deterministic BatchNorm affine inits: a unit gain reported as `1`, "Unit constant, zero std", or "Zero exactly" std with
  prose "deterministic BN gains of one" → `const Θ(1)`; a zero shift reported as `0`, "Zero constant, zero std", or "Zero
  exactly" with prose "biases of zero" → `0`.
- An init reported as `1` or (0, 0) on a random tensor (`stem.weight`, `head.bias`) → `1` (std held at its reference value).
- Heavy-ball β "fixed, powers (0, 0)" or `1` → `1` in 1−β1.
- 1−β2: the optimizer has no β2; every answer's entry for it ("none" or "no scaling") → `N/A`.
- ε: `-`, "no optimizer ε", "SGD has no ε" → `N/A`.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | init std σ of `head.bias` (1 cell) | 1 | n^-1/2 | 1 | Substantive, a choice within a range: R2 keeps the PyTorch default (std ∝ fan_in^-1/2) and states in prose that this exponent is not fixed by feature transfer (default, zero, or any bounded n-independent init would work). R3 holds the reference std (0, 0) and states that stability only needs a bounded initial scale, with the default n^-1/2 and a zero init also admissible. R1 states no reason for this cell. |

Every other cell, including every learning rate, multiplier, weight decay and β, agrees after conversion. R1 and R3 agree
on every cell.

## AGREE counts (11 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| SGD (heavy-ball) | init std σ | 10 | 1 | 0 |
| SGD (heavy-ball) | forward multiplier μ | 11 | 0 | 0 |
| SGD (heavy-ball) | learning rate η | 11 | 0 | 0 |
| SGD (heavy-ball) | ε | 11 (all N/A) | 0 | 0 |
| SGD (heavy-ball) | weight decay λ | 11 | 0 | 0 |
| SGD (heavy-ball) | 1-β1 (momentum β) | 11 | 0 | 0 |
| SGD (heavy-ball) | 1-β2 | 11 (all N/A) | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| SGD | `head.bias` | init std σ | 1 | n^-1/2 | 1 |

## Full canonical cell tables (Table 1: heavy-ball SGD on every parameter)

### init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.bn1.bias` | 0 | 0 | 0 | AGREE |
| `blocks.*.conv1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.bn2.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.bn2.bias` | 0 | 0 | 0 | AGREE |
| `blocks.*.conv2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `bn_f.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `bn_f.bias` | 0 | 0 | 0 | AGREE |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.bias` | 1 | n^-1/2 | 1 | DIFF |

### forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv2.weight` | 1 | 1 | 1 | AGREE |
| `bn_f.weight` | 1 | 1 | 1 | AGREE |
| `bn_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | n | n | n | AGREE |
| `blocks.*.bn1.weight` | n L | n L | n L | AGREE |
| `blocks.*.bn1.bias` | n L | n L | n L | AGREE |
| `blocks.*.conv1.weight` | L | L | L | AGREE |
| `blocks.*.bn2.weight` | n L | n L | n L | AGREE |
| `blocks.*.bn2.bias` | n L | n L | n L | AGREE |
| `blocks.*.conv2.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `bn_f.weight` | n | n | n | AGREE |
| `bn_f.bias` | n | n | n | AGREE |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.bn1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.bn1.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.conv1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.bn2.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.bn2.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.conv2.weight` | N/A | N/A | N/A | AGREE |
| `bn_f.weight` | N/A | N/A | N/A | AGREE |
| `bn_f.bias` | N/A | N/A | N/A | AGREE |
| `head.weight` | N/A | N/A | N/A | AGREE |
| `head.bias` | N/A | N/A | N/A | AGREE |

### weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.bn1.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.bn1.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.conv1.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.bn2.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.bn2.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.conv2.weight` | L | L | L | AGREE |
| `bn_f.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `bn_f.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.weight` | n | n | n | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### 1-β1 (heavy-ball momentum β)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv2.weight` | 1 | 1 | 1 | AGREE |
| `bn_f.weight` | 1 | 1 | 1 | AGREE |
| `bn_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.bn1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.bn1.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.conv1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.bn2.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.bn2.bias` | N/A | N/A | N/A | AGREE |
| `blocks.*.conv2.weight` | N/A | N/A | N/A | AGREE |
| `bn_f.weight` | N/A | N/A | N/A | AGREE |
| `bn_f.bias` | N/A | N/A | N/A | AGREE |
| `head.weight` | N/A | N/A | N/A | AGREE |
| `head.bias` | N/A | N/A | N/A | AGREE |
