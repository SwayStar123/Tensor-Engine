# P180 w4-resnet-muon (pre-activation ResNet, Muon on block convolutions + AdamW): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`ResNet(width=n, n_layer=L)`, reference n = 16, L = 1; Muon on
`blocks.*.conv1.weight` and `blocks.*.conv2.weight`, AdamW on every other parameter). Every value is the scaling of a
quantity relative to its value tuned at the reference point, written as a monomial in n and L (`1` = no scaling, `0` =
zero init, `const Θ(1)` = deterministic order-one init, whose std is exactly 0, `N/A` = the quantity does not exist for
that update). Rows are the model's `named_parameters()`; `blocks.*` stands for every block index (no answer distinguishes
an index). The question defines one table (Table 1), mixing the two updates per parameter; it is kept as one table with an
"update" column.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂ outside the root, `m̂ / (√v̂ + ε)`. If a parameter's gradient entries
  have scale s, an ε tracking it scales as s. All three answers use this convention (each states that its ε keeps a fixed
  ratio to the parameter's gradient-coordinate scale √v̂); no ε-convention conversion was needed.
- **Muon ε:** the normalisation ε of the question's Muon step, `N / (‖N‖_F + ε)` (Frobenius-norm units, tracks ‖N‖_F).
  Written `NS: …`. All three answers report it for both Muon rows.
- **Muon lr:** η multiplies the question's `U = 0.2·√max(fan_out, fan_in)·polar(N)`. All three answers use this U; no
  shape-factor conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** 1 − β1 and 1 − β2 exponents for AdamW; for Muon rows the 1 − β1 column holds 1 − β of its Nesterov momentum
  (β = 0.95) and 1 − β2 is N/A. `1` = fixed.

## Conversion rules

### 1. Residual-branch multiplier 1/L on the branch output (used by two answers: R1 and R3)

R1 and R3 both write every block as `x + L^-1 · F(x)` with `F(x) = conv2(relu(bn2(conv1(relu(bn1(x))))))` (R1: "each
block returns x + F(x)/L"; R3: the multiplier sits "immediately before the skip addition"), all per-parameter μ = 1, and
give `blocks.*.conv2.weight` hyperparameters (σ_B, η_B, ε_B, λ_B) in that gauge.

- **The multiplier is on a single matrix's output.** The last operation of F is `conv2`, a convolution with no bias, linear
  in its weight: `L^-1 · conv2(h; W_B) = conv2(h; L^-1 W_B)`. Define the canonical weight W = s W_B with s = L^-1. The
  network function is identical: f_B(θ, W_B) = f_canonical(θ, s W_B), for every input and every value of every other
  parameter θ.
- **Gradients.** ∂ℓ/∂W_B = s ∂ℓ/∂W exactly. Nesterov momentum is linear in the gradient (M ← βM + G, N = G + βM), so
  M_B = s M and N_B = s N at every step when both start at zero.
- **Muon normalisation.** N_B / (‖N_B‖_F + ε_B) = s N / (s ‖N‖_F + ε_B) = N / (‖N‖_F + ε_B / s): the Newton–Schulz input,
  hence its output O and U (same matrix shape, same 0.2·√max(fan_out, fan_in)), are identical when **ε = ε_B / s = L ε_B**.
- **Step.** ΔW = s ΔW_B = −(s η_B) U: **η = L^-1 η_B**.
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = λ_B η_B / η = L λ_B**.
- **Init.** σ = s σ_B = **L^-1 σ_B**.
- **Every other parameter.** The function, hence the whole training trajectory (every gradient of every other parameter,
  at every step), is identical in the two gauges, so all other hyperparameters carry over unchanged, Adam ε included. In
  particular the 1/L that the multiplier puts on the gradients of `bn1`, `conv1` and `bn2` in the multiplier gauge is, in
  the canonical gauge, carried by the L^-1-scaled trained `conv2` weight; R1's and R3's ε for those rows already contain it.
- **Exactness.** The map is exact through training (not only at init) for any betas, any fixed number of Newton–Schulz
  iterations and any ε, because N_B is an exact positive multiple of N. Checked numerically (Nesterov Muon, 5 quintic
  Newton–Schulz steps, decoupled decay, a nonlinear loss of W, s = 1/5, 6 steps): max |s W_B − W| ≤ 4e-16; the negative
  control with ε left unconverted differs by 5e-5.

Applied to R1's and R3's `blocks.*.conv2.weight`: raw (σ n^-1/2, μ 1 plus branch L^-1, η n^-1/2, NS ε L^-1, λ n^1/2) →
canonical (**σ n^-1/2 L^-1, μ 1, η n^-1/2 L^-1, NS ε 1, λ n^1/2 L**). No other row of R1 or R3 changes.

R2 already uses the canonical gauge (every μ = 1, no branch multiplier); no conversion applied.

### 2. Equivalent notations unified

Exponent pairs (a, b) of (n/16, L) written as monomials n^a L^b; an init std reported as zero for a BatchNorm gain that
starts at 1 → `const Θ(1)`; a BatchNorm bias starting at 0 → `0`; an init reported as `1` for a BatchNorm gain → `const
Θ(1)`; "β fixed / exponents (0,0)" → `1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | init std σ of `head.bias` (1 cell) | n^-1/2 (the source's default, fan-in n) | 1 (std held at its tuned base value) | n^-1/2 (the source's default) | Substantive (init of the readout bias). R1 says the head-bias init is undetermined within a bounded scale and could also be constant or zero; R3 says it is free up to stability and keeps the default because a fixed number of biases enter the logits. R2 gives exponent 0 and no reason for it. |

Every other cell agrees after conversion, including the update assignment (all three follow the question's), every
learning rate, init, multiplier, ε (Adam ε and Muon normalisation ε), weight decay and β. R1 and R3 agree with each other
on every cell.

## AGREE counts (11 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 | update | 11 | 0 | 0 |
| Table 1 | init std σ | 10 | 1 | 0 |
| Table 1 | forward multiplier μ | 11 | 0 | 0 |
| Table 1 | learning rate η | 11 | 0 | 0 |
| Table 1 | ε | 11 | 0 | 0 |
| Table 1 | weight decay λ | 11 | 0 | 0 |
| Table 1 | 1-β1 (Muon: 1-β of its momentum) | 11 | 0 | 0 |
| Table 1 | 1-β2 | 11 (of which 2 N/A in all three) | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Table 1 | `head.bias` | init std σ | n^-1/2 | 1 | n^-1/2 |

## Full canonical cell tables

### Table 1: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.bn1.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.bn1.bias` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.conv1.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.bn2.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.bn2.bias` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.conv2.weight` | Muon | Muon | Muon | AGREE |
| `bn_f.weight` | AdamW | AdamW | AdamW | AGREE |
| `bn_f.bias` | AdamW | AdamW | AdamW | AGREE |
| `head.weight` | AdamW | AdamW | AdamW | AGREE |
| `head.bias` | AdamW | AdamW | AdamW | AGREE |

### Table 1: init std σ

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
| `head.bias` | n^-1/2 | 1 | n^-1/2 | DIFF |

### Table 1: forward multiplier μ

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

### Table 1: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.bn2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `bn_f.weight` | 1 | 1 | 1 | AGREE |
| `bn_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Table 1: ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.bn1.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.bn1.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.conv1.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.bn2.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.bn2.bias` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.conv2.weight` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `bn_f.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `bn_f.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Table 1: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv1.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.bn2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv2.weight` | n^1/2 L | n^1/2 L | n^1/2 L | AGREE |
| `bn_f.weight` | 1 | 1 | 1 | AGREE |
| `bn_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | n | n | n | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |

### Table 1: 1-β1 (Muon: 1-β of its momentum)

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

### Table 1: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `stem.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn1.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv1.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `blocks.*.bn2.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.bn2.bias` | 1 | 1 | 1 | AGREE |
| `blocks.*.conv2.weight` | N/A | N/A | N/A | AGREE (N/A) |
| `bn_f.weight` | 1 | 1 | 1 | AGREE |
| `bn_f.bias` | 1 | 1 | 1 | AGREE |
| `head.weight` | 1 | 1 | 1 | AGREE |
| `head.bias` | 1 | 1 | 1 | AGREE |
