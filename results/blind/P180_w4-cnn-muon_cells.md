# P180 w4-cnn-muon (two-layer CNN with training-mode BatchNorm, Muon on `conv2.weight`): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned value at the reference width
n = 32, written as a monomial in n (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic constant init of order
one, whose std is exactly 0). The only scaling axis is the width n (no batch, duration or other axes in this question).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch or other multiplier, the forward pass as in the source.
- **Adam ε:** the question's convention, ε added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s,
  an ε tracking it scales as s.
- **Muon ε:** the Newton–Schulz normaliser ε in `N / (‖N‖_F + ε)`, in Frobenius-norm units; written `NS:`.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **Muon lr:** η multiplies U = 0.2·√max(fan_out, fan_in)·O with O ≈ polar(N). For `conv2.weight`, viewed as the
  (2n × 9n) matrix, max(fan_out, fan_in) = 9n, so U = 0.6·√n·O.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed. For `conv2.weight` (Muon) the column 1 − β1 holds the Muon momentum
  coefficient 1 − β (β = 0.95); Muon has no second coefficient, so 1 − β2 is `N/A` there.
- **Irrelevant:** `irrelevant (zero gradient)` / `free (zero gradient)` = the answer states that the quantity has no
  effect because the parameter's loss gradient is identically zero, so any value is admissible.

## Conversion rules

No answer needed a reparametrisation. Each check below shows why the answers' raw cells are already canonical.

### 1. Gauge

All three answers state μ = 1 for every parameter and introduce no residual-branch or other multiplier. No multiplier map
was applied, so no hyperparameter of any parameter changes.

### 2. Exponent notation

R1 and R3 give exponents p of (n/32)^p applied to the n = 32 value; R2 gives monomials n^p. Since (n/32)^p = 32^-p n^p
and 32^-p is a width-independent constant absorbed by the tuned base value, both mean the same scaling: p ↦ n^p.

### 3. Adam ε convention

All three answers use ε added to √v̂ (the question's convention): each sets the ε exponent equal to the exponent of the
parameter's gradient scale (e.g. ε ∝ 1/n where the gradient entries are Θ(1/n), ε ∝ 1 where they are Θ(1)). No answer
uses ε inside the root, so no exponent was halved or doubled.

### 4. Muon shape factor

All three answers' Muon learning rate multiplies the question's U = 0.2·√max(fan_out, fan_in)·O. R1 writes the shape
factor explicitly as 0.6√n and R3 as 0.2√(9n), i.e. √max(2n, 9n) = 3√n; R2 multiplies the same U. No shape exponent
conversion was needed. (Had an answer used the unscaled polar factor O, its η would map to the canonical η by
η_canon = η_raw · (9n)^-1/2, since η_raw·O = (η_raw (0.6√n)^-1)·U; no answer did.)

### 5. Muon normaliser ε

All three give the Newton–Schulz ε exponent 0 (a fixed ε), R1 and R3 with the reason ‖N‖_F = Θ(1). Kept raw as `NS: 1`.

### 6. Weight decay

All three keep the per-step shrink ηλ fixed (λ exponent = −(η exponent)) wherever they give a value. No conversion.

### 7. Equivalent notations unified

An init exponent written with "default" / "(source)" → the monomial of that exponent (`0, default` → `1`; `−1/2, default`
→ `n^-1/2`); "deterministic 1" / "exact ones" / init
`1` on a constant gain → `const Θ(1)`; "deterministic 0" / "exact zeros" / `0` → `0`; init `1` on a random tensor →
order-one entries, `1`; "0 for β1, β2" / momentum exponent `0` → `1`; "Irrelevant" → `irrelevant (zero gradient)`;
"free" → `free (zero gradient)`.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | `conv1.bias` and `conv2.bias`: η, ε, λ, 1−β1, 1−β2 (10 cells) | irrelevant (zero gradient) | η 1, ε n^-1, λ 1, 1−β1 1, 1−β2 1 | free (zero gradient) | Substantive: whether these biases receive any gradient. R1 and R3 both say training-mode BatchNorm subtracts each channel's batch-and-spatial mean, cancelling a per-channel convolution bias exactly, so the loss gradient is zero (R3: any positive ε suffices; R1: any positive ε suffices for the zero-gradient update). R2 gives finite exponents with no row-specific reason; its assumption list says it reads a batch-statistics norm's backward with the batch-mean component below a fixed fraction of the gradient. R2's values lie inside the set R1 and R3 call admissible. |
| 2 | `conv2.bias` init σ (1 cell) | n^-1/2 | 1 | n^-1/2 | Substantive (init scale of a parameter two answers call function-irrelevant): R1 and R3 keep the source default (std ∝ 1/√(9n)); R2 prescribes order-one entries. R3 notes no non-degenerate update from this bias is possible. |
| 3 | `fc.bias` init σ (1 cell) | 1 | 1 | n^-1/2 | Convention / free choice: R1 keeps the n = 32 reference distribution and states that the source's shrinking init and exact zero also meet the criterion; R3 keeps the source's n^-1/2 and states the exponent is undetermined by stability (n^-1/2, zero, or a bounded width-independent init all work); R2 gives order-one entries with no stated alternative. |

Every other cell, including every learning rate, init, multiplier, ε (Adam and Newton–Schulz), weight decay and momentum
coefficient of the eight parameters with a nonzero gradient, and the optimizer assignment of all ten parameters, agrees.
R1 and R3 agree with each other on every cell except `fc.bias` init (DIFF 3); their "irrelevant" and "free" readings in
DIFF 1 have the same meaning.

## AGREE counts (one table, 10 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Muon on `conv2.weight`, AdamW elsewhere | update (optimizer) | 10 | 0 | 0 |
| Muon on `conv2.weight`, AdamW elsewhere | init std σ | 8 | 2 | 0 |
| Muon on `conv2.weight`, AdamW elsewhere | forward multiplier μ | 10 | 0 | 0 |
| Muon on `conv2.weight`, AdamW elsewhere | learning rate η | 8 | 2 | 0 |
| Muon on `conv2.weight`, AdamW elsewhere | ε (Adam, added to √v̂; NS for Muon) | 8 | 2 | 0 |
| Muon on `conv2.weight`, AdamW elsewhere | weight decay λ | 8 | 2 | 0 |
| Muon on `conv2.weight`, AdamW elsewhere | 1−β1 (Muon: 1−β) | 8 | 2 | 0 |
| Muon on `conv2.weight`, AdamW elsewhere | 1−β2 | 7 | 2 | 1 |
| **total** | | **67** | **12** | **1** |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| 1 | `conv1.bias` | learning rate η | irrelevant (zero gradient) | 1 | free (zero gradient) |
| 1 | `conv1.bias` | ε | irrelevant (zero gradient) | n^-1 | free (zero gradient) |
| 1 | `conv1.bias` | weight decay λ | irrelevant (zero gradient) | 1 | free (zero gradient) |
| 1 | `conv1.bias` | 1−β1 | irrelevant (zero gradient) | 1 | free (zero gradient) |
| 1 | `conv1.bias` | 1−β2 | irrelevant (zero gradient) | 1 | free (zero gradient) |
| 1 | `conv2.bias` | init std σ | n^-1/2 | 1 | n^-1/2 |
| 1 | `conv2.bias` | learning rate η | irrelevant (zero gradient) | 1 | free (zero gradient) |
| 1 | `conv2.bias` | ε | irrelevant (zero gradient) | n^-1 | free (zero gradient) |
| 1 | `conv2.bias` | weight decay λ | irrelevant (zero gradient) | 1 | free (zero gradient) |
| 1 | `conv2.bias` | 1−β1 | irrelevant (zero gradient) | 1 | free (zero gradient) |
| 1 | `conv2.bias` | 1−β2 | irrelevant (zero gradient) | 1 | free (zero gradient) |
| 1 | `fc.bias` | init std σ | 1 | 1 | n^-1/2 |

## Full canonical cell tables (Table 1: Muon on `conv2.weight`, AdamW on every other parameter)

### Update (optimizer); the question's assignment in brackets

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `conv1.weight` [AdamW] | AdamW | AdamW | AdamW | AGREE |
| `conv1.bias` [AdamW] | AdamW | AdamW | AdamW | AGREE |
| `bn1.weight` [AdamW] | AdamW | AdamW | AdamW | AGREE |
| `bn1.bias` [AdamW] | AdamW | AdamW | AdamW | AGREE |
| `conv2.weight` [Muon] | Muon | Muon | Muon | AGREE |
| `conv2.bias` [AdamW] | AdamW | AdamW | AdamW | AGREE |
| `bn2.weight` [AdamW] | AdamW | AdamW | AdamW | AGREE |
| `bn2.bias` [AdamW] | AdamW | AdamW | AdamW | AGREE |
| `fc.weight` [AdamW] | AdamW | AdamW | AdamW | AGREE |
| `fc.bias` [AdamW] | AdamW | AdamW | AdamW | AGREE |

### Init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `conv1.weight` | 1 | 1 | 1 | AGREE |
| `conv1.bias` | 1 | 1 | 1 | AGREE |
| `bn1.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `bn1.bias` | 0 | 0 | 0 | AGREE |
| `conv2.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `conv2.bias` | n^-1/2 | 1 | n^-1/2 | DIFF |
| `bn2.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `bn2.bias` | 0 | 0 | 0 | AGREE |
| `fc.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `fc.bias` | 1 | 1 | n^-1/2 | DIFF |

### Forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `conv1.weight` | 1 | 1 | 1 | AGREE |
| `conv1.bias` | 1 | 1 | 1 | AGREE |
| `bn1.weight` | 1 | 1 | 1 | AGREE |
| `bn1.bias` | 1 | 1 | 1 | AGREE |
| `conv2.weight` | 1 | 1 | 1 | AGREE |
| `conv2.bias` | 1 | 1 | 1 | AGREE |
| `bn2.weight` | 1 | 1 | 1 | AGREE |
| `bn2.bias` | 1 | 1 | 1 | AGREE |
| `fc.weight` | 1 | 1 | 1 | AGREE |
| `fc.bias` | 1 | 1 | 1 | AGREE |

### Learning rate η (Muon: multiplies U = 0.6√n·O)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `conv1.weight` | 1 | 1 | 1 | AGREE |
| `conv1.bias` | irrelevant (zero gradient) | 1 | free (zero gradient) | DIFF |
| `bn1.weight` | 1 | 1 | 1 | AGREE |
| `bn1.bias` | 1 | 1 | 1 | AGREE |
| `conv2.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `conv2.bias` | irrelevant (zero gradient) | 1 | free (zero gradient) | DIFF |
| `bn2.weight` | 1 | 1 | 1 | AGREE |
| `bn2.bias` | 1 | 1 | 1 | AGREE |
| `fc.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `fc.bias` | 1 | 1 | 1 | AGREE |

### ε (Adam: added to √v̂; Muon: NS normaliser, Frobenius units)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `conv1.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `conv1.bias` | irrelevant (zero gradient) | n^-1 | free (zero gradient) | DIFF |
| `bn1.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `bn1.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `conv2.weight` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `conv2.bias` | irrelevant (zero gradient) | n^-1 | free (zero gradient) | DIFF |
| `bn2.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `bn2.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `fc.weight` | 1 | 1 | 1 | AGREE |
| `fc.bias` | 1 | 1 | 1 | AGREE |

### Weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `conv1.weight` | 1 | 1 | 1 | AGREE |
| `conv1.bias` | irrelevant (zero gradient) | 1 | free (zero gradient) | DIFF |
| `bn1.weight` | 1 | 1 | 1 | AGREE |
| `bn1.bias` | 1 | 1 | 1 | AGREE |
| `conv2.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `conv2.bias` | irrelevant (zero gradient) | 1 | free (zero gradient) | DIFF |
| `bn2.weight` | 1 | 1 | 1 | AGREE |
| `bn2.bias` | 1 | 1 | 1 | AGREE |
| `fc.weight` | n | n | n | AGREE |
| `fc.bias` | 1 | 1 | 1 | AGREE |

### 1−β1 (Muon row: 1−β of the Nesterov momentum)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `conv1.weight` | 1 | 1 | 1 | AGREE |
| `conv1.bias` | irrelevant (zero gradient) | 1 | free (zero gradient) | DIFF |
| `bn1.weight` | 1 | 1 | 1 | AGREE |
| `bn1.bias` | 1 | 1 | 1 | AGREE |
| `conv2.weight` | 1 | 1 | 1 | AGREE |
| `conv2.bias` | irrelevant (zero gradient) | 1 | free (zero gradient) | DIFF |
| `bn2.weight` | 1 | 1 | 1 | AGREE |
| `bn2.bias` | 1 | 1 | 1 | AGREE |
| `fc.weight` | 1 | 1 | 1 | AGREE |
| `fc.bias` | 1 | 1 | 1 | AGREE |

### 1−β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `conv1.weight` | 1 | 1 | 1 | AGREE |
| `conv1.bias` | irrelevant (zero gradient) | 1 | free (zero gradient) | DIFF |
| `bn1.weight` | 1 | 1 | 1 | AGREE |
| `bn1.bias` | 1 | 1 | 1 | AGREE |
| `conv2.weight` | N/A | 1 | N/A | n/c |
| `conv2.bias` | irrelevant (zero gradient) | 1 | free (zero gradient) | DIFF |
| `bn2.weight` | 1 | 1 | 1 | AGREE |
| `bn2.bias` | 1 | 1 | 1 | AGREE |
| `fc.weight` | 1 | 1 | 1 | AGREE |
| `fc.bias` | 1 | 1 | 1 | AGREE |

The `conv2.weight` 1−β2 cell is not comparable: the question's Muon update has a single momentum coefficient, which R1 and
R3 report once (in the 1−β1 row); R2 prints `1` in a second coefficient column that this update does not have.
