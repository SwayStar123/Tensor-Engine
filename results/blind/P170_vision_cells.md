# P170-vision (spatial-operation probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: three independent convolutional probe networks of 8×8 RGB images,
`ProbeMaxPool` (3×3 `stem` 3 → n, 3×3 `a` n → n, 2×2 max pooling with stride 2, 3×3 `b` n → n, global average pool,
linear head `head.2`), `ProbeUpsample` (the same with nearest-neighbour ×2 upsampling in place of the pooling) and
`ProbeUnfold` (the same `stem` and `a`, 2×2 patches with stride 2 gathered into 16 vectors of 4n entries, linear `b`
4n → n per patch, mean over patches, linear `head`). n → ∞ with batch 2, image size, step count, 3 input channels,
3×3 kernels and 10 classes fixed. Reference point n = 32. Every value is the scaling of a quantity relative to its tuned
value at n = 32, written as a monomial in n (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic order-one
init, `N/A` = the quantity does not exist for that optimizer). Rows are the `named_parameters()` of each network; Table T
rows are the source's `[tN]` tags.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch or other multiplier, the forward pass exactly as in the
  source (the spatial averages, the patch mean, the pooling and the upsampling are part of the forward pass, not
  parameter multipliers). All three answers already use this gauge.
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s. All three answers already use this convention.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β of the heavy-ball momentum coefficient (in the 1 − β1
  slot) and `N/A` for 1 − β2 (SGD has a single coefficient). `1` = fixed coefficient.
- **SGD ε:** `N/A` for every row; "irrelevant", "SGD has no ε" and `-` all read as `N/A` and agree.
- **Init σ:** the init std of the parameter's entries. PyTorch defaults (uniform on ±1/√fan_in) give exponent 0 for
  `stem.*` (fan-in 27), −1/2 for `a.*` and `b.*` (fan-in 9n, or 4n for `ProbeUnfold`'s `b`) and for the head (fan-in n).
- **Table T:** exponents of n of (a) the tagged tensor's typical entry RMS at init, (b) the typical entry RMS of ∂ℓ/∂t at
  init, (c) the typical entry RMS of its change per training step under the Table 1 (AdamW) rules. Gradient RMS is over
  all entries, including the exact zeros that max pooling routes to non-maximal positions.

## Conversion rules

### 1. No reparametrisation was needed

All three answers use μ = 1 for every parameter, introduce no residual-branch or other multiplier, report ε added to √v̂,
use decoupled decay with ηλ the per-step shrink, and report exponents for the raw source parameters. No cell was
rescaled, so no equivalence map (and no induced change to any other parameter's hyperparameters or to Adam's ε) applies.

The head-weight init change is an init statement, not a forward multiplier: one answer draws uniform on ±√32/n, another
multiplies the freshly initialised PyTorch weight (uniform ±1/√n, std 1/√(3n)) by √(32/n) once at init; both give std
√32/(√3 n), equal to the default at n = 32, exponent −1. The third gives n^-1 directly. No conversion.

### 2. Equivalent notations unified

Exponent p → monomial n^p (0 → `1`, 1 → `n`, −1 → `n^-1`, −1/2 → `n^-1/2`); `n^(-1/2)` → `n^-1/2`. An init exponent 0, or
a printed `1`, on a randomly initialised tensor (every weight and bias here) → `1` (order-one-scale entries, std held at its
n = 32 value); it is not zero init and not a deterministic init. A forward-multiplier exponent 0 or a printed `1` → `1`.
β given as "0, 0", "all specified β coefficients have exponent 0", "the momentum coefficient is 0.9" (at every n) or a
printed `1` → `1`. SGD 1 − β2: a printed `1` in a 1 − β2 column of the SGD table, or no entry → `N/A` (the question's SGD
has one coefficient; the printed `1` would also agree read literally).

No answer's parameterisation failed to map to the canonical gauge. Nothing was marked not convertible.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | init std σ of `a.bias`, `b.bias` and the head bias (`head.2.bias` / `head.bias`), in Table 1 and Table 2 of each of the three networks (18 cells) | n^-1/2 | 1 | n^-1/2 | Substantive: whether these biases keep the default init (std ∝ fan_in^-1/2, fan-in 9n, 4n or n, so their initial contribution vanishes as n^-1/2) or keep an order-one std at every n (their initial contribution persists). R1 keeps the default in its tables, says the vanishing default biases are permissible because the other terms supply their features and the bias updates are active from the first step, that the feature-update criterion does not determine these init exponents, and that an n-independent bias init also works. R3 keeps the default in its tables and says a bounded bias init, including an order-one or a zero init, also works. R2 gives the single value `1` with no alternative and no per-row reason. All three give the same η, ε, λ and β for these biases, and the same Table T values. |

Every other cell agrees: every multiplier, learning rate, ε, weight decay and β in both tables of all three networks, the
init of every weight and of `stem.bias`, and every Table T cell. R1 and R3 agree with each other on every cell.

Remarks next to the tables (not cells, not compared):

- R1 and R3: the ε rule keeps the tuned ratio of ε to the gradient scale (ε tracks the gradient: n^-1 in the body, 1 in
  the head); both say a smaller ε also preserves the update order. Both give a non-monomial lr for a prescribed
  (non-tracking) ε instead: R1 η(n) = η(32)(n/32)^-k (c + (n/32)^s ε(n)) / (c + ε(32)) with c a representative reference
  √v̂, k = 1 for growing-fan-in weights and 0 otherwise, s the gradient exponent, noting it is not an exact coordinatewise
  match; R3 η ≍ D(1 + ε/g), D the needed step and g the gradient scale. Their tables use the monomial rule.
- R1 and R3: the λ rule keeps the tuned per-step shrink ηλ; a vanishing decay is also compatible and a decay tuned to zero
  stays zero.
- R1: under AdamW a smaller head init n^-q, q > 1, can also work with ε = O(n^-q) (the body gradient then starts at n^-q
  and rises to n^-1 after the first head update); for SGD with fixed group rates it says matching the initial and later
  body-gradient scales matters. Its tables use q = 1.
- R1 and R3: degenerate data remove updates (all-zero images give identically zero `stem.weight` gradients); the
  max-pool change exponent assumes the RMS change of window maxima does not vanish, winner switches allowed.
- Assumption lists. All three assume centred, independent init draws (reused across spatial sites by a convolution),
  backward products of a random init matrix at their CLT size, and trained updates keeping a non-vanishing projection on
  the inputs that produced their gradients, without systematic cancellation across the batch, positions, layers or
  optimizer history. R1 and R3 add: optimizer state starting at zero; correlation allowed among neighbouring pixels,
  upsampled copies and patch positions; the logits vanishing at init so the initial class residual depends only on the
  labels. R2 adds: no gradient coordinate structurally zero, at init and on the training data at every n; each
  parameter's uses sit at as many positions per example as the loss averages over; a weight's backward product read with
  the update's structure acting on the backward signal as on its input; the n^-1 head init being maximal only while the
  head's coherence with its input's change stays bounded away from zero (assumed for generic base constants; where it
  vanishes a larger head init is stable); unfixed crossover constants read at 1; for `ProbeUnfold`, positions entering
  the patch mean orthogonal in uncentred second moment at init under a sign-symmetric input; for SGD, a step linear in
  the gradient sized by the largest gradient it sees during the run.

## AGREE counts

8 parameter rows per network per quantity in Tables 1 and 2 (24 over the three networks); 3 tags per network per
quantity in Table T (9 over the three networks). Per network, init σ is 5 AGREE / 3 DIFF in each of Tables 1 and 2;
every other quantity is 8/8, and Table T 3/3 per quantity.

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| 1 (AdamW) | init σ | 15 | 9 | 0 |
| 1 (AdamW) | μ | 24 | 0 | 0 |
| 1 (AdamW) | η | 24 | 0 | 0 |
| 1 (AdamW) | ε (added to √v̂) | 24 | 0 | 0 |
| 1 (AdamW) | λ | 24 | 0 | 0 |
| 1 (AdamW) | 1−β1 | 24 | 0 | 0 |
| 1 (AdamW) | 1−β2 | 24 | 0 | 0 |
| 2 (SGD) | init σ | 15 | 9 | 0 |
| 2 (SGD) | μ | 24 | 0 | 0 |
| 2 (SGD) | η | 24 | 0 | 0 |
| 2 (SGD) | ε (N/A) | 24 | 0 | 0 |
| 2 (SGD) | λ | 24 | 0 | 0 |
| 2 (SGD) | 1−β (momentum) | 24 | 0 | 0 |
| 2 (SGD) | 1−β2 (N/A) | 24 | 0 | 0 |
| T (tensors) | init RMS | 9 | 0 | 0 |
| T (tensors) | init grad RMS | 9 | 0 | 0 |
| T (tensors) | per-step change RMS | 9 | 0 | 0 |
| all | | 345 | 18 | 0 |

## Raw DIFF cells

| network | table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| ProbeMaxPool | Table 1 | `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeMaxPool | Table 1 | `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeMaxPool | Table 1 | `head.2.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeMaxPool | Table 2 | `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeMaxPool | Table 2 | `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeMaxPool | Table 2 | `head.2.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUpsample | Table 1 | `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUpsample | Table 1 | `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUpsample | Table 1 | `head.2.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUpsample | Table 2 | `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUpsample | Table 2 | `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUpsample | Table 2 | `head.2.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUnfold | Table 1 | `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUnfold | Table 1 | `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUnfold | Table 1 | `head.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUnfold | Table 2 | `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUnfold | Table 2 | `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 |
| ProbeUnfold | Table 2 | `head.bias` | init σ | n^-1/2 | 1 | n^-1/2 |

## Full canonical cell tables

### ProbeMaxPool

#### ProbeMaxPool, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `stem.weight` | init σ | 1 | 1 | 1 | AGREE |
| `stem.weight` | μ | 1 | 1 | 1 | AGREE |
| `stem.weight` | η | 1 | 1 | 1 | AGREE |
| `stem.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.weight` | λ | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `stem.bias` | init σ | 1 | 1 | 1 | AGREE |
| `stem.bias` | μ | 1 | 1 | 1 | AGREE |
| `stem.bias` | η | 1 | 1 | 1 | AGREE |
| `stem.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.bias` | λ | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | λ | n | n | n | AGREE |
| `a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `a.bias` | μ | 1 | 1 | 1 | AGREE |
| `a.bias` | η | 1 | 1 | 1 | AGREE |
| `a.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.bias` | λ | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | λ | n | n | n | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `b.bias` | μ | 1 | 1 | 1 | AGREE |
| `b.bias` | η | 1 | 1 | 1 | AGREE |
| `b.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.bias` | λ | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `head.2.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `head.2.weight` | μ | 1 | 1 | 1 | AGREE |
| `head.2.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `head.2.weight` | ε | 1 | 1 | 1 | AGREE |
| `head.2.weight` | λ | n | n | n | AGREE |
| `head.2.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `head.2.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `head.2.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `head.2.bias` | μ | 1 | 1 | 1 | AGREE |
| `head.2.bias` | η | 1 | 1 | 1 | AGREE |
| `head.2.bias` | ε | 1 | 1 | 1 | AGREE |
| `head.2.bias` | λ | 1 | 1 | 1 | AGREE |
| `head.2.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `head.2.bias` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeMaxPool, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `stem.weight` | init σ | 1 | 1 | 1 | AGREE |
| `stem.weight` | μ | 1 | 1 | 1 | AGREE |
| `stem.weight` | η | n | n | n | AGREE |
| `stem.weight` | ε | N/A | N/A | N/A | AGREE |
| `stem.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `stem.bias` | init σ | 1 | 1 | 1 | AGREE |
| `stem.bias` | μ | 1 | 1 | 1 | AGREE |
| `stem.bias` | η | n | n | n | AGREE |
| `stem.bias` | ε | N/A | N/A | N/A | AGREE |
| `stem.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | 1 | 1 | 1 | AGREE |
| `a.weight` | ε | N/A | N/A | N/A | AGREE |
| `a.weight` | λ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `a.bias` | μ | 1 | 1 | 1 | AGREE |
| `a.bias` | η | n | n | n | AGREE |
| `a.bias` | ε | N/A | N/A | N/A | AGREE |
| `a.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `a.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | 1 | 1 | 1 | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `b.bias` | μ | 1 | 1 | 1 | AGREE |
| `b.bias` | η | n | n | n | AGREE |
| `b.bias` | ε | N/A | N/A | N/A | AGREE |
| `b.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `b.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `head.2.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `head.2.weight` | μ | 1 | 1 | 1 | AGREE |
| `head.2.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `head.2.weight` | ε | N/A | N/A | N/A | AGREE |
| `head.2.weight` | λ | n | n | n | AGREE |
| `head.2.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `head.2.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `head.2.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `head.2.bias` | μ | 1 | 1 | 1 | AGREE |
| `head.2.bias` | η | 1 | 1 | 1 | AGREE |
| `head.2.bias` | ε | N/A | N/A | N/A | AGREE |
| `head.2.bias` | λ | 1 | 1 | 1 | AGREE |
| `head.2.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `head.2.bias` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeMaxPool, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.stem(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.stem(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.stem(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `p = self.pool(h)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `p = self.pool(h)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `p = self.pool(h)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `self.b(p)` | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `self.b(p)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `self.b(p)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeUpsample

#### ProbeUpsample, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `stem.weight` | init σ | 1 | 1 | 1 | AGREE |
| `stem.weight` | μ | 1 | 1 | 1 | AGREE |
| `stem.weight` | η | 1 | 1 | 1 | AGREE |
| `stem.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.weight` | λ | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `stem.bias` | init σ | 1 | 1 | 1 | AGREE |
| `stem.bias` | μ | 1 | 1 | 1 | AGREE |
| `stem.bias` | η | 1 | 1 | 1 | AGREE |
| `stem.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.bias` | λ | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | λ | n | n | n | AGREE |
| `a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `a.bias` | μ | 1 | 1 | 1 | AGREE |
| `a.bias` | η | 1 | 1 | 1 | AGREE |
| `a.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.bias` | λ | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | λ | n | n | n | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `b.bias` | μ | 1 | 1 | 1 | AGREE |
| `b.bias` | η | 1 | 1 | 1 | AGREE |
| `b.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.bias` | λ | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `head.2.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `head.2.weight` | μ | 1 | 1 | 1 | AGREE |
| `head.2.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `head.2.weight` | ε | 1 | 1 | 1 | AGREE |
| `head.2.weight` | λ | n | n | n | AGREE |
| `head.2.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `head.2.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `head.2.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `head.2.bias` | μ | 1 | 1 | 1 | AGREE |
| `head.2.bias` | η | 1 | 1 | 1 | AGREE |
| `head.2.bias` | ε | 1 | 1 | 1 | AGREE |
| `head.2.bias` | λ | 1 | 1 | 1 | AGREE |
| `head.2.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `head.2.bias` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeUpsample, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `stem.weight` | init σ | 1 | 1 | 1 | AGREE |
| `stem.weight` | μ | 1 | 1 | 1 | AGREE |
| `stem.weight` | η | n | n | n | AGREE |
| `stem.weight` | ε | N/A | N/A | N/A | AGREE |
| `stem.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `stem.bias` | init σ | 1 | 1 | 1 | AGREE |
| `stem.bias` | μ | 1 | 1 | 1 | AGREE |
| `stem.bias` | η | n | n | n | AGREE |
| `stem.bias` | ε | N/A | N/A | N/A | AGREE |
| `stem.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | 1 | 1 | 1 | AGREE |
| `a.weight` | ε | N/A | N/A | N/A | AGREE |
| `a.weight` | λ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `a.bias` | μ | 1 | 1 | 1 | AGREE |
| `a.bias` | η | n | n | n | AGREE |
| `a.bias` | ε | N/A | N/A | N/A | AGREE |
| `a.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `a.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | 1 | 1 | 1 | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `b.bias` | μ | 1 | 1 | 1 | AGREE |
| `b.bias` | η | n | n | n | AGREE |
| `b.bias` | ε | N/A | N/A | N/A | AGREE |
| `b.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `b.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `head.2.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `head.2.weight` | μ | 1 | 1 | 1 | AGREE |
| `head.2.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `head.2.weight` | ε | N/A | N/A | N/A | AGREE |
| `head.2.weight` | λ | n | n | n | AGREE |
| `head.2.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `head.2.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `head.2.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `head.2.bias` | μ | 1 | 1 | 1 | AGREE |
| `head.2.bias` | η | 1 | 1 | 1 | AGREE |
| `head.2.bias` | ε | N/A | N/A | N/A | AGREE |
| `head.2.bias` | λ | 1 | 1 | 1 | AGREE |
| `head.2.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `head.2.bias` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeUpsample, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.stem(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.stem(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.stem(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `u = F.interpolate(h, scale_factor=2, mode="nearest")` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `u = F.interpolate(h, scale_factor=2, mode="nearest")` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `u = F.interpolate(h, scale_factor=2, mode="nearest")` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `self.b(u)` | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `self.b(u)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `self.b(u)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeUnfold

#### ProbeUnfold, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `stem.weight` | init σ | 1 | 1 | 1 | AGREE |
| `stem.weight` | μ | 1 | 1 | 1 | AGREE |
| `stem.weight` | η | 1 | 1 | 1 | AGREE |
| `stem.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.weight` | λ | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `stem.bias` | init σ | 1 | 1 | 1 | AGREE |
| `stem.bias` | μ | 1 | 1 | 1 | AGREE |
| `stem.bias` | η | 1 | 1 | 1 | AGREE |
| `stem.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.bias` | λ | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | λ | n | n | n | AGREE |
| `a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `a.bias` | μ | 1 | 1 | 1 | AGREE |
| `a.bias` | η | 1 | 1 | 1 | AGREE |
| `a.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.bias` | λ | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | λ | n | n | n | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `b.bias` | μ | 1 | 1 | 1 | AGREE |
| `b.bias` | η | 1 | 1 | 1 | AGREE |
| `b.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.bias` | λ | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `head.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `head.weight` | μ | 1 | 1 | 1 | AGREE |
| `head.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `head.weight` | ε | 1 | 1 | 1 | AGREE |
| `head.weight` | λ | n | n | n | AGREE |
| `head.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `head.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `head.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `head.bias` | μ | 1 | 1 | 1 | AGREE |
| `head.bias` | η | 1 | 1 | 1 | AGREE |
| `head.bias` | ε | 1 | 1 | 1 | AGREE |
| `head.bias` | λ | 1 | 1 | 1 | AGREE |
| `head.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `head.bias` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeUnfold, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `stem.weight` | init σ | 1 | 1 | 1 | AGREE |
| `stem.weight` | μ | 1 | 1 | 1 | AGREE |
| `stem.weight` | η | n | n | n | AGREE |
| `stem.weight` | ε | N/A | N/A | N/A | AGREE |
| `stem.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `stem.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `stem.bias` | init σ | 1 | 1 | 1 | AGREE |
| `stem.bias` | μ | 1 | 1 | 1 | AGREE |
| `stem.bias` | η | n | n | n | AGREE |
| `stem.bias` | ε | N/A | N/A | N/A | AGREE |
| `stem.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `stem.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `stem.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | 1 | 1 | 1 | AGREE |
| `a.weight` | ε | N/A | N/A | N/A | AGREE |
| `a.weight` | λ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `a.bias` | μ | 1 | 1 | 1 | AGREE |
| `a.bias` | η | n | n | n | AGREE |
| `a.bias` | ε | N/A | N/A | N/A | AGREE |
| `a.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `a.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | 1 | 1 | 1 | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `b.bias` | μ | 1 | 1 | 1 | AGREE |
| `b.bias` | η | n | n | n | AGREE |
| `b.bias` | ε | N/A | N/A | N/A | AGREE |
| `b.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `b.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `head.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `head.weight` | μ | 1 | 1 | 1 | AGREE |
| `head.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `head.weight` | ε | N/A | N/A | N/A | AGREE |
| `head.weight` | λ | n | n | n | AGREE |
| `head.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `head.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `head.bias` | init σ | n^-1/2 | 1 | n^-1/2 | DIFF |
| `head.bias` | μ | 1 | 1 | 1 | AGREE |
| `head.bias` | η | 1 | 1 | 1 | AGREE |
| `head.bias` | ε | N/A | N/A | N/A | AGREE |
| `head.bias` | λ | 1 | 1 | 1 | AGREE |
| `head.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `head.bias` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeUnfold, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.stem(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.stem(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.stem(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `u = self.patches(h).transpose(1, 2)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `u = self.patches(h).transpose(1, 2)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `u = self.patches(h).transpose(1, 2)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `self.b(u)` (before the mean over patches) | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `self.b(u)` (before the mean over patches) | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `self.b(u)` (before the mean over patches) | per-step change RMS | 1 | 1 | 1 | AGREE |

