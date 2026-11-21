# P170-pooling (position-reduction probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: two independent probe networks, `ProbePositionMean` (embedding `tok`,
hidden `a`, mean over the 16 positions, hidden `b`, untied readout `out`) and `ProbePool` (embedding `tok`, hidden `v`
and `z`, per-channel softmax pooling over blocks of 4 positions with learned positional bias `pos_bias` (4 × n, init 0),
hidden `b`, untied readout `out`), n → ∞ with vocabulary 256, 16 positions, block size 4, batch 8 and step count fixed.
Reference point n = 256. Every value is the scaling of a quantity relative to its tuned base value, written as a monomial
in n (`1` = no scaling, `0` = zero init, `N/A` = the quantity does not exist for that optimizer). Rows are the
`named_parameters()` of each network; Table T rows are the source's `[tN]` tags.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source
  (the 1/16 of the mean and the softmax weights of the pool are part of the source's forward pass, not parameter
  multipliers).
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball momentum coefficient, and 1 − β2 and
  ε as `N/A` (SGD has neither). `1` = fixed coefficient.
- **Table T:** exponents of n of the typical entry RMS of (a) the tagged tensor at init, (b) the loss gradient ∂ℓ/∂t at
  init, (c) its change per training step under the Table 1 (AdamW) rules.

## Conversion rules

### 1. No reparametrisation was needed

All three answers already use μ = 1 for every parameter, introduce no residual-branch or other multiplier, report ε added
to √v̂, use decoupled decay with ηλ the per-step shrink, and report exponents for the raw source parameters. No cell was
rescaled, so no equivalence map (and no induced change to any other parameter's hyperparameters or to Adam's ε) applies.

The `out.weight` init change is an init statement, not a multiplier: one answer multiplies the PyTorch default (uniform
±1/√n, std 1/√(3n)) by √(256/n), another draws uniform on ±16/n; both give std 16/(√3 n), equal to the default at n = 256,
exponent −1. The third gives n^-1 directly. No conversion.

### 2. Equivalent notations unified

Exponent p → monomial n^p (0 → `1`, 1 → `n`); `n^(-1/2)` → `n^-1/2`. Init `0` exponent, or a printed `1`, on a random
tensor (`tok.weight`, N(0, 1) default) → `1` (order-one entries). `pos_bias` init "exactly zero" or a printed `0` → `0`.
"The betas / Adam coefficients have exponent 0", "fixed momentum, exponent 0" and a printed `1` in a β column → `1`. SGD ε
given as "no ε", "irrelevant", `—` or `-` → `N/A`. SGD 1 − β2: the question's SGD has a single coefficient; a printed `1`
in such a column, or no entry, → `N/A`.

No answer's parameterisation failed to map to the canonical gauge. Nothing was marked not convertible.

## DIFF list (classified, not judged)

None. All 155 cells agree after notation unification (Table 1: 70, Table 2: 70, Table T: 15).

Qualifications stated next to the tables (not cells, not compared):

- R1 and R2: the ε rule keeps the tuned ε-to-gradient ratio (ε tracks the gradient scale); both add that holding ε fixed
  instead would need a non-monomial lr correction, and give one (R1: η ∝ D(1 + ε/G), D the needed step, G the gradient
  scale; R2: a crossover ratio with a typical rescaled √v̂). Their tables use the monomial rule.
- R1 and R2: the λ rule keeps the tuned per-step shrink ηλ; a decay tuned to zero stays zero.
- R1 and R2: degeneracies of the pool. If every block holds four copies of one token, v_j = p, so `z.weight` and
  `pos_bias` get zero loss gradient and no scaling gives them a loss-driven update; a common shift of a channel's block
  scores is an exact softmax symmetry. R2 adds that the `pos_bias` gradient sums to zero over its four positions in each
  channel, and that position symmetries can cancel the aggregate bias gradient even in heterogeneous blocks. Unused
  embedding rows have zero gradient (R1, R2).
- Assumption lists. All three assume centred, independent init matrices whose backward products have CLT size, and
  training updates that keep a non-vanishing projection on the inputs that generated them, without systematic
  cancellation across the batch, positions, branches or momentum history. R1 and R2 add that the init logit residual is
  (uniform − target) because the logits vanish as n^-1/2, that the value and score projections are independent given
  the embeddings at init, that positions may be correlated (repeated tokens share a row), and that optimizer state starts
  at zero. R3 adds: dense gradient support with uniformly distributed token ids; for the mean, positions pairwise
  orthogonal in uncentred second moment at init under a sign-symmetric input; for the pool, softmax weights spread over
  the block (score range O(1), as at init) and each term of a product's change of the size of its factors' product; sums
  of backward contributions neither cancelling nor adding coherently beyond a constant; a normalised update's action on
  its tested input not cancelling; and the n^-1 readout init being maximal only while the readout's coherence with its
  input's change stays bounded away from zero (assumed for generic base constants).

## AGREE counts

10 parameter rows per quantity in Tables 1 and 2 (`ProbePositionMean` 4, `ProbePool` 6); 5 tag rows per quantity in
Table T (`ProbePositionMean` 2, `ProbePool` 3). Per network the counts are 4/4 and 6/6 (Tables 1, 2) and 2/2 and 3/3
(Table T) for every quantity.

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| 1 (AdamW) | init σ | 10 | 0 | 0 |
| 1 (AdamW) | μ | 10 | 0 | 0 |
| 1 (AdamW) | η | 10 | 0 | 0 |
| 1 (AdamW) | ε (added to √v̂) | 10 | 0 | 0 |
| 1 (AdamW) | λ | 10 | 0 | 0 |
| 1 (AdamW) | 1−β1 | 10 | 0 | 0 |
| 1 (AdamW) | 1−β2 | 10 | 0 | 0 |
| 2 (SGD) | init σ | 10 | 0 | 0 |
| 2 (SGD) | μ | 10 | 0 | 0 |
| 2 (SGD) | η | 10 | 0 | 0 |
| 2 (SGD) | ε (N/A) | 10 | 0 | 0 |
| 2 (SGD) | λ | 10 | 0 | 0 |
| 2 (SGD) | 1−β (momentum) | 10 | 0 | 0 |
| 2 (SGD) | 1−β2 (N/A) | 10 | 0 | 0 |
| T (tensors) | init RMS | 5 | 0 | 0 |
| T (tensors) | init grad RMS | 5 | 0 | 0 |
| T (tensors) | per-step change RMS | 5 | 0 | 0 |
| all | | 155 | 0 | 0 |

## Raw DIFF cells

| network | table | parameter / tag | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| (none) | | | | | | |

## Full canonical cell tables

### ProbePositionMean

#### ProbePositionMean, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | λ | n | n | n | AGREE |
| `a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | λ | n | n | n | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbePositionMean, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | 1 | 1 | 1 | AGREE |
| `a.weight` | ε | N/A | N/A | N/A | AGREE |
| `a.weight` | λ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | 1 | 1 | 1 | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbePositionMean, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `p = h.mean(dim=1)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `p = h.mean(dim=1)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `p = h.mean(dim=1)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbePool

#### ProbePool, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `v.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | μ | 1 | 1 | 1 | AGREE |
| `v.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | λ | n | n | n | AGREE |
| `v.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `z.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `z.weight` | μ | 1 | 1 | 1 | AGREE |
| `z.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `z.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `z.weight` | λ | n | n | n | AGREE |
| `z.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `z.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `pos_bias` | init σ | 0 | 0 | 0 | AGREE |
| `pos_bias` | μ | 1 | 1 | 1 | AGREE |
| `pos_bias` | η | 1 | 1 | 1 | AGREE |
| `pos_bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `pos_bias` | λ | 1 | 1 | 1 | AGREE |
| `pos_bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `pos_bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | λ | n | n | n | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbePool, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `v.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | μ | 1 | 1 | 1 | AGREE |
| `v.weight` | η | 1 | 1 | 1 | AGREE |
| `v.weight` | ε | N/A | N/A | N/A | AGREE |
| `v.weight` | λ | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `z.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `z.weight` | μ | 1 | 1 | 1 | AGREE |
| `z.weight` | η | 1 | 1 | 1 | AGREE |
| `z.weight` | ε | N/A | N/A | N/A | AGREE |
| `z.weight` | λ | 1 | 1 | 1 | AGREE |
| `z.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `z.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `pos_bias` | init σ | 0 | 0 | 0 | AGREE |
| `pos_bias` | μ | 1 | 1 | 1 | AGREE |
| `pos_bias` | η | n | n | n | AGREE |
| `pos_bias` | ε | N/A | N/A | N/A | AGREE |
| `pos_bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `pos_bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `pos_bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | 1 | 1 | 1 | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbePool, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `v = self.v(x)` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `v = self.v(x)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `v = self.v(x)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `z = self.z(x)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `z = self.z(x)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `z = self.z(x)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `p = pool(v, z, RATIO, bias=self.pos_bias)` | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `p = pool(v, z, RATIO, bias=self.pos_bias)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `p = pool(v, z, RATIO, bias=self.pos_bias)` | per-step change RMS | 1 | 1 | 1 | AGREE |
