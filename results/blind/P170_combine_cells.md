# P170-combine (activation-combining probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: four independent next-token probe networks, `ProbeConcat`,
`ProbeDropout`, `ProbeDetach` and `ProbeMix` (embedding `tok`, hidden layers, the combining operation, hidden `b`, untied
readout `out`), n → ∞ with vocabulary 256, 16 positions, batch 8, 4 candidates, dropout rate 0.1 and step count fixed.
Reference point n = 256. Every value is the scaling of a quantity relative to its tuned base value, written as a monomial
in n (`1` = no scaling, `N/A` = the quantity does not exist for that optimizer). Rows are the `named_parameters()` of each
network; Table T rows are the source's `[tN]` tags. No network has a constant-init or zero-init parameter.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source. The
  inverted-dropout factor 1/0.9 on kept entries and the sigmoid mixing weights are part of the source's forward pass, not
  parameter multipliers.
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball momentum coefficient, and 1 − β2 and ε
  as `N/A` (SGD has neither). `1` = fixed coefficient.
- **Optimizer assignment:** Table 1 is AdamW on every parameter and Table 2 heavy-ball SGD on every parameter, as the
  question assigns; all three answers used that assignment for every row (no scope deviation).
- **Table T:** exponents of n of the typical entry RMS of (a) the tagged tensor at init, (b) the loss gradient ∂ℓ/∂t at init,
  (c) its change per training step under the Table 1 (AdamW) rules. For a tensor produced by `detach()`, ∂ℓ/∂t is read as
  the cotangent of the node t, i.e. the derivative of ℓ with respect to t as an input of its consumers (convention C1
  below).

## Conversion rules

### 1. No reparametrisation was needed

All three answers already use μ = 1 for every parameter, introduce no residual-branch or other multiplier, report ε added
to √v̂ (each ties its ε exponents to the gradient-entry scale: n^-1 for the embedding and hidden matrices, 1 for the readout),
use decoupled decay with ηλ the per-step shrink (λ exponent = −η exponent in every row), and report exponents for the raw
source parameters. No cell was rescaled.

For reference, the identity that would apply had any answer put a multiplier c on a single matrix's output (none did):
with W̄ = c W, `W̄ x = c (W x)` exactly, the function and so the whole trajectory are identical; ∂ℓ/∂W = c ∂ℓ/∂W̄, Adam's
moments satisfy m_W = c m_W̄ and v_W = c² v_W̄, giving η_W = c^-1 η_W̄ and ε_W = c ε_W̄ (outside-root convention); for SGD
η_W = c^-2 η_W̄; decay maps with η_W λ_W = η_W̄ λ_W̄; init σ_W = c^-1 σ_W̄. Every other parameter's gradient, and so its
hyperparameters (ε included), is unchanged.

### 2. Convention C1: the loss gradient at a stopped-gradient tensor (`ProbeDetach` [t2])

`s = h.detach()` has `requires_grad = False`, so autograd stores no gradient for it and passes nothing back to `h`. The
derivative of ℓ with respect to s as the input of `c` is the cotangent Cᵀ ∂ℓ/∂y. R1's and R2's tables enter "no autograd
gradient" for this cell and both give, next to it, the cotangent's exponent −1 (R1: "If the requested derivative instead
treats s as an independent differentiable input to c, its cotangent is Cᵀ∂ℓ/∂y, with exponent −1"; R2: "Local sensitivity
to perturbing s is −1, with zero gradient transmitted through the stop"). R3 enters n^-1. Under the cotangent reading the
three coincide (n^-1, cell marked †); under the autograd reading, R1 and R2 say no gradient exists and R3 gives no entry of
that kind. All three agree that zero gradient reaches `h` through the stop, and that s's forward value and change equal h's.

### 3. Equivalent notations unified

Exponent p → monomial n^p (0 → `1`, 1 → `n`); `n^(-1/2)` → `n^-1/2`. Init `1` / exponent 0 on `tok.weight` (a random
N(0, 1) tensor) → `1` (order-one entries). "Both Adam coefficients have exponent 0", "all β1, β2 and heavy-ball momentum
coefficients have exponent 0", "momentum has exponent 0" and a printed `1` in the β columns → `1`. SGD ε given as "no ε",
"irrelevant" or `-` → `N/A`. SGD 1 − β2: the question's SGD has only one coefficient; no entry, or a printed `1` in such a
column, → `N/A`. A table entry "−1 fixed" (with an alternative step-dependent rate in prose or in the same cell) → the fixed
value, the alternative recorded as a qualification (‡ below).

No answer's parameterisation failed to map to the canonical gauge. Nothing was marked not convertible.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| D1 | `ProbeMix` Table T `[t2]` `weights = torch.sigmoid(self.g(x))`, init loss-gradient RMS (1 cell) | n^-1/2 | n^-1/2 | 1 | Substantive. R1 and R2 derive ∂ℓ/∂w_k = δᵀ W_out W_b v_k at one position, a centred random projection of size n^-1/2 at init because the readout is independent of W_b v_k, and both say it can become order one only after the readout has trained along W_b m (an order-n inner product with W_b v_k). R3 gives order one for this cell and gives no reason next to it; among its assumptions it reads the gradient of a mixing coefficient with the output gradient held fixed and independent of the noise of the vector it multiplies, and in training reads the two as completely aligned; it sets `g.weight`'s Adam ε (n^-1/2, as R1 and R2) at a gradient reading below that parameter's trained gradient. |

Resolved by convention (counted AGREE, marked †): `ProbeDetach` Table T `[t2]` `s = h.detach()`, init loss-gradient RMS
(Conversion rule 2). Raw entries: R1 "No autograd gradient" (cotangent −1 in prose), R2 "No autograd gradient; local
sensitivity −1", R3 n^-1.

Every other cell, including every init, multiplier, learning rate, ε, weight decay and β of both tables in all four
networks, agrees after notation unification. R1 and R2 agree with each other on every cell.

Qualified agreements (cells agree; the answers attach different remarks; not compared):

- ‡ `ProbeMix` Table 2 `g.weight` η n^-1, λ n. R1 and R2 both give this as the fixed rate that is maximal and stable once
  the gate gradient is order one, and both say it gives a first-step gate pre-activation change of only n^-1/2; an
  order-one first update would need η n^-1/2, λ n^1/2 on the initial steps and n^-1, n afterwards, and no single fixed
  monomial meets both, the switch step depending on the data (R2 writes both options in its table cell). R3 gives the
  fixed value with no alternative; among its assumptions it reads every step's gradients and changes from the second
  step on at the trained scale.
- ‡ `ProbeMix` Table 1 `g.weight` ε n^-1/2. R1 and R2 tie it to the gate's init gradient scale n^-1/2 and say it keeps
  AdamW's update order one both at init and once the gate gradient is order one; keeping ε comparable to the trained second
  moment instead would move its exponent to 0 (R1, R2), and a fixed ε (exponent 0) would suppress the first gate update (R1).
  R3 gives the same value and states that this ε sits below the trained gradient and so falls relative to it as n grows.
- `out.weight` (all networks) and `ProbeMix` `g.weight` init σ n^-1 differ from the PyTorch default (n^-1/2) in all three
  answers; R1 and R2 suggest uniform on ±16/n to match the default at n = 256.
- `ProbeDropout` [t2] per-step change: R1 and R2 say the change includes fresh-mask variation on the same input (R1: holding
  the mask fixed also gives exponent 0). R3 assumes a fresh, independent mask per entry and step, and reads the dropout
  backward with the mask independent of the output gradient, which it calls an approximation.
- Assumption lists. All three assume centred, independent init draws whose backward products through random matrices have
  CLT size, a readout independent of its input at init, and training updates aligned with the inputs that generated them,
  without systematic cancellation across batch, positions or momentum history. R1 and R2 add that the init logit residual is
  (uniform softmax − target), that optimizer states start at zero, and that a token absent from the loss gets no embedding
  gradient. R3 adds dense gradient support with uniform token ids; that the n^-1 readout init (and, in `ProbeMix`, the n^-1
  gate init) is maximal only while the weight's coherence with its input's change stays bounded away from zero; that a
  concatenation's training backward splits each slice's gradient as its readers' updates build it; and, for `ProbeMix`, that
  the weighted terms w_k v_k are pairwise orthogonal at init and that each term of a product's change has mean square within
  constant factors of the product of its factors' mean squares.

## AGREE counts

19 parameter rows per quantity in Tables 1 and 2 (`ProbeConcat` 5, `ProbeDropout` 4, `ProbeDetach` 5, `ProbeMix` 5); 11 tag
rows per quantity in Table T (3, 2, 3, 3). Every per-network count is full AGREE except `ProbeMix` Table T init grad RMS
(2 AGREE, 1 DIFF).

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| 1 (AdamW) | init σ | 19 | 0 | 0 |
| 1 (AdamW) | μ | 19 | 0 | 0 |
| 1 (AdamW) | η | 19 | 0 | 0 |
| 1 (AdamW) | ε (added to √v̂) | 19 | 0 | 0 |
| 1 (AdamW) | λ | 19 | 0 | 0 |
| 1 (AdamW) | 1−β1 | 19 | 0 | 0 |
| 1 (AdamW) | 1−β2 | 19 | 0 | 0 |
| 2 (SGD) | init σ | 19 | 0 | 0 |
| 2 (SGD) | μ | 19 | 0 | 0 |
| 2 (SGD) | η | 19 | 0 | 0 |
| 2 (SGD) | ε (N/A) | 19 | 0 | 0 |
| 2 (SGD) | λ | 19 | 0 | 0 |
| 2 (SGD) | 1−β (momentum) | 19 | 0 | 0 |
| 2 (SGD) | 1−β2 (N/A) | 19 | 0 | 0 |
| T (tensors) | init RMS | 11 | 0 | 0 |
| T (tensors) | init grad RMS | 10 (one by convention C1) | 1 | 0 |
| T (tensors) | per-step change RMS | 11 | 0 | 0 |
| all | | 298 | 1 | 0 |

## Raw DIFF cells

| network | table | parameter / tag | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| ProbeMix | T | `[t2]` `weights = torch.sigmoid(self.g(x))` | init grad RMS | n^-1/2 | n^-1/2 | 1 |

## Full canonical cell tables

† convention C1 (cotangent reading). ‡ qualified agreement (see above).

### ProbeConcat

#### ProbeConcat, Table 1 (AdamW)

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
| `c.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | μ | 1 | 1 | 1 | AGREE |
| `c.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | λ | n | n | n | AGREE |
| `c.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `c.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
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

#### ProbeConcat, Table 2 (SGD with heavy-ball momentum)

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
| `c.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | μ | 1 | 1 | 1 | AGREE |
| `c.weight` | η | 1 | 1 | 1 | AGREE |
| `c.weight` | ε | N/A | N/A | N/A | AGREE |
| `c.weight` | λ | 1 | 1 | 1 | AGREE |
| `c.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `c.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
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

#### ProbeConcat, Table T (tagged tensors, Table 1 rules)

| tag and expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `[t1]` `u = self.a(x)` | init RMS | 1 | 1 | 1 | AGREE |
| `[t1]` `u = self.a(x)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t1]` `u = self.a(x)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| `[t2]` `v = self.c(x)` | init RMS | 1 | 1 | 1 | AGREE |
| `[t2]` `v = self.c(x)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t2]` `v = self.c(x)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| `[t3]` `j = torch.cat([u, v], dim=-1)` | init RMS | 1 | 1 | 1 | AGREE |
| `[t3]` `j = torch.cat([u, v], dim=-1)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t3]` `j = torch.cat([u, v], dim=-1)` | per-step change RMS | 1 | 1 | 1 | AGREE |


### ProbeDropout

#### ProbeDropout, Table 1 (AdamW)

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

#### ProbeDropout, Table 2 (SGD with heavy-ball momentum)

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

#### ProbeDropout, Table T (tagged tensors, Table 1 rules)

| tag and expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `[t1]` `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| `[t1]` `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t1]` `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| `[t2]` `d = self.drop(h)` | init RMS | 1 | 1 | 1 | AGREE |
| `[t2]` `d = self.drop(h)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t2]` `d = self.drop(h)` | per-step change RMS | 1 | 1 | 1 | AGREE |


### ProbeDetach

#### ProbeDetach, Table 1 (AdamW)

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
| `c.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | μ | 1 | 1 | 1 | AGREE |
| `c.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | λ | n | n | n | AGREE |
| `c.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `c.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeDetach, Table 2 (SGD with heavy-ball momentum)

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
| `c.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | μ | 1 | 1 | 1 | AGREE |
| `c.weight` | η | 1 | 1 | 1 | AGREE |
| `c.weight` | ε | N/A | N/A | N/A | AGREE |
| `c.weight` | λ | 1 | 1 | 1 | AGREE |
| `c.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `c.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeDetach, Table T (tagged tensors, Table 1 rules)

| tag and expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `[t1]` `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| `[t1]` `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t1]` `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| `[t2]` `s = h.detach()` | init RMS | 1 | 1 | 1 | AGREE |
| `[t2]` `s = h.detach()` | init grad RMS | n^-1 † | n^-1 † | n^-1 † | AGREE |
| `[t2]` `s = h.detach()` | per-step change RMS | 1 | 1 | 1 | AGREE |
| `[t3]` `y = self.b(h) + self.c(s)` | init RMS | 1 | 1 | 1 | AGREE |
| `[t3]` `y = self.b(h) + self.c(s)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t3]` `y = self.b(h) + self.c(s)` | per-step change RMS | 1 | 1 | 1 | AGREE |


### ProbeMix

#### ProbeMix, Table 1 (AdamW)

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
| `g.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `g.weight` | μ | 1 | 1 | 1 | AGREE |
| `g.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `g.weight` | ε | n^-1/2 ‡ | n^-1/2 ‡ | n^-1/2 ‡ | AGREE |
| `g.weight` | λ | n | n | n | AGREE |
| `g.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `g.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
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

#### ProbeMix, Table 2 (SGD with heavy-ball momentum)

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
| `g.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `g.weight` | μ | 1 | 1 | 1 | AGREE |
| `g.weight` | η | n^-1 ‡ | n^-1 ‡ | n^-1 ‡ | AGREE |
| `g.weight` | ε | N/A | N/A | N/A | AGREE |
| `g.weight` | λ | n ‡ | n ‡ | n ‡ | AGREE |
| `g.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `g.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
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

#### ProbeMix, Table T (tagged tensors, Table 1 rules)

| tag and expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `[t1]` `values = self.v(x).view(B, T, CANDIDATES, -1)` | init RMS | 1 | 1 | 1 | AGREE |
| `[t1]` `values = self.v(x).view(B, T, CANDIDATES, -1)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t1]` `values = self.v(x).view(B, T, CANDIDATES, -1)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| `[t2]` `weights = torch.sigmoid(self.g(x))` | init RMS | 1 | 1 | 1 | AGREE |
| `[t2]` `weights = torch.sigmoid(self.g(x))` | init grad RMS | n^-1/2 | n^-1/2 | 1 | DIFF |
| `[t2]` `weights = torch.sigmoid(self.g(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| `[t3]` `m = mix(weights, values)` | init RMS | 1 | 1 | 1 | AGREE |
| `[t3]` `m = mix(weights, values)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| `[t3]` `m = mix(weights, values)` | per-step change RMS | 1 | 1 | 1 | AGREE |

