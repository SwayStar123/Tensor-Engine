# P170-attention (attention-core probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: three independent next-token probe networks, `ProbeAttention`
(written-out scores, softmax over all 16 keys, weighted sum), `ProbeCausal` (fused causal attention) and `ProbeWindow`
(fused attention, each query sees its last 4 keys), each with embedding `tok`, projections `q`, `k`, `v`, `o` (n × n, split
into n/32 heads of 32 channels) and untied readout `out`; n → ∞ with vocabulary 256, 16 positions, head dimension 32, score
scale 1/√32, batch 8 and step count fixed. Reference point n = 256. Every value is the scaling of a quantity relative to its
tuned base value, written as a monomial in n (`1` = no scaling, `N/A` = the quantity does not exist for that optimizer).
Rows are the `named_parameters()` of each network (the same six in all three: `tok.weight`, `q.weight`, `k.weight`,
`v.weight`, `o.weight`, `out.weight`); Table T rows are the source's `[tN]` tags.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source. The
  fixed score scale 1/√32 is part of the source's forward pass, not a parameter multiplier, and stays where it is.
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball momentum coefficient, and ε and 1 − β2
  as `N/A` (SGD has neither). `1` = fixed coefficient.
- **Table T:** exponents of n of the typical entry RMS of (a) the tagged tensor at init, (b) the loss gradient ∂ℓ/∂t at init,
  (c) its change per training step under the Table 1 (AdamW) rules.

## Conversion rules

### 1. No reparametrisation was needed

All three answers already use μ = 1 for every parameter, introduce no residual-branch or other multiplier, leave the score
scale 1/√32 in the forward pass, report ε added to √v̂ (each sets ε's exponent equal to its parameter's gradient exponent),
use decoupled decay with ηλ the per-step shrink (λ exponent = −η exponent in every row of all three), and report exponents
for the raw source parameters. No cell was rescaled. For reference only: had any answer put a multiplier c on a single
matrix W's output (none did), `(c W) x` with W̄ = c W is an exact reparametrisation (identical function and trajectory);
∂ℓ/∂W = c ∂ℓ/∂W̄, so σ_W = c^-1 σ_W̄, η_W = c^-1 η_W̄ (Adam) or c^-2 η_W̄ (SGD), ε_W = c ε_W̄ (outside-root convention),
η_W λ_W = η_W̄ λ_W̄, and every other parameter's gradient, hence its hyperparameters (ε included), is unchanged.

### 2. Equivalent notations unified

Exponent p → monomial n^p (0 → `1`, 1 → `n`, −1/2 → `n^-1/2`); printed monomials `n^(-1/2)` → `n^-1/2`. Init `1` / exponent
0 on `tok.weight` (a random N(0, 1) table) → `1` (order-one entries). "Both Adam coefficients have exponent 0", a β column
of exponent 0, "momentum has exponent 0", and a printed `1` in a 1 − β column → `1`. SGD ε given as "irrelevant" or `-` →
`N/A`. SGD 1 − β2: the question's SGD has a single coefficient; a printed `1` in such a column, or no entry, → `N/A`.

No answer's parameterisation failed to map to the canonical gauge. Nothing was marked not convertible.

## DIFF list (classified, not judged)

None. All 294 cells agree after notation unification (Table 1: 126, Table 2: 126, Table T: 42).

Qualifications stated next to the tables (not cells, not compared):

- All three change only `out.weight`'s init from the PyTorch default (σ n^-1 instead of n^-1/2). R1 and R3 give it as
  uniform on [−16/n, 16/n], matching the default at n = 256, and call n^-1 the largest generic init compatible with an
  order-one aligned (first-step) logit change, so that logits at init are Θ(n^-1/2). R2 adds that the n^-1 init is maximal
  only while the readout's coherence with its input's change stays bounded away from zero (assumed for generic base
  constants), and that where it vanishes a larger init would be stable.
- R1 and R3: the λ rule keeps the tuned per-step shrink ηλ and the ε rule keeps the tuned ε-to-√v̂ ratio; a decay tuned to
  zero stays zero, and by stability alone a weaker decay or an asymptotically smaller ε is also admissible. R3 adds that
  holding ε fixed instead would need a non-monomial lr correction, and gives one; its tables use the monomial rule. R3 also
  notes that with AdamW a smaller nonzero readout init can work if ε is small enough.
- R1 and R3 (exact zeros): in `ProbeCausal` and `ProbeWindow` the first query sees one key, so its [t1] loss gradient is
  exactly zero (its query can still move through the shared parameters); if every query only sees copies of one token,
  the `q.weight` and `k.weight` gradients vanish and no scaling gives them loss-driven updates; unused embedding rows get
  zero gradient. R1 adds that its `ProbeAttention` [t5] gradient is the ordinary derivative at `probs`, before the softmax
  Jacobian removes the row-constant part.
- R2: quantities along the growing head axis (scores, score changes, head shares) are read as averages (mean squares) over
  heads at the fixed head dimension; its per-entry softmax readings need every attention weight within fixed multiples of
  1/(visible keys), i.e. a score range bounded independently of n, and a non-cancelling gradient at the softmax output; it
  notes this need not survive training when the key count grows (it is fixed here).
- Assumption lists. All three assume centred, independent init, backward products through random init matrices of CLT
  size, training updates that stay aligned with the inputs that generated them (the fan-in factor), and no systematic
  cancellation across batch, positions or simultaneous updates. R1 and R3 add that Q, K, V projections are independent
  given the embeddings, that the init logit residual is (uniform − target) because the logits vanish as n^-1/2, that
  optimizer state starts at zero, and that a nonzero fraction of queries must have distinguishable visible keys with a
  signal that changes relative scores. R2 adds dense gradient support with uniform token ids, positively aligned gradient
  contributions from a parameter's uses within an example, and two-sided conditional moment bounds on the score
  contraction's factors.

## AGREE counts

6 parameter rows per network, 18 per quantity in Tables 1 and 2; Table T has 6 tags in `ProbeAttention` and 4 each in
`ProbeCausal` and `ProbeWindow`, 14 per quantity. Per network the counts are 6/6 (Tables 1, 2) and 6/6, 4/4, 4/4 (Table T)
for every quantity.

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| 1 (AdamW) | init σ | 18 | 0 | 0 |
| 1 (AdamW) | μ | 18 | 0 | 0 |
| 1 (AdamW) | η | 18 | 0 | 0 |
| 1 (AdamW) | ε (added to √v̂) | 18 | 0 | 0 |
| 1 (AdamW) | λ | 18 | 0 | 0 |
| 1 (AdamW) | 1−β1 | 18 | 0 | 0 |
| 1 (AdamW) | 1−β2 | 18 | 0 | 0 |
| 2 (SGD) | init σ | 18 | 0 | 0 |
| 2 (SGD) | μ | 18 | 0 | 0 |
| 2 (SGD) | η | 18 | 0 | 0 |
| 2 (SGD) | ε (N/A) | 18 | 0 | 0 |
| 2 (SGD) | λ | 18 | 0 | 0 |
| 2 (SGD) | 1−β (momentum) | 18 | 0 | 0 |
| 2 (SGD) | 1−β2 (N/A) | 18 | 0 | 0 |
| T (tensors) | init RMS | 14 | 0 | 0 |
| T (tensors) | init grad RMS | 14 | 0 | 0 |
| T (tensors) | per-step change RMS | 14 | 0 | 0 |
| all | | 294 | 0 | 0 |

## Raw DIFF cells

| network | table | parameter / tag | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| (none) | | | | | | |

## Full canonical cell tables

### ProbeAttention

#### ProbeAttention, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `q.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | μ | 1 | 1 | 1 | AGREE |
| `q.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | λ | n | n | n | AGREE |
| `q.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `k.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | μ | 1 | 1 | 1 | AGREE |
| `k.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | λ | n | n | n | AGREE |
| `k.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `v.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | μ | 1 | 1 | 1 | AGREE |
| `v.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | λ | n | n | n | AGREE |
| `v.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `o.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | μ | 1 | 1 | 1 | AGREE |
| `o.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | λ | n | n | n | AGREE |
| `o.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeAttention, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `q.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | μ | 1 | 1 | 1 | AGREE |
| `q.weight` | η | 1 | 1 | 1 | AGREE |
| `q.weight` | ε | N/A | N/A | N/A | AGREE |
| `q.weight` | λ | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `k.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | μ | 1 | 1 | 1 | AGREE |
| `k.weight` | η | 1 | 1 | 1 | AGREE |
| `k.weight` | ε | N/A | N/A | N/A | AGREE |
| `k.weight` | λ | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `v.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | μ | 1 | 1 | 1 | AGREE |
| `v.weight` | η | 1 | 1 | 1 | AGREE |
| `v.weight` | ε | N/A | N/A | N/A | AGREE |
| `v.weight` | λ | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `o.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | μ | 1 | 1 | 1 | AGREE |
| `o.weight` | η | 1 | 1 | 1 | AGREE |
| `o.weight` | ε | N/A | N/A | N/A | AGREE |
| `o.weight` | λ | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeAttention, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `q = self.split(self.q(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `q = self.split(self.q(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `q = self.split(self.q(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t4] | `scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD)` | init RMS | 1 | 1 | 1 | AGREE |
| [t4] | `scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] | `scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t5] | `probs = scores.softmax(dim=-1)` | init RMS | 1 | 1 | 1 | AGREE |
| [t5] | `probs = scores.softmax(dim=-1)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t5] | `probs = scores.softmax(dim=-1)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t6] | `y = probs @ v` | init RMS | 1 | 1 | 1 | AGREE |
| [t6] | `y = probs @ v` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t6] | `y = probs @ v` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeCausal

#### ProbeCausal, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `q.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | μ | 1 | 1 | 1 | AGREE |
| `q.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | λ | n | n | n | AGREE |
| `q.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `k.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | μ | 1 | 1 | 1 | AGREE |
| `k.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | λ | n | n | n | AGREE |
| `k.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `v.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | μ | 1 | 1 | 1 | AGREE |
| `v.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | λ | n | n | n | AGREE |
| `v.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `o.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | μ | 1 | 1 | 1 | AGREE |
| `o.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | λ | n | n | n | AGREE |
| `o.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeCausal, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `q.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | μ | 1 | 1 | 1 | AGREE |
| `q.weight` | η | 1 | 1 | 1 | AGREE |
| `q.weight` | ε | N/A | N/A | N/A | AGREE |
| `q.weight` | λ | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `k.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | μ | 1 | 1 | 1 | AGREE |
| `k.weight` | η | 1 | 1 | 1 | AGREE |
| `k.weight` | ε | N/A | N/A | N/A | AGREE |
| `k.weight` | λ | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `v.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | μ | 1 | 1 | 1 | AGREE |
| `v.weight` | η | 1 | 1 | 1 | AGREE |
| `v.weight` | ε | N/A | N/A | N/A | AGREE |
| `v.weight` | λ | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `o.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | μ | 1 | 1 | 1 | AGREE |
| `o.weight` | η | 1 | 1 | 1 | AGREE |
| `o.weight` | ε | N/A | N/A | N/A | AGREE |
| `o.weight` | λ | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeCausal, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `q = self.split(self.q(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `q = self.split(self.q(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `q = self.split(self.q(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t4] | `y = F.scaled_dot_product_attention(q, k, v, is_causal=True)` | init RMS | 1 | 1 | 1 | AGREE |
| [t4] | `y = F.scaled_dot_product_attention(q, k, v, is_causal=True)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] | `y = F.scaled_dot_product_attention(q, k, v, is_causal=True)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeWindow

#### ProbeWindow, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `q.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | μ | 1 | 1 | 1 | AGREE |
| `q.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | λ | n | n | n | AGREE |
| `q.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `k.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | μ | 1 | 1 | 1 | AGREE |
| `k.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | λ | n | n | n | AGREE |
| `k.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `v.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | μ | 1 | 1 | 1 | AGREE |
| `v.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | λ | n | n | n | AGREE |
| `v.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `o.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | μ | 1 | 1 | 1 | AGREE |
| `o.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | λ | n | n | n | AGREE |
| `o.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeWindow, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `q.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | μ | 1 | 1 | 1 | AGREE |
| `q.weight` | η | 1 | 1 | 1 | AGREE |
| `q.weight` | ε | N/A | N/A | N/A | AGREE |
| `q.weight` | λ | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `k.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | μ | 1 | 1 | 1 | AGREE |
| `k.weight` | η | 1 | 1 | 1 | AGREE |
| `k.weight` | ε | N/A | N/A | N/A | AGREE |
| `k.weight` | λ | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `v.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | μ | 1 | 1 | 1 | AGREE |
| `v.weight` | η | 1 | 1 | 1 | AGREE |
| `v.weight` | ε | N/A | N/A | N/A | AGREE |
| `v.weight` | λ | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `o.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | μ | 1 | 1 | 1 | AGREE |
| `o.weight` | η | 1 | 1 | 1 | AGREE |
| `o.weight` | ε | N/A | N/A | N/A | AGREE |
| `o.weight` | λ | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeWindow, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `q = self.split(self.q(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `q = self.split(self.q(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `q = self.split(self.q(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `k = self.split(self.k(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `v = self.split(self.v(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t4] | `y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible)` | init RMS | 1 | 1 | 1 | AGREE |
| [t4] | `y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] | `y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible)` | per-step change RMS | 1 | 1 | 1 | AGREE |
