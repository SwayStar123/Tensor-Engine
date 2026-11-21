# P170-sequence (causal sequence-mixer probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: three independent next-token probe networks, `ProbeScan` (prefix sum
over positions), `ProbeShortConv` (causal depthwise convolution with 4 learned taps per channel) and `ProbeDelta`
(delta-rule recurrence over n/32 heads of dimension 32), each with embedding `tok`, hidden n-by-n maps, the mixer, a
hidden n-by-n map and an untied readout `out`; n → ∞ with vocabulary 256, 16 positions, 8 sequences per step, 4 taps,
head dimension 32 and step count fixed. Reference point n = 256. Every value is the scaling of a quantity relative to its
tuned base value, written as a monomial in n (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic constant
init of order one, `N/A` = the quantity does not exist for that optimizer). Rows are the `named_parameters()` of each
network; Table T rows are the source's `[tN]` tags.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source
  (the L2 normalisations, the sigmoid and the recurrence keep their source form; no answer adds a constant to them).
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball momentum coefficient, and 1 − β2 and ε
  as `N/A` (SGD has neither). `1` = fixed coefficient.
- **Optimizer assignment:** the question puts every parameter on AdamW in Table 1 and on heavy-ball SGD in Table 2; every
  answer follows that assignment (no scope deviation).
- **Table T:** exponents of n of the typical entry RMS of (a) the tagged tensor at init, (b) the loss gradient ∂ℓ/∂t at init,
  (c) its change per training step under the Table 1 (AdamW) rules.

## Conversion rules

### 1. No reparametrisation was needed

All three answers already use μ = 1 for every parameter, introduce no residual-branch or other multiplier, report ε added
to √v̂, use decoupled decay with ηλ the per-step shrink (in all three every λ exponent is minus the η exponent), and
report exponents for the raw source parameters. No cell was rescaled, so no equivalence argument is load-bearing here.

For the referee's reference, the identity that would apply had any answer put a constant c on a single matrix's output
(none did): with `y = c W x` and the canonical matrix W̄ = c W, the function and hence the whole trajectory are identical;
∂ℓ/∂W = c ∂ℓ/∂W̄, so Adam's moments satisfy m_W = c m_W̄, v_W = c² v_W̄, giving η_W = c^-1 η_W̄ and ε_W = c ε_W̄
(outside-root convention); for SGD ΔW̄ = −c² η_W G_W̄, so η_W = c^-2 η_W̄; decay maps with η_W λ_W = η_W̄ λ_W̄; init
σ_W = c^-1 σ_W̄. Every other parameter's gradient, and so its hyperparameters (ε included), is unchanged.

### 2. Equivalent notations unified

Exponent p → monomial n^p (0 → `1`, 1 → `n`); `n^(-1/2)` → `n^-1/2`. Init exponent 0, or a printed `1`, on a random tensor
(`tok.weight`, N(0, 1); `taps`, N(0, 1/4)) → `1` (order-one entries); no parameter in these networks has a constant init.
"Both β1 and β2 have exponent 0", "the momentum coefficient has exponent 0" and a printed `1` in a β column → `1`. SGD ε
given as "there is no ε", "irrelevant" or `-` → `N/A`. SGD 1 − β2: the question's SGD has a single coefficient; a printed
`1` in such a column, or no entry, → `N/A`.

No answer's parameterisation failed to map to the canonical gauge. Nothing was marked not convertible.

## DIFF list (classified, not judged)

None. All 251 cells agree after notation unification (Table 1: 112, Table 2: 112, Table T: 27).

Qualifications stated next to the tables (not cells, not compared):

- `out.weight` init: all three give σ ∝ n^-1 in place of the default ±1/√n bound. R1 and R2 realise it as uniform on
  ±16/n (equal to the default at n = 256) and call n^-1 the largest stable readout init with maximal first-step hidden
  updates; R3 gives the exponent only.
- ε and λ rules: R1 and R2 say ε is chosen to keep the tuned ε-to-gradient ratio and λ to keep the tuned per-step shrink
  ηλ; for any other ε schedule the step-size condition becomes η ≍ d (1 + ε / s_G) (d the required entry step, s_G the
  gradient scale), not a single power in general; a decay tuned to zero stays zero. Their tables use the monomial rule.
- R2: a smaller nonzero readout init can also learn under Adam with small ε, but the upstream gradient scale then changes
  once the readout learns, so no single ε power keeps a fixed relative ε in both phases. Positive rescalings of the
  `q`/`k` projections give equivalent rules while the normalisation floor is inactive; its table keeps the source scale.
- R1: the per-step change exponents are for training inputs that overlap the update, not guaranteed for an unrelated
  held-out input.
- Assumption lists. All three assume centred, independent init matrices whose backward products have CLT size, and
  training updates that stay aligned with the inputs that generated them, without systematic cancellation across the
  sequences, positions or momentum history; all three read the fixed-size per-head operations (normalisation Jacobians,
  sigmoid derivative, recurrence over 16 positions) as introducing no power of n. R1 and R2 add that the init logit
  residual is the fixed uniform-softmax residual because the logits vanish as n^-1/2, that optimizer state starts at zero,
  that q/k updates keep a generic tangential component (R1) and that raw head norms are order one with the normalisation
  floor inactive (R2). R3 adds dense gradient support with uniform token ids; that the n^-1 readout init is maximal only
  while the readout's coherence with its input's change stays bounded away from zero (assumed for generic base
  constants); and, for `ProbeDelta`, that q, k, v and the write strength are independent at each position with isotropic
  keys, that the recurrence's change per step is taken to first order in its inputs' changes, that the write and erasure
  paths of the key and write-strength gradients do not cancel, that every normalised row's second moment stays at least
  the normalisation's ε, that the gradient at the normalisation is not radial, and that the state's memory is bounded by
  the sequence length and an erasure horizon of order the head dimension.

## AGREE counts

16 parameter rows per quantity in Tables 1 and 2 (`ProbeScan` 4, `ProbeShortConv` 5, `ProbeDelta` 7); 9 tag rows per
quantity in Table T (`ProbeScan` 2, `ProbeShortConv` 2, `ProbeDelta` 5). Per network the counts are 4/4, 5/5, 7/7 (Tables
1, 2) and 2/2, 2/2, 5/5 (Table T) for every quantity.

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| 1 (AdamW) | init σ | 16 | 0 | 0 |
| 1 (AdamW) | μ | 16 | 0 | 0 |
| 1 (AdamW) | η | 16 | 0 | 0 |
| 1 (AdamW) | ε (added to √v̂) | 16 | 0 | 0 |
| 1 (AdamW) | λ | 16 | 0 | 0 |
| 1 (AdamW) | 1−β1 | 16 | 0 | 0 |
| 1 (AdamW) | 1−β2 | 16 | 0 | 0 |
| 2 (SGD) | init σ | 16 | 0 | 0 |
| 2 (SGD) | μ | 16 | 0 | 0 |
| 2 (SGD) | η | 16 | 0 | 0 |
| 2 (SGD) | ε (N/A) | 16 | 0 | 0 |
| 2 (SGD) | λ | 16 | 0 | 0 |
| 2 (SGD) | 1−β (momentum) | 16 | 0 | 0 |
| 2 (SGD) | 1−β2 (N/A) | 16 | 0 | 0 |
| T (tensors) | init RMS | 9 | 0 | 0 |
| T (tensors) | init grad RMS | 9 | 0 | 0 |
| T (tensors) | per-step change RMS | 9 | 0 | 0 |
| all | | 251 | 0 | 0 |

## Raw DIFF cells

| network | table | parameter / tag | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| (none) | | | | | | |

## Full canonical cell tables

### ProbeScan

#### ProbeScan, Table 1 (AdamW)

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

#### ProbeScan, Table 2 (SGD with heavy-ball momentum)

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

#### ProbeScan, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `c = torch.cumsum(h, dim=1)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `c = torch.cumsum(h, dim=1)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `c = torch.cumsum(h, dim=1)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeShortConv

#### ProbeShortConv, Table 1 (AdamW)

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
| `taps` | init σ | 1 | 1 | 1 | AGREE |
| `taps` | μ | 1 | 1 | 1 | AGREE |
| `taps` | η | 1 | 1 | 1 | AGREE |
| `taps` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `taps` | λ | 1 | 1 | 1 | AGREE |
| `taps` | 1−β1 | 1 | 1 | 1 | AGREE |
| `taps` | 1−β2 | 1 | 1 | 1 | AGREE |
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

#### ProbeShortConv, Table 2 (SGD with heavy-ball momentum)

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
| `taps` | init σ | 1 | 1 | 1 | AGREE |
| `taps` | μ | 1 | 1 | 1 | AGREE |
| `taps` | η | n | n | n | AGREE |
| `taps` | ε | N/A | N/A | N/A | AGREE |
| `taps` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `taps` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `taps` | 1−β2 | N/A | N/A | N/A | AGREE |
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

#### ProbeShortConv, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `c = short_conv(h, self.taps)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `c = short_conv(h, self.taps)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `c = short_conv(h, self.taps)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeDelta

#### ProbeDelta, Table 1 (AdamW)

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
| `beta.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `beta.weight` | μ | 1 | 1 | 1 | AGREE |
| `beta.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `beta.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `beta.weight` | λ | n | n | n | AGREE |
| `beta.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `beta.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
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

#### ProbeDelta, Table 2 (SGD with heavy-ball momentum)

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
| `beta.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `beta.weight` | μ | 1 | 1 | 1 | AGREE |
| `beta.weight` | η | 1 | 1 | 1 | AGREE |
| `beta.weight` | ε | N/A | N/A | N/A | AGREE |
| `beta.weight` | λ | 1 | 1 | 1 | AGREE |
| `beta.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `beta.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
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

#### ProbeDelta, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `q = F.normalize(self.q(x).view(shape), dim=-1)` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `q = F.normalize(self.q(x).view(shape), dim=-1)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `q = F.normalize(self.q(x).view(shape), dim=-1)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `k = F.normalize(self.k(x).view(shape), dim=-1)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `k = F.normalize(self.k(x).view(shape), dim=-1)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `k = F.normalize(self.k(x).view(shape), dim=-1)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `v = self.v(x).view(shape)` | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `v = self.v(x).view(shape)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `v = self.v(x).view(shape)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t4] | `beta = torch.sigmoid(self.beta(x))` | init RMS | 1 | 1 | 1 | AGREE |
| [t4] | `beta = torch.sigmoid(self.beta(x))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] | `beta = torch.sigmoid(self.beta(x))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t5] | `o = delta_rule(q, k, v, beta=beta)` | init RMS | 1 | 1 | 1 | AGREE |
| [t5] | `o = delta_rule(q, k, v, beta=beta)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t5] | `o = delta_rule(q, k, v, beta=beta)` | per-step change RMS | 1 | 1 | 1 | AGREE |
