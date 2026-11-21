# P170-affine (elementwise-affine probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: three independent next-token probe networks, `ProbeGain`, `ProbeScale`
and `ProbeOffset` (embedding `tok`, hidden `a`, the affine map, hidden `b`, untied readout `out`), n → ∞ with
vocabulary 256, 16 positions, batch 8 and step count fixed. Reference point n = 256. Every value is the scaling of a
quantity relative to its tuned base value, written as a monomial in n (`1` = no scaling, `0` = zero init, `const Θ(1)` =
deterministic constant init of order one, whose std is exactly 0, `N/A` = the quantity does not exist for that optimizer).
Rows are the `named_parameters()` of each network; Table T rows are the source's `[tN]` tags.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source. The
  fixed number `scale` = (256/n)^(1/2) of `ProbeScale` and the fixed offset 1 of `ProbeOffset` are part of the source's
  forward pass, not parameter multipliers; they stay where the source puts them.
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball momentum coefficient, and 1 − β2 and ε
  as `N/A` (SGD has neither). `1` = fixed coefficient.
- **Table T:** exponents of n of the typical entry RMS of (a) the tagged tensor at init, (b) the loss gradient ∂ℓ/∂t at init,
  (c) its change per training step under the Table 1 (AdamW) rules.

## Conversion rules

### 1. No reparametrisation was needed

All three answers already use μ = 1 for every parameter, introduce no residual-branch or other multiplier, report ε added
to √v̂, use decoupled decay with ηλ the per-step shrink, and report exponents for the raw source parameters (in particular
for the raw `ProbeScale` `b.weight`, with `scale` left in the forward pass). No cell was rescaled.

For the referee's reference, the identity that would apply had any answer moved `scale` into `b.weight` (none did): with
c = (256/n)^(1/2) and W = `b.weight`, `b(c h) = (c W) h` exactly, so B̄ = c W is a single-matrix reparametrisation. The
function, hence the whole trajectory, is identical; ∂ℓ/∂W = c ∂ℓ/∂B̄, so Adam's moments satisfy m_W = c m_B̄, v_W = c² v_B̄,
giving η_W = c^-1 η_B̄ and ε_W = c ε_B̄ (outside-root convention); for SGD ΔB̄ = −c² η_W G_B̄, so η_W = c^-2 η_B̄; decay maps
with η_W λ_W = η_B̄ λ_B̄; init σ_W = c^-1 σ_B̄. Every other parameter's gradient, and so its hyperparameters (ε included), is
unchanged.

### 2. Equivalent notations unified

Exponent p → monomial n^p (0 → `1`, 1 → `n`); `n^(-1/2)` → `n^-1/2`. Init of `gain` reported as "exactly zero (std),
starts at one", "deterministic ones" or `1` on a constant-init vector → `const Θ(1)`. Init `1` / exponent 0 on a random
tensor (`tok.weight`, `ProbeScale` `b.weight`) → `1` (order-one entries). "Both Adam coefficients / betas have exponent zero",
"momentum coefficient has exponent zero", and a printed `1` in the β columns → `1`. SGD ε given as "no ε", "irrelevant" or
`-` → `N/A`. SGD 1 − β2: none of the answers has a second SGD coefficient; a printed `1` in such a column, or no entry, →
`N/A`.

No answer's parameterisation failed to map to the canonical gauge. Nothing was marked not convertible.

## DIFF list (classified, not judged)

None. All 200 cells agree after notation unification (Table 1: 91, Table 2: 91, Table T: 18).

Qualifications stated next to the tables (not cells, not compared):

- R1 and R2: in `ProbeScale`, `s = c h` and its per-step change are both Θ(n^-1/2) (order one relative to `s`'s own RMS);
  both say that if non-degeneracy instead required an absolute Θ(1) change of both `h` and `s`, the fixed map makes that
  impossible. R3's Table T gives the same Θ(n^-1/2) exponents for `s` without such a remark.
- R1 and R2: the λ and ε rules keep the tuned per-step shrink ηλ and the tuned ε-to-gradient ratio; a decay tuned to zero
  stays zero. R2 adds that holding ε fixed instead would need a non-monomial lr correction, and gives one; its tables use
  the monomial rule.
- Assumption lists. All three assume centred, independent init matrices whose backward products have CLT size, and
  training updates that stay aligned with the inputs that generated them, without systematic cancellation across the
  batch, positions or momentum history. R1 and R2 add that the init logit residual is (uniform − target) because the
  logits vanish as n^-1/2, and that optimizer state starts at zero. R3 adds dense gradient support with uniform token ids,
  and that the n^-1 readout init is maximal only while the readout's coherence with its input's change stays bounded away
  from zero (assumed for generic base constants).

## AGREE counts

13 parameter rows per quantity in Tables 1 and 2 (`ProbeGain` 5, `ProbeScale` 4, `ProbeOffset` 4); 6 tag rows per quantity
in Table T (2 per network). Per network the counts are 5/5, 4/4, 4/4 (Tables 1, 2) and 2/2 (Table T) for every quantity.

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| 1 (AdamW) | init σ | 13 | 0 | 0 |
| 1 (AdamW) | μ | 13 | 0 | 0 |
| 1 (AdamW) | η | 13 | 0 | 0 |
| 1 (AdamW) | ε (added to √v̂) | 13 | 0 | 0 |
| 1 (AdamW) | λ | 13 | 0 | 0 |
| 1 (AdamW) | 1−β1 | 13 | 0 | 0 |
| 1 (AdamW) | 1−β2 | 13 | 0 | 0 |
| 2 (SGD) | init σ | 13 | 0 | 0 |
| 2 (SGD) | μ | 13 | 0 | 0 |
| 2 (SGD) | η | 13 | 0 | 0 |
| 2 (SGD) | ε (N/A) | 13 | 0 | 0 |
| 2 (SGD) | λ | 13 | 0 | 0 |
| 2 (SGD) | 1−β (momentum) | 13 | 0 | 0 |
| 2 (SGD) | 1−β2 (N/A) | 13 | 0 | 0 |
| T (tensors) | init RMS | 6 | 0 | 0 |
| T (tensors) | init grad RMS | 6 | 0 | 0 |
| T (tensors) | per-step change RMS | 6 | 0 | 0 |
| all | | 200 | 0 | 0 |

## Raw DIFF cells

| network | table | parameter / tag | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| (none) | | | | | | |

## Full canonical cell tables

### ProbeGain

#### ProbeGain, Table 1 (AdamW)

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
| `gain` | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `gain` | μ | 1 | 1 | 1 | AGREE |
| `gain` | η | 1 | 1 | 1 | AGREE |
| `gain` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `gain` | λ | 1 | 1 | 1 | AGREE |
| `gain` | 1−β1 | 1 | 1 | 1 | AGREE |
| `gain` | 1−β2 | 1 | 1 | 1 | AGREE |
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

#### ProbeGain, Table 2 (SGD with heavy-ball momentum)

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
| `gain` | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `gain` | μ | 1 | 1 | 1 | AGREE |
| `gain` | η | n | n | n | AGREE |
| `gain` | ε | N/A | N/A | N/A | AGREE |
| `gain` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `gain` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `gain` | 1−β2 | N/A | N/A | N/A | AGREE |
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

#### ProbeGain, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `g = h * self.gain` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `g = h * self.gain` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `g = h * self.gain` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeScale

#### ProbeScale, Table 1 (AdamW)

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
| `b.weight` | init σ | 1 | 1 | 1 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | ε | n^-3/2 | n^-3/2 | n^-3/2 | AGREE |
| `b.weight` | λ | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeScale, Table 2 (SGD with heavy-ball momentum)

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
| `b.weight` | init σ | 1 | 1 | 1 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n | n | n | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeScale, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = torch.relu(self.a(self.tok(idx)))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = torch.relu(self.a(self.tok(idx)))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = torch.relu(self.a(self.tok(idx)))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `s = h * self.scale` | init RMS | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| [t2] | `s = h * self.scale` | init grad RMS | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| [t2] | `s = h * self.scale` | per-step change RMS | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |

### ProbeOffset

#### ProbeOffset, Table 1 (AdamW)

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

#### ProbeOffset, Table 2 (SGD with heavy-ball momentum)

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

#### ProbeOffset, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `o = h + 1.0` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `o = h + 1.0` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `o = h + 1.0` | per-step change RMS | 1 | 1 | 1 | AGREE |

