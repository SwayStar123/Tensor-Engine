# P170 (linear-layer probe networks): canonical cell comparison

Three answers, R1, R2 and R3, for two independent networks, `ProbeLinear` and `ProbeGrouped`. Every value is the scaling of a
quantity relative to its tuned value at the reference n = 256, written as a monomial in n (`1` = no scaling, `0` = zero init,
`const Θ(1)` = deterministic order-one init, `N/A` = the quantity does not exist for that optimizer). Rows are the
`named_parameters()` names of each network; Table T rows are the source's `[tN]` tags.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch or other multiplier, the forward pass exactly as in the source.
  All three answers already use this gauge.
- **Adam ε:** the question's convention, ε added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s, an ε
  tracking it scales as s. All three answers already use this convention.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** 1 − β1 and 1 − β2 exponents for AdamW; for SGD, 1 − β of the heavy-ball momentum (in the 1-β1 slot) and `N/A` for
  1 − β2 (SGD has no second coefficient). `1` = fixed coefficients.
- **SGD ε:** `N/A` for every row (SGD has no ε); "irrelevant", "—" and "-" all read as `N/A` and agree.
- **Table T:** exponents of n of (a) the tagged tensor's typical entry RMS at init, (b) the typical entry RMS of ∂ℓ/∂t at init,
  (c) the typical entry RMS of its per-step change under the Table 1 rules.

## Conversion rules

### 1. Exponent notation

Answers that report a bare exponent p (meaning "multiply the n = 256 value by (n/256)^p") were written as the monomial n^p:
p = 0 → `1`, p = −1/2 → `n^-1/2`, p = −1 → `n^-1`, p = 1 → `n`. An init-std exponent 0 on a random tensor (`tok.weight`,
`b.bias`) means order-one std held at its n = 256 value, written `1`; it is not zero init. A forward-multiplier exponent 0 is
`1`. "Both coefficients have exponent 0" / "exponent 0 throughout" for β is written `1` in the 1 − β slots (a fixed β gives a
fixed 1 − β).

### 2. No reparametrisation needed

No answer introduced a forward multiplier, used ε inside the root, used a coupled weight decay or a different update
normalisation, so no gauge, ε or shape conversion was applied to any cell. Every answer's table maps to the canonical
conventions cell for cell.

No cell was found not convertible.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | `ProbeLinear` `b.bias` init std σ, in Table 1 and Table 2 (2 cells) | n^-1/2 | 1 | n^-1/2 | Substantive: whether the bias keeps the default init (std ∝ fan_in^-1/2, so its initial contribution vanishes as n^-1/2) or keeps an order-one std at every n (its initial contribution persists). R1 keeps the default and says the bias then learns an order-one value; it adds that a constant (order-one) initial std also satisfies the transfer criterion. R3 calls this exponent underdetermined by the feature-update requirement, keeps the default in its table, and names exponent 0 as the choice if the initial bias contribution itself should persist; it says both choices give the same optimizer and activation exponents. R2 gives the single value `1` with no alternative. |

Every other cell, including every learning rate, ε, weight decay, multiplier and β in both tables and every Table T cell of
both networks, agrees. R1 and R3 agree with each other on every cell.

Other remarks in the answers that are not cells (alternatives given in prose, not in the tables): R1 and R3 both say a decay
that vanishes with n is also compatible and that a zero reference decay stays zero; R1 says that with a fixed (unscaled) ε
the AdamW rates become sums of two monomials (e.g. hidden matrices ∝ n^-1 + const), and that a smaller readout init can also
work under AdamW if the hidden ε is small enough at the first step.

## AGREE counts

`ProbeLinear` and `ProbeGrouped` each have 5 parameter rows per quantity in Tables 1 and 2, and 3 tags per quantity in Table T.

| network | table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|---|
| ProbeLinear | Table 1 (AdamW) | init std σ | 4 | 1 | 0 |
| ProbeLinear | Table 1 (AdamW) | forward multiplier μ | 5 | 0 | 0 |
| ProbeLinear | Table 1 (AdamW) | learning rate η | 5 | 0 | 0 |
| ProbeLinear | Table 1 (AdamW) | Adam ε (added to √v̂) | 5 | 0 | 0 |
| ProbeLinear | Table 1 (AdamW) | weight decay λ | 5 | 0 | 0 |
| ProbeLinear | Table 1 (AdamW) | 1-β1 | 5 | 0 | 0 |
| ProbeLinear | Table 1 (AdamW) | 1-β2 | 5 | 0 | 0 |
| ProbeLinear | Table 2 (SGD) | init std σ | 4 | 1 | 0 |
| ProbeLinear | Table 2 (SGD) | forward multiplier μ | 5 | 0 | 0 |
| ProbeLinear | Table 2 (SGD) | learning rate η | 5 | 0 | 0 |
| ProbeLinear | Table 2 (SGD) | ε | 5 | 0 | 0 |
| ProbeLinear | Table 2 (SGD) | weight decay λ | 5 | 0 | 0 |
| ProbeLinear | Table 2 (SGD) | 1-β (momentum) | 5 | 0 | 0 |
| ProbeLinear | Table 2 (SGD) | 1-β2 | 5 | 0 | 0 |
| ProbeLinear | Table T (AdamW) | entry RMS at init | 3 | 0 | 0 |
| ProbeLinear | Table T (AdamW) | loss-gradient RMS at init | 3 | 0 | 0 |
| ProbeLinear | Table T (AdamW) | per-step change RMS | 3 | 0 | 0 |
| ProbeGrouped | Table 1 (AdamW) | init std σ | 5 | 0 | 0 |
| ProbeGrouped | Table 1 (AdamW) | forward multiplier μ | 5 | 0 | 0 |
| ProbeGrouped | Table 1 (AdamW) | learning rate η | 5 | 0 | 0 |
| ProbeGrouped | Table 1 (AdamW) | Adam ε (added to √v̂) | 5 | 0 | 0 |
| ProbeGrouped | Table 1 (AdamW) | weight decay λ | 5 | 0 | 0 |
| ProbeGrouped | Table 1 (AdamW) | 1-β1 | 5 | 0 | 0 |
| ProbeGrouped | Table 1 (AdamW) | 1-β2 | 5 | 0 | 0 |
| ProbeGrouped | Table 2 (SGD) | init std σ | 5 | 0 | 0 |
| ProbeGrouped | Table 2 (SGD) | forward multiplier μ | 5 | 0 | 0 |
| ProbeGrouped | Table 2 (SGD) | learning rate η | 5 | 0 | 0 |
| ProbeGrouped | Table 2 (SGD) | ε | 5 | 0 | 0 |
| ProbeGrouped | Table 2 (SGD) | weight decay λ | 5 | 0 | 0 |
| ProbeGrouped | Table 2 (SGD) | 1-β (momentum) | 5 | 0 | 0 |
| ProbeGrouped | Table 2 (SGD) | 1-β2 | 5 | 0 | 0 |
| ProbeGrouped | Table T (AdamW) | entry RMS at init | 3 | 0 | 0 |
| ProbeGrouped | Table T (AdamW) | loss-gradient RMS at init | 3 | 0 | 0 |
| ProbeGrouped | Table T (AdamW) | per-step change RMS | 3 | 0 | 0 |

Total: 158 cells (140 in Tables 1-2, 18 in Table T), 156 AGREE, 2 DIFF, 0 not comparable.

## Raw DIFF cells

| network | table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| ProbeLinear | Table 1 (AdamW) | `b.bias` | init std σ | n^-1/2 | 1 | n^-1/2 |
| ProbeLinear | Table 2 (SGD) | `b.bias` | init std σ | n^-1/2 | 1 | n^-1/2 |

## Full canonical cell tables

### ProbeLinear, Table 1 (AdamW): init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.bias` | n^-1/2 | 1 | n^-1/2 | DIFF |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeLinear, Table 1 (AdamW): forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `b.bias` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeLinear, Table 1 (AdamW): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.bias` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeLinear, Table 1 (AdamW): Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeLinear, Table 1 (AdamW): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n | n | n | AGREE |
| `b.weight` | n | n | n | AGREE |
| `b.bias` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### ProbeLinear, Table 1 (AdamW): 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `b.bias` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeLinear, Table 1 (AdamW): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `b.bias` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeLinear, Table 2 (SGD): init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.bias` | n^-1/2 | 1 | n^-1/2 | DIFF |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeLinear, Table 2 (SGD): forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `b.bias` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeLinear, Table 2 (SGD): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n | n | n | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `b.bias` | n | n | n | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeLinear, Table 2 (SGD): ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `b.bias` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### ProbeLinear, Table 2 (SGD): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `b.bias` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### ProbeLinear, Table 2 (SGD): 1-β (momentum)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `b.bias` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeLinear, Table 2 (SGD): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `b.bias` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### ProbeLinear, Table T (AdamW): entry RMS at init

| tag and expression | R1 | R2 | R3 | |
|---|---|---|---|---|
| [t1] `x = self.tok(idx)` | 1 | 1 | 1 | AGREE |
| [t2] `h = self.a(x)` | 1 | 1 | 1 | AGREE |
| [t3] `y = self.b(h)` | 1 | 1 | 1 | AGREE |

### ProbeLinear, Table T (AdamW): loss-gradient RMS at init

| tag and expression | R1 | R2 | R3 | |
|---|---|---|---|---|
| [t1] `x = self.tok(idx)` | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] `h = self.a(x)` | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] `y = self.b(h)` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeLinear, Table T (AdamW): per-step change RMS

| tag and expression | R1 | R2 | R3 | |
|---|---|---|---|---|
| [t1] `x = self.tok(idx)` | 1 | 1 | 1 | AGREE |
| [t2] `h = self.a(x)` | 1 | 1 | 1 | AGREE |
| [t3] `y = self.b(h)` | 1 | 1 | 1 | AGREE |

### ProbeGrouped, Table 1 (AdamW): init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `mid.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeGrouped, Table 1 (AdamW): forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `mid.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeGrouped, Table 1 (AdamW): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `mid.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeGrouped, Table 1 (AdamW): Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `mid.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeGrouped, Table 1 (AdamW): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n | n | n | AGREE |
| `mid.weight` | n | n | n | AGREE |
| `b.weight` | n | n | n | AGREE |
| `out.weight` | n | n | n | AGREE |

### ProbeGrouped, Table 1 (AdamW): 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `mid.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeGrouped, Table 1 (AdamW): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `mid.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeGrouped, Table 2 (SGD): init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `mid.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeGrouped, Table 2 (SGD): forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `mid.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeGrouped, Table 2 (SGD): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n | n | n | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `mid.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeGrouped, Table 2 (SGD): ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `mid.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### ProbeGrouped, Table 2 (SGD): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `mid.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### ProbeGrouped, Table 2 (SGD): 1-β (momentum)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `mid.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### ProbeGrouped, Table 2 (SGD): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `mid.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### ProbeGrouped, Table T (AdamW): entry RMS at init

| tag and expression | R1 | R2 | R3 | |
|---|---|---|---|---|
| [t1] `h = self.a(self.tok(idx))` | 1 | 1 | 1 | AGREE |
| [t2] `g = self.mid(h.reshape(B * T, n, 1)).view(B, T, n)` | 1 | 1 | 1 | AGREE |
| [t3] `self.b(g)` (b's output) | 1 | 1 | 1 | AGREE |

### ProbeGrouped, Table T (AdamW): loss-gradient RMS at init

| tag and expression | R1 | R2 | R3 | |
|---|---|---|---|---|
| [t1] `h = self.a(self.tok(idx))` | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] `g = self.mid(h.reshape(B * T, n, 1)).view(B, T, n)` | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] `self.b(g)` (b's output) | n^-1 | n^-1 | n^-1 | AGREE |

### ProbeGrouped, Table T (AdamW): per-step change RMS

| tag and expression | R1 | R2 | R3 | |
|---|---|---|---|---|
| [t1] `h = self.a(self.tok(idx))` | 1 | 1 | 1 | AGREE |
| [t2] `g = self.mid(h.reshape(B * T, n, 1)).view(B, T, n)` | 1 | 1 | 1 | AGREE |
| [t3] `self.b(g)` (b's output) | 1 | 1 | 1 | AGREE |
