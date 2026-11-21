# P170-linear blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P170-linear-sol.txt` |
| R2 | engine | `results/pro_answers/P170-linear-engine.txt` |
| R3 | astra | `results/pro_answers/P170-linear-astra.txt` |

## Conversions applied

- **R1 (sol), R3 (astra):** notation only. Bare exponents p of r = n/256 (R1) / q = n/256 (R3) written as n^p. Init 0 on
  `tok.weight` / `b.bias` read as "std exponent 0" (order-one random entries), not zero init. "Both Adam coefficients have
  exponent 0" / "β1 = 0.9 and β2 = 0.95 have exponent 0" and "momentum coefficient exponent 0" → `1` in the 1 − β slots.
  Both use μ = 1, ε added to √v̂ (both say so explicitly), ηλ fixed. No gauge conversion.
- **R2 (engine):** none. Its ε is added to √v̂ (the question's convention), decay decoupled with ηλ the shrink, gauge mup with
  every multiplier 1. Monomials copied as printed (`n^(-1/2)` → `n^-1/2`).

## Extraction ambiguities and readings

- **R2 `b.bias` init "1".** `b.bias` is a random-init tensor (PyTorch default uniform ±1/√fan_in), not a constant-init gain,
  so "1" is read as order-one random entries with std exponent 0 (std held at its n = 256 value), i.e. a departure from the
  default, whose std scales n^-1/2. R1 and R3 keep the default (n^-1/2) in their tables and each names exponent 0 as also
  admissible in prose (R1: "A constant initial bias standard deviation also satisfies the transfer criterion"; R3: exponent 0
  if the initial contribution should persist, "underdetermined"). Table values used, per the brief; this is the only DIFF.
- **R2 `tok.weight` init "1"** on a random tensor = N(0, 1) default, exponent 0; matches R1/R3's 0.
- **R2 SGD 1-beta2 column "1".** SGD has no second coefficient; read as `N/A` like the ε `-` and counted AGREE with R1/R3, which
  give only the momentum coefficient. R2's SGD 1-beta1 "1" = momentum β fixed.
- **R1 SGD tables** have no ε column; its text says "ε is irrelevant" → `N/A`. R3 prints "—" → `N/A`. R2 prints `-` → `N/A`.
- **R1/R3 `out.weight` init:** both prescribe uniform on [−16/n, 16/n] (std ∝ n^-1); R2 n^-1. AGREE.
- **Prose alternatives not used as cells:** R1's non-monomial AdamW lr η ∝ r^d (1 + ε/(s₀ r^g)) for an unscaled ε and its
  remark that a smaller readout init can also work under AdamW; R1/R3's "vanishing decay is also compatible". Tables use the
  matched-ε monomials; recorded in the cells file as non-cell remarks for all three alike.
- R2's `stated:` lists are assumptions, not cells. `unresolved: []` in every section; no "undetermined" cells anywhere.

## Table T tag mapping (R2's AdamW `--- tensor scales` block)

| network | tag | expression | R2 traced tensor | forward / gradient / change |
|---|---|---|---|---|
| ProbeLinear | [t1] | `x = self.tok(idx)` | `linear [tok.weight]` output `tok.weight` | 1 / n^-1 / 1 |
| ProbeLinear | [t2] | `h = self.a(x)` | `linear [a.weight]` output `a.weight` | 1 / n^-1 / 1 |
| ProbeLinear | [t3] | `y = self.b(h)` | `bias [b.bias]` output `b.bias` (the full Linear output W_b h + bias; the `b.weight` op output is the pre-bias W_b h, untagged, same values) | 1 / n^-1 / 1 |
| ProbeGrouped | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]` output `a.weight` | 1 / n^-1 / 1 |
| ProbeGrouped | [t2] | `g = self.mid(...).view(B, T, n)` | `reshape` output `view` (after `grouped [mid.weight]` and `mid_merge_groups`; all three carry the same values) | 1 / n^-1 / 1 |
| ProbeGrouped | [t3] | `self.b(g)` | `linear [b.weight]` output `b.weight` | 1 / n^-1 / 1 |

Every tag has a traced tensor; none is inside a fused kernel. The untagged logits (`out.weight` output: n^-1/2 / 1 / 1) are not
compared. R2's SGD tensor blocks are identical to the AdamW ones but unused (Table T uses Table 1). R1/R3 Table T: every tag
0 / −1 / 0 → `1` / `n^-1` / `1`. R3 notes its gradient column is per position before summation; R1 does not say. The mean
over 128 positions is a fixed constant, so no exponent differs either way.

## Not convertible / not comparable

None. No cell needed a reparametrisation; no `n/c` cells.
