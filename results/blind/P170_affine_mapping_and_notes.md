# P170-affine blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P170-affine-astra.txt` |
| R2 | sol | `results/pro_answers/P170-affine-sol.txt` |
| R3 | engine | `results/pro_answers/P170-affine-engine.txt` |

Cells were transcribed independently per source (exponents for R1/R2, printed monomials for R3) into
`C:/blind/p170-normaliser-affine/gen.py`, normalised there and compared mechanically: 200 cells, 0 DIFF.

## Conversions applied

- **R1 (astra):** none. μ exponent 0 everywhere, ε outside the root (its derivation: scaling the gradient and the
  outside-the-root ε by the same factor), λ = −(η exponent) (ηλ fixed). Exponents → monomials only.
- **R2 (sol):** none. Same conventions as R1 (ε scaled by r^p with p the gradient exponent; λ = −η). It derives
  `ProbeScale` `b.weight` through B̄ = c·B but reports the raw `b.weight` (σ 0, η −1/2, ε −3/2, λ +1/2; SGD η +1, λ −1),
  so no conversion.
- **R3 (engine):** none. ε added to √v̂ (per brief), multiplier column all `1`, decoupled decay.

The exact identity for moving `scale` into `b.weight` is written out in the cells file (§Conversion rules 1) for reference
only; no source needed it.

## Extraction ambiguities and readings

- `gain` init: R1's table says "Exactly zero" in the init-std column, with prose "starts at exactly one ... entry RMS
  exponent zero ... std identically zero"; R2 "deterministic ones"; R3 `1` on a `torch.ones` parameter. All read as
  `const Θ(1)`.
- R3 init `1` on random tensors: `tok.weight` (N(0,1) default, order-one entries) and `ProbeScale` `b.weight` (order-one
  entries, i.e. default ±1/√n bound multiplied by n^1/2). Read as σ exponent 0, matching R1 ("uniform on ±1/16 at every
  width") and R2 ("multiply the default by r^1/2 ... ±1/16").
- `out.weight` init: R1/R2 tables −1, prose "uniform ±16/n" (std 16/(n√3), exponent −1); R3 `n^-1`. Consistent.
- β: R1 "Both Adam coefficients have exponent zero for every tensor" / "momentum coefficient has exponent zero"; R2 "Both
  betas have exponent 0" / "momentum coefficient has exponent 0"; R3 prints `1` in both β columns of both tables. All → `1`.
- SGD 1 − β2: the question's SGD has only one coefficient. R1/R2 give none; R3 prints `1` in its `1-beta2` column of the SGD
  table (a column for a coefficient SGD does not have). Recorded `N/A` for all three; the printed `1` (no scaling) would also
  agree if read literally.
- SGD ε: R1 "SGD has no ε", R2 "irrelevant", R3 `-` → `N/A`, agree (per brief).
- SGD momentum: R3's `1-beta1` column of the SGD table read as 1 − β for the heavy-ball coefficient.
- R2's non-monomial η formula for a fixed ε is an alternative in prose, not a correction; the table (monomial, ε tracking the
  gradient) was used. R1/R2's "decay tuned to zero stays zero" is a remark, not a cell.
- R1 and R2 both caveat `ProbeScale`: `s` and Δ`s` are Θ(n^-1/2), non-degenerate relative to `s`; an absolute Θ(1) change of
  both `h` and `s` is impossible. Recorded in the cells file as a qualification, not a cell.
- R3 `stated:` lists (assumptions) summarised neutrally in the cells file; not cells. Its "traced power laws" entry (exponents
  read from builds at several widths) was left out of the cells file as it would identify the source.

## Table T tag → traced tensor (R3, AdamW `--- tensor scales` block)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbeGain | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeGain | [t2] | `g = h * self.gain` | `gain [gain]: a.weight -> mul` | `mul` | 1 / n^-1 / 1 |
| ProbeScale | [t1] | `h = torch.relu(self.a(self.tok(idx)))` | `act: a.weight -> relu` | `relu` (post-ReLU) | 1 / n^-1 / 1 |
| ProbeScale | [t2] | `s = h * self.scale` | `scale: relu -> mul` | `mul` | n^-1/2 / n^-1/2 / n^-1/2 |
| ProbeOffset | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeOffset | [t2] | `o = h + 1.0` | `offset: a.weight -> add` | `add` | 1 / n^-1 / 1 |

Every tag has a traced tensor; no fused-kernel tags, so no Table T cell is `n/c`. R1 explicitly takes `ProbeScale` [t1] as
the post-ReLU tensor, matching R3's `relu`. The SGD tensor blocks of R3 (identical numbers) were not used, per brief.

## Not convertible / not comparable

None.
