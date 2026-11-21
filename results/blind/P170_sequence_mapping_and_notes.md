# P170-sequence blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P170-sequence-astra.txt` |
| R2 | sol | `results/pro_answers/P170-sequence-sol.txt` |
| R3 | engine | `results/pro_answers/P170-sequence-engine.txt` |

Cells were transcribed independently per source (exponents for R1 and R2 from their own tables, printed monomials for R3)
into `C:/blind/p170-normaliser-sequence/gen.py`, normalised there and compared mechanically: 251 cells, 0 DIFF.

## Conversions applied

- **R1 (astra):** none. μ exponent 0 everywhere ("gauge μ = 1 for every parameter"), ε outside the root ("preserves the
  tuned ratio of ε to the gradient RMS", gradient RMS n^-1 upstream, 1 at the readout), λ = −(η exponent) (ηλ fixed).
  Exponents → monomials only.
- **R2 (sol):** none. Same conventions as R1 ("ε ∝ g_n", λ ∝ 1/η). Exponents → monomials only.
- **R3 (engine):** none. ε added to √v̂ (per brief), multiplier column all `1`, decoupled decay with ηλ fixed
  (wd = 1/lr in every row of both tables).

## Extraction ambiguities and readings

- R3 init `1` on random tensors: `tok.weight` (N(0, 1) default) and `taps` (N(0, 1/4) from the source) read as order-one
  entries, σ exponent 0, matching R1/R2 (`0`; R1: "its source init std 1/2 already has the required scale"). No
  constant-init parameter exists in these networks.
- `out.weight` init: R1/R2 tables −1, prose "uniform on [−16/n, 16/n]" (std 16/(√3 n)); R3 `n^-1`. Consistent. All three
  depart from the PyTorch default (n^-1/2) here.
- `beta.weight`: R3 shape `n8 x n256` read as n/32 rows (grows with n), fan-in n; R1/R2 treat it the same (fan-in n,
  n/32 rows). Same values in all three.
- Row order: R1/R2 list `taps` before `tok.weight` in `ProbeShortConv`; rows matched by name. `named_parameters()` order
  (tok, a, taps, b, out) used in the cells file.
- β: R1 "Both β1 = 0.9 and β2 = 0.95 have exponent 0 for every row" / "momentum coefficient 0.9 has exponent 0"; R2 the
  same in its own words; R3 prints `1` in both β columns of both tables. All → `1`.
- SGD 1 − β2: the question's SGD has one coefficient. R1/R2 give none; R3 prints `1` in its `1-beta2` column of the SGD
  table. Recorded `N/A` for all three; the printed `1` (no scaling) would also agree if read literally.
- SGD ε: R1 "There is no ε", R2 "Adam's ε is irrelevant", R3 `-` → `N/A`, agree (per brief).
- SGD momentum: R3's `1-beta1` column of the SGD table read as 1 − β for the heavy-ball coefficient.
- R3's output has no `--- optimizer per parameter` block; the question assigns every parameter to the table's optimizer,
  and R3's per-table header (`ADAMW (adam ...)`, `SGD (sgd ...)`) plus its lr/ε columns are consistent with that. No
  scope deviation by any source.
- R1/R2's non-monomial η ≍ d(1 + ε/s) for other ε schedules, "decay tuned to zero stays zero", and R2's smaller-readout-init
  and q/k-rescaling remarks are prose alternatives, not corrections; their tables were used. Recorded in the cells file
  as qualifications.
- R3 `stated:` lists (assumptions) summarised neutrally in the cells file; not cells. Entries that would identify the
  source (exponents read as power laws over builds at several n, references to Lean / claims / internal modules / P-numbers)
  were left out or paraphrased.

## Table T tag → traced tensor (R3, AdamW `--- tensor scales` block)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbeScan | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeScan | [t2] | `c = torch.cumsum(h, dim=1)` | `scan: a.weight -> cumsum` | `cumsum` | 1 / n^-1 / 1 |
| ProbeShortConv | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeShortConv | [t2] | `c = short_conv(h, self.taps)` | `shortconv [taps]: a.weight -> taps` | `taps` (the conv output, named after its parameter) | 1 / n^-1 / 1 |
| ProbeDelta | [t1] | `q = F.normalize(self.q(x).view(shape), dim=-1)` | `norm: view -> normalize` | `normalize` | 1 / n^-1 / 1 |
| ProbeDelta | [t2] | `k = F.normalize(self.k(x).view(shape), dim=-1)` | `norm: view_1 -> normalize_1` | `normalize_1` | 1 / n^-1 / 1 |
| ProbeDelta | [t3] | `v = self.v(x).view(shape)` | `reshape: v.weight -> view_2` | `view_2` | 1 / n^-1 / 1 |
| ProbeDelta | [t4] | `beta = torch.sigmoid(self.beta(x))` | `act: beta.weight -> sigmoid` | `sigmoid` | 1 / n^-1 / 1 |
| ProbeDelta | [t5] | `o = delta_rule(q, k, v, beta=beta)` | `delta_rule: normalize, normalize_1, view_2, sigmoid -> delta_rule` | `delta_rule` | 1 / n^-1 / 1 |

Every tag has a traced tensor (the delta-rule loop is traced as one op whose output is `[t5]`; no tag sits inside it), so
no Table T cell is `n/c`. The SGD tensor blocks of R3 (identical numbers) were not used, per brief.

Note on the q/k exponents: R1 says normalised q, k have entry RMS 1/√32 (exponent 0) and their normalisation Jacobians
keep the n-power of a tangential change; R2 the same; R3's `norm` lines give 1 / n^-1 / 1. All agree.

## Not convertible / not comparable

None.
