# P170-combine blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P170-combine-astra.txt` |
| R2 | sol | `results/pro_answers/P170-combine-sol.txt` |
| R3 | engine | `results/pro_answers/P170-combine-engine.txt` |

Cells were transcribed independently per source (exponents for R1/R2, printed monomials for R3, copied verbatim) into
`C:/blind/p170-normaliser-combine/gen.py`, normalised there and compared mechanically: 299 cells (Table 1: 133, Table 2:
133, Table T: 33), 298 AGREE, 1 DIFF.

## Conversions applied

- **R1 (astra):** none. μ exponent 0 everywhere ("gauge μ = 1 throughout", no branch multiplier), ε "matches the scale of the
  gradient at initialization" and is added to √v̂ (outside the root), λ = −(η exponent) ("preserves the tuned fractional
  shrinkage ηλ"). Exponents → monomials only.
- **R2 (sol):** none. Same conventions ("gauge μ = 1 for every parameter"; AdamW update n^p/(n^p + ε), so ε outside the root
  at the gradient scale; ηλ preserved). Exponents → monomials only.
- **R3 (engine):** none. ε added to √v̂ (per brief), multiplier column all `1`, decoupled decay, AdamW / SGD on every row.
- **Convention C1** (not a rescaling): `ProbeDetach` [t2] loss gradient read as the cotangent of the node `s`. R1/R2 table
  entries "No autograd gradient" were recorded as their stated cotangent exponent −1 (R1 prose under the ProbeDetach Table T;
  R2 inside the cell); R3's n^-1 is its gradient column for the `stop_gradient` op's output. Both raw readings are written out
  in the cells file (§Conversion rules 2) so the referee can reverse it.

## Extraction ambiguities and readings

- R3 init `1` on `tok.weight`: a random N(0, 1) tensor (PyTorch default), order-one entries → σ exponent 0, matching R1/R2
  (σ 0). No parameter in these four networks has a constant or zero init.
- `out.weight` (all four) and `ProbeMix` `g.weight` init: R1/R2 tables −1, prose "uniform on [−16/n, 16/n]" (std
  16/(√3 n), exponent −1); R3 `n^-1`. Consistent.
- β: R1 "Both Adam coefficients have exponent 0 for every row" / "Momentum has exponent 0 everywhere"; R2 "All supplied β1,
  β2, and heavy-ball momentum coefficients have exponent 0"; R3 prints `1` in both β columns of both tables. All → `1`.
- SGD 1 − β2: R1/R2 give none; R3 prints `1` in its SGD `1-beta2` column (a coefficient SGD does not have). Recorded `N/A`
  for all three; the printed `1` would also agree if read literally. R3's SGD `1-beta1` column read as 1 − β (momentum).
- SGD ε: R1 "SGD has no ε", R2 "Epsilon is irrelevant for every row", R3 `-` → `N/A`, agree (per brief).
- `ProbeMix` SGD `g.weight`: R1 table "−1 fixed" / "1 fixed", prose gives (−1/2, +1/2) then (−1, +1) as the step-dependent
  alternative; R2 table cell "−1 fixed, or −1/2 initially and −1 in the order-one momentum regime" (λ likewise 1 / 1/2, 1).
  Neither marks the alternative as a correction; the fixed value is the table's primary entry and was used. R3 `n^-1` /
  `n`. Recorded AGREE with a ‡ qualification.
- `ProbeMix` AdamW `g.weight` ε: R1/R2 −1/2 with the remark that a trained-moment-tracking ε would switch to 0; R3
  `n^(-1/2)` with its `eps below the trained gradient` stated entry. AGREE, ‡.
- Table T `[t2]` of `ProbeMix`: R1 adds "The initial weights themselves have exponent 0 because they tend to 1/2. Their
  initial deviations from 1/2 have exponent −1/2." The init RMS cell is the weights themselves (0), matching R2 and R3.
- R3's `stated:` lists were summarised neutrally in the cells file; the D1 entry quotes R3's `coefficient-gradient
  independence` and `eps below the trained gradient` entries, and the ‡ SGD note its `attainment step undetermined` entry,
  in plain words. Entries that would identify the source (traced power laws over builds, Lean/claims references, test
  files, `P_eff`/sign-update statements irrelevant to AdamW/SGD here) were left out.
- Observation for D1 (kept out of the cells file because it would reveal a traced untagged tensor): R3's AdamW tensor block
  also gives gradient `1` at the untagged gate pre-activation `linear [g.weight]` (forward `n^(-1/2)`), while R3's AdamW ε for
  `g.weight` is `n^(-1/2)`; with an order-one embedding input, a `g.weight` gradient of n^-1/2 corresponds to an n^-1/2
  gradient at the pre-activation. Its gradient column may therefore be reporting the trained gate-gradient scale rather
  than the init value; not resolved here (not the normaliser's call).

## Table T tag → traced tensor (R3, AdamW `--- tensor scales` block)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbeConcat | [t1] | `u = self.a(x)` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeConcat | [t2] | `v = self.c(x)` | `linear [c.weight]: tok.weight -> c.weight` | `c.weight` | 1 / n^-1 / 1 |
| ProbeConcat | [t3] | `j = torch.cat([u, v], dim=-1)` | `concat: a.weight, c.weight -> cat` | `cat` | 1 / n^-1 / 1 |
| ProbeDropout | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeDropout | [t2] | `d = self.drop(h)` | `dropout: a.weight -> drop` | `drop` | 1 / n^-1 / 1 |
| ProbeDetach | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeDetach | [t2] | `s = h.detach()` | `stop_gradient: a.weight -> detach` | `detach` | 1 / n^-1 / 1 |
| ProbeDetach | [t3] | `y = self.b(h) + self.c(s)` | `add: b.weight, c.weight -> add` | `add` | 1 / n^-1 / 1 |
| ProbeMix | [t1] | `values = self.v(x).view(B, T, CANDIDATES, -1)` | `reshape: v.weight -> view` | `view` | 1 / n^-1 / 1 |
| ProbeMix | [t2] | `weights = torch.sigmoid(self.g(x))` | `act: g.weight -> sigmoid` | `sigmoid` | 1 / 1 / 1 |
| ProbeMix | [t3] | `m = mix(weights, values)` | `mix: sigmoid, view -> mix` | `mix` | 1 / n^-1 / 1 |

Every tag has a traced tensor; no fused-kernel tags, so no Table T cell is `n/c`. ProbeMix [t1] marks the reshaped
`values`; the pre-reshape `linear [v.weight]` line has the same numbers. The SGD tensor blocks of R3 (identical numbers)
were not used, per brief.

## Not convertible / not comparable

None.
