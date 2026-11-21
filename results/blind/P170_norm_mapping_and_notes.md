# P170-norm blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P170-norm-sol.txt` |
| R2 | engine | `results/pro_answers/P170-norm-engine.txt` |
| R3 | astra | `results/pro_answers/P170-norm-astra.txt` |

Cells were transcribed independently per source (exponents for R1/R3, printed monomials for R2) into
`C:/blind/p170-normaliser-norm/gen.py`, normalised there and compared mechanically: 358 cells, 279 AGREE, 32 AGREE-2,
14 DIFF, 33 n/c. All DIFF cells are in `ProbeFeatureMean`.

## Conversions applied

- **R1 (sol):** none. "I use the gauge μ = 1 everywhere, with no residual or other forward multiplier"; ε tracks each
  group's initial gradient scale, outside the root; "p_λ = −p_η". Exponents → monomials only.
- **R2 (engine):** none. ε added to √v̂ (per brief), multiplier column all `1`, decoupled decay with ηλ the per-step
  shrink. No Muon table, so no `NS:` cells.
- **R3 (astra):** none. "forward multiplier μ = 1 for every parameter, with no multiplier on the head mean and no residual
  multiplier"; ε like the initial raw gradient RMS, outside the root; ηλ width-independent. Exponents → monomials only.

## Extraction ambiguities and readings

- Init "1" in R2: on `norm.weight` (RMSNorm, LayerNorm, per-head gain; constant init 1) → `const Θ(1)`; on `tok.weight`
  (random N(0, 1)) and on `ProbeFeatureMean`'s `b.weight` (random, fan-in 32, default std 1/√96) → `1` (order-one
  entries, default kept). `norm.bias` `0` → `0`. R1 "deterministic 1 / 0" and R3 "ones / zeros" → `const Θ(1)` / `0`.
- β: R1 "All momentum coefficients have exponent zero"; R3 "All β exponents are zero" and "The momentum coefficient stays
  at 0.9, exponent 0"; R2 prints `1` in both β columns of both tables. All → `1`. R2's SGD `1-beta1` read as 1 − β for the
  heavy-ball coefficient; its SGD `1-beta2` `1` and `eps` `-` → `N/A` (the question's SGD has neither).
- `ProbeFeatureMean` configurations (the main extraction decision):
  - R1 Table 1 keys rows by "`b` output at init": n^-1/2 rows (b σ 0, out σ −1) → config R; 1 rows (b σ +1/2, out σ −1)
    → config B. R1 Table 2 n^-1/2 rows have out σ −1/2 (b σ 0) → config D; 1 rows (b σ +1/2, out σ −1) → config B. So R1
    offers R and B under AdamW, D and B under SGD. R1 Table T rows follow its Table 1 keys (R, B).
  - R3 Table 1 keys rows by "Readout std": PyTorch → config D, 1/n → config R. R3 Table 2 has one set of rows with out σ
    −1/2 → config D. R3's Table 2 prose ("If the 1/n readout initialization is imposed on SGD as well ... (1,0,1,−1)")
    gives fixed rates for config R as a case with a start-up obstruction, no λ: recorded as η-only `(prose)` rows, `n/c`;
    no config-R λ rows exist. R3 does not offer config R's out σ for SGD in its table, so its SGD `out.weight` σ set is
    {n^-1/2}.
  - R2 has one table per optimizer with the default inits → config D in both.
  - R3 Table T: one "Init entry RMS" column for both readouts, gradient columns per readout (PyTorch → D, 1/n → R), one
    "Step-change RMS, either" column → used for both D and R.
  - Table T (a) is compared in one [D/R] row because the forward pass up to [t3] depends on `b.weight`'s init only: R1's
    values come from its config-R rows, R2's from config D, R3's from its shared column. All three give 1, n^-1/2,
    n^-1/2. R1's config-B (a) row has [t3] 1.
- R1 config B Table T [t1] change "−1/2 from the task. 0 with nonzero fixed fractional decay on `a.weight` or
  `tok.weight`" kept as a compound cell (`n/c`, single source).
- R2's `stated:` lists (assumptions) summarised neutrally in the cells file; not cells. The "traced power laws along
  width", sign-update and step-reading ("onset") items were left out or generalised, as they would identify the source.
  `unresolved: []` in every section: no undetermined cells.
- No source's table and prose disagreed. R1 and R3 prose alternatives (first-step rates, ε phase caveat, decay-to-zero)
  recorded as qualifications, not cells.

## Table T tag → traced tensor (R2, AdamW `--- tensor scales` blocks)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbeRMSNorm | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeRMSNorm | [t2] | `z = self.norm(h)` | `norm [norm.weight]: a.weight -> norm.weight` | `norm.weight` | 1 / n^-1 / 1 |
| ProbeLayerNorm | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeLayerNorm | [t2] | `z = self.norm(h)` | `bias [norm.bias]: norm.weight -> norm.bias` | `norm.bias` | 1 / n^-1 / 1 |
| ProbeHeadNorm | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeHeadNorm | [t2] | `z = self.norm(h.view(B, T, self.heads, HEAD))` | `norm [norm.weight]: view -> norm.weight` | `norm.weight` | 1 / n^-1 / 1 |
| ProbeFeatureMean | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1/2 / 1 |
| ProbeFeatureMean | [t2] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | `feature_reduce: view -> mean` | `mean` | n^-1/2 / n^1/2 / 1 |
| ProbeFeatureMean | [t3] | `self.b(m)` | `linear [b.weight]: mean -> b.weight` | `b.weight` | n^-1/2 / n^-1/2 / 1 |

Notes: LayerNorm is traced as a gain op (`norm [norm.weight]`) followed by a bias op; [t2] (the LayerNorm output) is the
bias op's output; the gain op's line has the same three exponents. In `ProbeHeadNorm` and `ProbeFeatureMean` the
`reshape` / `view` lines around the tagged ops carry the same numbers as the tensors they reshape. Every tag has a
traced tensor; no Table T cell is `n/c` for lack of one. R2's SGD tensor blocks (identical numbers) were not used, per
brief.

## Not convertible / not comparable

- Nothing was not convertible.
- Not comparable (`n/c`, one source only, 33 cells): `ProbeFeatureMean` config B (R1 only: Table 1 η, ε, λ, 12 cells;
  Table 2 η, λ, 8 cells; Table T, 9 cells) and config R under SGD (R3 prose η only, 4 cells).
- `AGREE-2` (32 cells): `ProbeFeatureMean` config D under AdamW (R2, R3; R1 gives no config-D AdamW rules) and config R
  under AdamW (R1, R3; R2 gives only the default init), plus the matching Table T (b), (c) rows.
