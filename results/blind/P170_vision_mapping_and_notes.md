# P170-vision blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P170-vision-sol.txt` |
| R2 | engine | `results/pro_answers/P170-vision-engine.txt` |
| R3 | astra | `results/pro_answers/P170-vision-astra.txt` |

Cells were transcribed per source (exponents for R1/R3, printed monomials for R2) into
`C:/blind/p170-normaliser-vision/gen.py`, normalised there and compared mechanically: 363 cells, 18 DIFF, 0 n/c. R1's and
R3's printed table rows were checked equal by a line diff (R1's extra SGD ε and β columns aside); R2's three per-network
tables were checked equal row by row. The model file `C:/blind/p170-models/prim_vision.py` equals the question's source.

## Conversions applied

- **R1 (sol):** notation only. Exponents of n/32 → monomials. μ exponent 0 everywhere ("Use μ=1 for every tensor"), ε
  added to √v̂ (scaled with the gradient, "With ε outside the square root"), ηλ fixed. β column "0, 0" (AdamW) and
  momentum exponent 0 (SGD) → `1`. SGD ε "Irrelevant" → `N/A`.
- **R3 (astra):** notation only. Same conventions (ε ∝ g, η ∝ D, e_λ = −e_η). No β column; prose "All specified β
  coefficients have exponent 0" and "Its momentum coefficient is 0.9 at every width" → `1`. SGD ε: no column, "SGD has no
  ε" → `N/A`.
- **R2 (engine):** none. ε added to √v̂ (per brief), multiplier column all `1`, decoupled decay with ηλ the shrink.
  `n^(-1/2)` → `n^-1/2`.

No gauge, ε or shape conversion was applied to any cell.

## Extraction ambiguities and readings

- **R2 bias init "1".** Every bias here is randomly initialised (PyTorch uniform ±1/√fan_in), not a constant-init gain,
  so "1" is read as order-one random entries, std exponent 0. For `stem.bias` (fan-in 27) that equals the default and
  agrees with R1/R3's 0. For `a.bias`, `b.bias` (fan-in 9n; 4n for ProbeUnfold's linear `b`) and the head bias (fan-in n)
  it departs from the default n^-1/2 that R1 and R3 keep in their tables; both name an order-one (and zero) bias init as
  also admissible in prose (R1: "Width-independent bias initialization also works"; R3: "including an order-one or zero
  initialization, also works"). Table values used, per the brief: 18 DIFF cells (3 biases × 2 tables × 3 networks),
  classified substantive as in the P170-linear precedent. This is the only DIFF.
- **R2 `stem.weight` init "1"**: random tensor, default fan-in 27, exponent 0; agrees with R1/R3.
- **Head weight init:** R1 "uniformly on [−√32/n, √32/n]"; R3 "multiply the freshly initialized PyTorch head weight by
  √(32/n) once, at initialization"; R2 `n^-1`. All std √32/(√3 n) ∝ n^-1. AGREE; R3's rescale is an init statement, not
  a forward multiplier.
- **SGD 1 − β2:** R2 prints `1` in its SGD `1-beta2` column; read `N/A` (single coefficient), as in the sibling
  normalisations. R2's SGD `1-beta1` `1` = momentum fixed.
- **Prose alternatives not used as cells:** R1's non-monomial lr for a prescribed ε and its q > 1 head-init variant under
  AdamW; R3's η ≍ D(1 + ε/g); R1/R3 "vanishing decay also compatible / zero stays zero" and "smaller ε also preserves the
  update order". Recorded as remarks for R1/R3 in the cells file. No source's table and prose disagree; no prose is a
  correction.
- **R2 `stated:` lists** summarised neutrally in the cells file. Left out as identifying or not applicable: "traced power
  laws along width" (exponents read from builds at several widths), the sign-update items ("attained step magnitude",
  "conditionally Gaussian update coherence", "declared P_eff", "tested-use noncancellation"), "non-lazy tensors" (printed
  as "open" only), "canonical built part". References to Lean, claims modules and findings logs dropped. `unresolved: []`
  in every section: no undetermined cells.
- Axis-name wording ("width") in quoted prose rewritten to n in the cells file.

## Table T tag → traced tensor (R2, AdamW `--- tensor scales` block)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbeMaxPool | [t1] | `h = self.a(self.stem(x))` | `bias [a.bias]: a.weight -> a.bias` | `a.bias` (full conv output incl. bias) | 1 / n^-1 / 1 |
| ProbeMaxPool | [t2] | `p = self.pool(h)` | `spatial_pool: a.bias -> pool` | `pool` | 1 / n^-1 / 1 |
| ProbeMaxPool | [t3] | `self.b(p)` | `bias [b.bias]: b.weight -> b.bias` | `b.bias` | 1 / n^-1 / 1 |
| ProbeUpsample | [t1] | `h = self.a(self.stem(x))` | `bias [a.bias]: a.weight -> a.bias` | `a.bias` | 1 / n^-1 / 1 |
| ProbeUpsample | [t2] | `u = F.interpolate(h, ...)` | `spatial_transform: a.bias -> interpolate` | `interpolate` | 1 / n^-1 / 1 |
| ProbeUpsample | [t3] | `self.b(u)` | `bias [b.bias]: b.weight -> b.bias` | `b.bias` | 1 / n^-1 / 1 |
| ProbeUnfold | [t1] | `h = self.a(self.stem(x))` | `bias [a.bias]: a.weight -> a.bias` | `a.bias` | 1 / n^-1 / 1 |
| ProbeUnfold | [t2] | `u = self.patches(h).transpose(1, 2)` | `reshape: patches -> transpose` (after `unfold` → `patches_gather`, `reshape` → `patches`; same values) | `transpose` | 1 / n^-1 / 1 |
| ProbeUnfold | [t3] | `self.b(u)` (before the patch mean) | `bias [b.bias]: b.weight -> b.bias` | `b.bias` | 1 / n^-1 / 1 |

Every tag has a traced tensor; none is inside a fused kernel, so no Table T cell is `n/c`. The pre-bias conv/linear
outputs (`a.weight`, `b.weight` ops) carry the same exponents and are untagged. Untagged tensors (stem output, head
input, logits: n^-1/2 / 1 / 1) not compared. R2's SGD tensor blocks (identical numbers) unused, per brief. R1/R3 Table T:
every tag 0 / −1 / 0 → `1` / `n^-1` / `1`; both state the max-pool gradient RMS includes the zeros at non-maximal
positions (R1 "the exact zeros at max-pool losers leave the tensor RMS at order n^-1"; R3 "including any zeros from
max-pool routing").

## Not convertible / not comparable

None.
