# P170-routing blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P170-routing-sol.txt` |
| R2 | engine | `results/pro_answers/P170-routing-engine.txt` |
| R3 | astra | `results/pro_answers/P170-routing-astra.txt` |

Cells were transcribed independently per source (exponents for R1/R3, R2's printed monomials copied verbatim) into
`C:/blind/p170-normaliser-routing/gen.py`, normalised there and compared mechanically: 156 cells (Table 1: 63, Table 2:
63, Table T: 30), 4 DIFF, 11 cells AGREE with R3 `n/c` (sub-expression rows only).

## Conversions applied

- **R1 (sol):** none. μ exponent 0 everywhere ("gauge μ = 1 for every parameter, with no additional forward or residual
  multipliers"), ε outside the root ("matches ε to the initial gradient RMS because it is added outside the square
  root"), λ = −η in every row (ηλ fixed). Exponents → monomials only.
- **R2 (engine):** none. ε added to √v̂ (per brief), multiplier column all `1`, decoupled decay.
- **R3 (astra):** none. μ = 1 everywhere, ε outside the root (Adam step-one argument m̂ = G, √v̂ = |G| with ε on the
  gradient scale), λ = −η in every row.

The single-matrix multiplier identity is written out in the cells file (§Conversion rules 1) for reference only; no
source needed it.

## Extraction ambiguities and readings

- **SGD router schedule.** R1's Table 2 cell is "−1/2 → −1" for η and "+1/2 → +1" for λ ("startup and subsequent
  exponents; the subsequent regime starts when the router momentum has order-one entry RMS, generically on the second
  step"). R3's cell is "−1 in training, −1/2 on the first step for immediate maximality" / "1 in training, 1/2 with the
  first-step rate", and its prose adds "If each SGD parameter must have one time-independent learning rate ... The stable
  fixed choice is η_router ∝ n^-1". Both read as the same schedule `n^-1/2 on step 1, then n^-1` (λ `n^1/2 on step 1, then
  n`). The table was used; R3's fixed fallback (n^-1) would equal R2's fixed value if read as the cell, which would turn
  DIFF #1 into an R1-vs-rest split; recorded here, not in the cells. R1's prose has no fixed fallback in the table but
  says a fixed n^-1 rate gives only an O(n^-1/2) first-step logit update.
- **R2's Table T gradient for the router scores and `probs`.** R2's AdamW tensor block prints gradient `1` for both
  `linear [router.weight]` (the router logits) and `feature_softmax` (probs). Taken at face value as the init gradient
  (the brief defines the column as the loss gradient at init). Possible reading: R2's assumption list includes an entry
  saying it reads gradients and changes from step 2 at the training scale ("attainment step undetermined"), and its
  "coefficient-gradient independence" entry says the routing-weight gradient is read with the output gradient independent
  of the multiplied vector at init and as completely aligned in training; R1/R3 both say the router-score gradient is
  n^-1/2 at init and order one after the readout learns. So R2's printed value may be the training-scale gradient. Not
  used to change the cell; DIFF #2/#3 classified substantive. The same training-scale reading would also explain R2's
  fixed SGD router rate n^-1 (its "sgd sized by its largest gradient" entry).
- **Table T sub-expression rows.** R1 splits [t1] (`self.router(x)` and `probs`), [t2] (`grouped_linear(x, self.w_up)` and
  `hidden`) in `ProbeMoE`, and [t1] (`self.tok(idx)` and `h`), [t2] (`h.view(...)` and `s`) in `ProbeGroupSoftmax`. R3 gives
  only the assigned tensor of each line. Canonical main row = the assigned tensor; the inner expressions are separate
  sub-expression rows with R3 `n/c`. R3's prose implies values for two of them (router scores: init RMS n^-1/2 from
  "probabilities 1/4 + O_RMS(n^-1/2)", gradient n^-1/2 "the same order for the two scalar derivatives", change Θ(1) from
  "order-one probability change"; w_up pre-activation gradient "hidden preactivation gradient of order 1/n"); these would
  agree with R1 but were not entered (not tabled).
- **R2 init "1"** on `tok.weight` (random N(0, 1)): order-one entries, σ exponent 0. No constant-init parameters exist
  in these networks. R2's `n^-1` init for `router.weight` and `out.weight` read as std ∝ n^-1, matching R1/R3's
  "multiply the source initialization by (n/256)^-1/2".
- **β:** R1 "β1, β2: 0, 0" per row and "Momentum β: 0"; R3 "Both Adam coefficients stay fixed at (0.9, 0.95)" and
  "Momentum stays at 0.9"; R2 prints `1` in both β columns of both tables. All → `1`. SGD 1 − β2: R2 prints `1` in a column
  for a coefficient SGD does not have; recorded `N/A` for all three (precedent P170-affine).
- **SGD ε:** R1 "—", R3 "SGD has no ε", R2 `-` → `N/A`, agree.
- **R1 Table T** gradient for `[t1] probs` −1/2 and change 0, consistent with its prose (∂ℓ/∂p_j RMS n^-1/2 at init).
- **R1/R3 prose alternatives** (router ε would need order one in the later phase to keep the ε-to-gradient ratio; zero
  decay admissible; fixed-λ bound n^1/2 for the SGD router) are remarks, not corrections; tables used.
- R2's `stated:` lists summarised neutrally in the cells file. Left out as identifying: the "traced power laws along
  width" entry, the Lean / claims / test-file references, the numerical-check details, and tool identifiers
  (`Stated(...)`, `onset`, module names). `unresolved: []` in every section; no `undetermined` cells.

## Table T tag → traced tensor (R2, AdamW `--- tensor scales` block)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbeMoE | [t1] sub | `self.router(x)` | `linear [router.weight]: tok.weight -> router.weight` | `router.weight` | n^(-1/2) / 1 / 1 |
| ProbeMoE | [t1] | `probs = torch.softmax(...)` | `feature_softmax: router.weight -> softmax` | `softmax` | 1 / 1 / 1 |
| ProbeMoE | [t2] sub | `grouped_linear(x, self.w_up)` | `grouped [w_up]: tok.weight -> w_up` | `w_up` | 1 / n^-1 / 1 |
| ProbeMoE | [t2] | `hidden = F.silu(...)` | `act: w_up -> silu` | `silu` | 1 / n^-1 / 1 |
| ProbeMoE | [t3] | `values = grouped_linear(hidden, self.w_down, batched=True)` | `grouped [w_down]: silu -> w_down` | `w_down` | 1 / n^-1 / 1 |
| ProbeMoE | [t4] | `y = route(probs, values, TOP)` | `route: softmax, w_down -> route` | `route` | 1 / n^-1 / 1 |
| ProbeGroupSoftmax | [t1] sub | `self.tok(idx)` | `linear [tok.weight]: tok_ids -> tok.weight` | `tok.weight` | 1 / n^-1 / 1 |
| ProbeGroupSoftmax | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbeGroupSoftmax | [t2] sub | `h.view(B, T, self.groups, GROUP)` | `reshape: a.weight -> view` | `view` | 1 / n^-1 / 1 |
| ProbeGroupSoftmax | [t2] | `s = ....softmax(dim=-1)` | `feature_softmax: view -> softmax` | `softmax` | 1 / n^-1 / 1 |

Every tag has a traced tensor; no fused-kernel tags, so no R2 Table T cell is `n/c`. The `[t4]` mapping takes R2's `route`
output as `y` (the kept-weighted sum). R2's SGD tensor blocks (identical numbers to the AdamW blocks) were not used, per
brief.

## Not convertible / not comparable

None not convertible. Not comparable: R3 on the four Table T sub-expression rows (12 cells, 1 of them a DIFF between R1
and R2); counted as AGREE/DIFF on the two answers that give a value.
