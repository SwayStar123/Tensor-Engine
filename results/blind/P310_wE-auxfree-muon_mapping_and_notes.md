# P310-wE-auxfree-muon mapping and notes

## Mapping

| Label | Source | Input |
|---|---|---|
| R1 | sol | `results/pro_answers/P310-wE-auxfree-muon-sol.txt` |
| R2 | engine | `results/pro_answers/P310-wE-auxfree-muon-engine.txt` |
| R3 | astra | `results/pro_answers/P310-wE-auxfree-muon-astra.txt` |

## Table selection and row coverage

- The supplied question labels its only table **Table 1**, with Muon on eight tensors and AdamW on five. All three answers give this assignment. For R2, the optimizer-per-parameter block identifies both assignments. Its Muon entries identify Nesterov momentum, Newton–Schulz orthogonalization and the prescribed shape scaling. Its three expert rows are stacks of `E` matrices and use the question’s member-wise update convention.
- R2 prints `blocks.0` and R1/R3 print `blocks.*`. The question fixes depth at one, so `blocks.*` denotes only `blocks.0`. There are 13 named tensors, of which three have an internal expert index. No answer distinguishes members of those stacks. The balance buffer and the disabled shared expert supply no named-parameter rows.
- The axes are `n` and `E`, with no batch, duration, depth, granularity or rank scaling requested in this case.

## Conversions applied

- **R1 (sol).** Rendered `(n, E)` exponent pairs as rational monomials. Preserved the Gaussian router’s `n^-1/2 f(E)` and the exact factor `f(E) = sqrt(log(4)/log(E))`. Rewrote the named router factor `R = sqrt(n max(n, E))` to `max(E^1/2 n^1/2, n)` in the decay cell and its inverse to `min(E^-1/2 n^-1/2, n^-1)` in the LR cell. Rendered deterministic gains as `const Θ(1)` and fixed coefficients as `1` where present in the update. Prefixed Muon ε with `NS:`.
- **R2 (engine).** Used the `format_table` values, reading `adam` as the AdamW update with decoupled decay specified for the input. Renamed `width` to `n` wherever needed and `experts` to `E`. Preserved all `min` and `max` expressions and retained every expert ε value in Frobenius-norm units with the `NS:` prefix. Rendered `n^(-1/2)` and `n^(1/2)` as `n^-1/2` and `n^1/2`. Interpreted the three norm gains’ init `1` as `const Θ(1)` and the token embedding’s init `1` as an order-one random entry scale. Used `1` for each applicable momentum coefficient.
- **R3 (astra).** Rewrote its `R` and `R^-1` in the same exact min/max form as R1. Its norm entries “0, value 1” give zero standard deviation and a deterministic gain value of 1, recorded as `const Θ(1)`. Its token embedding entry `1` gives an order-one random entry scale. The prose fixes all applicable momentum coefficients, recorded as `1`. Prefixed Muon ε with `NS:`.
- The forward gauge, extra residual multipliers, AdamW ε placement, Muon ε units, Muon LR shape convention and decoupled λ all required identity maps. No rescaling of parameters, gradients, moments, ε, learning rates or decay was applied. The exact router notation equivalence and its effect on the updates are written in the cells file.

## Extraction readings and qualifications

- **R2 router initialization.** The table specifies `min(E^1/2 n^-1, n^-1/2)`. The assumptions describe a coherent response of the initialized router and output matrices to learned input changes at generic tuned constants. They give no separate formula or explicit correction for the router initializer. The table does not specify an initializer distribution for that entry. R1 specifies Gaussian entries, and R3 retains the source’s bounded uniform draws. The distributions accompany their stated σ scaling rationales.
- **Routed-expert ε.** R1 and R3 explicitly size it on a nonzero initial gradient conditional on a hit. R2’s table gives `E^-1/2` for all three normalized expert matrices. Its assumptions give balanced exposure and include a qualification that the expert’s chance of being hit can fall at fixed token count. An RMS that includes inactive experts would be consistent with the `E^-1/2` factor relative to an order-one active norm. The source does not identify that RMS as the exact reporting statistic for these entries. Kept the table value and classified the difference as substantive for the same tuned ε.
- **Attainment and gradient timing.** R1 and R3 qualify their update statements by the presence of training signal and discuss first nonzero gradients at initialization. R2 states separate assumptions about balanced exposure, per-step selection and gradients or changes after the first step. It flags that the per-step selection premise can fail as the number of experts grows. These statements qualify the answers’ interpretations of the limit. They provide no replacement table cells. R2’s `stated:` and `unresolved:` blocks are treated as assumptions and diagnostics.
- **Table and prose.** R1’s and R3’s router LR/decay piecewise statements equal their table entries exactly. Their comments on smaller damping and on zero or negligible decay give alternatives to the displayed tracking and fixed-shrink choices. The displayed choices supply the cells. R2’s assumptions do not explicitly correct a printed cell.
- **Fixed moments.** The `1−β1` column displays Muon’s sole `1−β` on its eight rows. R2 prints `1` in both generic beta columns. For Muon its update description specifies only one coefficient (0.95). R1 and R3 likewise fix the sole Muon coefficient and both AdamW betas. The second generic column on Muon rows was read as a placeholder and is represented by `N/A` for all sources.

## Not convertible or not comparable

All applicable cells map to the canonical units and gauge. The eight Muon `1−β2` cells are `n/c` because the recipe has no second coefficient. The expert ε values are comparable as choices for the same hyperparameter despite their different stated conditioning. Update assignments agree on all 13 rows.
