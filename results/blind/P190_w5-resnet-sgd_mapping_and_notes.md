# P190-w5-resnet-sgd blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | engine | `results/pro_answers/P190-w5-resnet-sgd-engine.txt` |
| R2 | astra | `results/pro_answers/P190-w5-resnet-sgd-astra.txt` |
| R3 | sol | `results/pro_answers/P190-w5-resnet-sgd-sol.txt` |

## Conversions applied

- **R1 (engine):** none. Gauge `mup` with every multiplier 1 and no branch multiplier; its `conv2.weight` row (init
  L^-1 n^(-1/2), lr L^-1, wd L) is already in the canonical gauge. Axis names rewritten: width → n, depth → L.
- **R2 (astra):** residual-branch multiplier 1/L after `conv2` (its Table 1). Converted `blocks.*.conv2.weight` only:
  σ × L^-1, η × L^-2, λ × L² (exact reparametrisation V = W/L; argument in the cells file). R2's own "Table 2" (forward
  unchanged) gives exactly the converted row (σ (−1/2,−1), η (0,−1), λ (0,1)); used as a check, it matches.
- **R3 (sol):** the same 1/L multiplier after `conv2`, before the skip add. Same conversion applied to
  `blocks.*.conv2.weight` (raw σ (−1/2,0), η (0,1), λ (0,−1) → n^-1/2 L^-1, L^-1, L). R3 gives no converted table itself.
- All other rows of R2 and R3 carry over unchanged (identical trajectory; branch interiors upstream of the multiplier see
  identical gradients in both gauges).

## Extraction ambiguities and readings

- **R1 block rows** are printed for `blocks.0.*` only: the base build has L = 1, so there is one block. Read as `blocks.*`
  (all indices identical), consistent with R1's stated assumption that depth is read from the stack structure with
  identical repeated blocks.
- **R1 init `1`:** for `bn1/bn2/bn_f.weight` (constant-init gains) read as `const Θ(1)`; for `stem.weight` (random, fixed
  fan-in 27) read as std held at its reference value (exponent 0); for `head.bias` (random in PyTorch's default, uniform
  ±fan_in^-1/2) read the same way, exponent 0, i.e. hold the base std rather than follow the default n^-1/2. Either reading
  of `1` (order-one entries, or constant) gives exponent 0, so the DIFF does not depend on it.
- **R2 BN inits:** its σ column says "Zero exactly" for all six BN affine rows (weight and bias); its prose says
  "deterministic BN gains of one and biases of zero ... zero standard deviation". Read as weights `const Θ(1)`, biases `0`.
- **R2 `head.bias` init:** table "(−1/2, 0), default retained"; prose "The `head.bias` init exponent is undetermined by
  feature transfer. Its default works, as would zero or a bounded width-independent initialization." The prose qualifies
  rather than corrects the table, so the table value n^-1/2 is used and the prose quoted in the DIFF list.
- **R3 `head.bias` init:** table "(0,0) to preserve the reference std"; prose says the default (−1/2,0) and zero are also
  admissible. Table value used (`1`).
- **β:** R1 prints 1-beta1 `1` and 1-beta2 `1`. R2: "momentum coefficient β = 0.9 with powers (0,0) ... SGD has no ε or β2".
  R3: "SGD has no ε, β1, or β2 for any row. Heavy-ball momentum stays at β = 0.9, with powers (0,0)". Canonical: the heavy-ball
  β goes in 1−β1 (`1` for all); 1−β2 is `N/A` for all (R1's `1` there refers to a hyperparameter the question's optimizer does
  not have; recorded as N/A so it neither counts as agreement on a value nor reveals the source).
- **ε:** R1 `-`; R2 and R3 say SGD has none. All `N/A`. BatchNorm's own numerical ε is fixed in R2/R3 prose; R1 gives none.
- **λ:** R2 and R3 both note that the amount of decay is not fixed by stability / feature learning and that their column
  preserves ηλ (zero decay stays zero). R1's λ also equals the inverse of its η in every row. Not a DIFF.
- **head.weight init:** all three n^-1; R2 and R3 say to rescale PyTorch's default by √(16/n). R1 gives n^-1 only.
- **R1 `stated:` list** (assumptions, not cells) is partly truncated in the file; one entry, 'inits held on joint rays',
  lists `head.bias` with other parameters but its statement text is cut off, so it is not used as R1's reason for the
  `head.bias` cell. `unresolved: []`.

## Not convertible / not comparable

- None. Every cell of every answer mapped to the canonical gauge; the only multiplier introduced (1/L after `conv2`) sits on
  the output of a single bias-free linear map and converts exactly.
