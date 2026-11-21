# P310 pre-activation ResNet · mapping and extraction notes

For the normaliser’s records. The blind comparison is in `P310_wE-resnet-normuon_cells.md`.

## Mapping

| Label | Source | File |
|---|---|---|
| R1 | engine | `results/pro_answers/P310-wE-resnet-normuon-engine.txt` |
| R2 | astra | `results/pro_answers/P310-wE-resnet-normuon-astra.txt` |
| R3 | sol | `results/pro_answers/P310-wE-resnet-normuon-sol.txt` |

## Conversions by source

- **R1.** Canonical forward gauge as reported. Transcribed the displayed powers into `n` and `L` without changing exponents. AdamW ε is outside the square root. The NorMuon assignment and final RMS of 0.2 give the question’s LR convention, and the displayed decay uses the question’s decoupled convention. No shape, decay-convention, or ε-unit conversion. The optimizer listing calls the remaining update `adam`, read as AdamW with the stated decoupled decay. Both moment complements are `1`.
- **R2.** Absorbed `L^-1` at the output of the bias-free `conv2` by setting `W = L^-1 W_B` for each exit. The raw `conv2` triple `(σ, η, λ) = (n^-1/2, n^-1, n)` becomes `(n^-1/2 L^-1, n^-1 L^-1, n L)`. The exact mapped exit update uses `L ε_B` for Newton–Schulz and `ε_B` for row damping. Its shared positive scalar is not convertible for general `L`. Kept the reported `conv1` shared rule, the AdamW entries, and the two fixed momentum complements as `1` on each row. The one-time head initializer adjustment is already represented by the reported `n^-1` init standard deviation.
- **R3.** Applied the same exit conversion to the same raw `(σ, η, λ)` values. Rewrote `1/max(n/16,L)` as the identical `min((n/16)^-1,L^-1)` in the canonical comparison and preserved the reciprocal maximum in the raw table. The exact exit step again needs two damping constants. Kept the other parameter settings, including AdamW ε in gradient units, and transcribed fixed optimizer coefficients as `1`. The discussion of a separate crossover that preserves only the row ratio is conditional and does not replace the shared rule.

The exact step and gradient argument, including unchanged settings for every other parameter, appears in the cells file. Its trajectory identity uses the two-constant image of the exit step. The compared exit LR is the mapped coefficient on an update of entry RMS 0.2 and the compared decay preserves per-step shrinkage. Neither comparison assumes that a one-scalar update reproduces that direction.

## Extraction readings

- The question names only Table 1, with NorMuon on the two block convolutions and AdamW on the remaining nine roles. R2’s heading “Table 2. Gradient scales and the reason for each update” introduces supporting gradient and LR reasoning. The optimizer assignments come from its hyperparameter table. All three assignments agree with the question.
- R1 prints the block at index 0 at the reference depth of 1 and describes the stack as structurally repeated with identical operations. Read those entries as role-wise rules for all indices. R2 and R3 use wildcards directly. No answer supplies a distinct prescription for any block index.
- R1’s `1` for BatchNorm weights was read as scale exponent zero on a deterministic gain, and its `0` for the BatchNorm biases as exact zero. R2 and R3 specify those values explicitly. R1’s `1` for `stem.weight` and `head.bias` was read as order-one random scale, since the corresponding initializations are random. Neither R2 nor R3 requires a deterministic head-bias initialization.
- R1’s NorMuon ε is read as the shared scalar in the question’s update. The optimizer listing has Newton–Schulz, a row second moment and final unit-RMS scaling. Its assumptions explicitly describe one ε shared across the inner normalization and the row square root. The label `NS: … (shared)` identifies the first use and preserves the second use. R1 reports `min(L^-1, n^-1/2)` for `conv1` and `n^-1/2` for `conv2`. These were kept separately, with no square-root conversion. The full-rank, comparable-singular-value, overlap and shared-damping statements were treated as assumptions accompanying the values.
- R2’s `head.bias` table lists `n^-1/2`, the optional default. Its prose also permits zero and bounded width-independent initialization. R3’s table says undetermined with the default admissible, and its prose says the bias only needs to be bounded. The comparison retains each table’s prescription with its qualifier. The distinction receives a DIFF even though the stated admissible choices overlap.
- R2 and R3 describe their shared NorMuon ε rules as ways to limit damping, while their prose allows smaller values and leaves ε undetermined by update amplitude alone. The comparison uses the tabulated rule in each case and treats that prose as a qualification. R2 and R3 also qualify the decay powers as preserving `ηλ`. R1’s assumptions and unresolved fields do not supply further cells.

## Not convertible or not comparable

Only the canonical shared ε for `blocks.*.conv2.weight` is not comparable across all three answers. R2 and R3 each give a raw scalar in their own gauge. Its exact image in the source forward uses two constants with ratio `L`, so neither gives an exact positive canonical scalar across depths. R1’s raw shared value remains visible in that row. The convention-only residual multiplier and `conv2` init differences resolve. There are no optimizer-assignment scope disagreements.
