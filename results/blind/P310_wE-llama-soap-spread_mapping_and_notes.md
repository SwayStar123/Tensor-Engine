# P310 Llama SOAP/AdamW mapping and extraction notes

Keep this file separate from the referee's cell comparison.

## Mapping

| Label | Source | File |
|---|---|---|
| R1 | engine | `results/pro_answers/P310-wE-llama-soap-spread-engine.txt` |
| R2 | astra | `results/pro_answers/P310-wE-llama-soap-spread-astra.txt` |
| R3 | sol | `results/pro_answers/P310-wE-llama-soap-spread-sol.txt` |

## Conversions by source

- **R1 (engine).** The tabulated parameter multipliers are one and the branch exits already carry the depth powers in their weights and optimizer settings. Read this as the canonical forward gauge. Rewrote exponents into `n^a L^b` with the reference point understood. Kept every ε as reported since it has the question's outside-root meaning. The embedding shape is displayed as `n × 50304`, the transpose of the stored `50304 × n`. Matched `tok.weight` by name and read the shape as the lookup orientation. The SOAP transpose symmetry in the cells file covers either orientation without changing a scalar exponent.
- **R2 (astra).** Converted the exponent pairs into monomials and absorbed the explicit `L^-1` branch factors into `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`. For each exit, raw `(σ, μ, η, ε, λ) = (n^-1/2, 1, 1, L^-1, 1)` maps to `(n^-1/2 L^-1, 1, L^-1, 1, L)`. Both betas and all non-exit settings carry over, including the AdamW ε for the gains. The exit ε rescaling is due to the gradient change under the gauge map.
- **R3 (sol).** Applied the same pair notation and the same two exit conversions to the same raw values as for R2. Both betas and all non-exit settings carry over. R2 and R3 separately state unit parameter multipliers and a branch output factor, so their table's `μ = 1` and the prose branch factor describe different locations.
- **All sources.** The question has one mixed table. SOAP uses the same ε in the shifted covariances and outside the rotated second-moment square root. AdamW ε is also outside the root. No root-unit or update-shape conversion applies. The reported decay powers preserve the decoupled shrinkage `ηλ`. R2 and R3 state that a zero reference decay can stay zero, while their table gives the transfer powers for a nonzero tuned decay.

## Readings and ambiguities

- **Parameter coverage.** The model has `9L + 3` named tensors, with nine repeating roles and three global roles. There are no bias tensors or learned gains in the functional Q/K normalization. R1 prints index zero only, at the base depth `L = 1`. Its stated structural depth rule treats the block as repeated with identical operations, so the comparison reads each `blocks.0` line as the common rule for its role. R2 and R3 use wildcards. No answer gives a distinct value for any other block index.
- **Update assignment.** R2 and R3 explicitly use SOAP on matrices and AdamW on RMSNorm gains. The R1 file has a single `SOAP_REFRESH` table and omits the “optimizer per parameter” block mentioned in the generic format description. Read its matrix rows as SOAP and its vector gain rows as AdamW from the requested recipe and their coordinate-gradient ε values. The two-sided SOAP prescription applies to matrices, and R1 gives no alternate update for the vectors. The gain assignment is inferred and contributes to the 12 update agreements.
- **Initialization.** R1's init `1` on the three RMSNorm rows denotes deterministic order-one gains. The source initializes them to one, and R2 and R3 explicitly give gain one and standard deviation zero. These are `const Θ(1)`. R1's init `1` on the random embedding is an order-one standard deviation and stays `1`. All three recommend an `n^-1` readout init in place of the default width power.
- **Betas.** R1 supplies two `1` entries per row. R2 and R3 specify the fixed betas once for every row. All entries are `1` for `1−β1` and `1−β2`. The displayed powers are relative to the tuned reference values.
- **Rank treatment in R1.** The assumption list calls for a per-step gradient rank budget `R` at least every fan, comparable counted singular values and a rank reading `min(R, fan_in, fan_out)` at the base build. It also mentions raw gradient support and finite-precision sensitivity to a degenerate eigenbasis. These are premises, not a conditional correction to the printed table or a stated count of nonzero entries in the refreshed SOAP basis. The R1 K/V ε cells therefore retain `n^-1/2 L^-1` as printed.
- **Rank treatment in R2 and R3.** Both discuss the K/V cap `r = min(n/4, 256)` on the proportional family, the 248-query cap for Q, and the distinct-token cap for embeddings. R2 additionally records the zero-sum logit-gradient cap for the readout. R3 gives `k = 64 max(1, floor(n/256))` for the source's stored K/V output fan, including its plateau at 256 on the constructor's width grid. Both distinguish the per-step rank from the cumulative covariance spans and leave rotated support unspecified.
- **Table versus rank prose.** R2 gives a sample K/V first-step η factor `√(64/r)` relative to `n = 256`, under cap attainment, input overlap and negligible shrinkage on the active directions. Its alternate first-step ε calibration is `‖G‖_F/√r`. R3 gives `η ∝ √(a d_X/(b r))` under comparable input singular values and order-one active response, with K/V example `a = k, b = n, d_X = 256`. Its alternate K/V ε is `L^-1 √(k/(n r))`. R2 and R3 leave later finite-width transfer undetermined from rank alone. These are conditional examples alongside their asymptotic tables. Kept the tables' `η = 1` and `ε = L^-1` on K/V and did not insert either example as a correction. If a conditional η factor were used, their prose pairs it with reciprocal adjustment to λ.

## Not convertible or not comparable

Every parameter cell is convertible and comparable under the readings above. SOAP trajectory equivalence uses exact arithmetic and paired ordered eigenbases, including a common basis within tied eigenspaces. The input files give no conflicting tie-breaking rules. The rank assumptions and optional first-step formulas remain contextual, outside the 96 canonical cell comparisons.

The two canonical DIFF cells are the K/V SOAP ε values. The eight tabulated exit differences and two auxiliary branch factors are accounted for by the gauge map.
