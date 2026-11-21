# P310 Llama and Lion mapping and extraction notes

## Mapping

| Label | Source | File |
|---|---|---|
| R1 | sol | `results/pro_answers/P310-wE-llama-bd-lion-sol.txt` |
| R2 | astra | `results/pro_answers/P310-wE-llama-bd-lion-astra.txt` |
| R3 | engine | `results/pro_answers/P310-wE-llama-bd-lion-engine.txt` |

## Conversions applied

- **R1 (sol).** The per-parameter multipliers are all one, and the prose explicitly places `L^-1` immediately before each attention and SwiGLU residual addition. For every `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`, store `W_c = L^-1 W_s`. The final bias-free linear map absorbs the multiplier exactly. The source gradient and EMA are `L^-1` times their canonical counterparts, so the Lion sign is identical. Multiply init std and η by `L^-1`, multiply λ by `L`, and remove the extra branch multiplier. This preserves `ηλ` and the full trajectory. ε remains inapplicable, and both beta gaps and all other parameters' cells carry over unchanged. The exact finite-run η factor carries over as well, since the rescaling is independent of `B,D` and the gradient mean-to-noise ratio and the decay retention are invariant.
- **R2 (astra).** The Table 1 exit values already include the equivalent `W_c = L^-1 W_s` map. The prose also says it is already absorbed into `wo.weight` and `w2.weight`. Applying the map again would duplicate their depth factors. Expand grouped parameter names to separate rows.
- **R3 (engine).** Take the `LION_BD` table as already canonical. All multipliers are one, and only the two residual exit roles carry depth powers. Read the monomials in `n,L,B,D` (the table already uses `B` and `D`, corresponding to batch and tokens in its metadata). The table-level Lion assignment applies to all rows. There is no separate optimizer-per-parameter block in this answer.
- **All sources.** Normalize tuple or monomial spelling, fixed beta gaps, deterministic gain initialization and ε applicability. The update is Lion throughout. There is no ε unit conversion, optimizer shape conversion, or decay-convention conversion.

## Extraction and table/prose readings

- In R3, init `1` is random order-one entries for `tok.weight`. At the three source-default RMSNorm gains (`blocks.*.attn_norm.weight`, `blocks.*.mlp_norm.weight`, `norm.weight`), it is a deterministic unit value and becomes `const Θ(1)`. R1 and R2 explicitly describe exactly zero std with gain value one. R3's ε dashes and the other answers' irrelevant ε become `N/A`. R3 reports both beta-gap powers as `1`. R1 and R2 specify fixed betas across the four axes, including in R2's prose for the whole table.
- R1's prose depth exponents of zero for rates refer to the explicit-multiplier coordinates and match its raw table. R2's separate “Table 2” covers supplementary `B,D` cases for Lion, with no second optimizer in the question. Neither source's finite-run prose overrides its primary reported monomial. R1's `R(S,r;p)` is the RMS sum, while R2's `H(B,D)` is its reciprocal and R2's `R` denotes retention. Use `p` for the retention and `H` for the reciprocal RMS in the blinded file.
- R1 and R2 qualify their decay columns by matching run retention. Both say the scaling is undetermined from the feature-learning and noise criteria alone, and both give the exact retention formula. The conditional values are distinct from the undetermined case. R3 reports a decay monomial without an exact retention formula or an explicit separate undetermined case. Its monomial agrees with the tabulated fixed-retention powers. The matching powers alone do not establish R3's exact transfer rule.
- R1 and R2 discuss cumulative Lion step length and nearly constant signs as alternative cases. R2 further mentions stationary mean drift in the absence of decay as a separate target. Both give the same finite-run RMS rule with zero initial momentum. R1 explicitly allows averaging entry-specific squared RMS sums at the tensor level. These qualifications are retained as scope, with the reported power-law cells as the primary comparison.
- R3 gives block index zero at its reference depth and describes repeated blocks with identical operations. No input distinguishes a block index in the exponents, so the comparison uses wildcards for all nine block parameter roles. Per-head query/key normalization is functional and adds no parameter rows. The table covers 12 roles with seven hyperparameters each.
- R3's training metadata and `stated:` / `unresolved:` text are supporting statements. Its `axis_ranges` for batch and tokens are both `(1,1)`, and `stationary_response`, `stationary_mean_response` and `integrated_covariance` are `None`. The metadata do not give an exact finite-run transfer factor and do not assert that saturation is impossible over all admissible runs. No extra exponents were inferred from the assumptions.

## Not convertible or not comparable

- Every reported hyperparameter cell maps into the canonical gauge. All optimizer assignments match the question.
- R3's additional finite-run rule is unreported for η and λ across all 12 roles. The 24 supplementary comparisons are scope / `n/c`, with 84 AGREE in the primary comparison. There is no reported finite-run formula from R3 to convert.
