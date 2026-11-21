# P310 Mixtral-style MoE canonical cell comparison

The three answers are R1, R2 and R3. Monomials give exponents in model width `n`, number of blocks `L`, and number of experts `E`. Omitted axes have exponent zero. The reference size is `(n, L, E) = (64, 1, 8)`. Batch size, sequence length and training horizon are fixed. `1` denotes no scaling, `0` denotes zero initialization, and `const Θ(1)` denotes a deterministic order-one initialization with zero standard deviation. `blocks.*` covers every block index. Each expert stack is one named parameter.

## Canonical gauge and conventions

- Every forward parameter multiplier is `μ = 1`. Both residual additions use the forward pass in the question as written.
- All three answers use AdamW on every parameter. The question specifies one optimizer table, Table 1.
- Adam uses `U = m̂ / (√v̂ + ε)`. An ε that tracks gradient entries of scale `s` scales as `s`. All three answers report ε in these units.
- Weight decay is decoupled, with `W ← (1 − ηλ)W − ηU`. The compared decay powers preserve the fractional shrinkage `ηλ` across sizes.
- The β columns report the scaling of `1−β1` and `1−β2`. The three answers use fixed betas, recorded as `1`.

## Conversion rules

### Absorbing the branch multipliers in R1 and R2

R1 and R2 place `c = L^-1` on the attention branch and on the MoE branch immediately before their respective residual additions. Each table reports unit parameter multipliers in this gauge. R3 already uses the canonical forward pass.

- **Attention.** The branch ends with the bias-free linear map `W_B y`, where `W_B` is `blocks.*.attn.wo.weight`. Replace this matrix by `W_C = c W_B` and remove the explicit branch multiplier. The increment is identical for every attention input.
- **MoE.** Let `h_e` be the SwiGLU feature of expert `e`, and let `a_e` be its renormalized routing weight for the token. The router and its selection depend on the input and router parameters. The selected values use the down-projection slices `W_B[e]`. For each token, `c Σ_e a_e W_B[e] h_e = Σ_e a_e (c W_B[e]) h_e`, summing over the selected experts. Thus `W_C[e] = c W_B[e]` for every slice of `blocks.*.moe.w_down` absorbs the multiplier exactly. The identity path, routing weights, and all gate and up projections are preserved by this substitution.

For either transformed parameter, write `g_B` and `g_C` for the gradients at corresponding weights. The chain rule gives `g_B = c g_C`. From zero moment initialization, or corresponding initial states, the bias-corrected moments satisfy `m̂_B = c m̂_C` and `v̂_B = c² v̂_C` at every step. Because `c > 0`, the scaled update direction obeys `m̂_B / (√v̂_B + ε_B) = m̂_C / (√v̂_C + ε_B/c)`. Multiplying the entire original update by `c` therefore yields the canonical update with the following hyperparameters.

| Quantity | Exact map | R1 and R2 before conversion, both exit roles | R1 and R2 after conversion, both exit roles |
|---|---|---|---|
| Init σ | `σ_C = c σ_B` | `n^-1/2` | `n^-1/2 L^-1` |
| Learning rate η | `η_C = c η_B` | `n^-1` | `n^-1 L^-1` |
| Adam ε | `ε_C = ε_B/c` | `n^-1 L^-1` | `n^-1` |
| Weight decay λ | `λ_C = λ_B/c` | `n` | `n L` |

The decay relation preserves `η_Cλ_C = η_Bλ_B`. Betas and bias-correction steps carry over. Every other parameter has the same gradient and Adam state at corresponding weights, including the router and the two gains upstream of the transformed maps. The factor in the branch adjoint is now carried by the scaled exit parameter, so ε for those other parameters carries over at its original scale. With corresponding initialization, this gives the same forward values, routing decisions and training trajectory in exact arithmetic with the same tie-breaking.

### Notation and scope of the entries

Exponent triples are written as monomials. Order-one random initialization is recorded as `1`, and unit RMSNorm gains are recorded as `const Θ(1)`. Scaling of an initialization alone belongs to the σ column.

R1 and R2 tabulate ε against typical nonzero initial gradients. For the routed tensors this means an initially selected row or slice with a nonzero gradient. R1 also gives the router’s later target as `L^-1 A`, where `A` is the characteristic bias-corrected RMS of the finite contrast-gradient history, evaluated over active coordinates with the factor `L^-1` removed. R2 describes the possibility of a later `n^0` contrast before branch scaling under alignment, as well as suppression by cancellation, and gives its tabulated exponent for initialization. The router row’s numerical comparison uses the reported initial power for R1 and R2.

## DIFF list

| Kind | Cells or scope | Description |
|---|---|---|
| Substantive | Adam ε for `blocks.*.moe.w_gate`, `blocks.*.moe.w_up`, `blocks.*.moe.w_down` (3 cells) | R1 and R2 give `E^0` on a hit with the fixed token divisor. R3 gives `E^-1/2` for each of the three tensors, assumes selection probability `2/E` independently across token positions under balanced exposure, and leaves the hit conditioning of these ε cells unspecified. The `n` and `L` powers agree in the canonical gauge. |
| Substantive | Adam ε for `blocks.*.moe.router.weight` (1 cell) | R1 and R2 use the typical nonzero initial gradient of a selected router row, with the selected-pair contraction giving `n^-1/2` and renormalization canceling the full-softmax denominator. R3 also gives `n^-1/2 L^-1` and includes `E^-1/2`. R3 qualifies the router result as a product of separate axis scalings whose maximality was unchecked. |
| Scope qualification | Expert and router-row updates under sparse selection | R1 and R2 give learning rates conditional on selection. With a fixed horizon of `S` steps, at most `512S` distinct experts in a block can be selected, giving probability at most `min(1, 512S/E)` for any specified expert under exchangeability. R3’s reported changes for individual members assume selection at every step, with a caveat about smaller expected changes when hits become sparse. The numerical learning rates agree and the optimizer assignment is AdamW throughout. |
| Convention, reconciled | Both branch exit roles | R1 and R2 write explicit `L^-1` branch multipliers. Absorbing them makes the exit σ, η, ε depth power, and λ agree with R3. The expert down-projection ε still differs in its `E` power. |
| Extraction, reconciled | All three kinds of RMSNorm gain | The reported zero standard deviation of an all-ones gain and a unit constant initialization describe the same initialization. All three are recorded as `const Θ(1)`. |

The four differing cells compare proposed values of the same AdamW hyperparameter. Their gradient-statistic and selection qualifications are documented above.

## AGREE counts

Counts are per parameter role and quantity, with block wildcards counted once. The uniform AdamW assignment is displayed in the full table.

| Table | Quantity | AGREE | DIFF | n/c |
| --- | --- | ---: | ---: | ---: |
| AdamW | Init σ | 13 | 0 | 0 |
| AdamW | Forward μ | 13 | 0 | 0 |
| AdamW | Learning rate η | 13 | 0 | 0 |
| AdamW | Adam ε | 9 | 4 | 0 |
| AdamW | Weight decay λ | 13 | 0 | 0 |
| AdamW | 1−β1 | 13 | 0 | 0 |
| AdamW | 1−β2 | 13 | 0 | 0 |
| **Total** |  | **87** | **4** | **0** |

## Raw DIFF cells

Entries below are in the reported gauges, expressed in a common notation. In particular, R1 and R2's raw down-projection ε still has the explicit branch multiplier's depth factor. Canonical values are in the full table.

| Table | Parameter | Quantity | R1 | R2 | R3 |
| --- | --- | --- | --- | --- | --- |
| AdamW | `blocks.*.moe.router.weight` | Adam ε | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1 E^-1/2` |
| AdamW | `blocks.*.moe.w_gate` | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1 E^-1/2` |
| AdamW | `blocks.*.moe.w_up` | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1 E^-1/2` |
| AdamW | `blocks.*.moe.w_down` | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 E^-1/2` |

## Full canonical cell table

### Table 1 · AdamW

| Parameter | Update | Quantity | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | Init σ | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | Learning rate η | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | Adam ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `tok.weight` | AdamW | Weight decay λ | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `tok.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Learning rate η | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | Weight decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | AdamW | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wq.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | AdamW | Learning rate η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.attn.wq.weight` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.attn.wq.weight` | AdamW | Weight decay λ | `n` | `n` | `n` | AGREE |
| `blocks.*.attn.wq.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wk.weight` | AdamW | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wk.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wk.weight` | AdamW | Learning rate η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.attn.wk.weight` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.attn.wk.weight` | AdamW | Weight decay λ | `n` | `n` | `n` | AGREE |
| `blocks.*.attn.wk.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wk.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wv.weight` | AdamW | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wv.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wv.weight` | AdamW | Learning rate η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.attn.wv.weight` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.attn.wv.weight` | AdamW | Weight decay λ | `n` | `n` | `n` | AGREE |
| `blocks.*.attn.wv.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wv.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wo.weight` | AdamW | Init σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.attn.wo.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wo.weight` | AdamW | Learning rate η | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.attn.wo.weight` | AdamW | Adam ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.attn.wo.weight` | AdamW | Weight decay λ | `n L` | `n L` | `n L` | AGREE |
| `blocks.*.attn.wo.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wo.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Learning rate η | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | Weight decay λ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | AdamW | Init σ | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.moe.router.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | AdamW | Learning rate η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.moe.router.weight` | AdamW | Adam ε | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1 E^-1/2` | DIFF |
| `blocks.*.moe.router.weight` | AdamW | Weight decay λ | `n` | `n` | `n` | AGREE |
| `blocks.*.moe.router.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_gate` | AdamW | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.w_gate` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_gate` | AdamW | Learning rate η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.moe.w_gate` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1 E^-1/2` | DIFF |
| `blocks.*.moe.w_gate` | AdamW | Weight decay λ | `n` | `n` | `n` | AGREE |
| `blocks.*.moe.w_gate` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_gate` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_up` | AdamW | Init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.w_up` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_up` | AdamW | Learning rate η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.moe.w_up` | AdamW | Adam ε | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1 E^-1/2` | DIFF |
| `blocks.*.moe.w_up` | AdamW | Weight decay λ | `n` | `n` | `n` | AGREE |
| `blocks.*.moe.w_up` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_up` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_down` | AdamW | Init σ | `n^-1/2 L^-1` | `n^-1/2 L^-1` | `n^-1/2 L^-1` | AGREE |
| `blocks.*.moe.w_down` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_down` | AdamW | Learning rate η | `n^-1 L^-1` | `n^-1 L^-1` | `n^-1 L^-1` | AGREE |
| `blocks.*.moe.w_down` | AdamW | Adam ε | `n^-1` | `n^-1` | `n^-1 E^-1/2` | DIFF |
| `blocks.*.moe.w_down` | AdamW | Weight decay λ | `n L` | `n L` | `n L` | AGREE |
| `blocks.*.moe.w_down` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_down` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | Init σ | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `norm.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | Learning rate η | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | Adam ε | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `norm.weight` | AdamW | Weight decay λ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | Init σ | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | AdamW | Forward μ | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | Learning rate η | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | AdamW | Adam ε | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | Weight decay λ | `n` | `n` | `n` | AGREE |
| `out.weight` | AdamW | 1−β1 | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | 1−β2 | `1` | `1` | `1` | AGREE |
