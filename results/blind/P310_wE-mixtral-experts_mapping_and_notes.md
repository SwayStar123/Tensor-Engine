# P310 Mixtral-style MoE mapping and notes

This file contains the source identities.

## Mapping

| Label | Source | File |
|---|---|---|
| R1 | sol | `results/pro_answers/P310-wE-mixtral-experts-sol.txt` |
| R2 | astra | `results/pro_answers/P310-wE-mixtral-experts-astra.txt` |
| R3 | engine | `results/pro_answers/P310-wE-mixtral-experts-engine.txt` |

## Conversions applied

- **R1 (sol).** Converted exponent triples in `(n,L,E)` order to monomials. The table reports unit parameter multipliers and the prose places `c_L = L^-1` on both residual branches. Absorbed this scalar in `blocks.*.attn.wo.weight` and in every slice of `blocks.*.moe.w_down`. For each exit, applied `σ × L^-1`, `η × L^-1`, `ε × L`, and `λ × L` to the tabulated values. The exact map is `W_C = L^-1 W_B` and the gradients of all other parameters are identical at corresponding points. Recorded the fixed betas as unit powers of their complements.
- **R2 (astra).** Converted exponent triples in the same axis order and applied the same two exit maps with the same four factors, using the prose's explicit multiplier after each branch (after the selected-expert sum in MoE). The rest of its numerical cells carry over directly. Recorded the fixed betas as unit powers of their complements.
- **R3 (engine).** The table already uses the canonical gauge, the outside-root Adam ε, and learning rates multiplying the question's Adam update. Kept its powers, rewrote `experts` as `E`, and standardized factor order and notation. Its lone printed block is `blocks.0` at the reference depth of one. The stated structural-depth interpretation repeats the same operations and rules in each block, so the block index was generalized to `*`. The two beta columns already report `1−β1` and `1−β2`.

All three use decoupled decay and report powers preserving `ηλ`. No inside-root ε conversion was applied. The exit ε conversion in R1 and R2 comes from the changed stored parameter and its gradient.

## Extraction ambiguities and readings

- **Question and coverage.** The actual question gives Table 1 only, with AdamW throughout. All three answer that table. R3 has one AdamW header and no separate optimizer assignment block in this file. The question's model and the supplied standalone model have the same parameter roles. The three stacked expert tensors are each one named parameter per block. No source differentiates indices within a block role, and no extra axes beyond `n,L,E` are scaled. The optional shared expert is disabled and the routing balance is a buffer.
- **Init notation.** R1 and R2 give all-ones RMSNorm gains and zero std. R3's init `1` for `blocks.*.attn_norm.weight`, `blocks.*.moe_norm.weight`, and `norm.weight` is read as the source's deterministic unit gain, represented as `const Θ(1)` for all three. In contrast, the random embedding init `1` for `tok.weight` is an order-one entry std, matching the zero exponent triplets. There are no zero-initialized parameters in the extracted tables. R1's `sqrt(64/n)` adjustment for the router and readout is explicitly init-only. R2 states bounded router entries. Both report the same router std exponent in their tables.
- **R1 (sol) and R2 (astra) routed ε.** R1's table preamble applies typical nonzero initial gradients across the ε column, and its router cell explicitly adds the later `c_L A` target. The router is an upstream parameter and its ε and the definition of `A` carry over under the exit reparametrization. R2 marks expert entries as on-hit and its router entry as an initial hit, within the table's initialization convention. Its prose discusses the potentially different later contrast scale without supplying a unique replacement exponent. Both discuss a logarithmic Gaussian initialization example under an additional top-two gap objective. Their actual router init cells give `n^-1`.
- **R3 (engine) routed ε.** The printed table gives the factor `E^-1/2` on all four routed parameter roles, and no such factor on the MoE norm. The table does not label these terms as explicitly conditional on a hit or as unconditional gradient RMS. The assumptions refer to balanced exposure and independence across positions, and separately flag per-member update results when selection on every step fails. These qualifications are retained without substituting a new exponent or inferring an exact statistic from the `E^-1/2` factor.
- **R3 router footnote.** The terminal `*` in `blocks.0.moe.router.weight*` is a qualification marker. The answer identifies the router as using a product of separate axis scalings and flags that maximality has not been checked. The table values stand. The `stated:` and `unresolved:` lists are assumptions or qualifications rather than entries. No table/prose correction was identified in any answer.

## Convertibility and comparability

All 91 cells map into the canonical gauge and are comparable as hyperparameter proposals. The four differences are in Adam ε for the router, gate, up and down tensors. The scope qualification concerns selection and the gradient statistic used to set ε. It carries no change to the optimizer assignment and no cell is marked `n/c`.
