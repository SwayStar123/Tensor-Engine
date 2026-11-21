# P310-wE-llama-bd-adafactor mapping and extraction notes

Keep this file separate from the blind comparison.

## Mapping

| Label | Source | Answer file |
|---|---|---|
| R1 | sol | `results/pro_answers/P310-wE-llama-bd-adafactor-sol.txt` |
| R2 | astra | `results/pro_answers/P310-wE-llama-bd-adafactor-astra.txt` |
| R3 | engine | `results/pro_answers/P310-wE-llama-bd-adafactor-engine.txt` |

## Conversions applied

- **R1.** Interpreted tuples in the reported order `(n,L,B,D)`. Expanded `z` to all zero exponents and `m` to `B D^-1` for both beta complements. Applied `W = L^-1 W_raw` to every `mixer.wo.weight` and `mlp.w2.weight`. On those rows multiplied σ and η by `L^-1`, ε1 by `L²`, and λ by `L`. The branch multipliers become 1, and all raw parameter μ values were already 1. The same squared-gradient units apply on every row. Preserved the reported B,D factors `F`, `F²` and `F^-1` for η, ε1 and λ, respectively, expressing them through `F = sqrt(K)` in the canonical comparison. Retained the exact memory and cumulative-decay formulas as stated, with canonical η when computing λ.
- **R2.** Joined its first table's `(n,L)` powers to its second table's `(B,D)` rules for each tensor, and expanded combined parameter rows. Applied the same `W = L^-1 W_raw` map as for R1 on all `mixer.wo.weight` and `mlp.w2.weight` rows. On those rows multiplied σ and η by `L^-1`, ε1 by `L²`, and λ by `L`. All raw parameter μ values were 1. Its floor already uses squared-gradient units. The reference-normalized B,D factors for η, ε1 and λ are `sqrt(u K)`, `K/(B/B₀)` and `sqrt(u/K)` at the stated scaling precision. The canonical tables display the equivalent leading monomials times the corresponding factors in `K`. Both beta complements have `(n,L)` powers zero and `(B,D)` powers `(1,-1)` while slow. The exact exponential beta and decay formulas agree with R1.
- **R3.** Kept its parameter μ = 1 and its Adafactor init, lr, ε1, wd and beta powers. Its Adafactor ε is the floor in `G² + ε1`. Reordered the factors as `n, L, B, D`, with batch `B` and total training tokens `D`. The displayed row and column orientation of `tok.weight` requires no change to the entries. No residual, ε-unit or update-shape conversion was applied.

For the two converted matrices, the raw leading powers are the same in R1 and R2.

| Quantity | R1 and R2 before conversion | Canonical leading power in all three |
|---|---|---|
| σ | n^-1/2 | n^-1/2 L^-1 |
| η | n^-1 B^1/2 D^-1/2 | n^-1 L^-1 B^1/2 D^-1/2 |
| ε1 | n^-2 L^-2 B^-1 | n^-2 B^-1 |
| λ | n B^1/2 D^-1/2 | n L B^1/2 D^-1/2 |

The cells file gives the exact state and trajectory equivalence, including the unchanged gradients and ε1 on every other tensor.

## Extraction and scope

- The question's sole optimizer table is Adafactor with momentum and update clipping on every parameter. R2's heading “Table 2” supplies only the B,D factors for the same Adafactor rows. R3 contains one `AF_BD (adafactor, …)` table and no separate per-parameter optimizer block. Its heading covers all 12 entries, consistent with both other answers. The AdamW and Muon provisions from the general brief do not enter this comparison.
- R3 prints only `blocks.0` for each block parameter. Its assumptions describe identical operations repeated by the stack and the structural depth reading. Read index 0 as representative of the reported rule for each repeated role. R1 and R2 use wildcards explicitly and none of the inputs distinguishes a block index. The 12 rows cover nine block roles plus `tok.weight`, `norm.weight` and `out.weight`. The question's functional QK normalization and RoPE supply no additional parameter tensors.
- R3 prints `1` for the deterministic RMSNorm gains `blocks.*.attn_norm.weight`, `blocks.*.mlp_norm.weight` and `norm.weight`. This is their constant order-one initialization, with std exactly zero and gain initialized to one as given explicitly by R1 and R2. R3 also prints `1` for the random embedding. On that row it is a genuinely order-one random initialization scale.
- R3 displays `tok.weight` as `n256 x f50304` whereas the stored embedding is `50304 × 256` at reference. The table does not establish whether this is only a display convention. Even if the same Adafactor update is computed on the transpose and mapped back, the row and column moments swap and the update is equivalent. No shape factor was inferred from the printed orientation.
- R1 and R2's statements about keeping the branch matrices' default initialization refer to their original multiplier gauge. In the canonical gauge their exits absorb the extra `L^-1` in std. Their tables and prose agree when read in that gauge. There was no conflicting per-parameter table/prose value to override.
- R3's `stated:` and `unresolved:` entries are assumptions. Its training metadata shows reference-only batch and token axis ranges, a disabled change in the noise-versus-signal setting, and a `mean_noise_ratio` entry of 0.5. These do not supply a reported crossover function for any cell. The monomials are recorded as printed, with no inferred per-tensor crossover constants or finite-run implementation.
- R1 uses a characteristic factored denominator to give the B,D scaling, and R2 explicitly leaves an exact finite-run learning-rate crossover for individual entries unspecified. Both permit signal-to-noise constants that differ by entry. Their floor-matching and cumulative-decay choices retain reference effects. R1 states that fixed movement alone leaves the floor undetermined, and R2 states that stability alone leaves an irrelevant floor or decay undetermined. The tables preserve their supplied tuned-coefficient rules.

## Not convertible or not comparable

- Every reported gauge change is exactly convertible under the question's update equations. All 84 leading-power cells agree across the three answers. This counts 12 parameter rows for each of seven quantities, separately from the update assignment.
- Across the crossover, R3 gives no corresponding factor for η, ε1 or λ. The full canonical tables mark these 36 cells `n/c` for scope while retaining all three reported values. R1 and R2's crossover expressions agree after identifying `ρ = κ² B₀/D₀`. R3's reported powers match their powers on the side where step noise dominates, and the comparison makes no assumption about an unreported continuation.
- R1 and R2 give the same exact finite-run beta and cumulative-decay prescriptions under the conventions stated in their answers. R3 gives the complementary beta powers and the decay powers only. This coverage difference is recorded separately from the requested power counts.
