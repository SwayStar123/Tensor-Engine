# P310-wE-llama-sphere mapping and extraction notes

## Mapping

| Label | Source | File |
|---|---|---|
| R1 | astra | `results/pro_answers/P310-wE-llama-sphere-astra.txt` |
| R2 | engine | `results/pro_answers/P310-wE-llama-sphere-engine.txt` |
| R3 | sol | `results/pro_answers/P310-wE-llama-sphere-sol.txt` |

## Conversions applied

- **R1 (astra).** The main table and forward prescription multiply each residual branch output by `L^-1`. At each `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`, fold it into `W = W_b/L`. Multiply σ by `L^-1` and the outside-root Adam ε by `L`. The relative η stays `n^-1/2`, λ stays exactly zero, μ stays `1`, and both betas stay fixed. Every other tensor carries over unchanged. R1's separate folded-replacements table matches this conversion in all five reported quantities for both exits. The raw comparison uses its main table and branch multiplier.
- **R2 (engine).** The parameter table already has μ = `1`, the depth factor in the exit matrices, and Adam ε outside the square root. Recorded the exponents as given, rewriting factor order and exponent notation. Used the relative sphere η and decoupled decay convention supplied with the input. The three gain rows pair ordinary Adam with the reported decoupled decay.
- **R3 (sol).** Fold its `L^-1` branch multiplier into the same two exit matrices. At both exits, `σ: n^-1/2 → n^-1/2 L^-1` and `ε: n^-1 L^-1 → n^-1`. Relative η, λ, μ and both betas carry over, along with the hyperparameters for every other tensor.

## Extraction ambiguities and readings

- **Update geometry.** The question has one table, with row spheres, column spheres and unconstrained gains. R1 and R3 describe the requested column geometry for `wo` and `w2`, token rows for the embedding, input-length rows for the other matrices, and ordinary gain updates. R2 uses the shared recipe label `ROW_SPHERE (sphere(adam, rows))` and prints “on row sphere with normalized steps” on all nine constrained entries. It also designates `side out` on `tok`, `wo` and `w2` and `side in` on the other six matrices. I read the more specific per-parameter side as the coordinates of the constrained vector. For the linears, `side in` is the PyTorch row and `side out` is the PyTorch column. The embedding is displayed with shape `n256 x f50304`, and the answer describes its lookup by columns. Its output-facing vector is a column of that view, or a row of `tok.weight` in PyTorch. This yields the question's assignment for all 12 roles. A literal PyTorch-row reading of the shared label would constitute a scope difference at `wo` and `w2`. The supplied optimizer description leaves the slice recurrence implicit. The comparison uses the per-tensor sides.
- **Block indices.** R2 prints `blocks.0` only and says depth is structural, with the same operations repeated. I read those nine entries as rules for every block, matching R1 and R3's wildcards. The supplied standalone model and the question's source match.
- **Init values.** I read R2's `1` on `blocks.*.attn_norm.weight`, `blocks.*.mlp_norm.weight` and `norm.weight` as deterministic ones. R1 writes “Ones” and R3 writes zero standard deviation with gain initialized to one. All three therefore give `const Θ(1)` for those parameters. R2's init `1` on `tok.weight` is an order-one random entry scale.
- **Decay and betas.** On constrained tensors, R2's decay dash denotes disabled decay, recorded as exact `0`, matching R1 and R3. On gains, each answer gives a fixed factor for any tuned nonzero decay. R1 fixes both betas in prose. R3 gives zero exponents and fixes both betas in prose. R2 gives `1` for both `1−β` factors on every row.
- **Table and prose.** R1's statement to keep the default block-matrix initializers and R3's statement to keep all default initializers except the readout refer to their gauge with an external branch multiplier. The fold changes the two exit init scales as recorded above. R1 and R3 choose ε to preserve its tuned ratio to the gradient scale and discuss the freedom to choose other ε scalings when considering sphere step size alone. R3 also gives the conditional gain LR factor `(1 + ε/G)/(1 + ε/G_ref)` for fixed ε as an alternative to its table prescription. The comparison uses the main table values. R2's stated and unresolved lists are assumptions.
- **Counts.** The raw comparison has two init differences and two ε differences, plus two auxiliary branch multipliers. The canonical comparison covers 12 parameter roles. All 84 hyperparameter cells and 12 update assignments agree after the fold using the readings above.

## Not convertible or not comparable

Zero cells were marked `not convertible` or `n/c`. The update comparisons use the geometry reading above.
