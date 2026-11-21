# P310-wE-lora-depth mapping and extraction notes

This file contains the identity key and is for the normalisation record.

## Mapping

| Label | Source | Input |
|---|---|---|
| R1 | sol | `results/pro_answers/P310-wE-lora-depth-sol.txt` |
| R2 | engine | `results/pro_answers/P310-wE-lora-depth-engine.txt` |
| R3 | astra | `results/pro_answers/P310-wE-lora-depth-astra.txt` |

## Conversions applied

- **R1 (sol).** Converted exact `(n, L, r)` tuples to monomials, “Exactly zero” to `0`, and “Fixed” to `1` for each complement. The reported forward multipliers are all unity. The denominator comparison `ε/g` and fixed-ε adjustment in the prose use ε outside the root. The learning rates `η₀` are the reported scaling of η with the tabulated gradient-matched ε, since the stated adjustment `1 + ε/g` is order one there. Used the tabulated λ conditional on a fixed nonzero fractional shrinkage.
- **R2 (engine).** Read the column order as multiplier, init std, lr, eps, wd, `1-beta1`, `1-beta2`. Renamed `n_layer` to `L` and `rank` to `r`; the table already uses `n`. Reordered monomial factors and removed parentheses around fractional powers. Trimmed the trailing footnote marker from the four `A.weight*` labels. Read the only optimizer heading, `ADAMW_ADAPTERS`, with the populated adapter update columns and the frozen-row dashes. The supplied metadata places Adam ε outside the square root and uses the question's update and decay definitions. Read `-` as `N/A` in the frozen update columns.
- **R3 (astra).** Converted `(n, L, r)` tuples to monomials, “Exactly zero, exponents irrelevant” to `0`, and the fixed `0.9, 0.95` betas to `1` for each complement. The reported gauge is unity and the prose explicitly uses ε outside the root. Expanded each grouped table row to the named adapter roles. Used the tabulated λ conditional on preserving a tuned nonzero fractional shrinkage.
- **All three.** The checkpoint is used as stored and the adapter multipliers are already one. The `L^-1` factors describe stored checkpoint choices or the scale of adapter updates. The identity map preserves each tensor, every Adam moment and ε, the update, and the decoupled shrinkage. The question specifies only Table 1 (AdamW), so no Muon or other optimizer conversion applies.

## Extraction ambiguities and readings

- **R1, Table 1 and surrounding prose.** The table is a conditional candidate from the first and unamplified balances. R1 rejects it as a general transfer rule in the stated small-`r/n` setting. It explicitly makes the A ε balance conditional on the cotangent retaining its scale and overlap persisting. It gives the later possible branch-interior B gradient scale `L^-1 sqrt(n^-2 + (n r)^-1)` alongside the initial `n^-1 L^-1`. The latter is the table entry for the two interior B rows. The arbitrary-ε learning-rate adjustment in the prose addresses a different ε choice. The prose also permits zero decay or vanishing shrinkage, whereas the λ column is explicitly for fixed nonzero shrinkage.
- **R2, Table 1 footnote and assumptions.** The four starred A rows give `n^-1` init with maximality unchecked across axes. The stated assumptions include coherence when the initialized A acts on a learned input change, with a coefficient bounded away from zero assumed for generic constants. The B ε entries are `n_layer^-1 n^(-3/2)` for `c_attn` and `c_fc` and `n^(-3/2)` for `c_proj` and `c_out`. The assumptions describe using step-two training scales and allow an ε chosen for a smaller gradient to fall relative to the trained gradient. The B entries themselves carry no separate time label. The assumption lists and the A footnote qualify the tabulated values and supply no separate cells.
- **R3, Table 1 and surrounding prose.** The A init exponent `(-1, 0, 1/2)` is a proposed replacement for source Kaiming. The B ε entries match the first nonzero B gradient under that init. The prose's alternative for source Kaiming or for later, order-one bottleneck features concerns a different gradient scale. The A ε estimate assumes output-coordinate alignment after B moves. The prose's incoherent alternative is conditional. Its proposal targets feature learning within two steps, with a possibly vanishing B-only first feature change for small `r/n`. The λ column transfers a nonzero reference shrinkage, and the prose preserves zero decay if selected.
- **Block indices.** R1 and R3 specify `h.*` explicitly. R2 prints only `h.0` at the reference depth `L=1` and states that depth is treated structurally by repeating identical block operations. Read its rows as block-role rules for the wildcard. The input provides no separately printed R2 values for higher indices. There are eight displayed adapter roles (`8L` actual tensors) and seventeen displayed frozen roles (`12L+5` actual tensors).
- **Rank cap.** The comparison keeps every `r` exponent exactly as printed over admissible ranks. R1 and R3 both explicitly discuss the conflict between the finite cap and a literal limit.

## Frozen checkpoint readings

The question asks for adapter hyperparameters and takes the base as a checkpoint for fine-tuning. R2 also tabulates frozen initialization scales. They are recorded here as its checkpoint-construction entries. R1 and R3 discuss pretraining or stored scales in prose with different coverage. The frozen inventory in the cells file covers every name and records the common fine-tuning interpretation `μ = 1`, with fine-tuning init and update quantities `N/A`.

| Frozen names | R2 printed init | Read as |
|---|---|---|
| `wte.weight`, `wpe.weight` | `1` | Order-one random entries |
| `h.*.ln_1.weight`, `h.*.ln_2.weight`, `ln_f.weight` | `1` | `const Θ(1)`, deterministic order-one gain with exactly zero init std |
| `h.*.ln_1.bias`, `h.*.ln_2.bias`, `ln_f.bias` | `0` | Exactly zero init |
| `h.*.c_attn.base.weight`, `h.*.c_fc.base.weight` | `n^(-1/2)` | `n^-1/2` random-entry std |
| `h.*.c_attn.base.bias`, `h.*.c_fc.base.bias` | `1` | Order-one random-entry std for these linear biases |
| `h.*.c_proj.base.weight`, `h.*.c_out.base.weight` | `n_layer^-1 n^(-1/2)` | `n^-1/2 L^-1` random-entry std |
| `h.*.c_proj.base.bias`, `h.*.c_out.base.bias` | `n_layer^-1` | `L^-1` random-entry std for these linear biases |
| `lm_head.weight` | `n^-1` | `n^-1` random-entry std |

R1 gives example pretraining init stds of `n^-1/2` for branch-interior dense weights, `n^-1/2 L^-1` for branch-end dense weights, and `n^-1` for the head. It allows branch-end biases initialized to zero or attenuated by `L^-1` and suggests source initializations for the embeddings and LayerNorm affine tensors. R3 gives branch-interior and branch-end dense init std examples of `n^-1/2` and `n^-1/2 L^-1`, says the stored branch-end projections include attenuation of their biases, and gives a stored head entry scale of `n^-1`. Its stored head scale includes the learned component.

## Not convertible or not comparable

All 56 in-scope scaling cells are convertible and comparable, with 48 AGREE and 8 DIFF. All eight adapter optimizer assignments agree. The pretraining examples and extra frozen init rows have differing coverage and refer to checkpoint construction, which is outside the fine-tuning comparison.
