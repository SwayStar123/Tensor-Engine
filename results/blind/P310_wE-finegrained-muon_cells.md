# P310-wE-finegrained-muon canonical cell comparison

## Canonical gauge and conventions

- **Question table.** The question specifies one table with Muon on 11 tensors and AdamW on five. All three answers use the prescribed assignment. The table below covers every tensor returned by `named_parameters()`. Every `blocks.*` row denotes the sole block, `blocks.0`. Each routed weight stack is one parameter tensor, with its Muon step applied separately to each member.
- **Scaling.** The axes are `n` and `G`, with `1 ≤ G ≤ n` and reference `(128, 1)`. An omitted axis has exponent zero. `1` denotes no scaling, `0` denotes zero init, and `const Θ(1)` denotes a deterministic order-one initial value with exactly zero std. All 16 per-parameter multipliers are `1`, and the canonical forward pass uses `moe.scale=1` and unit multipliers on both residual additions.
- **AdamW and Muon ε.** AdamW uses `m̂ / (√v̂ + ε)`, so ε has the units of a gradient entry. `NS:` denotes ε in `D / (‖D‖_F + ε)`, in the Frobenius-norm units of the Muon momentum direction for one matrix. All three answers already use these ε conventions.
- **Muon learning rate.** In every answer η multiplies `0.2 · √max(fan_out, fan_in) · O`, where `O` is the Newton–Schulz output. The maximum dimension is a single member's dimension for each routed stack. It is `n` for the four attention matrices, the three shared matrices and each routed member, and `max(n, 8G)` for the whole router matrix. All learning rates already use that update factor.
- **Decay and momentum.** Decay is `W ← (1 − ηλ) W − η U`. Each answer reports λ for a fixed tuned per-step shrink when decay is used. For AdamW, `1` in either beta column means fixed betas. Both Adam beta quantities are `N/A` on Muon rows. All three answers give `1−β_M = 1` in scaling notation on all 11 Muon rows, meaning the question's Nesterov coefficient stays fixed at `β_M = 0.95`.
- **Cell status.** AGREE compares scaling over the stated domain and includes shared inapplicability. DIFF marks a difference after conversion. `n/c` denotes a cell without comparable prescriptions.

## Conversion rules

### Absorbing the factor on the routed sum

R1 uses a routed-sum factor `A = √G`, applied after the weighted sum and before the shared expert is added. For each token, write `p_e(x)` for the selected and normalized score and `h_e(x)` for the SwiGLU feature. The routed output is `A Σ_e p_e(x) W_raw,e h_e(x)`. Selection, weights and hidden features are determined upstream of the down matrices. Defining `W_e = A W_raw,e` for every member of `blocks.*.moe.w_down` gives the identical routed output `Σ_e p_e(x) W_e h_e(x)` for all inputs and all parameter values. The shared expert and both residual additions use their original unit factors.

- **Gradients and state.** The chain rule gives `g_raw,e = A g_e`. With matching initial state (in particular, zero buffers), the linear momentum recurrence and lookahead give `D_raw,e = A D_e` at every step.
- **Muon normalisation and step.** For positive `A`, `D_raw,e / (‖D_raw,e‖_F + ε_raw) = D_e / (‖D_e‖_F + ε_raw/A)`. Thus `ε = ε_raw/A` gives the very same Newton–Schulz input and output for any fixed iteration count. The shape factor is identical. Multiplying the raw step by `A` gives `W⁺ = (1 − η_raw λ_raw) W − A η_raw U`, so `η = A η_raw` and `λ = λ_raw/A`. The init becomes `σ = A σ_raw`. In this case the four fields go from `n^-1/2 G^1/2`, `n^-1/2`, `NS: G^-1`, `n^1/2` to `n^-1/2 G`, `n^-1/2 G^1/2`, `NS: G^-3/2`, `n^1/2 G^-1/2`.
- **AdamW ε and other parameters.** For an AdamW matrix in such a rescaling, the bias-corrected moments would satisfy `m̂_raw = A m̂` and `v̂_raw = A² v̂`. Then `m̂_raw / (√v̂_raw + ε_raw) = m̂ / (√v̂ + ε_raw/A)`, so its outside-root ε would also be divided by `A`. Here the rescaled tensor is on Muon. Equality of the forward functions gives equal gradients for every other parameter at matched points. With the same states and hyperparameters, including ε, the router, routed gate and up matrices, shared expert and all AdamW parameters therefore follow the same trajectory under the change of coordinates.

### Router shape formulas and agreement in scaling

Define `R(n,G) = √(8G)/(√n √max(n, 8G)) = min(√8 n^-1 G^1/2, n^-1/2)`. It changes shape branch at `8G = n` and its reciprocal is `max(n G^-1/2/√8, n^1/2)`. The function `R(n,G)` is retained where reported. The reported min/max expressions without the factor of eight are also retained.

On `G ≤ n`, `min(n^-1 G^1/2, n^-1/2) = n^-1 G^1/2`, and its reciprocal equals `max(n G^-1/2, n^1/2)`. Writing `M = n^-1 G^1/2`, the bounds `n ≤ max(n, 8G) ≤ 8n` give `1 ≤ R(n,G)/M ≤ √8`. The reciprocal ratio is bounded as well. This makes the three reported router learning rates and the three reciprocal decay scales agree in powers of both axes uniformly over the allowed domain. The finite-size formulas, and the ratios obtained by normalizing them by their reference values, can still differ. The same scaling comparison applies to the R1 and R3 router init entries. These are comparisons of the reported learning rates and inits. Every source's optimizer uses the question's actual matrix shape in its update factor.

## DIFF list

| # | Classification | Table 1 cells | Reading |
| --- | --- | --- | --- |
| 1 | Substantive | Router init (1) | R1 and R3 give the same scaling as `n^-1 G^1/2`, citing control of logit changes from aligned updates upstream of the router. R2 gives `n^-1`, under an assumption of coherent interaction between the initial router weights and the changes in their input, and qualifies its maximality claim. |
| 2 | Substantive | Routed down init (1) | R1's order-one initial routed-sum prescription gives `n^-1/2 G` in canonical coordinates. R2 and R3 give `n^-1/2 G^1/2` with unit routed scale. R3 allows the initial routed RMS to fall as `G^-1/2` with the shared expert supplying an order-one contribution. |
| 3 | Substantive | Routed gate and up init (2) | R1 and R3 give fan-in scaling `n^-1/2`. R2 adds `G^-1/4`, with its init choice conditional on the alignment of the initial weights with changes in their inputs. |
| 4 | Substantive | Router NS ε (1) | R1 gives `1`, R2 gives `G^-1`, and R3 gives `G^-1/2`. R1 and R3 use initial centered projections of the expert outputs in the router gradient, under their respective routed-sum prescriptions. Both distinguish the tabulated ε from tracking a fixed fraction of the later router norm, which depends on learned expert alignment. |
| 5 | Substantive | Routed down NS ε (1) | R1 and R3 both give canonical `G^-3/2`. Their estimates use one expert's gradient norm and only the tokens routed to that expert. R2 gives `G^-2`. |
| 6 | Substantive | Routed gate and up NS ε (2) | R1 gives `G^-1/2`, R2 gives `G^-5/4`, and R3 gives `G^-1`. The R1 values carry over because absorbing the routed factor into the down matrices preserves those upstream adjoints. R3 matches ε to the initial per-member gradient with unit routed scale. R2 also reports a smaller gate and up init. |
| 7 | Convention | Routed factor, routed down η and λ, and the reported form of its ε | The exact change of coordinates removes the factor in R1 and resolves the raw η and λ differences. It also puts the R1 down ε in the canonical units used in item 5. |
| 8 | Convention | Router η and λ formulas | The table retains all three formulas. The domain bounds above give the same exponent scaling. |
| 9 | Scope | Conditional alternative for the routed branch | R3 separately gives changes for a stronger condition, an order-one initial routed sum with `moe.scale=√G`. Its primary table for unit routed scale supplies its comparison cells. R1's additional shape table elaborates the same optimizer recipe as its main table. All update assignments agree with the question. |
| 10 | Extraction | Router shape detail and beta reporting | R1's parameter table gives monomial router η and λ. Its text gives `R(n,G)` and prescribes reciprocal decay, so the shape-dependent forms are `R(n,G)` and `R(n,G)^-1`. The parameter table supplies the cells. Fixed momentum and beta statements are interpreted according to the update on each row. |

## AGREE counts

The eight substantive differences are four init cells and four ε cells. The beta counts include 11 shared `N/A` cells per beta quantity. The separate Muon momentum statement agrees for all 11 applicable rows.

| Question table | Quantity | AGREE | DIFF | n/c |
| --- | --- | --- | --- | --- |
| Table 1 | Update | 16 | 0 | 0 |
| Table 1 | Init std σ | 12 | 4 | 0 |
| Table 1 | Forward multiplier μ | 16 | 0 | 0 |
| Table 1 | Learning rate η | 16 | 0 | 0 |
| Table 1 | ε | 12 | 4 | 0 |
| Table 1 | Decoupled decay λ | 16 | 0 | 0 |
| Table 1 | 1−β1 | 16 | 0 | 0 |
| Table 1 | 1−β2 | 16 | 0 | 0 |
| Total |  | 120 | 8 | 0 |

## Raw DIFF cells

Values are in the reported gauges with notation standardized. The raw rows underlying each canonical DIFF appear here, along with formula and gauge differences resolved in the comparison.

| Parameter or path | Quantity | R1 raw | R2 raw | R3 raw | Canonical result |
| --- | --- | --- | --- | --- | --- |
| `blocks.*.moe.router.weight` | Init std σ | `n^-1 G^1/2` | `n^-1` | `R(n,G)` | DIFF |
| `blocks.*.moe.w_gate` | Init std σ | `n^-1/2` | `n^-1/2 G^-1/4` | `n^-1/2` | DIFF |
| `blocks.*.moe.w_up` | Init std σ | `n^-1/2` | `n^-1/2 G^-1/4` | `n^-1/2` | DIFF |
| `blocks.*.moe.w_down` | Init std σ | `n^-1/2 G^1/2` | `n^-1/2 G^1/2` | `n^-1/2 G^1/2` | DIFF after absorbing the routed factor |
| `blocks.*.moe.router.weight` | ε | `NS: 1` | `NS: G^-1` | `NS: G^-1/2` | DIFF |
| `blocks.*.moe.w_gate` | ε | `NS: G^-1/2` | `NS: G^-5/4` | `NS: G^-1` | DIFF |
| `blocks.*.moe.w_up` | ε | `NS: G^-1/2` | `NS: G^-5/4` | `NS: G^-1` | DIFF |
| `blocks.*.moe.w_down` | ε | `NS: G^-1` | `NS: G^-2` | `NS: G^-3/2` | DIFF |
| Routed sum | Forward scale | `G^1/2` | `1` | `1` | Absorbed into the routed down matrices of R1 |
| `blocks.*.moe.w_down` | Learning rate η | `n^-1/2` | `n^-1/2 G^1/2` | `n^-1/2 G^1/2` | AGREE after absorption |
| `blocks.*.moe.w_down` | Decoupled decay λ | `n^1/2` | `n^1/2 G^-1/2` | `n^1/2 G^-1/2` | AGREE after absorption |
| `blocks.*.moe.router.weight` | Learning rate η | `n^-1 G^1/2` | `min(n^-1 G^1/2, n^-1/2)` | `R(n,G)` | AGREE in exponents on the stated domain |
| `blocks.*.moe.router.weight` | Decoupled decay λ | `n G^-1/2` | `max(n G^-1/2, n^1/2)` | `R(n,G)^-1` | AGREE in exponents on the stated domain |

## Full canonical cells for question Table 1

### Update assignment and scope

| Parameter | Prescribed update | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.wq.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wk.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wv.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wo.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.router.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.w_gate` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.w_up` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.w_down` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.shared_gate.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | Muon | Muon | Muon | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AdamW | AGREE |

### Init std σ

| Parameter | Update | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.moe.router.weight` | Muon | `n^-1 G^1/2` | `n^-1` | `R(n,G)` | DIFF |
| `blocks.*.moe.w_gate` | Muon | `n^-1/2` | `n^-1/2 G^-1/4` | `n^-1/2` | DIFF |
| `blocks.*.moe.w_up` | Muon | `n^-1/2` | `n^-1/2 G^-1/4` | `n^-1/2` | DIFF |
| `blocks.*.moe.w_down` | Muon | `n^-1/2 G` | `n^-1/2 G^1/2` | `n^-1/2 G^1/2` | DIFF |
| `blocks.*.moe.shared_gate.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `norm.weight` | AdamW | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `out.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |

### Forward multiplier μ

| Parameter | Update | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_gate` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_up` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.w_down` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.shared_gate.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `1` | `1` | `1` | AGREE |

### Learning rate η

| Parameter | Update | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | `n^-1 G^1/2` | `min(n^-1 G^1/2, n^-1/2)` | `R(n,G)` | AGREE |
| `blocks.*.moe.w_gate` | Muon | `n^-1/2 G^-1/2` | `n^-1/2 G^-1/2` | `n^-1/2 G^-1/2` | AGREE |
| `blocks.*.moe.w_up` | Muon | `n^-1/2 G^-1/2` | `n^-1/2 G^-1/2` | `n^-1/2 G^-1/2` | AGREE |
| `blocks.*.moe.w_down` | Muon | `n^-1/2 G^1/2` | `n^-1/2 G^1/2` | `n^-1/2 G^1/2` | AGREE |
| `blocks.*.moe.shared_gate.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |

### ε

| Parameter | Update | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | `NS: 1` | `NS: G^-1` | `NS: G^-1/2` | DIFF |
| `blocks.*.moe.w_gate` | Muon | `NS: G^-1/2` | `NS: G^-5/4` | `NS: G^-1` | DIFF |
| `blocks.*.moe.w_up` | Muon | `NS: G^-1/2` | `NS: G^-5/4` | `NS: G^-1` | DIFF |
| `blocks.*.moe.w_down` | Muon | `NS: G^-3/2` | `NS: G^-2` | `NS: G^-3/2` | DIFF |
| `blocks.*.moe.shared_gate.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | `NS: 1` | `NS: 1` | `NS: 1` | AGREE |
| `norm.weight` | AdamW | `n^-1` | `n^-1` | `n^-1` | AGREE |
| `out.weight` | AdamW | `1` | `1` | `1` | AGREE |

### Decoupled decay λ

| Parameter | Update | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.attn.wk.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.attn.wv.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.attn.wo.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | `n G^-1/2` | `max(n G^-1/2, n^1/2)` | `R(n,G)^-1` | AGREE |
| `blocks.*.moe.w_gate` | Muon | `n^1/2 G^1/2` | `n^1/2 G^1/2` | `n^1/2 G^1/2` | AGREE |
| `blocks.*.moe.w_up` | Muon | `n^1/2 G^1/2` | `n^1/2 G^1/2` | `n^1/2 G^1/2` | AGREE |
| `blocks.*.moe.w_down` | Muon | `n^1/2 G^-1/2` | `n^1/2 G^-1/2` | `n^1/2 G^-1/2` | AGREE |
| `blocks.*.moe.shared_gate.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | `n^1/2` | `n^1/2` | `n^1/2` | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `n` | `n` | `n` | AGREE |

### 1−β1

| Parameter | Update | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wk.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wv.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wo.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_gate` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_up` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_down` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_gate.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | N/A | N/A | N/A | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `1` | `1` | `1` | AGREE |

### 1−β2

| Parameter | Update | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.wq.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wk.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wv.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wo.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `blocks.*.moe.router.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_gate` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_up` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_down` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_gate.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | N/A | N/A | N/A | AGREE |
| `norm.weight` | AdamW | `1` | `1` | `1` | AGREE |
| `out.weight` | AdamW | `1` | `1` | `1` | AGREE |
