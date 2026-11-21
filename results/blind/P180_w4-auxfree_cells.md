# P180 w4-auxfree (sigmoid-routed MoE language model with a loss-free balancing bias, AdamW): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (n = 64, E = 4),
written as a monomial in the width n and the number of routed experts E (`1` = no scaling, `0` = zero init,
`const Θ(1)` = deterministic constant init of order one, whose std is exactly 0). Rows are the model's
`named_parameters()` in their PyTorch order; depth is fixed at 1, so `blocks.0.*` is the only block. The question has one
optimizer (AdamW on every parameter), so there is one table.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
  All three answers already use this gauge (unit residual and routed-output multipliers; the source's own 1/√16 score
  scale of `scaled_dot_product_attention` is kept by all and is not an introduced multiplier).
- **Adam ε:** the question's convention, added to √v̂: `U = m̂ / (√v̂ + ε)`. If a parameter's gradient entries have scale
  s, an ε tracking it scales as s. All three answers use this convention; no ε conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas (all three keep β1 = 0.9, β2 = 0.95 fixed).
- **Update:** the question assigns AdamW to every parameter; every answer uses AdamW on every parameter.
- **Axes:** every cell carries both axes; an omitted E factor means E exponent 0.

## Conversion rules

### 1. No reparametrisation

No answer introduces a multiplier, uses ε inside the root, or uses a coupled or differently normalised weight decay, so
no gauge, ε or decay conversion was applied to any cell. Since nothing was mapped, no equivalence argument is needed:
every cell below is the answer's own value.

### 2. Equivalent notations unified

Exponent pairs (a, b) for a factor (n/64)^a (E/4)^b written as monomials n^a E^b. "Exactly ones, std 0",
"Deterministic ones" and an init `1` reported for a constant-init RMSNorm gain → `const Θ(1)`; an init `1` / (0, 0) for
the randomly initialised embedding (`nn.Embedding`, N(0, 1) entries) → `1` (order-one entries). "Fixed betas" / (0, 0) →
`1`. Minima of monomials are kept as given. Where an answer prescribes a distribution as well as a scale ("bounded
uniform"), the distribution is noted in parentheses; it is not part of the exponent.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Adam ε of the routed experts: `blocks.0.moe.w_gate`, `blocks.0.moe.w_up`, `blocks.0.moe.w_down` (3 cells) | n^-1 | n^-1 E^-1/2 | n^-1 | Substantive: which gradient scale an expert's ε tracks as E grows. R1 and R3 size ε on a step in which the expert is hit: a single selected token contributes its gradient with factor 1/256 whatever E is, and both say that putting the mean load 2·256/E into the second moment would mix the frequency of a hit with the size of the gradient on a hit. R2's assumption list reads each expert as selected with probability k/N independently across the step's tokens, so its gradient sums over 1 + Binomial(P − 1, 2/E) of the P token positions (selection rate 2/E), and reads every expert as selected on every step; its E^-1/2 is the incoherent sum over those tokens. |
| 2 | Adam ε of `blocks.0.moe.router.weight` (1 cell) | n^-1/2 | n^-1/2 E^-1/2 | n^-1/2 | Substantive: the same E question for the router rows (each row gets gradient only from the tokens that select its expert). All three agree on the n part, n^-1/2, from the init router-logit gradient p_e(1 − s_e)⟨d, v_e − y⟩, a random inner product of order n^-1/2. |
| 3 | Init std of `blocks.0.moe.router.weight` (1 cell) | n^-1 (bounded uniform, half-width c/n) | min(n^-1 E^1/2, n^-1/2) | n^-1 (bounded uniform, half-width c/n) | Substantive: how the router init depends on E. R1 and R3 (both replacing the source's default, std of order n^-1/2) bound every entry by c/n so that every initial logit is O(1) uniformly in E, including the top-2 maximum over E rows, keeping the selected sigmoid derivatives away from zero. R1 adds that it bounds the logit change from an order-one update of the router input even under alignment; R3 adds that it keeps the router's contribution to the upstream gradient coordinates at most order 1/n once the router gradient becomes order one. R2 gives no per-row reason; its assumption list reads the router's (and the readout's) init as acting coherently on the trained change of its input, and its value grows as E^1/2 at fixed n up to the source default n^-1/2, reached at E ≈ n. At fixed E all three have n exponent −1. |
| 4 | not a cell: what the E exponents of the routed rows describe | E exponents of routed rows describe updates on steps where the row is hit | E exponents read an expert's gradient over its expected 2·256/E routed tokens per step, with every expert assumed selected on every step | as R1 | Scope: R1 and R3 open by stating that no scaling gives a typical expert a non-degenerate update from its own gradient as E → ∞ at fixed batch: in T steps at most 512·T distinct experts receive a gradient, so a uniformly chosen expert has probability at most min(1, 512·T/E) of any gradient. R2 states, as an assumption, that every expert is selected on every step (noting the true probability 1 − (1 − 2/E)^P per step) and that selection is balanced. This frames DIFFs 1 and 2. |

Every other cell, including every learning rate, multiplier, weight decay and β, and every init except the router's,
agrees. R1 and R3 agree with each other on every cell.

Qualifications the answers attach to agreeing cells (recorded, not cells):

- **`blocks.0.moe.router.weight`, ε n part n^-1/2.** R1 and R3 each derive the router gradient at init as order n^-1/2
  and say that once the readout aligns with an expert-output contrast it can grow to order one, so no single exponent
  keeps ε/√v̂ fixed at both times; both give the init-matched value. R2 gives the same n exponent; its assumption list
  says, for every parameter, that an ε sized at an early-training gradient below the trained gradient falls relative to
  it as n grows.
- **Every ε.** R1 and R3 both say a smaller positive ε, already negligible against the relevant nonzero gradients,
  preserves the same maximal-update exponents; their ε column is the scale that keeps ε comparable to the first active
  gradient.
- **`out.weight`, σ = n^-1.** All three replace the source's default (`nn.Linear`, std of order n^-1/2) by order n^-1.
  R3: with the default, an aligned update of the final RMSNorm gain gives a logit contribution of order n·σ_out; R1: the
  1/n readout gives a 1/n backward coordinate at the first step.
- **Weight decay.** R1 and R3: the λ column keeps a tuned nonzero ηλ; zero decay can stay zero (exponent then
  irrelevant). R2 gives the same exponents without that remark.
- **β.** R1 and R3 note the Adam moments start at zero; rows never hit keep zero moments and get only decoupled decay;
  previously hit rows can still move from momentum.

## AGREE counts (13 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | update | 13 | 0 | 0 |
| AdamW | init std σ | 12 | 1 | 0 |
| AdamW | forward multiplier μ | 13 | 0 | 0 |
| AdamW | learning rate η | 13 | 0 | 0 |
| AdamW | Adam ε (added to √v̂) | 9 | 4 | 0 |
| AdamW | weight decay λ | 13 | 0 | 0 |
| AdamW | 1-β1 | 13 | 0 | 0 |
| AdamW | 1-β2 | 13 | 0 | 0 |

Total: 99 AGREE, 5 DIFF, 0 not comparable.

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| AdamW | `blocks.0.moe.w_gate` | Adam ε (added to √v̂) | n^-1 | n^-1 E^-1/2 | n^-1 |
| AdamW | `blocks.0.moe.w_up` | Adam ε (added to √v̂) | n^-1 | n^-1 E^-1/2 | n^-1 |
| AdamW | `blocks.0.moe.w_down` | Adam ε (added to √v̂) | n^-1 | n^-1 E^-1/2 | n^-1 |
| AdamW | `blocks.0.moe.router.weight` | Adam ε (added to √v̂) | n^-1/2 | n^-1/2 E^-1/2 | n^-1/2 |
| AdamW | `blocks.0.moe.router.weight` | init std σ | n^-1 (bounded uniform) | min(n^-1 E^1/2, n^-1/2) | n^-1 (bounded uniform) |

## Full canonical cell tables

### AdamW: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.attn.wq.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.attn.wk.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.attn.wv.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.attn.wo.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.moe_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.moe.w_gate` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.moe.w_up` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.moe.w_down` | AdamW | AdamW | AdamW | AGREE |
| `blocks.0.moe.router.weight` | AdamW | AdamW | AdamW | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AGREE |

### AdamW: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.0.attn.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.attn.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.attn.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.attn.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.0.moe.w_gate` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe.w_up` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe.w_down` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe.router.weight` | n^-1 (bounded uniform) | min(n^-1 E^1/2, n^-1/2) | n^-1 (bounded uniform) | DIFF |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### AdamW: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wk.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wv.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.w_up` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.w_down` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.router.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### AdamW: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn_norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wk.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wv.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe_norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.w_gate` | n^-1 | n^-1 E^-1/2 | n^-1 | DIFF |
| `blocks.0.moe.w_up` | n^-1 | n^-1 E^-1/2 | n^-1 | DIFF |
| `blocks.0.moe.w_down` | n^-1 | n^-1 E^-1/2 | n^-1 | DIFF |
| `blocks.0.moe.router.weight` | n^-1/2 | n^-1/2 E^-1/2 | n^-1/2 | DIFF |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | n | n | n | AGREE |
| `blocks.0.attn.wk.weight` | n | n | n | AGREE |
| `blocks.0.attn.wv.weight` | n | n | n | AGREE |
| `blocks.0.attn.wo.weight` | n | n | n | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | n | n | n | AGREE |
| `blocks.0.moe.w_up` | n | n | n | AGREE |
| `blocks.0.moe.w_down` | n | n | n | AGREE |
| `blocks.0.moe.router.weight` | n | n | n | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### AdamW: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |
