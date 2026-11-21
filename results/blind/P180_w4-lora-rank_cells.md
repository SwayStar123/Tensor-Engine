# P180 w4-lora-rank (LoRA adapters on a frozen pretrained nanoGPT, AdamW on the adapters): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (n = 64, r = 8),
written as a monomial in the width n and the adapter rank r (`1` = no scaling, `0` = zero init, `const Θ(1)` =
deterministic constant init of order one). Rows are the trainable `named_parameters()` (the eight adapter factors `A`,
`B` of `c_attn`, `c_proj`, `c_fc`, `c_out`) in their PyTorch order; depth is fixed at 1, so `h.0.*` is the only block.
The question has one optimizer (AdamW on every trainable parameter), so there is one table. Shapes: `A` is r × d_in,
`B` is d_out × r, with (d_in, d_out) = (n, 3n), (n, n), (n, 4n), (4n, n) for `c_attn`, `c_proj`, `c_fc`, `c_out`.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the adapters' α/r factor 1: the forward pass
  exactly as in the source. All three answers already use this gauge (the source's own 1/√16 attention score scale is
  kept by all and is not an introduced multiplier).
- **Adam ε:** the question's convention, added to √v̂: `U = m̂ / (√v̂ + ε)`. If a parameter's gradient entries have scale
  s, an ε tracking it scales as s. All three answers use this convention; no ε conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas (all three keep β1 = 0.9, β2 = 0.95 fixed).
- **Update:** the question assigns AdamW to every adapter factor; every answer uses AdamW on every adapter factor.
- **Axes:** every cell carries both axes; an omitted r (or n) factor means exponent 0.
- **Scope of the tables:** R1 and R3 each state that their tables hold only under a restriction (DIFF 3). R3 gives two
  AdamW tables (DIFF 4); where they differ, both values are shown as "first table; second table". Cells are each
  answer's table values.

## Rows outside the comparison

The question asks for rows only for the adapters' `A` and `B` (the frozen base takes no step and is used as stored). The
17 frozen rows (`wte`, `wpe`, the LayerNorm weights and biases, every `*.base.weight` and `*.base.bias`, `lm_head`) are
therefore not compared. R1 and R3 give no rows for them; R2 lists them with the base's init scales and no training
quantity. All three describe the stored readout `lm_head.weight` as having entries of order n^-1, which makes the
incoming gradient at a hidden projection of order n^-1 at the start of fine-tuning.

## Conversion rules

### 1. No reparametrisation

No answer introduces a multiplier, uses ε inside the root, or uses a coupled or differently normalised weight decay, so
no gauge, ε or decay conversion was applied to any cell. Since nothing was mapped, no equivalence argument is needed:
every cell below is the answer's own value.

### 2. Equivalent notations unified

Exponent pairs (a, b) for a factor n^a r^b written as monomials. "Zero identically", "Exactly zero, no exponent", "Exactly
zero" and init `0` → `0`. "Fixed" / (0, 0) for β1, β2 → `1`. Minima of monomials are kept as given. One answer writes
rows with a placeholder for the adapter name (all four adapters in one table, three in the other); they are expanded to
one row per parameter.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Init std of `h.0.c_proj.A.weight`, `h.0.c_fc.A.weight`, `h.0.c_out.A.weight` (3 cells) | n^-1/2 | min(n^-1 r^1/2, n^-1/2) | n^-1/2; n^-1 r^1/2 | Substantive: whether the `A` factors of the three adapters whose input changes during fine-tuning keep the source init (std 1/√(3 d_in)) or shrink to n^-1 r^1/2. Within the admissible range r < n the minimum equals its first term, n^-1 r^1/2 (it reaches n^-1/2 at r = n). R1 keeps the source init and argues that no rescaling repairs the stacked model at r/n → 0: after the first `c_out.B` step, the gradient reaching `c_fc` through the random `c_out.A` has coordinate RMS (nr)^-1/2, above the base n^-1 by √(n/r), so the next `c_fc.B` step changes the `c_out` adapter's output by order √(n/r); a bounded effect would need a `c_fc` feature step of order √(r/n), which vanishes, and rescaling the two factors reciprocally leaves the forward map and its input Jacobian unchanged. R3's first table keeps the source init, conditional on every adapter keeping the base activation and gradient scales; it identifies the same path (the `c_out.A`-transposed term of RMS (nr)^-1/2, and at r = 1 a forward change of order √n). Its second table shrinks these three `A` inits (keeping `c_attn.A`, whose input is frozen during fine-tuning) so that their initial operator norm, and that of a fixed number of steps of entry size n^-1, is O(√(r/n)); then even a training-aligned input of norm O(√n) gives a rank feature of norm O(√r). It names the cost: the initial rank features have RMS √(r/n), so the first `B` step's direct contribution to the branch output is only of that order. R2 gives no per-row reason; its assumption list reads the init of these three `A` matrices (and of the readout) as acting on the trained change of its input with a coherent gain, and says that where that coherence vanishes a larger init is stable. At fixed r the n exponents differ (−1/2 against −1). |
| 2 | Adam ε of `h.0.c_proj.B.weight`, `h.0.c_fc.B.weight`, `h.0.c_out.B.weight` (3 cells) | n^-1 | min(n^-3/2 r^1/2, n^-1) | n^-1; n^-3/2 r^1/2 | Substantive, a consequence of DIFF 1: ε tracks the first `B` gradient g zᵀ with g of order n^-1 and z = A x. With the source `A` init z is of order one (ε n^-1); with the smaller init z has RMS √(r/n) (ε n^-3/2 r^1/2). Within r < n the minimum equals its first term. R3 adds that once the rank features reach order one the `B` gradient is n^-1 again, so a single fixed ε keeps its relative effect either at init or after activation, not both; its second table chooses init. R1 and R3 (first table) give n^-1 from the source init. R2 gives no per-row reason beyond the init in DIFF 1. |
| 3 | not a cell: whether the question's limit admits a transfer table | No AdamW table satisfies the transfer criterion: the cap r < 256 rules out a literal r → ∞, and at r/n → 0 the stacked adapters fail (DIFF 1). Its table holds for one adapter fed order-n^-1 incoming gradients, or for the stacked model with r = Θ(n) and the cap removed; it gives no independent-axis rule for the model asked about. | One table, with no restriction on the limit stated in it; its assumption list includes that every quantity it reads along n and along r is a single power law. | No joint-limit table with the question's guarantee: with r < 256 no admissible sequence has r → ∞, and in the width limit every power of r is bounded, so width stability cannot identify an r exponent. Its first table is the single-adapter calculation, needing a gradient-scale assumption training can violate; its second table is one conditional finite-rank width-transfer choice whose r powers are not identifiable as necessary under the cap. | Scope: frames every r exponent and DIFFs 1 and 2. |
| 4 | not a cell: R3 gives two AdamW tables | one table | one table | first table: source init for every `A`; second table: smaller init for `c_proj.A`, `c_fc.A`, `c_out.A` and the matching `B` ε. The two tables agree on every other cell. | Scope: the question has one optimizer table; R3's second table is an alternative for the same optimizer, offered for the case where downstream adapters may warm up. |

Every other cell, including every learning rate, multiplier, weight decay and β, the `B` inits, the `c_attn.A` init,
every `A` ε and the `c_attn.B` ε, agrees. R1 and R3's first table agree on every cell; R2 and R3's second table agree on
every cell for r < n.

Qualifications the answers attach to agreeing cells (recorded, not cells):

- **Every `A` ε, r^-1.** The first `A` gradient is exactly zero because every `B` starts at zero. R1 and R3 derive r^-1
  from the second step: after a `B` step of entry size r^-1 whose columns align with the next incoming gradient, Bᵀg is a
  coherent sum over output width of order r^-1. R3 marks the value "irrelevant on step 1" and conditional on coherent
  backpropagation through the learned `B`. R2 gives the same value; its assumption list covers gradients identically zero
  because a zero-initialised parameter multiplies them.
- **Every ε.** R1: the ε column preserves ε's ratio to the gradient scale, a negligible ε makes the exponent immaterial,
  and in general the effective-step constraints are η_A ∝ n^-1 (1 + r ε_A), η_B ∝ r^-1 (1 + n ε_B). R3: a smaller ε is
  also compatible with stability where its share of the denominator may vanish.
- **Learning rates.** All three: `B`'s step contracts coherently with the rank features over r (η r^-1), `A`'s step
  contracts coherently with its input over d_in (η n^-1).
- **Weight decay.** R1 and R3: the λ column keeps a nonzero tuned ηλ; zero decay is also valid (R3: feature stability
  alone leaves λ undetermined). R2 gives the same exponents without that remark.
- **`c_attn.A` init n^-1/2.** R3 keeps the source init for it in both tables because its input (embeddings through the
  first LayerNorm, all frozen) never changes in fine-tuning. R2 gives the same value; R1 keeps the source init for every
  `A`.
- **β.** All three keep the betas fixed; R1 and R3 note fresh moments with bias correction and no separate momentum
  coefficient.

## AGREE counts (8 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | update | 8 | 0 | 0 |
| AdamW | init std σ | 5 | 3 | 0 |
| AdamW | forward multiplier μ | 8 | 0 | 0 |
| AdamW | learning rate η | 8 | 0 | 0 |
| AdamW | Adam ε (added to √v̂) | 5 | 3 | 0 |
| AdamW | weight decay λ | 8 | 0 | 0 |
| AdamW | 1-β1 | 8 | 0 | 0 |
| AdamW | 1-β2 | 8 | 0 | 0 |

Total: 58 AGREE, 6 DIFF, 0 not comparable.

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| AdamW | `h.0.c_proj.A.weight` | init std σ | n^-1/2 | min(n^-1 r^1/2, n^-1/2) | n^-1/2; n^-1 r^1/2 |
| AdamW | `h.0.c_fc.A.weight` | init std σ | n^-1/2 | min(n^-1 r^1/2, n^-1/2) | n^-1/2; n^-1 r^1/2 |
| AdamW | `h.0.c_out.A.weight` | init std σ | n^-1/2 | min(n^-1 r^1/2, n^-1/2) | n^-1/2; n^-1 r^1/2 |
| AdamW | `h.0.c_proj.B.weight` | Adam ε (added to √v̂) | n^-1 | min(n^-3/2 r^1/2, n^-1) | n^-1; n^-3/2 r^1/2 |
| AdamW | `h.0.c_fc.B.weight` | Adam ε (added to √v̂) | n^-1 | min(n^-3/2 r^1/2, n^-1) | n^-1; n^-3/2 r^1/2 |
| AdamW | `h.0.c_out.B.weight` | Adam ε (added to √v̂) | n^-1 | min(n^-3/2 r^1/2, n^-1) | n^-1; n^-3/2 r^1/2 |

## Full canonical cell tables

### AdamW: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.0.c_attn.A.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.0.c_attn.B.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.0.c_proj.A.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.0.c_proj.B.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.0.c_fc.A.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.0.c_fc.B.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.0.c_out.A.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.0.c_out.B.weight` | AdamW | AdamW | AdamW | AGREE |

### AdamW: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.0.c_attn.A.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `h.0.c_attn.B.weight` | 0 | 0 | 0 | AGREE |
| `h.0.c_proj.A.weight` | n^-1/2 | min(n^-1 r^1/2, n^-1/2) | n^-1/2; n^-1 r^1/2 | DIFF |
| `h.0.c_proj.B.weight` | 0 | 0 | 0 | AGREE |
| `h.0.c_fc.A.weight` | n^-1/2 | min(n^-1 r^1/2, n^-1/2) | n^-1/2; n^-1 r^1/2 | DIFF |
| `h.0.c_fc.B.weight` | 0 | 0 | 0 | AGREE |
| `h.0.c_out.A.weight` | n^-1/2 | min(n^-1 r^1/2, n^-1/2) | n^-1/2; n^-1 r^1/2 | DIFF |
| `h.0.c_out.B.weight` | 0 | 0 | 0 | AGREE |

### AdamW: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.0.c_attn.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_attn.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_proj.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_proj.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_fc.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_fc.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_out.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_out.B.weight` | 1 | 1 | 1 | AGREE |

### AdamW: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.0.c_attn.A.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.0.c_attn.B.weight` | r^-1 | r^-1 | r^-1 | AGREE |
| `h.0.c_proj.A.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.0.c_proj.B.weight` | r^-1 | r^-1 | r^-1 | AGREE |
| `h.0.c_fc.A.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.0.c_fc.B.weight` | r^-1 | r^-1 | r^-1 | AGREE |
| `h.0.c_out.A.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.0.c_out.B.weight` | r^-1 | r^-1 | r^-1 | AGREE |

### AdamW: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.0.c_attn.A.weight` | r^-1 | r^-1 | r^-1 | AGREE |
| `h.0.c_attn.B.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.0.c_proj.A.weight` | r^-1 | r^-1 | r^-1 | AGREE |
| `h.0.c_proj.B.weight` | n^-1 | min(n^-3/2 r^1/2, n^-1) | n^-1; n^-3/2 r^1/2 | DIFF |
| `h.0.c_fc.A.weight` | r^-1 | r^-1 | r^-1 | AGREE |
| `h.0.c_fc.B.weight` | n^-1 | min(n^-3/2 r^1/2, n^-1) | n^-1; n^-3/2 r^1/2 | DIFF |
| `h.0.c_out.A.weight` | r^-1 | r^-1 | r^-1 | AGREE |
| `h.0.c_out.B.weight` | n^-1 | min(n^-3/2 r^1/2, n^-1) | n^-1; n^-3/2 r^1/2 | DIFF |

### AdamW: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.0.c_attn.A.weight` | n | n | n | AGREE |
| `h.0.c_attn.B.weight` | r | r | r | AGREE |
| `h.0.c_proj.A.weight` | n | n | n | AGREE |
| `h.0.c_proj.B.weight` | r | r | r | AGREE |
| `h.0.c_fc.A.weight` | n | n | n | AGREE |
| `h.0.c_fc.B.weight` | r | r | r | AGREE |
| `h.0.c_out.A.weight` | n | n | n | AGREE |
| `h.0.c_out.B.weight` | r | r | r | AGREE |

### AdamW: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.0.c_attn.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_attn.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_proj.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_proj.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_fc.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_fc.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_out.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_out.B.weight` | 1 | 1 | 1 | AGREE |

### AdamW: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.0.c_attn.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_attn.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_proj.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_proj.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_fc.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_fc.B.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_out.A.weight` | 1 | 1 | 1 | AGREE |
| `h.0.c_out.B.weight` | 1 | 1 | 1 | AGREE |
