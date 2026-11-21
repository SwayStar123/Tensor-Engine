# P180 w4-dsmoe (DeepSeek-style MoE language model, AdamW): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (n = 64, L = 1),
written as a monomial in the width n and the depth L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic
constant init of order one, whose std is exactly 0). Rows are the model's `named_parameters()` in their PyTorch order,
`blocks.*` standing for every block index (no answer distinguishes an index). The question has one optimizer (AdamW on
every parameter), so there is one table.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂: `U = m̂ / (√v̂ + ε)`. If a parameter's gradient entries have scale
  s, an ε tracking it scales as s. All three answers use this convention; no ε convention conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas (all three keep β1 = 0.9, β2 = 0.95 fixed).
- **Update:** the question assigns AdamW to every parameter; every answer uses AdamW on every parameter.

## Conversion rules

### 1. A 1/L multiplier on each residual branch (used by two answers: R1 and R2)

R1 and R2 both write each block as

    x = x + attn(attn_norm(x)) / L
    x = x + moe(moe_norm(x)) / L          # the 1/L on the sum of the routed and the shared output

with μ = 1 on every parameter, and report exponents relative to the reference L = 1, where the multiplier is 1. Write
W_B for a parameter in that gauge, with hyperparameters (σ_B, η_B, ε_B, λ_B).

**Where the multiplier lands.** `attn(z) = wo(y)` with `y` independent of `wo`, so `attn(z) / L = (L^-1 wo)(y)`: a
multiplier on a single matrix's output. The MoE output is

    moe(x) = 2.5 · Σ_{e ∈ top2(x)} w_e(x) · (w_down[e] h_e(x)) + shared_down(s(x)),

where the selection top2(x) and the weights w_e(x) depend on the router scores only (`route` takes the top-k of the
detached scores and gathers the scores; it is linear in `values`), h_e(x) depends on w_gate[e], w_up[e] only, and
s(x) = silu(shared_gate x) · (shared_up x). Each of the two terms is linear in exactly one tensor (`w_down`, all N
expert slices, and `shared_down`), and nothing else in the expression depends on those tensors. Hence
`moe(x) / L` is `moe(x)` with `w_down → L^-1 w_down` and `shared_down → L^-1 shared_down`, every other parameter
unchanged, for every input and every value of the router (selection included). So the multiplier on this residual sum
is exactly a multiplier on the outputs of two single matrices.

**The map.** Define the canonical exits W = L^-1 W_B for `blocks.*.attn.wo.weight`, `blocks.*.moe.w_down`,
`blocks.*.moe.shared_down.weight`. The network function is identical: f_B(θ, W_B) = f_canonical(θ, L^-1 W_B).

- **Gradients.** ∂ℒ/∂W_B = L^-1 ∂ℒ/∂W, so Adam's moments satisfy m_B = L^-1 m and √v̂_B = L^-1 √v̂ exactly at every step
  (bias correction is a scalar common to both).
- **Adam step (ε added to √v̂).** ΔW_B = −η_B m̂_B / (√v̂_B + ε_B) = −η_B m̂ / (√v̂ + L ε_B). Hence
  ΔW = L^-1 ΔW_B = −(L^-1 η_B) m̂ / (√v̂ + L ε_B): **η = L^-1 η_B, ε = L ε_B**.
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.
- **Init.** **σ = L^-1 σ_B**.
- **β.** Unchanged (the moment recursions are linear / quadratic in the gradient and the factor is exact).
- **Every other parameter** (`tok`, the RMSNorm gains, `wq`, `wk`, `wv`, `router`, `w_gate`, `w_up`, `shared_gate`,
  `shared_up`, `norm`, `out`): because the function, and therefore the whole trajectory, is identical, their gradients
  are identical in the two gauges at every step, so all their hyperparameters, ε included, carry over unchanged. The
  L^-1 that the branch multiplier puts on the branch-interior adjoint in the R1/R2 gauge is, in the canonical gauge, the
  L^-1 carried by the trained exit matrices themselves; R1's and R2's interior ε (n^-1 L^-1) already contains it.
- **Exactness.** The map is exact through training for AdamW with ε added to √v̂, decoupled decay and any betas. Checked
  numerically on the question's model (n = 64, L = 3, float64, 20 AdamW steps, per-parameter lr, decay and ε with each ε
  set to its parameter's initial gradient RMS so that it is active): every parameter of the two runs agrees to a
  relative 4.4e-16 and the losses to 4.4e-16; leaving ε unconverted (ε_B = ε) gives relative differences up to 8e-2 on
  the exits, so the check can fire.

Applied to R1's and R2's three exit roles, identically: raw (σ n^-1/2, μ 1 with the branch 1/L, η n^-1, ε n^-1 L^-1,
λ n) → canonical (**σ n^-1/2 L^-1, μ 1, η n^-1 L^-1, ε n^-1, λ n L**). R3's table already uses the canonical gauge; no
conversion was applied to it.

### 2. Equivalent notations unified

Exponent pairs (a, b) over (n, L) written as monomials (n^a L^b). "Zero std, gain initialized to 1" and an init `1`
reported for a constant-init RMSNorm gain → `const Θ(1)`; an init `1` / (0, 0) for the randomly initialised embedding →
`1` (order-one entries). "Fixed betas" / (0, 0) → `1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

None. After the conversion above, every cell of every quantity agrees across R1, R2 and R3.

Qualifications the answers attach to agreeing cells (recorded, not cells):

- **`blocks.*.moe.router.weight`, ε = n^-1/2 L^-1.** R1 and R2 each derive the router gradient at init as order
  n^-1/2 L^-1 and state that once the vocabulary-side adjoint aligns with the expert-output contrast it can grow to order
  L^-1, so no single monomial matches it at both times; both give the init-matched value (R1 adds a history-dependent
  rescaling as the exact alternative). R3 gives the same value; its assumption list says, for every parameter rather than the
  router specifically, that an ε sized at an early-training gradient reading below the trained gradient falls relative
  to that gradient as n grows.
- **`out.weight` and `blocks.*.moe.router.weight`, σ = n^-1.** All three replace the source's default
  (`nn.Linear`'s, std of order n^-1/2) by order n^-1. R1 and R2 give the same reason: a fan-in-n row read by an
  aligned upstream feature change would otherwise give an order-√n logit change.
- **Exit matrices, σ = n^-1/2 L^-1** in the canonical gauge (the source's default has no L factor). All three agree
  (R1 and R2 through their 1/L branch multiplier).

## AGREE counts (16 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | update | 16 | 0 | 0 |
| AdamW | init std σ | 16 | 0 | 0 |
| AdamW | forward multiplier μ | 16 | 0 | 0 |
| AdamW | learning rate η | 16 | 0 | 0 |
| AdamW | Adam ε (added to √v̂) | 16 | 0 | 0 |
| AdamW | weight decay λ | 16 | 0 | 0 |
| AdamW | 1-β1 | 16 | 0 | 0 |
| AdamW | 1-β2 | 16 | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| — | (none) | — | — | — | — |

## Full canonical cell tables

### AdamW: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.wq.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.wk.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.wv.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.wo.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.w_gate` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.w_up` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.w_down` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.router.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.shared_gate.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.shared_up.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.shared_down.weight` | AdamW | AdamW | AdamW | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AGREE |

### AdamW: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.attn.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wo.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.moe_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.moe.w_gate` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.w_up` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.w_down` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.moe.router.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.shared_up.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.shared_down.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### AdamW: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_up.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_down.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn.wk.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn.wv.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn.wo.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.w_up` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.w_down` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe.router.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.shared_up.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.shared_down.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### AdamW: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.attn.wq.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.attn.wk.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.attn.wv.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.attn.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe.w_gate` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe.w_up` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe.w_down` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.router.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe.shared_up.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe.shared_down.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | n | n | n | AGREE |
| `blocks.*.attn.wk.weight` | n | n | n | AGREE |
| `blocks.*.attn.wv.weight` | n | n | n | AGREE |
| `blocks.*.attn.wo.weight` | n L | n L | n L | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | n | n | n | AGREE |
| `blocks.*.moe.w_up` | n | n | n | AGREE |
| `blocks.*.moe.w_down` | n L | n L | n L | AGREE |
| `blocks.*.moe.router.weight` | n | n | n | AGREE |
| `blocks.*.moe.shared_gate.weight` | n | n | n | AGREE |
| `blocks.*.moe.shared_up.weight` | n | n | n | AGREE |
| `blocks.*.moe.shared_down.weight` | n L | n L | n L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### AdamW: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_up.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_down.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_up.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_down.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |
