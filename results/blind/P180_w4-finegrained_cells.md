# P180 w4-finegrained (fine-grained sigmoid-routed MoE with a shared expert, AdamW): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value at n = 64, G = 1,
written as a monomial in n and G, the question's two scaling axes (`1` = no scaling, `0` = zero init, `const Θ(1)` =
deterministic constant init of order one, whose std is exactly 0). One table (AdamW on every parameter, the question's
only optimizer), 16 `named_parameters()` rows (depth 1, so every block name is `blocks.0.*`), 7 quantities.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, `moe.scale = 1.0`: the forward pass exactly as
  in the source.
- **Adam ε:** the question's convention, added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s,
  an ε tracking it scales as s. All three answers already use this convention; no ε convention conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)) on
  every row.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas. All three keep β1 = 0.9, β2 = 0.95 on every row.
- **Update assignment:** the question puts AdamW on every parameter; all three answers do the same (no scope deviation).
- **Minimum / maximum cells:** kept as given. Where one is equal, as an order in n and G, to the other answers' monomial on
  the question's domain G ≤ n, the cell is marked `AGREE (on G ≤ n)` (argument in Conversion rule 2).

## Conversion rules

### 1. Multiplier on the routed sum (used by one answer: R1)

R1 sets `moe.scale = A = √G` (A = 1 at the reference G = 1), multiplying the normalised routed sum only, before the shared
expert is added, and gives hyperparameters (σ_s, η_s, ε_s, λ_s) for `blocks.0.moe.w_down` in that gauge. The routed output
is `A · Σ_e p_e (W_e h_e)` with W_e the e-th slice of the single parameter tensor `w_down`, which enters the model nowhere
else; the routing weights p_e and the selection depend only on the router and the input, not on `w_down` or A. So the
routed output is linear in `w_down` and `A · Σ_e p_e W_e h_e = Σ_e p_e (A W_e) h_e`. Define the canonical tensor
W_c = A W_s. The network function is identical: f_R1(θ, W_s) = f_canonical(θ, A W_s), for every input and every θ.

- **Gradients.** ∂L/∂W_s = A ∂L/∂W_c, so Adam's moments satisfy m_s = A m_c and v_s = A² v_c exactly at every step
  (linear / quadratic in the gradient; bias correction is a scalar common to both).
- **Adam step (ε outside the root).** U_s = A m̂_c / (A √v̂_c + ε_s) = m̂_c / (√v̂_c + ε_s / A), and
  ΔW_c = A ΔW_s = −(A η_s) U_s: **η_c = A η_s, ε_c = ε_s / A**.
- **Decay.** W_s ← (1 − η_s λ_s) W_s maps to W_c ← (1 − η_s λ_s) W_c, so η_c λ_c = η_s λ_s: **λ_c = λ_s / A**.
- **Init.** **σ_c = A σ_s**.
- **Everything else.** The function, and therefore the whole trajectory, is identical, so every other parameter's
  gradient (router, gate, up, shared expert, attention, embedding, gains, readout) is identical in the two gauges at every
  step, and its hyperparameters, ε included, carry over unchanged. The router's gradient
  A p_e (1 − s_e) ⟨δ, v_e − v̄⟩ in R1's gauge equals p_e (1 − s_e) ⟨δ, v'_e − v̄'⟩ with v'_e = W_c h_e in the canonical one.
- **Exactness.** The map is exact through training (AdamW with ε outside the root, decoupled decay, any betas). Checked
  numerically: 20 AdamW steps at n = 64, G = 2 in float64 from matched inits, R1's gauge with the converted w_down
  hyperparameters vs the canonical gauge: identical loss to 12 digits, max |W_c − A W_s| = 6e-16, max difference of every
  other parameter 4e-16; without the ε / λ / η conversion (negative control) the losses differ in the 4th digit and w_down
  by 2e-2.

Applied to R1's `blocks.0.moe.w_down`, with A = G^1/2: raw (σ n^-1/2 G^1/2, η n^-1 G^1/2, ε n^-1 G^-1/2, λ n G^-1/2) →
canonical (**σ n^-1/2 G, η n^-1 G, ε n^-1 G^-1, λ n G^-1**). No other R1 row changes.

R2 gives the same multiplier (`self.scale ∝ √G`, 1 at the reference) as a secondary table "if the initial routed branch
must have order-one RMS"; its primary table is for the model as written (scale = 1) and is the one used in the cells.
Converted by this rule, R2's secondary table equals R1's canonical values on every cell (σ, η, ε, λ of router, gate, up and
down).

### 2. Minimum / maximum cells on the domain G ≤ n (one answer: R3)

- Router σ `min(n^-1 G^1/2, n^-1/2)`: the ratio of the first term to the second is (G/n)^1/2 ≤ 1 on G ≤ n (constant
  when G ∝ n), so the minimum is of order n^-1 G^1/2 everywhere on the domain.
- w_down η `min(n^-1/2 G^1/2, n^-1 G)`: the ratio of the second to the first is (G/n)^1/2 ≤ 1, so the minimum is of order
  n^-1 G.
- w_down λ `max(n G^-1, n^1/2 G^-1/2)`: the ratio of the first to the second is (n/G)^1/2 ≥ 1, so the maximum is of order
  n G^-1 (and η·λ = 1 exactly, as on every other row).

If both terms are normalised to 1 at the base, the literal crossover is at G = n/64 instead of G = n; beyond it the
terms differ by at most the constant 64^1/2, so the order is unchanged. These three cells are `AGREE (on G ≤ n)`; they are counted as AGREE. No other cell needed a domain argument.

### 3. Equivalent notations unified

Exponent pairs (a, b) over (n, G) written as monomials; "Gain 1, std 0", "exactly zero std, initialized to ones" and an
init `1` on an RMSNorm gain → `const Θ(1)`; an init `1` or (0, 0) on the embedding (a random tensor, source init N(0, 1))
→ `1` (order-one entries); "keep β1, β2" / "(0, 0)" → `1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | init σ of `blocks.0.moe.w_gate`, `blocks.0.moe.w_up` (2 cells) | n^-1/2 | n^-1/2 | n^-1/2 G^-1/2 | Substantive: whether the routed experts' gate and up projections keep the source's fan-in init n^-1/2 or shrink with G. R1 and R2 keep the source init (fan-in n); R3 gives no per-row reason. |
| 2 | init σ of `blocks.0.moe.w_down` (1 cell) | n^-1/2 G | n^-1/2 G^1/2 | n^-1/2 G^1/2 | Substantive: whether the routed branch must have order-one RMS at init. At the source init the weighted mean of k = 2G independent expert outputs with weights ≈ 1/k has RMS ∝ G^-1/2 (R1 and R2 both derive this). R1 restores order one (its √G routed-sum multiplier, converted by rule 1); R2's primary table keeps the source init and states that its initial routed branch then has RMS ∝ G^-1/2, giving R1's choice as its secondary variant; R3 keeps the source init. |
| 3 | Adam ε of `blocks.0.moe.w_down` (1 cell) | n^-1 G^-1 | n^-1 G^-1 | n^-1 G^-2 | Substantive: the size of the down-projection gradient that ε tracks. R1 and R2 size it at the init gradient entry (R2: A/(G n) with A = 1; R1: 1/(n √k) in its gauge, n^-1 G^-1 after conversion); R3 gives no per-row reason. |
| 4 | Adam ε of `blocks.0.moe.w_gate`, `blocks.0.moe.w_up` (2 cells) | n^-1 | n^-1 G^-1/2 | n^-1 G^-1 | Substantive: the size of the gate/up gradient at init, which passes through one routing weight and one down-projection column. R2: entry A/(n √G) with A = 1. R1: 1/√(n k h) ≍ 1/n with its larger routed-branch scale (DIFF 2); R2's secondary variant (same scale as R1) also gives n^-1. R3 also differs in the gate/up init (DIFF 1); no per-row reason. R1 and R2 both note that after training starts these gradients can reach order 1/n. |
| 5 | Adam ε of `blocks.0.moe.router.weight` (1 cell) | n^-1/2 G^-1/2 | n^-1/2 G^-1 | n^-1/2 G^-2 | Substantive: the size of the router gradient. R1 and R2 both size ε at the init router gradient A p_e (1 − s_e) ⟨δ, v_e − v̄⟩ x ≍ A / (G √n), differing by the routed-branch scale A (DIFF 2: A = √G for R1, A = 1 for R2; R2's secondary variant gives R1's value). Both state that no single static ε tracks the trained router gradient (R1: combined scale √(1/(n k) + 1/k²); R2: a learned expert contrast can make it ∝ 1/G). R3 gives no per-row reason. |

Every other cell, including every learning rate, multiplier, weight decay and β, and every init and ε outside the routed
experts and router, agrees after conversion. R1 and R2's secondary variant agree on every cell; R1 and R2's primary table
differ only on cells coupled to the routed-branch init scale (DIFF 2, 4, 5).

Qualifications the answers attach (not cells): R1 and R2 both say ε is sized to the first-step / init gradient and that a
smaller ε also gives maximal updates; both say a reference weight decay of zero stays zero and the λ column applies to a
nonzero decay (ηλ fixed); both say the source alone cannot guarantee a nonzero learning signal on every tensor for
arbitrary data (unvisited experts, constant inputs). R3 states that each routed expert's gradient sees a k/N = 1/4 share of
tokens under balanced selection and that the active experts' contributions to the input gradient add coherently.

## AGREE counts (16 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | init std σ | 13 | 3 | 0 |
| AdamW | forward multiplier μ | 16 | 0 | 0 |
| AdamW | learning rate η | 16 | 0 | 0 |
| AdamW | Adam ε (added to √v̂) | 12 | 4 | 0 |
| AdamW | weight decay λ | 16 | 0 | 0 |
| AdamW | 1-β1 | 16 | 0 | 0 |
| AdamW | 1-β2 | 16 | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| AdamW | `blocks.0.moe.w_gate` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 G^-1/2 |
| AdamW | `blocks.0.moe.w_up` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 G^-1/2 |
| AdamW | `blocks.0.moe.w_down` | init std σ | n^-1/2 G | n^-1/2 G^1/2 | n^-1/2 G^1/2 |
| AdamW | `blocks.0.moe.w_gate` | Adam ε (added to √v̂) | n^-1 | n^-1 G^-1/2 | n^-1 G^-1 |
| AdamW | `blocks.0.moe.w_up` | Adam ε (added to √v̂) | n^-1 | n^-1 G^-1/2 | n^-1 G^-1 |
| AdamW | `blocks.0.moe.w_down` | Adam ε (added to √v̂) | n^-1 G^-1 | n^-1 G^-1 | n^-1 G^-2 |
| AdamW | `blocks.0.moe.router.weight` | Adam ε (added to √v̂) | n^-1/2 G^-1/2 | n^-1/2 G^-1 | n^-1/2 G^-2 |

## Full canonical cell tables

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
| `blocks.0.moe.w_gate` | n^-1/2 | n^-1/2 | n^-1/2 G^-1/2 | DIFF |
| `blocks.0.moe.w_up` | n^-1/2 | n^-1/2 | n^-1/2 G^-1/2 | DIFF |
| `blocks.0.moe.w_down` | n^-1/2 G | n^-1/2 G^1/2 | n^-1/2 G^1/2 | DIFF |
| `blocks.0.moe.router.weight` | n^-1 G^1/2 | n^-1 G^1/2 | min(n^-1 G^1/2, n^-1/2) | AGREE (on G ≤ n) |
| `blocks.0.moe.shared_gate.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe.shared_up.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe.shared_down.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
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
| `blocks.0.moe.shared_gate.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.shared_up.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.shared_down.weight` | 1 | 1 | 1 | AGREE |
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
| `blocks.0.moe.w_down` | n^-1 G | n^-1 G | min(n^-1/2 G^1/2, n^-1 G) | AGREE (on G ≤ n) |
| `blocks.0.moe.router.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.shared_gate.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.shared_up.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.shared_down.weight` | n^-1 | n^-1 | n^-1 | AGREE |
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
| `blocks.0.moe.w_gate` | n^-1 | n^-1 G^-1/2 | n^-1 G^-1 | DIFF |
| `blocks.0.moe.w_up` | n^-1 | n^-1 G^-1/2 | n^-1 G^-1 | DIFF |
| `blocks.0.moe.w_down` | n^-1 G^-1 | n^-1 G^-1 | n^-1 G^-2 | DIFF |
| `blocks.0.moe.router.weight` | n^-1/2 G^-1/2 | n^-1/2 G^-1 | n^-1/2 G^-2 | DIFF |
| `blocks.0.moe.shared_gate.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.shared_up.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.shared_down.weight` | n^-1 | n^-1 | n^-1 | AGREE |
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
| `blocks.0.moe.w_down` | n G^-1 | n G^-1 | max(n G^-1, n^1/2 G^-1/2) | AGREE (on G ≤ n) |
| `blocks.0.moe.router.weight` | n | n | n | AGREE |
| `blocks.0.moe.shared_gate.weight` | n | n | n | AGREE |
| `blocks.0.moe.shared_up.weight` | n | n | n | AGREE |
| `blocks.0.moe.shared_down.weight` | n | n | n | AGREE |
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
| `blocks.0.moe.shared_gate.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.shared_up.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.shared_down.weight` | 1 | 1 | 1 | AGREE |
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
| `blocks.0.moe.shared_gate.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.shared_up.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.shared_down.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |
