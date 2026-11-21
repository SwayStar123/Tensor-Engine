# P180 w4-mixtral (top-2 softmax-routed MoE language model) hyperparameter scaling: canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned value at the reference point
(n = 64, L = 1), written as a monomial in n (width) and L (depth): `1` = no scaling, `0` = zero init, `const Θ(1)` =
deterministic constant init of order one (std exactly 0). The question has one optimizer (Table 1: AdamW on every
parameter), so there is one table. Rows are the model's `named_parameters()`; `blocks.*` stands for every block index
(no answer distinguishes indices).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂ outside the root, `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s. All three answers already use this convention; no ε was halved.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(η exponent)) and
  use this convention; no λ convention conversion was needed.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas. All three keep β1 = 0.9, β2 = 0.95 at every size.
- **Update assignment:** the question puts AdamW on every parameter; all three answers do so on every row.
- **Init:** the source defaults are std n^-1/2 for every `nn.Linear` (fan-in n) and for `w_gate`, `w_up`, `w_down`
  (`randn / √fan_in`), N(0, 1) for the embedding, and 1 for the RMSNorm gains. The canonical init column is the init the
  answer prescribes in the canonical gauge (so it can differ from the source default, e.g. n^-1 for `out.weight` and
  `moe.router.weight` in all three answers).

## Conversion rules

### 1. Residual-branch multiplier 1/L on each branch exit (used by two answers: R1 and R2)

R1 and R2 both write each block as `x' = x + L^-1 · attn(attn_norm(x))` and `x'' = x' + L^-1 · moe(moe_norm(x'))`, with
μ = 1 on every parameter and the multiplier equal to 1 at the reference depth L = 1.

**Attention branch.** `attn(z) = wo(y)` with y independent of `wo`, so `L^-1 · attn(z) = (L^-1 W_o,B) y`: the multiplier
sits on the output of the single matrix `wo`.

**MoE branch.** `moe(x) = scale · Σ_{e ∈ S(x)} p_e(x) · w_down[e] h_e(x)`, where the selected set S, the renormalised weights
p_e and the hidden vectors h_e depend only on `router`, `w_gate`, `w_up` and x, not on `w_down` (the einsum producing
`values` is linear in `w_down`, and `route` is linear in `values`; the top-k uses `scores` only). Hence
`L^-1 · moe(x) = scale · Σ_e p_e (L^-1 W_down,B[e]) h_e`: the multiplier sits on the output of the single tensor `w_down`
(every expert slice scaled by the same L^-1).

**The map.** Define the canonical tensors `W = L^-1 W_B` for `wo` and `w_down`. The network function is then identical,
f_R(θ, W_B) = f_canonical(θ, L^-1 W_B), so the two gauges run the same trajectory:

- **Gradients.** ∂ℓ/∂W_B = L^-1 ∂ℓ/∂W at every step, so Adam's moments satisfy m_B = L^-1 m and √v̂_B = L^-1 √v̂ exactly
  (m is linear and v quadratic in the gradient; bias correction is a scalar common to both).
- **Adam step.** ΔW_B = −η_B m̂_B / (√v̂_B + ε_B) = −η_B m̂ / (√v̂ + L ε_B), so ΔW = L^-1 ΔW_B = −(L^-1 η_B) m̂ / (√v̂ + L ε_B):
  **η = L^-1 η_B, ε = L ε_B** (ε outside the root; it scales with the gradient).
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.
- **Init.** σ = L^-1 σ_B.
- **β.** Unchanged (the moment recursions are linear in the gradient scale).
- **Every other parameter.** Because the function, and therefore the whole trajectory, is identical, the gradients of every
  other parameter (`tok`, the norm gains, `wq`, `wk`, `wv`, `router`, `w_gate`, `w_up`, `out`) are identical in the two
  gauges at every step, so their σ, η, ε, λ and β carry over unchanged. The L^-1 that the branch multiplier puts on the
  branch-interior adjoint in the multiplier gauge is, in the canonical gauge, carried by the trained exit tensor
  W = L^-1 W_B itself; the interior ε values (n^-1 L^-1, and n^-1/2 L^-1 for the router) already contain it.
- **Exactness.** The map is exact through training for AdamW with ε outside the root (with the ε rescaling above),
  decoupled decay and any betas, because each multiplier sits on the output of one tensor (for the MoE branch, one
  stacked expert tensor whose every slice gets the same factor). The reference values are unchanged (L^-1 = 1 at L = 1).

Applied to R1's and R2's `blocks.*.attn.wo.weight` and `blocks.*.moe.w_down`: raw (σ n^-1/2, μ 1 with branch L^-1,
η n^-1, ε n^-1 L^-1, λ n) → canonical (**σ n^-1/2 L^-1, μ 1, η n^-1 L^-1, ε n^-1, λ n L**). No other row of R1 or R2 changes.

R3 uses the canonical gauge (μ = 1, no branch multiplier) already; no conversion was applied.

### 2. Equivalent notations unified

Exponent pairs (p, q) over (n/64, L) written as monomials n^p L^q; "deterministic 1, std 0" / "exactly zero std, gain
initialised to 1" / an init reported as `1` for a constant-init gain → `const Θ(1)`; an init reported as `1` (or (0, 0))
for the random embedding → `1` (order-one entries); "β exponents (0, 0)" / "fixed" → `1`; `L^-1 n^(-1/2)` → `n^-1/2 L^-1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

None. After the conversion in rule 1, all three answers give the same value in every cell (91 value cells, 13 update
cells).

**Shared qualifications attached to agreeing cells (not DIFFs).**

- `blocks.*.moe.router.weight` ε (n^-1/2 L^-1): R1 and R2 both say this is the router's gradient scale at init (a
  cancelling contraction of an expert-output difference against the stream adjoint), that the trained router gradient can
  grow toward L^-1 if expert-output differences align with the adjoint, that no single monomial tracks ε/√v̂ through
  training, and that a smaller ε also preserves the update. R3 records the corresponding assumption that an ε sized below
  the trained gradient falls relative to it along n.
- Weight decay: R1 and R2 say the λ exponents keep ηλ fixed for a nonzero reference decay and that a zero reference decay
  stays zero; maximal updates alone do not fix the decay strength.
- Router and readout init n^-1 (below the source default n^-1/2): all three give it; R1 and R2 justify it by the feedback of
  a fixed-count readout row onto its own input's Adam update.
- Routed-expert rows (`w_gate`, `w_up`, `w_down`, `router`): R1 and R2 state that the values hold for typical active
  experts and tokens; the k/N = 1/4 routed fraction gives no power of n or L, and an expert can receive no tokens on a step.
  R3 assumes each expert is selected with probability k/N independently across tokens, and comparable selected scores.

## AGREE counts (13 parameter rows per quantity; one table, AdamW)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | init std σ | 13 | 0 | 0 |
| AdamW | forward multiplier μ | 13 | 0 | 0 |
| AdamW | learning rate η | 13 | 0 | 0 |
| AdamW | Adam ε (added to √v̂) | 13 | 0 | 0 |
| AdamW | weight decay λ | 13 | 0 | 0 |
| AdamW | 1-β1 | 13 | 0 | 0 |
| AdamW | 1-β2 | 13 | 0 | 0 |
| AdamW | update (AdamW per the question) | 13 | 0 | 0 |

Total: 91 of 91 value cells AGREE (plus 13 of 13 update-assignment cells).

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| — | (none) | — | — | — | — |

## Full canonical cell tables (Table 1, AdamW)

Every row is on AdamW in all three answers (update column: `AdamW` for R1, R2 and R3 on every row, AGREE).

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
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |
