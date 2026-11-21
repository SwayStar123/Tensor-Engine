# P180-w4-dsmoe-muon (MoE LM, sigmoid top-2 routing + shared expert, Muon + AdamW): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (n = 64, L = 1),
written as a monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic constant init of order
one, whose std is exactly 0, `N/A` = the update has no such coefficient). Rows are per `named_parameters()` role; `blocks.*`
is every block index (no answer distinguishes an index).

The question defines one optimizer recipe (its "Table 1"): Muon on the ten attention / expert / shared-expert matrices,
AdamW on the norm gains, the router, the embedding and the readout. So there is one table, with an "update" column.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source
  (the source constants 2.5 on the routed output and 1/√16 in the attention scores are kept and carry no exponent).
- **Adam ε:** the question's convention, added to √v̂ (`m̂ / (√v̂ + ε)`). An ε tracking a gradient of entry scale s scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **Muon:** η multiplies U = 0.2 · √max(fan_out, fan_in) · polar(D), √max taken over one member matrix for the 3-D expert
  stacks, as the question defines it. The ε of a Muon row is the Newton–Schulz normaliser ε in D / (‖D‖_F + ε)
  (Frobenius-norm units), written `NS:`.
- **β:** 1 − β1 and 1 − β2 exponents (`1` = fixed). For Muon rows 1 − β1 is 1 − (Nesterov momentum 0.95) and 1 − β2 is N/A.

## Conversion rules

### 1. Residual-branch multiplier L^-1 on each branch output (used by R1 and R2)

R1 and R2 write `x = x + attn(attn_norm(x)) / L` and `x = x + moe(moe_norm(x)) / L`, the MoE multiplier applied once to
the sum of the routed and the shared output, with raw hyperparameters (σ_B, η_B, ε_B, λ_B) for the branch matrices.

- **Exact absorption.** The attention branch output is `wo(y)`, linear in `wo`, so `attn / L` is the source branch with
  `wo = wo_B / L`. The MoE output is `2.5 · Σ_selected p_e · w_down[e] h_e + shared_down(h_s)`: the selection index and the
  weights p_e depend only on the router scores, each routed value is linear in its member `w_down[e]`, and the shared term
  is linear in `shared_down`. So `moe / L` is the source MoE with `w_down = w_down_B / L` (every member) and
  `shared_down = shared_down_B / L`. Hence f_R(θ, wo_B, w_down_B, shared_down_B) = f_canonical(θ, wo_B/L, w_down_B/L,
  shared_down_B/L) for every θ: the two gauges compute the same function and follow the same trajectory.
- **Gradients and Muon state.** ∂L/∂W_B = L^-1 ∂L/∂W, so the Nesterov buffers satisfy M_B = L^-1 M and D_B = L^-1 D exactly
  (both linear in the gradient), member by member for `w_down`.
- **Muon step.** D_B / (‖D_B‖_F + ε_B) = D / (‖D‖_F + L ε_B), so the Newton–Schulz input, and therefore O, is identical
  when **ε = L ε_B**. ΔW = L^-1 ΔW_B = −(L^-1 η_B) · 0.2 √max · O, so **η = L^-1 η_B**; the shape factor is the same in both
  gauges (same matrix shapes).
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.
- **Init.** σ = L^-1 σ_B (the source's default std ∝ n^-1/2 becomes n^-1/2 L^-1 in the canonical gauge).
- **(Adam, not needed here.)** For an AdamW matrix on a branch output, m_B = L^-1 m and √v̂_B = L^-1 √v̂, giving η = L^-1 η_B
  and ε = L ε_B (ε added to √v̂). No AdamW parameter sits on a branch output in this model, so no Adam ε changes.
- **Everything else.** Because the function and the trajectory are identical, the gradients of every other parameter
  (`wq`, `wk`, `wv`, `w_gate`, `w_up`, `shared_gate`, `shared_up`, the router, both branch gains, the embedding, the final
  gain, the readout) are identical in the two gauges at every step. Their σ, η, ε (Adam and Newton–Schulz), λ and β carry
  over unchanged. The L^-1 that R1 and R2 attribute to the branch-interior gradients (branch-gain ε n^-1 L^-1, router ε
  n^-1/2 L^-1, interior Newton–Schulz ε L^-1) is, in the canonical gauge, carried by the trained exit matrices W = W_B / L.

Applied to R1's and R2's `blocks.*.attn.wo.weight`, `blocks.*.moe.w_down`, `blocks.*.moe.shared_down.weight`:
raw (branch multiplier L^-1, σ n^-1/2, η n^-1/2, NS ε L^-1, λ n^1/2) → canonical (μ 1, **σ n^-1/2 L^-1, η n^-1/2 L^-1,
NS ε 1, λ n^1/2 L**). Nothing else in R1's or R2's tables needed conversion. At L = 1 the map is the identity.

### 2. ε convention

All three answers add Adam's ε to √v̂ (ε at the gradient's entry scale); no ε was rescaled for convention. Their Muon ε is
the Newton–Schulz normaliser ε in Frobenius-norm units, kept as given (after rule 1 for the three exit matrices).

### 3. Muon shape factor

All three answers use the question's U = 0.2 · √max(fan_out, fan_in) · polar(D) (one member's shape for the 3-D stacks);
no shape-factor conversion was applied.

### 4. Equivalent notations unified

Exponent pairs (a, b) over (n, L) written as monomials; "exactly zero std, initialised to ones" and an init `1` on a
constant-init RMSNorm gain → `const Θ(1)`; init exponent 0 on the N(0, 1) embedding → `1` (order-one random entries);
"keep the momentum / betas fixed" → `1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

None. After conversion rule 1, every cell of every quantity agrees across R1, R2 and R3, including the update assignment
(all three use the question's Muon / AdamW split; no scope DIFF).

Qualifications attached to agreeing cells (recorded, not DIFFs; all three answers listed alike):

| # | cells | R1 | R2 | R3 |
|---|---|---|---|---|
| Q1 | AdamW ε of `blocks.*.moe.router.weight` (n^-1/2 L^-1) | The router gradient is n^-1/2 L^-1 at init and can grow to L^-1 once the expert-output contrast aligns with the downstream gradient; the value is a fixed choice that works in both phases; no single monomial tracks the gradient throughout. | Same two phases (n^-1/2 L^-1 at init, L^-1 aligned); a fixed ε that preserves the initial router update and becomes negligible later; no universal crossover in n, L alone. | No router-specific qualification; states generally, as an assumption, that an ε sized at an early-training gradient scale below the trained gradient falls relative to the trained gradient along n. |
| Q2 | Newton–Schulz ε of the ten Muon matrices | An upper bound for the finite Newton–Schulz iteration (keeps the normalised matrix from shrinking); irrelevant for an exact polar factor. | Of the order of the gradient's Frobenius scale; a smaller ε is also valid. | Value given; states as an assumption that a Θ(1) fraction of singular directions keeps a non-negligible normalised value after the ε damping. |
| Q3 | λ of every row (ηλ fixed) | Fixed per-step shrinkage; stability and maximal update alone also allow weaker or zero decay. | Same; those criteria alone leave the decay exponent undetermined. | Value given (ηλ fixed), no qualification. |
| Q4 | routed experts (`w_gate`, `w_up`, `w_down`) and the router | Each expert sees k/N of the tokens in expectation; the realised count can be zero. | Same; the 1/4 share contributes no power of n or L and does not guarantee occupancy. | States as assumptions balanced selection (probability k/N per member) and each member selected at every step. |

## AGREE counts (16 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 (Muon + AdamW) | update | 16 | 0 | 0 |
| Table 1 (Muon + AdamW) | init std σ | 16 | 0 | 0 |
| Table 1 (Muon + AdamW) | forward multiplier μ | 16 | 0 | 0 |
| Table 1 (Muon + AdamW) | learning rate η | 16 | 0 | 0 |
| Table 1 (Muon + AdamW) | ε (Adam ε on AdamW rows, NS ε on Muon rows) | 16 | 0 | 0 |
| Table 1 (Muon + AdamW) | weight decay λ | 16 | 0 | 0 |
| Table 1 (Muon + AdamW) | 1-β1 (Muon rows: 1 − momentum) | 16 | 0 | 0 |
| Table 1 (Muon + AdamW) | 1-β2 (N/A on the 10 Muon rows) | 16 | 0 | 0 |

## Raw DIFF cells

None.

## Full canonical cell tables

### Table 1 (Muon + AdamW): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn.wq.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wk.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wv.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.attn.wo.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.moe_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.w_gate` | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.w_up` | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.w_down` | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.router.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.moe.shared_gate.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.shared_up.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.moe.shared_down.weight` | Muon | Muon | Muon | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AGREE |

### Table 1 (Muon + AdamW): init std σ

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

### Table 1 (Muon + AdamW): forward multiplier μ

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

### Table 1 (Muon + AdamW): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wo.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.w_up` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.w_down` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.moe.router.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.shared_up.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.shared_down.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (Muon + AdamW): ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.attn.wq.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.attn.wk.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.attn.wv.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.attn.wo.weight` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `blocks.*.moe_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe.w_gate` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.moe.w_up` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.moe.w_down` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `blocks.*.moe.router.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.moe.shared_up.weight` | NS: L^-1 | NS: L^-1 | NS: L^-1 | AGREE |
| `blocks.*.moe.shared_down.weight` | NS: 1 | NS: 1 | NS: 1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (Muon + AdamW): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.attn.wk.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.attn.wv.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.attn.wo.weight` | n^1/2 L | n^1/2 L | n^1/2 L | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.moe.w_up` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.moe.w_down` | n^1/2 L | n^1/2 L | n^1/2 L | AGREE |
| `blocks.*.moe.router.weight` | n | n | n | AGREE |
| `blocks.*.moe.shared_gate.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.moe.shared_up.weight` | n^1/2 | n^1/2 | n^1/2 | AGREE |
| `blocks.*.moe.shared_down.weight` | n^1/2 L | n^1/2 L | n^1/2 L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 1 (Muon + AdamW): 1-β1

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

### Table 1 (Muon + AdamW): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wk.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wo.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_up` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_down` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_up.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_down.weight` | N/A | N/A | N/A | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |
