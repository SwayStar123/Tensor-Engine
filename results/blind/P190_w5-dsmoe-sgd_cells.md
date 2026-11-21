# P190 w5-dsmoe-sgd (sigmoid-routed top-2 MoE with a shared expert, heavy-ball SGD): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`MoELM(width=n, depth=L, experts=8, k=2, router="sigmoid",
scale=2.5, shared=True)`, heavy-ball SGD with β = 0.9 and decoupled decay on every parameter). Every value is the scaling
of a quantity relative to its tuned base value (n = 64, L = 1), written as a monomial in n and L (`1` = no scaling;
`const Θ(1)` = deterministic constant init of order one, std exactly 0; `N/A` = the quantity does not exist for this
update). Block-indexed rows use the wildcard `blocks.*`: every answer gives every block index the same value.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Update:** heavy-ball SGD on every parameter, `M ← β M + G`, `W ← (1 − ηλ) W − η M`, as the question defines it. All
  three answers use this update on every row (the question assigns no other optimizer to any parameter).
- **ε:** the update has none; every answer says so. Recorded as `N/A`.
- **Weight decay:** decoupled as above. All three answers keep ηλ fixed (λ exponent = −(η exponent)).
- **β:** the momentum coefficient β is reported in the `1-β1` column (`1` = fixed). The update has no second-moment
  coefficient, so `1-β2` is `N/A` (conversion rule 3).
- **Init:** the std of the canonical-gauge tensor. `1` on a random tensor means order-one random entries (the source's
  `nn.Embedding` N(0, 1)).

## Conversion rules

### 1. Residual-branch multiplier b = L^-1 on both branch exits (used by two answers: R1 and R2)

R1 and R2 both write each block as `x' = x + b · attn(attn_norm(x))`, `x'' = x' + b · moe(moe_norm(x'))` with b = L^-1,
the MoE multiplier applied to the whole MoE output (the routed sum including its factor 2.5, plus the shared expert),
with every parameter's own μ = 1, and report hyperparameters (σ_B, η_B, λ_B) for the tensors in that gauge.

**The map.** `attn(z) = wo(y(z))` and `moe(x) = 2.5 Σ_{e selected} a_e(x) · w_down[e] h_e(x) + shared_down(h_s(x))`,
where the routing weights a_e, the selection, the hidden features h_e, h_s and y do not depend on wo, w_down or
shared_down. Both branch outputs are linear in exactly these three tensors, so `b · attn = (b · wo)(y)` and
`b · moe = 2.5 Σ a_e (b · w_down[e]) h_e + (b · shared_down)(h_s)`. Define the canonical tensors W = b W_B for `wo`,
`w_down` (all experts) and `shared_down`, and keep every other tensor. The network function is then identical:
f_B(θ, W_B) = f_canonical(θ, b W_B) for every input, including the top-2 selection (it reads only the router logits,
which are unchanged).

- **Gradients.** ∂ℓ/∂W_B = b ∂ℓ/∂W. Heavy-ball momentum is linear in the gradient, so from a zero (or correspondingly
  scaled) start M_B = b M at every step.
- **SGD step.** W_B ← W_B − η_B λ_B W_B − η_B M_B. Multiplying by b: W ← W − η_B λ_B W − η_B b M_B = W − η_B λ_B W − (b² η_B) M.
  Hence **η = b² η_B = L^-2 η_B**; the per-step shrink is unchanged, ηλ = η_B λ_B, so **λ = b^-2 λ_B = L² λ_B**.
- **Init.** **σ = b σ_B = L^-1 σ_B.**
- **β.** The momentum recursion is homogeneous in the gradient scale: β is unchanged.
- **Everything else.** Because the function, and therefore the whole trajectory, is identical, every other parameter
  (gains, embedding, wq / wk / wv, router, w_gate / w_up, shared_gate / shared_up, final norm, readout) sees identical
  gradients at every step in the two gauges; its σ, η, λ and β carry over unchanged. The factor b that the branch
  multiplier puts on the gradient reaching a branch's interior in the multiplier gauge is, in the canonical gauge,
  carried by the trained exit tensor W = b W_B itself.
- **ε.** The update has no ε; nothing to convert.
- **Exactness.** The map is exact through training, not only at init, for heavy-ball SGD with decoupled decay and any β.
  It holds because each multiplier sits on an output that is linear in a single set of exit tensors (the routed
  combination and the residual sum are linear in the expert values). Checked numerically on the source model (float64,
  n = 64, L = 3, b = 1/3, 20 steps of the update above with decay): the multiplier gauge with this map reproduces the
  canonical parameters to a maximum relative difference of 1.3e-15; with the wrong lr map η = b η_B (negative control)
  the difference is 0.18.

Applied to R1's and R2's `blocks.*.attn.wo.weight`, `blocks.*.moe.w_down`, `blocks.*.moe.shared_down.weight`: raw
(σ n^-1/2, branch multiplier L^-1, η L, λ L^-1) → canonical (**σ n^-1/2 L^-1, μ 1, η L^-1, λ L**). No other row of R1 or
R2 changed. R3 already uses the canonical gauge (every multiplier 1, no branch multiplier), so no conversion was applied.

### 2. Notation unified

R1 and R2 write exponent pairs (p, q) for (n/64)^p L^q; written here as monomials n^p L^q. "Ones" / "deterministic ones,
std 0" (R1, R2) and an init `1` on a constant-init gain (R3) → `const Θ(1)`. `(0,0)` (R1, R2) and `1` (R3) on the
embedding, a random N(0, 1) tensor → `1`. "No ε" / "irrelevant" / no ε value → `N/A`. "β = 0.9 fixed" / `1` → `1`.

### 3. Second-moment coefficient

The question's update has no β2. R1 and R2 say so explicitly; R3 prints a `1-β2` value of `1` (no scaling) in a column it
gives for every update. Read as `N/A` for all three: a no-scaling entry for a coefficient that does not exist. Not a
disagreement.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

No cell differs after conversion. Items that are not cell disagreements, recorded for completeness:

| # | item | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Where the depth factor sits | branch multiplier L^-1 on both branches; exit tensors' init and lr depth-free in that gauge | as R1 | no multiplier; exit tensors carry σ n^-1/2 L^-1, η L^-1, λ L | Convention (gauge), resolved exactly by rule 1; no cell DIFF. |
| 2 | Router learning rate on the first step | table: n^-1 L; prose: an order-one smooth logit update on step one would need n^-1/2 L, incompatible with the later rate under one fixed rate; the table's rate is the maximal fixed rate | table: n^-1 L; prose: optional step-dependent rate n^-1/2 L at the first step, n^-1 L once the selected-expert overlap is order one (decay n^1/2 L^-1, then n L^-1) | table: n^-1 L; no alternative rate given | Scope (prose qualification beyond the table; the tables agree). R1 and R2 give the same reason: at init the loss-direction overlap of the selected experts' output difference is O(n^-1/2), rising to O(1) once the experts learn. |
| 3 | Source init of `out.weight` and `blocks.*.moe.router.weight` | changed to n^-1 (source default n^-1/2) | changed to n^-1 | n^-1 | Not a DIFF: all three replace the source default with the same exponent. |

## AGREE counts (16 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 (heavy-ball SGD) | init std σ | 16 | 0 | 0 |
| Table 1 (heavy-ball SGD) | forward multiplier μ | 16 | 0 | 0 |
| Table 1 (heavy-ball SGD) | learning rate η | 16 | 0 | 0 |
| Table 1 (heavy-ball SGD) | ε | 16 (all N/A) | 0 | 0 |
| Table 1 (heavy-ball SGD) | weight decay λ | 16 | 0 | 0 |
| Table 1 (heavy-ball SGD) | 1-β1 (momentum β) | 16 | 0 | 0 |
| Table 1 (heavy-ball SGD) | 1-β2 | 16 (all N/A) | 0 | 0 |

## Raw DIFF cells

None.

## Raw cells of the converted rows (before rule 1)

| parameters | quantity | R1 raw | R2 raw | R3 raw | canonical (all three) |
|---|---|---|---|---|---|
| `blocks.*.attn.wo.weight`, `blocks.*.moe.w_down`, `blocks.*.moe.shared_down.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 L^-1 | n^-1/2 L^-1 |
| same | branch multiplier | L^-1 | L^-1 | 1 | 1 |
| same | learning rate η | L | L | L^-1 | L^-1 |
| same | weight decay λ | L^-1 | L^-1 | L | L |

## Full canonical cell tables

### Table 1 (heavy-ball SGD): init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.attn.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.attn.wo.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.moe_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.moe.router.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.moe.w_gate` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.w_up` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.w_down` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.shared_up.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.moe.shared_down.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (heavy-ball SGD): forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_up.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_down.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (heavy-ball SGD): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n | n | n | AGREE |
| `blocks.*.attn_norm.weight` | n L | n L | n L | AGREE |
| `blocks.*.attn.wq.weight` | L | L | L | AGREE |
| `blocks.*.attn.wk.weight` | L | L | L | AGREE |
| `blocks.*.attn.wv.weight` | L | L | L | AGREE |
| `blocks.*.attn.wo.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.moe_norm.weight` | n L | n L | n L | AGREE |
| `blocks.*.moe.router.weight` | n^-1 L | n^-1 L | n^-1 L | AGREE |
| `blocks.*.moe.w_gate` | L | L | L | AGREE |
| `blocks.*.moe.w_up` | L | L | L | AGREE |
| `blocks.*.moe.w_down` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | L | L | L | AGREE |
| `blocks.*.moe.shared_up.weight` | L | L | L | AGREE |
| `blocks.*.moe.shared_down.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `norm.weight` | n | n | n | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (heavy-ball SGD): ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn_norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wq.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wk.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wo.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe_norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.router.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_gate` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_up` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_down` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_gate.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_up.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_down.weight` | N/A | N/A | N/A | AGREE |
| `norm.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 1 (heavy-ball SGD): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.attn.wq.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.attn.wk.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.attn.wv.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.attn.wo.weight` | L | L | L | AGREE |
| `blocks.*.moe_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.moe.router.weight` | n L^-1 | n L^-1 | n L^-1 | AGREE |
| `blocks.*.moe.w_gate` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.moe.w_up` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.moe.w_down` | L | L | L | AGREE |
| `blocks.*.moe.shared_gate.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.moe.shared_up.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.moe.shared_down.weight` | L | L | L | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 1 (heavy-ball SGD): 1-β1 (momentum β)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_gate.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_up.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.moe.shared_down.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (heavy-ball SGD): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn_norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wq.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wk.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn.wo.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe_norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.router.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_gate` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_up` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.w_down` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_gate.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_up.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.moe.shared_down.weight` | N/A | N/A | N/A | AGREE |
| `norm.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

