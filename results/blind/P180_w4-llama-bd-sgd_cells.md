# P180 w4 (Llama, heavy-ball SGD, n / L / B / D): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`Llama(width=n, depth=L)`, heavy-ball SGD `M ← βM + G`, `U = M` on
every parameter, batch B and duration D in the stated gradient-noise convention, momentum span proportional to the step
count S = D / (32B)). Every value is the scaling of a quantity relative to its tuned value at the reference point
(n = 256, L = 1, B = 8, D = 2^20), written as a monomial in n, L, B, D; an axis absent from a monomial has exponent 0.
`1` = no scaling, `const Θ(1)` = deterministic order-one init (RMSNorm gains, initialised to ones; std exactly 0), `N/A` =
the quantity does not exist for this update. Rows are the 12 `named_parameters()` rows; `blocks.*` covers every block
index (no answer distinguishes an index). The question has one optimizer table (Table 1); there is no Table 2.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **ε:** heavy-ball SGD has none (`U = M`). All three answers say so; every ε cell is `N/A`.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`, the question's convention, used by all three answers. In every row
  of every answer, before and after conversion, ηλ ∝ B D^-1 = 1/S up to a constant.
- **β:** the single heavy-ball coefficient β is reported as 1 − β in the `1-β1` table; the update has no second
  coefficient, so `1-β2` is `N/A` (n/c where an answer printed a value for it). `1` = fixed.
- **Batch / duration:** the cells hold each answer's table monomials (fresh, step-independent minibatch noise; see the
  qualifiers below).

## Conversion rules

### 1. Residual-branch multiplier on a branch exit (used by two answers: R2 and R3)

R2 and R3 both write `x' = x + L^-1 · wo(y)` and `x'' = x' + L^-1 · w2(h)` in every block ("after its output projection
and before the residual addition" / "immediately before its skip addition"), keeping every parameter multiplier at 1. The
exit matrices W_B (`wo`, `w2`, no bias) carry hyperparameters (σ_B, η_B, λ_B, β). Each branch output is exactly the output
of that single matrix (`Attention.forward` returns `self.wo(...)`, `SwiGLU.forward` returns `self.w2(...)`), so define
the canonical matrix W = L^-1 W_B. The network function is identical: f_multiplier(θ, W_B) = f_canonical(θ, L^-1 W_B).

- **Gradients.** ∂ℓ/∂W_B = L^-1 ∂ℓ/∂W at every step (same function, same data, same state).
- **Momentum.** M_B ← β M_B + G_B is linear in the gradient; with both buffers started at zero (both answers state a
  zero start), M_B = L^-1 M exactly at every step, for any β (so β is unchanged).
- **Step.** W_B ← (1 − η_B λ_B) W_B − η_B M_B. Multiplying by L^-1: W ← (1 − η_B λ_B) W − η_B L^-1 M_B
  = (1 − η_B λ_B) W − (L^-2 η_B) M. Hence **η = L^-2 η_B**, and the per-step shrink is unchanged, ηλ = η_B λ_B, so
  **λ = L^2 λ_B**. (The update is linear in the gradient, so the lr picks up the multiplier twice: once on the gradient,
  once on the map from W_B to W.)
- **Init.** σ = L^-1 σ_B. **Multiplier.** μ = 1. **ε.** None exists.
- **Everything else.** The function, hence the whole trajectory, is identical, so every other parameter's gradient (the
  gains, `wq` / `wk` / `wv`, `w1` / `w3` inside the branches, `tok`, `norm`, `out`) is identical in the two gauges at
  every step; their hyperparameters carry over unchanged. The L^-1 the multiplier puts on the branch-interior adjoint in
  the multiplier gauge is, canonically, the L^-1 carried by the trained exit matrix W = L^-1 W_B itself.
- **Exactness.** Exact through training for heavy-ball SGD with zero-started momentum, decoupled decay and any β. At L = 1
  the multiplier is 1, so reference constants are unchanged.

Applied to R2's and R3's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`: raw (σ n^-1/2, μ L^-1 on the branch,
η L B^2 D^-3/2, λ L^-1 B^-1 D^1/2) → canonical (**σ n^-1/2 L^-1, μ 1, η L^-1 B^2 D^-3/2, λ L B^-1 D^1/2**). No other row
of either answer changes.

R1 already uses the canonical gauge (multiplier 1 on every row, the 1/L carried by the `wo` / `w2` init and lr); no
conversion.

### 2. Equivalent notations unified

Exponent tuples (a, b, c, d) over (n, L, B, D) written as monomials. Init of an RMSNorm gain given as "zero std, gains
initialized to 1", "exactly zero, gain initialized to +1" or `1` on a constant-ones vector → `const Θ(1)`. Init `1` /
(0,0,0,0) on `tok.weight` (source default N(0, 1), random) → `1` (order-one entries). Momentum 1 − β given as (0,0,1,−1)
or `B D^-1` → `B D^-1`. ε given as "irrelevant", "no denominator or ε" or `-` → `N/A`. Grouped rows (several parameters
on one line) expanded to the per-parameter rows. No answer's parameterisation failed to map to the canonical gauge.

## Update assignment

The question puts heavy-ball SGD on every parameter. All three answers do so for all 12 rows. No scope deviation. (One
answer has a second table; it lists that answer's settings shared by every row of Table 1, not a second optimizer, and
was read into the Table 1 cells.)

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | 1 − β2 of every row (12 cells) | `B D^-1` printed | N/A | N/A | Extraction: heavy-ball SGD has one momentum coefficient; one answer printed a value for a second coefficient that does not exist (the same value as its 1 − β). Marked n/c, not counted as a disagreement. |

Every other cell (every update, init, multiplier, learning rate, ε, weight decay and heavy-ball β) agrees after
conversion. R2 and R3 agree with each other on every cell, raw and converted.

Qualifiers attached to agreeing cells (not DIFFs; recorded so the cells are read with them):

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | η of every row, B and D exponents | B^2 D^-3/2, no alternative given | B^2 D^-3/2 under fresh minibatch noise across steps; says the convention gives no cross-step covariance, so without a temporal-noise assumption the B, D powers of η (and of λ at fixed shrinkage) are undetermined in general; with the same noise reused every step the accumulated noise becomes S^2 σ/√B | B^2 D^-3/2 under independent step noise (or correlations preserving the Θ(S^3) variance of the weighted sum); says the convention alone leaves the powers undetermined without a temporal assumption; with the same noise reused every step the noise-dominated factor is B^5/2 D^-2 | qualifier on the reading of the question, same table values |
| 2 | η of every row: drift vs noise | values given | accumulated mean S^2 \|A\| and accumulated noise S^3/2 σ/√B both give D^3/2 / B^2; per-step noise dominance need not persist | the same two terms with the same powers; the reference single-step condition does not decide which is larger after accumulation | same values |
| 3 | λ of every row | values given | values given; says stability and maximal feature learning alone do not determine a nonzero decay; the column preserves the tuned fractional shrinkage over the run, exact finite-step λ = [1 − (1 − η_0 λ_0)^(S_0/S)] / η, S_0 = 4096; a zero reference decay stays zero | the same statement and the same exact finite-step rule | qualifier, same values |
| 4 | 1 − β of every row | B D^-1 | B D^-1 long-run; exact 1 − β = 0.1 S_0/S if memory means 1/(1 − β), or β = 0.9^(S_0/S) if it means e-folding time | B D^-1 with a non-monomial short-run crossover; exact β = 0.9^(S_0/S) | notation: same exponent |
| 5 | B, D in general | values given | gives an exact finite-S displacement expression (fresh noise, constant mean) to hold fixed where the many-step powers are insufficient; independent B, D must give an integer step count | the step count must be a positive integer | qualifier, same values |
| 6 | `out.weight` init | n^-1 | n^-1; replace the source default by a centered init with std s_out(256)·256/n | n^-1; override the default, e.g. source init × √(256/n), giving 16/(√3 n) | same value |

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 (heavy-ball SGD) | update | 12 | 0 | 0 |
| Table 1 (heavy-ball SGD) | init std σ | 12 | 0 | 0 |
| Table 1 (heavy-ball SGD) | forward multiplier μ | 12 | 0 | 0 |
| Table 1 (heavy-ball SGD) | learning rate η | 12 | 0 | 0 |
| Table 1 (heavy-ball SGD) | ε | 12 | 0 | 0 |
| Table 1 (heavy-ball SGD) | weight decay λ | 12 | 0 | 0 |
| Table 1 (heavy-ball SGD) | 1-β1 (heavy-ball β) | 12 | 0 | 0 |
| Table 1 (heavy-ball SGD) | 1-β2 | 0 | 0 | 12 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| (none; the 12 `1-β2` cells are n/c, DIFF list item 1) | | | | | |

## Full canonical cell tables

### Table 1 (heavy-ball SGD): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.attn_norm.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.mixer.wq.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.mixer.wk.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.mixer.wv.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.mixer.wo.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.mlp_norm.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.mlp.w1.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.mlp.w3.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `blocks.*.mlp.w2.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `norm.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |
| `out.weight` | heavy-ball SGD | heavy-ball SGD | heavy-ball SGD | AGREE |

### Table 1 (heavy-ball SGD): init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (heavy-ball SGD): forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (heavy-ball SGD): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n B^2 D^-3/2 | n B^2 D^-3/2 | n B^2 D^-3/2 | AGREE |
| `blocks.*.attn_norm.weight` | n L B^2 D^-3/2 | n L B^2 D^-3/2 | n L B^2 D^-3/2 | AGREE |
| `blocks.*.mixer.wq.weight` | L B^2 D^-3/2 | L B^2 D^-3/2 | L B^2 D^-3/2 | AGREE |
| `blocks.*.mixer.wk.weight` | L B^2 D^-3/2 | L B^2 D^-3/2 | L B^2 D^-3/2 | AGREE |
| `blocks.*.mixer.wv.weight` | L B^2 D^-3/2 | L B^2 D^-3/2 | L B^2 D^-3/2 | AGREE |
| `blocks.*.mixer.wo.weight` | L^-1 B^2 D^-3/2 | L^-1 B^2 D^-3/2 | L^-1 B^2 D^-3/2 | AGREE |
| `blocks.*.mlp_norm.weight` | n L B^2 D^-3/2 | n L B^2 D^-3/2 | n L B^2 D^-3/2 | AGREE |
| `blocks.*.mlp.w1.weight` | L B^2 D^-3/2 | L B^2 D^-3/2 | L B^2 D^-3/2 | AGREE |
| `blocks.*.mlp.w3.weight` | L B^2 D^-3/2 | L B^2 D^-3/2 | L B^2 D^-3/2 | AGREE |
| `blocks.*.mlp.w2.weight` | L^-1 B^2 D^-3/2 | L^-1 B^2 D^-3/2 | L^-1 B^2 D^-3/2 | AGREE |
| `norm.weight` | n B^2 D^-3/2 | n B^2 D^-3/2 | n B^2 D^-3/2 | AGREE |
| `out.weight` | n^-1 B^2 D^-3/2 | n^-1 B^2 D^-3/2 | n^-1 B^2 D^-3/2 | AGREE |

### Table 1 (heavy-ball SGD): ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.attn_norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wq.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wk.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wv.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mixer.wo.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp_norm.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w1.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w3.weight` | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.w2.weight` | N/A | N/A | N/A | AGREE |
| `norm.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 1 (heavy-ball SGD): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 B^-1 D^1/2 | n^-1 B^-1 D^1/2 | n^-1 B^-1 D^1/2 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 B^-1 D^1/2 | n^-1 L^-1 B^-1 D^1/2 | n^-1 L^-1 B^-1 D^1/2 | AGREE |
| `blocks.*.mixer.wq.weight` | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | L B^-1 D^1/2 | L B^-1 D^1/2 | L B^-1 D^1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 B^-1 D^1/2 | n^-1 L^-1 B^-1 D^1/2 | n^-1 L^-1 B^-1 D^1/2 | AGREE |
| `blocks.*.mlp.w1.weight` | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | L^-1 B^-1 D^1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | L B^-1 D^1/2 | L B^-1 D^1/2 | L B^-1 D^1/2 | AGREE |
| `norm.weight` | n^-1 B^-1 D^1/2 | n^-1 B^-1 D^1/2 | n^-1 B^-1 D^1/2 | AGREE |
| `out.weight` | n B^-1 D^1/2 | n B^-1 D^1/2 | n B^-1 D^1/2 | AGREE |

### Table 1 (heavy-ball SGD): 1-β1 (heavy-ball β)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |

### Table 1 (heavy-ball SGD): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.attn_norm.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.mixer.wq.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.mixer.wk.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.mixer.wv.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.mixer.wo.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.mlp_norm.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.mlp.w1.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.mlp.w3.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `blocks.*.mlp.w2.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `norm.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
| `out.weight` | B D^-1 (printed; no such coefficient) | N/A | N/A | n/c |
