# P180 w4 (Llama, relative-step optimizers): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (Llama-style decoder, scaled in n and L, reference n = 256, L = 1;
Table 1 = LAMB on every parameter, Table 2 = LARS on every parameter). Every value is the scaling of a quantity relative
to its tuned base value, written as a monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` =
deterministic constant init of order one, whose std is exactly 0, `N/A` = the quantity does not exist for that update).
Rows are the model's `named_parameters()`; `blocks.*` stands for every block index (no answer distinguishes an index).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **ε (LAMB):** the question's convention, added to √v̂: Q = m̂ / (√v̂ + ε). If a parameter's gradient entries have scale s,
  an ε tracking it scales as s. All three answers use this convention; no ε convention conversion was needed.
- **Weight decay:** decoupled and applied first, `W ← (1 − ηλ) W`, then RMS(W) is read and `W ← W − η U`. All three answers
  report λ in this convention; no λ convention conversion was needed.
- **Learning rate:** η multiplies exactly the question's U (LAMB: RMS(W)·Q/RMS(Q); LARS: RMS(W)·M/RMS(M)), so η is a
  relative step size. No answer used another shape factor.
- **β:** 1 − β1 and 1 − β2 exponents for LAMB, 1 − β for the LARS heavy-ball coefficient; `1` = fixed. LARS has no ε and no
  second coefficient (`N/A`).
- **Update assignment:** the question puts every parameter on LAMB (Table 1) and on LARS (Table 2). All three answers used
  that assignment on every row (the "update" quantity below); no scope deviation.

## Conversion rules

### 1. Residual-branch multiplier on a branch exit (used by two answers: R1 and R2)

R1 and R2 both multiply the output of `self.mixer(...)` and of `self.mlp(...)` by c = 1/L immediately before each residual
addition, with μ = 1 on every parameter. `Attention.forward` returns `self.wo(·)` and `SwiGLU.forward` returns `self.w2(·)`,
both bias-free `nn.Linear`, so each multiplier sits on the output of a single matrix: x + c·W'_o y = x + (c W'_o) y.
Write the stored matrix in that gauge as W' with hyperparameters (σ', η', ε', λ'), and define the canonical matrix
W = c W'. The network function is identical: f_src(θ, W') = f_canonical(θ, c W') for all other parameters θ.

- **Gradients.** ∂ℓ/∂W' = c ∂ℓ/∂W, so G = G'/c at every step.
- **LAMB.** m̂ = m̂'/c and √v̂ = √v̂'/c exactly (m is linear and v quadratic in the gradient, c > 0; bias correction is a scalar
  common to both), so Q = m̂ / (√v̂ + ε) equals Q' = m̂' / (√v̂' + ε') exactly iff **ε = ε'/c = L ε'**. Decay first:
  (1 − η'λ') W' times c is (1 − η'λ') W. Then RMS(W) = c RMS(W'), RMS(Q) = RMS(Q'), so U = c U' and
  c (W' − η' U') = W − η' U: **η = η', λ = λ'** (the trust ratio makes the step relative, so the learning rate carries no
  factor of c, unlike an absolute-step optimizer).
- **LARS.** M = M'/c (linear recursion in G), so M/RMS(M) = M'/RMS(M'), U = c U', and again **η = η', λ = λ'**; no ε.
- **Init.** **σ = c σ' = L^-1 σ'**.
- **β.** Unchanged (the moment recursions are linear in G or G², so the scale c factors out).
- **Everything else.** The function, and therefore the whole trajectory, is identical, so every other parameter's gradient
  and optimizer state are identical in the two gauges at every step; their σ, η, ε, λ and β carry over unchanged. In
  particular the pre-norm gains and the branch-interior matrices (wq, wk, wv, w1, w3), whose gradients carry the branch's
  L^-1 in either gauge (in the canonical gauge it is carried by the L^-1-scaled exit matrix), keep their ε (n^-1 L^-1).
- **Exactness.** The map is exact through training, not only at init, for LAMB with ε added to √v̂ (with ε rescaled as
  above), for LARS, for decoupled decay applied first, and for any betas. A numerical check of a two-matrix model with
  the multiplier on one matrix's output (c = 1/3, 20 steps, nonzero ε and λ) reproduces both trajectories to 4e-16 for LAMB
  and LARS. At the reference point L = 1, c = 1, so the base values are untouched.

Applied to R1's and R2's `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` (both tables): raw (σ n^-1/2, μ on the
branch L^-1, η n^-1/2, ε n^-1 L^-1, λ n^1/2) → canonical (**σ n^-1/2 L^-1, μ 1, η n^-1/2, ε n^-1, λ n^1/2**). No other row
of R1 or R2 changes. R3's table is already in the canonical gauge (μ = 1 everywhere, no branch multiplier); no
conversion was applied to it.

### 2. Equivalent notations unified

- Exponent pairs (a, b), meaning the reference value times (n/256)^a L^b, written as monomials n^a L^b (`(0,0)` → `1`).
- Gains initialised to ones ("ones", "Ones", or an init scale `1` reported for a constant-init gain) → `const Θ(1)`.
  An init scale reported as `(0,0)` or `1` for `tok.weight` (random N(0, 1) entries, the source default) → `1`.
- "None", "-", "no ε" for LARS → `N/A`. "Fixed betas", "(0,0) for every row" → `1`.
- A row given for block 0 only, or grouped rows (several parameters sharing one line), expanded to the per-parameter rows.

No parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Weight decay λ of the seven block matrices `wq`, `wk`, `wv`, `wo`, `w1`, `w3`, `w2`, in both tables (14 cells) | n^1/2 | n^1/2 | n^-1/2 | Substantive: the n-scaling of the per-step shrink ηλ. With η ∝ n^-1/2 in all three, R1 and R2 keep ηλ fixed (n^0); R3's ηλ ∝ n^-1. R1's reason: the column preserves the tuned fractional shrinkage η0λ0, and the update criterion alone permits smaller decay, including zero. R2's reason: the column keeps 1 − ηλ fixed and positive, and maximality alone leaves decay underdetermined. R3 gives no reason tied to this column; its assumption list says a weight under a relative step keeps its init's scale while training (update no larger than init), and that because both the step and the decay act in proportion to the weight's norm, no radius is restoring. |
| 2 | Table 2, 1 − β2 (12 cells) | N/A | N/A | `1` printed | Extraction: LARS has one momentum coefficient only; one answer printed a no-scaling entry for a second coefficient that does not exist. Marked n/c, not counted as a disagreement. |

Every other cell (every init, multiplier, learning rate, LAMB ε, the λ of the embedding, gains and readout, and every β in
both tables) agrees after conversion. R1 and R2 agree with each other on every cell.

Prose qualifiers recorded, not DIFFs: R1 and R2 both state that stability and maximal update alone leave the LAMB ε (and the
decay) undetermined, and give the gradient-tracking ε in their tables; R1 adds that with a different raw scale of the
Q and K projections (which QK normalisation permits) the `wq` / `wk` ε becomes r_L / [n √(s_q² + ε_RMS)], possibly
non-monomial, while its table uses order-one raw projections. The tables are used.

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 (LAMB) | update | 12 | 0 | 0 |
| Table 1 (LAMB) | init std σ | 12 | 0 | 0 |
| Table 1 (LAMB) | forward multiplier μ | 12 | 0 | 0 |
| Table 1 (LAMB) | learning rate η | 12 | 0 | 0 |
| Table 1 (LAMB) | ε (added to √v̂) | 12 | 0 | 0 |
| Table 1 (LAMB) | weight decay λ | 5 | 7 | 0 |
| Table 1 (LAMB) | 1-β1 | 12 | 0 | 0 |
| Table 1 (LAMB) | 1-β2 | 12 | 0 | 0 |
| Table 2 (LARS) | update | 12 | 0 | 0 |
| Table 2 (LARS) | init std σ | 12 | 0 | 0 |
| Table 2 (LARS) | forward multiplier μ | 12 | 0 | 0 |
| Table 2 (LARS) | learning rate η | 12 | 0 | 0 |
| Table 2 (LARS) | ε | 12 | 0 | 0 |
| Table 2 (LARS) | weight decay λ | 5 | 7 | 0 |
| Table 2 (LARS) | 1-β (momentum) | 12 | 0 | 0 |
| Table 2 (LARS) | 1-β2 | 0 | 0 | 12 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| Table 1 (LAMB) | `blocks.*.mixer.wq.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 1 (LAMB) | `blocks.*.mixer.wk.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 1 (LAMB) | `blocks.*.mixer.wv.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 1 (LAMB) | `blocks.*.mixer.wo.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 1 (LAMB) | `blocks.*.mlp.w1.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 1 (LAMB) | `blocks.*.mlp.w3.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 1 (LAMB) | `blocks.*.mlp.w2.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 2 (LARS) | `blocks.*.mixer.wq.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 2 (LARS) | `blocks.*.mixer.wk.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 2 (LARS) | `blocks.*.mixer.wv.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 2 (LARS) | `blocks.*.mixer.wo.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 2 (LARS) | `blocks.*.mlp.w1.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 2 (LARS) | `blocks.*.mlp.w3.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |
| Table 2 (LARS) | `blocks.*.mlp.w2.weight` | weight decay λ | n^1/2 | n^1/2 | n^-1/2 |

## Full canonical cell tables

### Table 1 (LAMB): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.attn_norm.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.mixer.wq.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.mixer.wk.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.mixer.wv.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.mixer.wo.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.mlp_norm.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.mlp.w1.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.mlp.w3.weight` | LAMB | LAMB | LAMB | AGREE |
| `blocks.*.mlp.w2.weight` | LAMB | LAMB | LAMB | AGREE |
| `norm.weight` | LAMB | LAMB | LAMB | AGREE |
| `out.weight` | LAMB | LAMB | LAMB | AGREE |

### Table 1 (LAMB): init std σ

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

### Table 1 (LAMB): forward multiplier μ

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

### Table 1 (LAMB): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (LAMB): ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (LAMB): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mixer.wk.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mixer.wv.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mixer.wo.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mlp.w3.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mlp.w2.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (LAMB): 1-β1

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

### Table 1 (LAMB): 1-β2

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

### Table 2 (LARS): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.attn_norm.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.mixer.wq.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.mixer.wk.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.mixer.wv.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.mixer.wo.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.mlp_norm.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.mlp.w1.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.mlp.w3.weight` | LARS | LARS | LARS | AGREE |
| `blocks.*.mlp.w2.weight` | LARS | LARS | LARS | AGREE |
| `norm.weight` | LARS | LARS | LARS | AGREE |
| `out.weight` | LARS | LARS | LARS | AGREE |

### Table 2 (LARS): init std σ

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

### Table 2 (LARS): forward multiplier μ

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

### Table 2 (LARS): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (LARS): ε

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

### Table 2 (LARS): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mixer.wk.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mixer.wv.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mixer.wo.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mlp.w3.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `blocks.*.mlp.w2.weight` | n^1/2 | n^1/2 | n^-1/2 | DIFF |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (LARS): 1-β (momentum)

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

### Table 2 (LARS): 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.attn_norm.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.mixer.wq.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.mixer.wk.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.mixer.wv.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.mixer.wo.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.mlp_norm.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.mlp.w1.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.mlp.w3.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `blocks.*.mlp.w2.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `norm.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
| `out.weight` | N/A | N/A | 1 (printed; no such coefficient) | n/c |
