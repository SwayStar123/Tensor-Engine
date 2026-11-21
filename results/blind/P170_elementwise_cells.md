# P170 (elementwise-operation probe networks): canonical cell comparison

Three answers, R1, R2 and R3, for four independent networks (`ProbeAct`, `ProbeMul`, `ProbeAdd`, `ProbeLerp`). Every value is
the scaling of a quantity relative to its tuned value at n = 256, written as a monomial in n (`1` = no scaling, `0` = zero init,
`const Θ(1)` = deterministic order-one init whose std is exactly 0, `N/A` = the quantity does not exist for that optimizer).
Rows are the `named_parameters()` names of each network, in `named_parameters()` order (`ProbeLerp` lists `w` first); no index
wildcards are used. 26 parameter rows per quantity (10 + 5 + 5 + 6) and 12 tagged tensors (5 + 3 + 1 + 3).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch or other multiplier, the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂, `m̂ / (√v̂ + ε)`. An ε tracking gradient entries of scale s scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball momentum and `N/A` for β2. `1` = fixed.
- **SGD ε:** `N/A` (none exists); every answer's "none / irrelevant / -" reads as `N/A`.
- **Table T:** exponents of n of the typical entry RMS of (a) the tagged tensor at init, (b) the loss gradient ∂ℓ/∂t at init,
  (c) its change per training step under that answer's Table 1 rules, written as monomials (exponent 0 → `1`).

## Conversion rules

### 1. No reparametrisation was needed

All three answers state that they use μ = 1 for every parameter and introduce no branch or residual multiplier; all three put
Adam's ε outside the root (added to √v̂), as the question does; all three use decoupled decay with ηλ the per-step shrink. So no
gauge map (multiplier on a matrix output), no ε-convention change and no shape factor was applied to any cell. In particular no
cell rests on a multiplier inside a nonlinearity or on a sum, and nothing was marked not convertible.

For reference only (not applied): a multiplier c on the output of a single matrix, with canonical matrix W = c W_B, leaves the
network function and so the whole trajectory, and every other parameter's gradients, unchanged. Then ∂L/∂W_B = c ∂L/∂W, so
Adam's moments satisfy m_B = c m, v_B = c² v and ΔW = c ΔW_B = −(c η_B) m̂ / (√v̂ + ε_B / c): η = c η_B, ε = ε_B / c; heavy-ball
SGD gives η = c² η_B; decay maps as ηλ = η_B λ_B; init σ = c σ_B. No answer needed it.

### 2. Equivalent notations unified

- Exponent e of n (written as a bare rational, e.g. `−1/2`, `+1`, `0`) → the monomial `n^e` (`0` → `1`).
- Init std exponent `0` on a random tensor (`tok.weight`, N(0, 1)) and an init printed `1` on that random tensor → `1`
  (order-one random entries). An init printed `1` on the scalar `w`, "exactly zero [std], value 1/2" and "det. 1/2" →
  `const Θ(1)` (deterministic init 1/2, std exactly 0).
- "Both Adam coefficients keep their stated values", "(0, 0)" and "β = 0.9, exponent 0" → `1` for every row.
- An answer's statement that the readout init must change to std ∝ n^-1 (e.g. "multiply the default draw by √(256/n)") is a value
  (init std `n^-1`), not a conversion; all three answers give it.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Table 2, `ProbeLerp`, `w`: learning rate η and weight decay λ (2 cells) | η `1`, λ `1` | η `1`, λ `1` | η `n^1/2` initially, `1` once its momentum is Θ(1); λ `n^-1/2` initially, `1` once its momentum is Θ(1) | Substantive: whether the scalar's SGD rate is set for its initial gradient or for its later one. All three describe the same two gradient scales for `w` (Θ(n^-1/2) at init, possibly Θ(1) once training aligns the readout with c(x) − a(x)). R1: a maximal loss-driven update of `w` from the first step would need η ∝ n^1/2 at first and η ∝ 1 later, incompatible with later stability at one fixed rate; it keeps the rate that is stable throughout, so the first gradient-driven move of `w` is only Θ(n^-1/2), and notes the later Θ(1) gradient is possible, not inevitable (branch symmetry at w = 1/2). R2: a step linear in the gradient is sized by the largest gradient it sees over training, taking the scalar's gradient at its largest order (Θ(1)), which it states as an assumption on the loss and data (an upper bound). R3: its table gives the two-phase value, plus a state-dependent rate η_w(t) = η_w,256 F_t(r), λ_w(t) = λ_w,256 / F_t(r) with F_t(r) = (m* + \|M_w,t\|) / (m* r^-1/2 + \|M_w,t\|); in prose it says that under a fixed-rate reading exponent 0 suits the Θ(1)-gradient phase, with a smaller loss-driven first step, and that a constant n^1/2 works only while the momentum stays Θ(n^-1/2). |

Every other cell agrees after notation unification: every init (including the readout's n^-1 std, below PyTorch's default
n^-1/2, in all three), every multiplier, every Table 1 learning rate, ε and weight decay (including `w`'s Adam ε n^-1/2, which all
three size at the scalar's initial gradient), every β, every Table 2 cell other than the two above, and every Table T cell.
R1 and R2 agree with each other on every cell.

Related, not a DIFF: for `w`'s Adam ε (all `n^-1/2`) all three note the same two gradient scales. R1: ε tracks the initial
gradient so the scalar gets a non-degenerate first update, and the damping becomes negligible once the gradient is Θ(1). R2: an ε
sized below the later gradient falls relative to it as n grows. R3: no fixed ε matches the second-moment RMS at both scales; the
tabled one matches the initial gradient and stays small enough for an order-one update later.

## AGREE counts

26 parameter rows per quantity in Tables 1 and 2 (`ProbeAct` 10, `ProbeMul` 5, `ProbeAdd` 5, `ProbeLerp` 6); 12 tags per
quantity in Table T (5 + 3 + 1 + 3).

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 (AdamW) | init std σ | 26 | 0 | 0 |
| Table 1 (AdamW) | forward multiplier μ | 26 | 0 | 0 |
| Table 1 (AdamW) | learning rate η | 26 | 0 | 0 |
| Table 1 (AdamW) | Adam ε (added to √v̂) | 26 | 0 | 0 |
| Table 1 (AdamW) | weight decay λ | 26 | 0 | 0 |
| Table 1 (AdamW) | 1-β1 | 26 | 0 | 0 |
| Table 1 (AdamW) | 1-β2 | 26 | 0 | 0 |
| Table 2 (heavy-ball SGD) | init std σ | 26 | 0 | 0 |
| Table 2 (heavy-ball SGD) | forward multiplier μ | 26 | 0 | 0 |
| Table 2 (heavy-ball SGD) | learning rate η | 25 | 1 | 0 |
| Table 2 (heavy-ball SGD) | ε | 26 | 0 | 0 |
| Table 2 (heavy-ball SGD) | weight decay λ | 25 | 1 | 0 |
| Table 2 (heavy-ball SGD) | 1-β (momentum) | 26 | 0 | 0 |
| Table 2 (heavy-ball SGD) | 1-β2 | 26 | 0 | 0 |
| Table T | (a) entry RMS at init | 12 | 0 | 0 |
| Table T | (b) loss-gradient entry RMS at init | 12 | 0 | 0 |
| Table T | (c) per-step change RMS (Table 1 rules) | 12 | 0 | 0 |

## Raw DIFF cells

| table | network | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| Table 2 (heavy-ball SGD) | ProbeLerp | `w` | learning rate η | 1 | 1 | n^1/2 initially; 1 once its momentum is Θ(1) |
| Table 2 (heavy-ball SGD) | ProbeLerp | `w` | weight decay λ | 1 | 1 | n^-1/2 initially; 1 once its momentum is Θ(1) |

## Full canonical cell tables

### Table 1 (AdamW), ProbeAct: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a_gelu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a_relu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a_tanh.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b_silu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b_gelu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b_relu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b_tanh.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (AdamW), ProbeAct: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | 1 | 1 | 1 | AGREE |
| `a_gelu.weight` | 1 | 1 | 1 | AGREE |
| `a_relu.weight` | 1 | 1 | 1 | AGREE |
| `a_tanh.weight` | 1 | 1 | 1 | AGREE |
| `b_silu.weight` | 1 | 1 | 1 | AGREE |
| `b_gelu.weight` | 1 | 1 | 1 | AGREE |
| `b_relu.weight` | 1 | 1 | 1 | AGREE |
| `b_tanh.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeAct: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a_gelu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a_relu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a_tanh.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b_silu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b_gelu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b_relu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b_tanh.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (AdamW), ProbeAct: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a_silu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a_gelu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a_relu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a_tanh.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b_silu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b_gelu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b_relu.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b_tanh.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeAct: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | n | n | n | AGREE |
| `a_gelu.weight` | n | n | n | AGREE |
| `a_relu.weight` | n | n | n | AGREE |
| `a_tanh.weight` | n | n | n | AGREE |
| `b_silu.weight` | n | n | n | AGREE |
| `b_gelu.weight` | n | n | n | AGREE |
| `b_relu.weight` | n | n | n | AGREE |
| `b_tanh.weight` | n | n | n | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 1 (AdamW), ProbeAct: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | 1 | 1 | 1 | AGREE |
| `a_gelu.weight` | 1 | 1 | 1 | AGREE |
| `a_relu.weight` | 1 | 1 | 1 | AGREE |
| `a_tanh.weight` | 1 | 1 | 1 | AGREE |
| `b_silu.weight` | 1 | 1 | 1 | AGREE |
| `b_gelu.weight` | 1 | 1 | 1 | AGREE |
| `b_relu.weight` | 1 | 1 | 1 | AGREE |
| `b_tanh.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeAct: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | 1 | 1 | 1 | AGREE |
| `a_gelu.weight` | 1 | 1 | 1 | AGREE |
| `a_relu.weight` | 1 | 1 | 1 | AGREE |
| `a_tanh.weight` | 1 | 1 | 1 | AGREE |
| `b_silu.weight` | 1 | 1 | 1 | AGREE |
| `b_gelu.weight` | 1 | 1 | 1 | AGREE |
| `b_relu.weight` | 1 | 1 | 1 | AGREE |
| `b_tanh.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeMul: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (AdamW), ProbeMul: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeMul: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (AdamW), ProbeMul: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeMul: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n | n | n | AGREE |
| `c.weight` | n | n | n | AGREE |
| `b.weight` | n | n | n | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 1 (AdamW), ProbeMul: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeMul: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeAdd: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (AdamW), ProbeAdd: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeAdd: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (AdamW), ProbeAdd: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeAdd: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n | n | n | AGREE |
| `c.weight` | n | n | n | AGREE |
| `b.weight` | n | n | n | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 1 (AdamW), ProbeAdd: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeAdd: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeLerp: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (AdamW), ProbeLerp: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeLerp: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (AdamW), ProbeLerp: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `c.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeLerp: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n | n | n | AGREE |
| `c.weight` | n | n | n | AGREE |
| `b.weight` | n | n | n | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 1 (AdamW), ProbeLerp: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (AdamW), ProbeLerp: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAct: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a_gelu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a_relu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a_tanh.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b_silu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b_gelu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b_relu.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b_tanh.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAct: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | 1 | 1 | 1 | AGREE |
| `a_gelu.weight` | 1 | 1 | 1 | AGREE |
| `a_relu.weight` | 1 | 1 | 1 | AGREE |
| `a_tanh.weight` | 1 | 1 | 1 | AGREE |
| `b_silu.weight` | 1 | 1 | 1 | AGREE |
| `b_gelu.weight` | 1 | 1 | 1 | AGREE |
| `b_relu.weight` | 1 | 1 | 1 | AGREE |
| `b_tanh.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAct: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n | n | n | AGREE |
| `a_silu.weight` | 1 | 1 | 1 | AGREE |
| `a_gelu.weight` | 1 | 1 | 1 | AGREE |
| `a_relu.weight` | 1 | 1 | 1 | AGREE |
| `a_tanh.weight` | 1 | 1 | 1 | AGREE |
| `b_silu.weight` | 1 | 1 | 1 | AGREE |
| `b_gelu.weight` | 1 | 1 | 1 | AGREE |
| `b_relu.weight` | 1 | 1 | 1 | AGREE |
| `b_tanh.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAct: ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a_silu.weight` | N/A | N/A | N/A | AGREE |
| `a_gelu.weight` | N/A | N/A | N/A | AGREE |
| `a_relu.weight` | N/A | N/A | N/A | AGREE |
| `a_tanh.weight` | N/A | N/A | N/A | AGREE |
| `b_silu.weight` | N/A | N/A | N/A | AGREE |
| `b_gelu.weight` | N/A | N/A | N/A | AGREE |
| `b_relu.weight` | N/A | N/A | N/A | AGREE |
| `b_tanh.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 2 (heavy-ball SGD), ProbeAct: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a_silu.weight` | 1 | 1 | 1 | AGREE |
| `a_gelu.weight` | 1 | 1 | 1 | AGREE |
| `a_relu.weight` | 1 | 1 | 1 | AGREE |
| `a_tanh.weight` | 1 | 1 | 1 | AGREE |
| `b_silu.weight` | 1 | 1 | 1 | AGREE |
| `b_gelu.weight` | 1 | 1 | 1 | AGREE |
| `b_relu.weight` | 1 | 1 | 1 | AGREE |
| `b_tanh.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 2 (heavy-ball SGD), ProbeAct: 1-β (momentum)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a_silu.weight` | 1 | 1 | 1 | AGREE |
| `a_gelu.weight` | 1 | 1 | 1 | AGREE |
| `a_relu.weight` | 1 | 1 | 1 | AGREE |
| `a_tanh.weight` | 1 | 1 | 1 | AGREE |
| `b_silu.weight` | 1 | 1 | 1 | AGREE |
| `b_gelu.weight` | 1 | 1 | 1 | AGREE |
| `b_relu.weight` | 1 | 1 | 1 | AGREE |
| `b_tanh.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAct: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a_silu.weight` | N/A | N/A | N/A | AGREE |
| `a_gelu.weight` | N/A | N/A | N/A | AGREE |
| `a_relu.weight` | N/A | N/A | N/A | AGREE |
| `a_tanh.weight` | N/A | N/A | N/A | AGREE |
| `b_silu.weight` | N/A | N/A | N/A | AGREE |
| `b_gelu.weight` | N/A | N/A | N/A | AGREE |
| `b_relu.weight` | N/A | N/A | N/A | AGREE |
| `b_tanh.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 2 (heavy-ball SGD), ProbeMul: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeMul: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeMul: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n | n | n | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeMul: ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `c.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 2 (heavy-ball SGD), ProbeMul: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 2 (heavy-ball SGD), ProbeMul: 1-β (momentum)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeMul: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `c.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 2 (heavy-ball SGD), ProbeAdd: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAdd: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAdd: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n | n | n | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAdd: ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `c.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 2 (heavy-ball SGD), ProbeAdd: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 2 (heavy-ball SGD), ProbeAdd: 1-β (momentum)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeAdd: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `c.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 2 (heavy-ball SGD), ProbeLerp: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `c.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeLerp: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeLerp: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | n^1/2 initially; 1 once its momentum is Θ(1) | DIFF |
| `tok.weight` | n | n | n | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeLerp: ε

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | N/A | N/A | N/A | AGREE |
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `c.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table 2 (heavy-ball SGD), ProbeLerp: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | n^-1/2 initially; 1 once its momentum is Θ(1) | DIFF |
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 2 (heavy-ball SGD), ProbeLerp: 1-β (momentum)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `a.weight` | 1 | 1 | 1 | AGREE |
| `c.weight` | 1 | 1 | 1 | AGREE |
| `b.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (heavy-ball SGD), ProbeLerp: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `w` | N/A | N/A | N/A | AGREE |
| `tok.weight` | N/A | N/A | N/A | AGREE |
| `a.weight` | N/A | N/A | N/A | AGREE |
| `c.weight` | N/A | N/A | N/A | AGREE |
| `b.weight` | N/A | N/A | N/A | AGREE |
| `out.weight` | N/A | N/A | N/A | AGREE |

### Table T, ProbeAct

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `F.silu(self.a_silu(x))` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t1] | `F.silu(self.a_silu(x))` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `F.silu(self.a_silu(x))` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
| [t2] | `F.gelu(self.a_gelu(x))` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t2] | `F.gelu(self.a_gelu(x))` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `F.gelu(self.a_gelu(x))` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
| [t3] | `F.relu(self.a_relu(x))` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t3] | `F.relu(self.a_relu(x))` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `F.relu(self.a_relu(x))` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
| [t4] | `torch.tanh(self.a_tanh(x))` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t4] | `torch.tanh(self.a_tanh(x))` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] | `torch.tanh(self.a_tanh(x))` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
| [t5] | `y = b_silu(y_silu) + b_gelu(y_gelu) + b_relu(y_relu) + b_tanh(y_tanh)` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t5] | `y = b_silu(y_silu) + b_gelu(y_gelu) + b_relu(y_relu) + b_tanh(y_tanh)` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t5] | `y = b_silu(y_silu) + b_gelu(y_gelu) + b_relu(y_relu) + b_tanh(y_tanh)` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |

### Table T, ProbeMul

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `g = self.a(x)` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t1] | `g = self.a(x)` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `g = self.a(x)` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
| [t2] | `u = self.c(x)` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t2] | `u = self.c(x)` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `u = self.c(x)` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
| [t3] | `p = g * u` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t3] | `p = g * u` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `p = g * u` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |

### Table T, ProbeAdd

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `s = self.a(x) + self.c(x)` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t1] | `s = self.a(x) + self.c(x)` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `s = self.a(x) + self.c(x)` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |

### Table T, ProbeLerp

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `u = self.a(x)` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t1] | `u = self.a(x)` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `u = self.a(x)` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
| [t2] | `v = self.c(x)` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t2] | `v = self.c(x)` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `v = self.c(x)` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
| [t3] | `m = torch.lerp(u, v, self.w)` | (a) entry RMS at init | 1 | 1 | 1 | AGREE |
| [t3] | `m = torch.lerp(u, v, self.w)` | (b) loss-gradient entry RMS at init | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `m = torch.lerp(u, v, self.w)` | (c) per-step change RMS (Table 1 rules) | 1 | 1 | 1 | AGREE |
