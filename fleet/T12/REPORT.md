# F200-T12: the training-time half of the row-moment calculus

`F200-T12 | DONE | floor survives training iff the cumulative update budget R = Σ r_t stays below √(π·lo); a per-step O(1) relative size alone does not give it`

Base: master bbf02df. Check: `python fleet/T12/check_row_moment_training.py` (numpy only, ~10 s, exit 0).
No engine, test or doc file was touched. Nothing here is Lean-checked or independently refereed.

## Setting

Rows x (a sample's vector of n entries), row moment m = |x|²/n, row law E. Init state: a share π of rows has
m ≥ lo·E m; hi = E m; q = E m²/(E m)². Training: x_T = x_0 + Σ_t δ_t, d_t the row moment of δ_t,
r_t = √(E d_t / E m_0), R = Σ_t r_t, k_t = E d_t²/(E d_t)², S = Σ_t √d_t (per row).

## Derivation

| | statement | status |
|---|---|---|
| T1 | per row, \|√m_T − √m_0\| ≤ S | exact (triangle inequality: √m is a norm) |
| T2 | (1−R)² ≤ E m_T / E m_0 ≤ (1+R)², i.e. √hi_T ∈ √hi_0·[1−R, 1+R] | exact (Minkowski in L², ‖S‖₂ ≤ R√E m_0) |
| T3 | q_T^¼ ≤ (q_0^¼ + Σ_t k_t^¼ r_t)/(1−R), R < 1 | exact (Minkowski in L⁴ on √m, T2 for the denominator) |
| T4 | for κ ∈ (0,1): share{m_T ≥ (1−κ)² lo E m_0} ≥ π − R²/(κ² lo) | exact (T1 + Markov on S²: P(S² > κ² lo E m_0) ≤ R²/(κ² lo)) |
| T5 | if ⟨x_0, D⟩ ≥ −c\|x_0\|\|D\| per row (D = Σδ_t): m_T ≥ (1−c)(m_0 + \|D\|²/n) | exact given the separation; the separation is stated |
| T6 | a row-uniform rescale (weight decay's (1−ηλ)^T, a gain) leaves lo, π, q unchanged, hi × the factor² | exact (degree-2 homogeneity) |
| T7 | q alone gives a floor: share{m ≥ θ E m} ≥ (1−θ)²/q (Paley–Zygmund) | exact; links T3 to the floor |

Relative to the trained mean, T4 with T2 gives lo_T = (1−κ)² lo/(1+R)², π_T = π − R²/(κ² lo).

**When the floor survives.**
1. R → 0 along the scaling axis (the change's exponent strictly below the tensor's): (lo, hi, q) → init values,
   π_T → π. Exact; this is an exponent comparison the engine already makes (onset.py's N1, "change strictly below").
2. R = Θ(1) (maximal update): survives iff R² < π·lo up to κ, a condition on O(1) base constants the theory leaves
   open. So it is **stated**, but as one scalar budget in place of a per-row premise on every step.
3. Separation (T5, the row-wise form of `SUM_SEPARATION`; c = 0 is the init calculus's "orthogonal sums additive",
   e.g. a tangent step on a sphere): survives at any R, lo_T ≥ (1−c) lo/(1+R)². Stated premise, exact consequence.
4. Row-uniform shrink (T6): always.

**When it does not.** "Relative size O(1) per step over T steps" is not a budget: steps of size ρ relative to the
*current* row, coherent against it, give m_T = (1−ρ)^{2T} m_0. The budget is the sum R, so T coherent steps need
r_t = O(1/T). The init rule "orthogonal sums additive" (S² = Σ d_t) is false in training without T5.

Model-level caveats: E is one fixed row law (the training rows); unseen inputs need the same bounds under their
law. k_t bounded is a hypothesis of T3 (stated), not derived. T4 is worst-case, so loose (measured share 0.98 vs
bound 0.62 at R = 0.10).

## Numerical check

Tiny net: 2048 rows, fan-in 32, width 256, h = xWᵀ through a floored row normaliser, ReLU, linear readout;
100 steps; 3 seeds; SGD and sign descent. lo = 0.25, κ = 0.5.

- Clean (R ≈ 0.10 SGD, 0.02 sign): T1–T5 hold on all 6 runs and bind: π_T = 0.62–0.64 (SGD), 0.78 (sign) against
  π_0 ≈ 0.79; q_T ≤ 6.5–7.6 (SGD), 3.3–3.6 (sign) against measured q ≈ 2.8–3.0.
- Negative control (hypothesis fails): gradient descent on mean m at 5% of the current rows per step. R = 1.02,
  E m_T/E m_0 = 0.0000, floor share 0.0000. The guard π_T ≤ 0 refuses it on all 3 seeds.
- Plant (wrong rule): S² = Σ d_t in T1 on the same run is violated by +4.5 to +5.4 on all 3 seeds.

The bounds are theorems, so the clean runs test the implementation and non-vacuity, not the mathematics.

## Claim statement (proposed)

`row_moment_training`: for rows x_0 and changes δ_1..δ_T in L⁴ of a row law with E m_0 > 0 and R < 1, T1–T4 hold;
with row separation c < 1, T5. Rests: none for T1–T4; `SUM_SEPARATION` (row-wise) for T5. Elementary
(triangle, Minkowski, Markov): suited to Lean over a finite row law, next to `Proofs/Core/InitMoment.lean`.

## Code location and premises

- State transition: beside the init row calculus (`measurable.Rows`, `Proofs/Core/InitMoment.lean`'s `Level`), as
  one more transport step `(lo, π, hi, q), (R, Σk_t^¼ r_t) ↦ (lo_T, π_T, hi_T, q_T)`.
- Consumer: `primitives/base.py::floor_premises` (line ~2600) returns `init.remainder` stated unconditionally;
  `onset.py:1405` appends the same remainder.
- Discharges, case 1 (change exponent strictly below the forward's): `floor_attained("output", ·).remainder`
  ("floored divisor attenuation attained in training") becomes DERIVED from its init half; likewise the training
  half of `ROW_QUOTIENT_MOMENTS` (T3) and, with m_0 ≥ eps/(1−R)² margin, of `NORM_EPS_NEGLIGIBLE` and
  `floor_rows_above_eps`' "nothing past init is shown".
- Case 2 (maximal update): the remainder is replaced by the weaker scalar premise R² < π·lo, still stated.
- Not discharged: the gradient side (`_FLOOR_GRADIENT`) needs the joint law of (u, m); T1 bounds m only.
