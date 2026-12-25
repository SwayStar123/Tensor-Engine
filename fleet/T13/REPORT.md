# F200-T13 — cotangent fourth-moment calculus

**Verdict: DONE (init derived; training reduced to a sharper premise).** Master bbf02df. No engine, test or doc edits.
Check: `python fleet/T13/check_cotangent_m4.py` (numpy, ~25 s, seed 0): 45 lines, all pass, 5 negative controls.
Nothing here is formalised or refereed; the equalities are hand derivations checked by Monte Carlo only.

## Premises addressed (code location)

- `assumptions._FLOOR_GRADIENT` → `floor_attained("gradient", op)` (`tensor_engine/assumptions.py:2262-2285`, raised
  from `primitives/base.py:2600`): "E[(|u_perp|² + ρ²|u_par|²)/(m + eps)] is of the order E|u|²/(E m + eps)", at init
  and (its `remainder`) in training.
- `assumptions.ROW_QUOTIENT_MOMENTS` (`:1493`, read by `claims/monomial.py:102`): E[(m/E m)²] bounded.
- Forward analogue being mirrored: the AbsInt init certificate (e; lo, hi, N0) with law m4
  (`claims/obligations.py:24`, `formal/TensorEngine/AbsInt/`). A cotangent certificate would sit beside it.

## State

Cotangent g, rows of n entries, s = ms(row). Certificate (lo, hi, q; κ, ε₄): lo ≤ q = E s ≤ hi; row kurtosis
κ = E s²/q²; entry kurtosis ε₄ = E mean_j g_j⁴/q² (κ ≤ ε₄, Jensen). The row moment alone does not close: the
activation rule reads ε₄ (same lesson as findings 2026-11-05 for the forward m4).

## Rules at init

Hypothesis per rule in brackets. "=" is exact in expectation, "≤" holds under any joint law.

| backward | q | κ | ε₄ |
|---|---|---|---|
| linear g W, W m×n, var σ², entry kurtosis k_w [W independent of g] | σ² m q | κ(1 + (2 + (k_w−3)r)/n), r ∈ [0,1]; Gaussian: κ(1 + 2/n) | (3 + (k_w−3)r) κ ≤ max(3,k_w) κ |
| activation φ'(x) ⊙ g, a₂ = Eφ'², k_d = Eφ'⁴/a₂² [φ'(x_j) i.i.d., independent of g] | a₂ q | κ + (k_d−1) ε₄/n | k_d ε₄ |
| any law, \|φ'\| ≤ ℓ | ≤ ℓ² q | Q = E s² ≤ ℓ⁴ Q (no lower) | m4 ≤ ℓ⁴ m4 |
| norm (u_perp + ρ u_par)/D [any joint law of (u, m)] | q_perp/(κ_perp (E m+eps)) ≤ q ≤ √(κ_u J) q_u/(E m+eps) | ≤ J∞² κ_u κ_perp²/share² | same constant |
| softmax p(g − ⟨p,g⟩) [c'/K ≤ p ≤ c/K, sure] | c'² q_centred/K² ≤ q ≤ 2c²(1+c) q/K² | ≤ (2c²(1+c)/(c'² share))² κ | same constant |
| residual a + b [any law] | upper √q ≤ √q_a + √q_b | Q^¼ ≤ Q_a^¼ + Q_b^¼ | m4^¼ likewise |
| residual g + β g W [W fresh, zero mean, Gaussian] | (1 + β²) q | κ(1 + (4β² + 2β⁴)/(n(1+β²)²)) | — |

Norm row: J = E[((E m+eps)/(m+eps))²], J∞ its sup-version, share = q_perp/q_u (ρ-weighted on the floor-bound branch),
κ_perp the tangential part's row kurtosis. Lower bound: Cauchy–Schwarz (E√X)² ≤ E[X/Y] E Y and Hölder
(E√X)² ≥ (E X)³/E X². Upper: Cauchy–Schwarz. Softmax share = centred part of g (the all-ones direction is the op's
null space).

Consequences (checked):
- ReLU layer = linear then mask: κ(1 + 5/n) per layer; a real ReLU MLP's backprop (shared forward/backward weights,
  n = 32, L = 6) matches (1 + 5/n)^L within 1% (band 6%). Measured there, not proved without the independence hypotheses.
- Plain depth-L chain: κ = κ₀ Π(1 + c/n_l), bounded iff Σ 1/n_l is: **fails for depth ≳ width**.
- Residual stream with β = L^-α, α ≥ ½: κ ≤ κ₀ e^{4/n} at every depth. The engine's α ∈ [½, 1] is exactly the
  range where the cotangent kurtosis is depth-uniform.

## Premise discharged / sharpened

`floored divisor gradient at its mean moment at init` is **not** a joint-law premise on (u, m). It follows, two-sided,
from three marginal facts:
1. cotangent row kurtosis κ_u, κ_perp bounded — derived by the table from the loss cotangent's (κ, ε₄);
2. J bounded (upper side only) — free on the floor-bound branch (J ≤ (1 + E m/eps)²); on the eps-free branch it is an
   inverse second moment of m (Gaussian row: n²/((n−2)(n−4)), needs n > 4) — this is the sharp form of
   `ROW_QUOTIENT_MOMENTS`, whose E[(m/E m)²] bound is the wrong tail (it bounds large m, the gradient needs small m);
3. tangential share bounded below (lower side, eps-free branch only) — remains stated (a radial cotangent defeats it,
   as the premise text already says).
The premise's own counterexample m = N^a Z² is exactly J → ∞ (control: q/read = 3.4, 11.7, 38.6, 124 at N = 10..10⁴).

## Training: not derivable; sharper premise

The linear and activation equalities need the weight / mask independent of the cotangent, false after one step.
Control: every row of g has ms = 1 (κ = 1) but rows aligned with the top or bottom singular vector of a square W give
κ_in ≈ 1/p (measured 10.3, 92.4 at p = 0.1, 0.01). So "bounded cotangent kurtosis" does not propagate by itself.
What does hold under any dependence: sure operator bounds, s_min² (m/n) s ≤ s_in ≤ s_max² (m/n) s, hence
κ_in ≤ (s_max/s_min)⁴ κ_out. Sharper training premise, replacing the kurtosis one:

> **Trained-weight conditioning.** On each linear backward the trained weight W₀ + U has s_max/s_min ≤ C on the
> cotangent's span, uniformly in width.

It is derivable only for strictly contracting backwards (fan_out/fan_in ≤ γ < 1: s_min ≥ σ√n(1 − √γ) − ‖U‖_op, with a
declared operator-norm bound on U; `UpdateDecl` declares entry moments only, which give Frobenius, not operator, norm).
Square or expanding backwards keep it stated. Activation in training: upper only (|φ'| ≤ ℓ); the lower side is the
existing `act_backward_lower` premise. Norm and softmax rows already hold under any law, so they carry over unchanged.

## Claim statement (proposed, unformalised)

`cotangent_m4_linear`: W ∈ R^{m×n} with i.i.d. centred entries, variance σ², fourth moment k_w σ⁴, independent of
g ∈ R^m with E|g|⁴ < ∞. Then E ms(gW) = σ² E|g|² and
E ms(gW)² = σ⁴ E[|g|⁴ (1 + 2/n) + (k_w − 3) Σ_i g_i⁴ / n].
`floor_gradient_two_sided`: for X ≥ 0, Y > 0 with finite moments, (E X)³/(E X² · E Y) ≤ E[X/Y] ≤ √(E X² · E Y⁻²).

## Limits of the check

Rows use a fresh weight per row (the per-row law is what the expectations read; one shared draw's concentration over
rows is not tested). Softmax κ bound is width-uniform but loose (constant ~3·10⁵ at logits in ±½ vs measured ~2).
Deep-chain controls are heavy-tailed: L kept ≤ 16, bands 12%.
