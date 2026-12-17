# P489: certified bivariate activation moments at Gaussian inputs with means and unequal variances

Goal: an enclosure algorithm, with complete proofs organised for Lean/Mathlib, for

  K_f(μ₁, σ₁, μ₂, σ₂, ρ) := E[f(X) f(Y)],  (X, Y) jointly Gaussian, E X = μ₁, E Y = μ₂, Var X = σ₁², Var Y = σ₂²,
  Corr(X, Y) = ρ ∈ [−1, 1], σ₁, σ₂ > 0,

and for the one-point moments E f(X), E f(X)², for f ∈ {relu, tanh, gelu (x Φ(x)), silu (x / (1 + e^(−x)))}.
The answer must give rational upper and lower bounds whose width goes to 0 as a precision parameter grows, using
only exact rational arithmetic on certified one-dimensional inputs (below). Nothing may be settled by simulation;
the numbers at the end are sanity targets, not evidence.

## Why (context, not part of the statement)

An init-moment evaluator propagates, per tensor, a mean and second moment per position and a position Gram.
Elementwise activations of a Gaussian pre-activation are read today only at mean zero and equal variance, through
Mehler's expansion h(ρ) = Σ_k a_k ρ^k with a_k = (E[f(σZ) He_k(Z)])² / k! ≥ 0. The existing certified checker
encloses such an h from interval values of a_k (k < n) and of the totals M_j = Σ_k k^(j) a_k (falling factorials),
using test polynomials and a geometric tail. With means and unequal variances the coefficients become
c_k = α_k β_k / k!, where α_k = E[f(μ₁ + σ₁Z) He_k(Z)] and β_k = E[f(μ₂ + σ₂Z) He_k(Z)]. These have no sign,
so the nonnegative-coefficient certificate no longer applies.

## Available certified inputs (you may assume these)

For each f above and rational μ and σ > 0, there are interval enclosures, of any requested width, of the
one-dimensional Gaussian integrals E[f(μ + σZ) p(Z)] for any polynomial p with rational coefficients. These come from
a verified quadrature with error bounds. They include E f(μ + σZ)², and the Hermite coefficients α_k for k ≤ n.

## Wanted

1. **The statement.** Write K_f = Σ_k α_k β_k ρ^k / k! (Mehler with means). State exactly when this series
   converges and when it equals K_f, including at |ρ| = 1.
2. **A tail bound.** Bound |Σ_{k ≥ n} α_k β_k ρ^k / k!| by quantities available from the certified inputs. A
   candidate is Cauchy–Schwarz with the Parseval remainders R_n(μ, σ) = E f(μ + σZ)² − Σ_{k<n} α_k²/k!. Prove it,
   or prove a sharper bound. Give the decay rate in n for each f; relu's kink gives the slowest decay.
3. **ρ near ±1.** At |ρ| = 1 the tail need not be small for finite n. Give either a different scheme or a proof that
   the bound still closes (e.g. via the Parseval identity at ρ = ±1, which is directly a one-dimensional integral
   when σ₁ = σ₂ and μ₁ = μ₂), and say which.
4. **Interval-valued arguments.** Extend the scheme to (μ, σ, ρ) given as rational intervals, since the evaluator's
   inputs are themselves enclosures.
5. **Formalisation.** List the lemmas, ordered for Lean/Mathlib, with the measure-theoretic facts they rest on
   (Hermite completeness in L²(γ), Mehler's formula for jointly Gaussian pairs, Cauchy–Schwarz on ℓ²). Say which
   already exist in Mathlib to your knowledge, and which need a proof.

What counts as an answer: the statements of items 1–4 with full proofs, plus the lemma list in item 5. Where a natural
statement is false, give a counterexample and the corrected statement.

## Sanity targets (30-digit quadrature, shown to 15 digits)

| f | μ₁, μ₂ | σ₁, σ₂ | ρ | E f(X) f(Y) |
|---|---|---|---|---|
| relu | 0.5, 0.5 | 1, 1 | 0.3 | 0.636102140618294 |
| relu | 0.5, −1 | 1, 2 | 0.7 | 0.632537905016959 |
| relu | 1, 0 | 0.5, 1.5 | −0.4 | 0.455605756616320 |
| tanh | 0.5, 0.5 | 1, 1 | 0.3 | 0.183711243723721 |
| tanh | 0.5, −1 | 1, 2 | 0.7 | 0.148012871408043 |
| tanh | 1, 0 | 0.5, 1.5 | −0.4 | −0.063701915468842 |
| gelu | 0.5, 0.5 | 1, 1 | 0.3 | 0.496689094690672 |
| gelu | 0.5, −1 | 1, 2 | 0.7 | 0.544255724539233 |
| gelu | 1, 0 | 0.5, 1.5 | −0.4 | 0.288034154507929 |
| silu | 0.5, 0.5 | 1, 1 | 0.3 | 0.390221590435282 |
| silu | 0.5, −1 | 1, 2 | 0.7 | 0.442871904922679 |
| silu | 1, 0 | 0.5, 1.5 | −0.4 | 0.175241785135972 |

For each row, report the n your tail bound needs for an enclosure of width 1e−6, and the enclosure itself.
