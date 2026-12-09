I need the Tensor Programs master theorem for programs with scalar moments whose nonlinearities are only
parameter-controlled (possibly discontinuous in the inputs, e.g. step(θx), or normalisations dividing by a moment with
a positive limit), under rank stability, with external random parameters. A Lean formalisation has the jointly
pseudo-Lipschitz case under rank stability, and Lipschitz-stable or mean-square-stable cases for degree-1 tests. It
will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit
hypotheses and constants. Write proofs at a level that can be formalised (explicit constants, named lemmas). If the
target is false, give an explicit counterexample program with a complete verification and the strongest true
replacement.

### End goal (quoted)
- TP III `thm:PCNetsorT+MasterTheorem` [A:144-159]: rank stability and φ^u(−;−) parameter-controlled at Θ̊^u for all
  vectors and scalars u; "Then for any random vector Θ ∈ ℝ^l with Θ →a.s. Θ̊ and any ψ(−;−) parameter-controlled at
  Θ̊: (1/n) Σ_α ψ(g¹_α..g^k_α; Θ) →a.s. E ψ(Z^{g¹}..Z^{g^k}; Θ̊) for any G-vars g¹..g^k; and any scalar θ →a.s. θ̊."
- TP I `thm:Netsor+MasterTheorem` [L:2464] and `thm:selfParamNetsorplusMasterTheorem` [L:2649]: the same without
  transposes, with TP I's controlled growth in place of polynomial growth.
- Parameter-controlled at Θ̊ (TP III `defn:parameterControlled` [A:119]): φ(−; Θ̊) polynomially bounded, and there are
  a polynomially bounded φ̄ and f : ℝ^l → [0, ∞] with f(Θ̊) = 0, f continuous at Θ̊, and |φ(x; Θ) − φ(x; Θ̊)| ≤
  f(Θ) φ̄(x) for all x, Θ.
- Rank stability (`assm:asRankStab` [A:103]): for any matrix W and any collection 𝓗 of vectors h such that Wh appears
  in the program, rank 𝓗 = rank{Z^h : h ∈ 𝓗} almost surely for sufficiently large n.

### Setting
- Width n; M independent n×n matrices, iid N(0, 1) entries. Program: g^k = n^{-1/2} W_{mat(k)} x̃^k or
  n^{-1/2} W_{mat(k)}ᵀ x̃^k; moments m_b = (1/n) Σ_i ψ_b(g^{<b}_i; Θ_b); inputs x̃^k_i = σ_k φ_k(g^{<k}_i; Θ_k), where
  Θ_k collects earlier moments and external random parameters converging a.s. (each input is written directly as a
  function of G-vars, Yang's φ^• form, so no composition of parameter-controlled maps is needed).
- Limit Z: X^k = σ_k φ_k(Z^{<k}; Θ̊_k), m̊_b = E ψ_b(Z^{<b}; Θ̊_b), Z^k = Ẑ^k + Ż^k; Ẑ centred Gaussian with
  Cov(Ẑ^j, Ẑ^k) = E[X^j X^k] within a class (matrix, orientation), independent across classes; Ż^k the element of
  span{X^t : t < k, opposite class} with E[X^t Ż^k] = E[Ẑ^t X^k].
- Pivot form of rank stability used in Lean: every use of a reused matrix whose limit Gram–Schmidt pivot (within its
  class) is 0 has a zero empirical pivot, with Σ_n P(empirical pivot ≠ 0) < ∞ (a.s. form) or → 0 (in-probability form).

### Take as given (proved; quote, do not re-derive)
- (Companion result, assume it.) The moment-free master theorem holds almost surely for measurable polynomially
  bounded φ, ψ, with transposes (or its stated replacement, if a discontinuity at an atom of Z breaks it).
- Jointly pseudo-Lipschitz φ, ψ (in parameters and inputs) under the summable pivot form of rank stability: every PL
  average and every moment converges completely (summable bad events), hence a.s. under every coupling; under the
  in-probability form, in probability.
- No rank hypothesis, degree-1 tests: mean-square-stable inputs (Lipschitz rows, moment-continuous coefficients, products
  with a bounded stable factor) in probability; Lipschitz-stable inputs at the limit moments with P(bad) ≤ C/n².
- Piecewise programs (PL maps and unit steps of expressions, no atom of the limit at any kink) under the in-probability
  rank condition: in probability.
- Exact resampling and the row-map identity: resampled rows G_i = F(θ̂_n, e_i), limit F(θ*, ξ), θ̂_n the empirical
  parameters (pivots, Cholesky and projection coefficients, moments), θ̂_n → θ* under the rank condition.
- Necessity (TP I/III remarks): ψ(x; θ) = 1(θx ≠ 0) at θ̊ = 0 is not parameter-controlled and fails (θ = 1/n gives
  average 1, limit 0); without rank stability, h² = e^{-n} g², ψ = 1 off {y = 0} fails.

### Target
Prove TP III's parameter-controlled NETSOR⊤⁺ master theorem a.s. (complete convergence preferred) under rank stability
(Yang's form or the summable pivot form; state which), with external Θ → Θ̊ a.s. in the tests and inputs, and the
moments converging. Or a counterexample within the stated hypotheses and the strongest true replacement. Then the TP I
controlled-growth version without transposes.
