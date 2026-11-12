I need the variable-dimension Tensor Programs master theorem at irrational width ratios for programs whose
nonlinearities read scalar moments (RMSNorm / LayerNorm, possibly without ε) with pseudo-Lipschitz nonlinearities and
tests of any degree. A Lean formalisation has every degree without moments, degree 1 with moments, and every degree with
moments only at commensurate (rational) ratios; the missing piece is width-uniform moment bounds with moment feedback.
It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit
hypotheses and constants. Write proofs at a level that can be formalised (explicit constants, named lemmas). If the
target is false, give an explicit counterexample program with a complete verification and the strongest true
replacement.

### End goal (quoted)
TP III `thm:PLNetsorT+MasterTheoremVarDim` [A:366-379]: the pseudo-Lipschitz NETSOR⊤⁺ master theorem (rank stability,
every nonlinearity pseudo-Lipschitz; averages of test functions of the vectors of one dimension class converge a.s.
to E ψ(Z), scalars θ →a.s. θ̊) for programs with variable dimensions under `setup:netsortVarDim` [A:311]: W ∈ ℝ^{n×m}
with entries N(0, σ_W²/m), n, m → ∞ with n/m → ρ ∈ (0, ∞), Z per `defn:ZVarDim` [A:321]. This prompt asks the
in-probability form at real ratios; a.s. and ratio-free forms are a separate problem.

### Setting
- Dimension classes c ∈ C with dimensions n_c; width sequence n_c(m)/m → ρ_c > 0 (any reals). Matrices w with
  target(w), source(w) ∈ C and iid N(0, 1) entries, W_w ∈ ℝ^{n_target × n_source}. Instruction k: forward
  g^k = n_source^{-1/2} W x̃^k (x̃^k ∈ ℝ^{n_source}, g^k ∈ ℝ^{n_target}) or transposed g^k = n_source^{-1/2} Wᵀ x̃^k
  (both orientations keep the fan-in of the original matrix). Input class in(k), output class out(k).
- Moments μ_b = (1/n_{c_b}) Σ_i ψ_b(μ_{<b}; h_i) over class c_b; inputs x̃^k_i = σ_k φ_k(μ_{<k}; h_i), h_i the row
  i of the earlier G-vars of class in(k) (other entries 0). Initial vectors are constants (σ_0 φ_0 of the empty
  history).
- PL of degree p: |f(u) − f(v)| ≤ L(1 + ‖u‖ + ‖v‖)^p ‖u − v‖ (sup norms). Feedback classes: (F1) φ_k, ψ_b jointly PL
  in (moments, row) of any degree; (F2) the same only for moments in a neighbourhood of the limit α (e.g. RMSNorm
  without ε, u_j/√μ_b with α_b > 0).
- Limit Z_ρ, per class: X^k = σ_k φ_k(α_{<k}; Z history), Z^k = Ẑ^k + Ż^k; Ẑ centred Gaussian, independent across
  oriented matrix classes, Cov(Ẑ^j, Ẑ^k) = E[X^j X^k] for forward uses and (ρ_target/ρ_source) E[X^j X^k] for
  transposed uses; Ż^k the element of span{X^t : t < k, same matrix, opposite orientation} with E[X^t Ż^k] =
  (ρ_in(k)/ρ_out(k)) E[Ẑ^t X^k]. α_b is the limit of ψ_b(α_{<b}; ·) under the program frozen at α below b.
- Rank condition (R): every use of a reused matrix with zero limit pivot has zero empirical pivot with probability → 1
  (removing (R) is a separate square-matrix problem; not asked).
- Balanced profiles: n_c ∈ [ν, Rν] for all c.

### Take as given (proved; quote, do not re-derive)
- Moment-free, PL φ of any degree, any reuse and transposes: width-uniform moments: there are M(k, q) with
  E (1/n_c) Σ_i |h^k_i|^q ≤ M(k, q) at every balanced profile (Gaussian Poincaré on the operator-norm event for the
  program clipped at K, a clipping defect bounded by earlier moments, K = t^{1/(2a)}, layer cake).
- Moment-free, PL φ and tests of any degree, real ratios: class averages → E ψ(Z_ρ) in probability and in every L^r
  (clip at K, L¹ clipping error O(1/K) uniformly over balanced widths, law stability, ε/3).
- Law stability: ρ ↦ E ψ(Z_ρ) is continuous for PL programs and tests, singular covariances included.
- Feedback at real ratios, degree 1 and no rank hypothesis: inputs ℓ¹-Lipschitz in the history with constant
  L(1 + |μ|₁ + |μ′|₁) and in the moments with weight L(1 + |μ|₁ + |μ′|₁ + |v|₁), moment maps jointly PL of degree 1,
  degree-1 tests: class averages → E ψ(Z_ρ) of the program frozen at α, moments → α, in probability. Proof: executed
  and frozen programs on the same weights; on the operator event the gaps obey a causal recursion quadratic in the
  running gap, forced by the frozen moment fluctuations; a bootstrap closes it.
- Commensurate profiles (n_c = m·s_c, s_c fixed natural numbers): the class master theorem at every degree with
  jointly PL moment feedback, under embedded rank stability.

### Target
Under (R) and (F1): for every PL test of every degree, class averages converge in probability to E ψ(Z_ρ) of the
program frozen at α, and every moment μ_b → α_b, at every real ratio vector ρ. First missing lemma: width-uniform
tightness of the executed moments with feedback: ∀k, q, δ ∃B, N_0 such that P((1/n_c) Σ_i |h^k_i|^q > B) ≤ δ at every
balanced profile with min_c n_c ≥ N_0 (expectation bounds can fail with feedback). Then the same under (F2). If false:
the counterexample and the strongest true replacement.
