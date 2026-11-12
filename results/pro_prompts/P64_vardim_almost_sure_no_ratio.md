I need the variable-dimension Tensor Programs master theorem almost surely and without assuming the width ratios
converge. A Lean formalisation has it in probability (and in L^r) along sequences with n_c(m)/m → ρ_c > 0, and almost
surely only at commensurate (rational) ratios. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit
hypotheses and constants. Write proofs at a level that can be formalised (explicit constants and rates, named lemmas).
If the target is false, give a counterexample with a complete verification and the strongest true replacement.

### End goal (quoted)
- TP I `thm:netsorMasterTheoremVarDim` [L:3771] (no transposes): "For any CDC 𝒞 … for any controlled ψ, as all
  dimensions in the program tend to infinity, (1/n) Σ_α ψ(g¹_α..g^M_α) →a.s. E_{Z∼N(μ^𝒞,Σ^𝒞)} ψ(Z)"; the CDC
  dimensions "are not required to have a convergent ratio" [L:3774 footnote]; the proof "only requires the minimum of
  all dimensions to go to infinity" [L:3811].
- TP III `thm:NetsorTMasterTheoremVarDim` [A:356-364] and the NETSOR⊤⁺ forms [A:366-399]: a.s., with n/m → ρ ∈ (0, ∞).

### Setting
- Dimension classes c ∈ C, dimensions n = (n_c), N = min_c n_c. Matrices w with target(w), source(w) ∈ C, iid N(0, 1)
  entries. Forward use g = n_source^{-1/2} W x̃ (x̃ ∈ ℝ^{n_source}); transposed g = n_source^{-1/2} Wᵀ x̃
  (x̃ ∈ ℝ^{n_target}); any reuse and order. Inputs x̃^k_i = σ_k φ_k(h_i), h_i the row i of the earlier G-vars of the
  input class (moment-free here; moment feedback in part 3).
- PL of degree p: |f(u) − f(v)| ≤ L(1 + ‖u‖ + ‖v‖)^p ‖u − v‖ (sup norms).
- Limit Z_ρ for a ratio vector ρ (depends only on ratios, so Z_n means Z at ρ = n): X^k = σ_k φ_k(Z history); Ẑ
  centred Gaussian, independent across oriented matrix classes, Cov(Ẑ^j, Ẑ^k) = E[X^j X^k] (forward) or
  (ρ_target/ρ_source) E[X^j X^k] (transposed); Ż^k the element of span{X^t : t < k, same matrix, opposite orientation}
  with E[X^t Ż^k] = (ρ_in(k)/ρ_out(k)) E[Ẑ^t X^k]. Without transposes Z does not depend on ρ.
- Complete convergence along a profile sequence n(m): Σ_m P(|X_m − x_m| ≥ ε) < ∞ for every ε > 0.

### Take as given (proved; quote, do not re-derive)
- Width-uniform moments (moment-free, PL φ of any degree, transposes, reuse): E (1/n_c) Σ_i |h^k_i|^q ≤ M(k, q) at every
  profile with n_c ∈ [ν, Rν].
- In probability and in L^r along n_c(m)/m → ρ_c > 0, PL φ and tests of any degree: class averages → E ψ(Z_ρ). Route:
  clip at K (ℓ¹-Lipschitz program, degree-1 test), L¹ error O(1/K) uniformly over balanced profiles, real ratios
  approximated by rational profiles through a pad/crop coupling (degree-1 test bounded by deterministic energies on the
  operator event; exchangeable deletion gives E[error·1_G] = O(√δ)), law stability.
- Law stability: ρ ↦ E ψ(Z_ρ) continuous for PL programs and tests.
- Square case: P(|avg − E ψ(Z)| ≥ ε) ≤ C/n² (fourth-moment LLN after exact resampling), and complete convergence ⇒
  a.s. under every coupling; under the product coupling a.s. ⇔ complete convergence.
- (Companion result, assume it.) In-probability convergence with jointly PL moment feedback at every degree, at real
  ratios, under the pivot rank condition (zero limit pivot ⇒ zero empirical pivot with probability → 1).

### Target
1. Moment-free, PL φ and tests of any degree, transposes allowed: for every compact ratio box [a, b]^C ⊂ (0, ∞)^C and
   ε > 0, a bound P(|class average − E ψ(Z_n)| ≥ ε) ≤ C N^{-2} (or another explicit rate summable along every sequence
   with N(m) ≥ m) uniformly over profiles n with ratios in the box; hence a.s. along any such sequence with no ratio
   limit, and a.s. to E ψ(Z_ρ) when ratios converge.
2. Without transposes: the same uniformly over all profiles (only N → ∞), TP I's statement; state the correct a.s.
   formulation (repeated profiles under the product coupling cannot converge a.s.).
3. With moment feedback (rated version of the companion result): moments and averages converge completely under the
   summable pivot rank condition. Or counterexamples and the strongest true replacements.
