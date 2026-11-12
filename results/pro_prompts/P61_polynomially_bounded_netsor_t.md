I need the Tensor Programs master theorem for moment-free programs with transposes when nonlinearities and test
functions are only measurable and polynomially bounded (TP II, TP III) or controlled (TP I), possibly discontinuous. A
Lean formalisation has it, almost surely with O(n⁻²) bad events, for pseudo-Lipschitz ones. It will be formalised in
Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit
hypotheses and constants. Write proofs at a level that can be formalised (explicit constants, named lemmas). If the
target is false, give an explicit counterexample program with a complete verification and the strongest true
replacement.

### End goal (quoted)
- TP III `thm:NetsorTMasterTheorem` [N:186-200]: "Assume all nonlinearities φ used in Nonlin are polynomially bounded.
  Then for any fixed k and any polynomially bounded ψ : ℝ^k → ℝ, as n → ∞, (1/n) Σ_α ψ(h¹_α, …, h^k_α) →a.s.
  E ψ(Z^{h¹}, …, Z^{h^k}) … for any collection of vectors h¹, …, h^k in the program". TP II `thm:netsorTMasterTheoremFormal`
  [F:201-214] is the same for BP-like programs.
- TP I `thm:netsorMasterTheorem` [L:490] (no transposes): "Fix any NETSOR program … with all nonlinearities controlled.
  … for any controlled ψ, … (1/n) Σ_α ψ(g¹_α, …, g^M_α) →a.s. E_{Z∼N(μ,Σ)} ψ(Z)". Controlled: |φ(x)| ≤
  exp(C‖x‖^{2−ε} + c) for some C, c, ε > 0 (`defn:controlled` [L:479]).

### Setting
- Width n; M independent n×n matrices with iid N(0, 1) entries; ⟨a, b⟩_n = (1/n) Σ_i a_i b_i.
- Moment-free program of K instructions: g^k = n^{-1/2} W_{mat(k)} x̃^k or n^{-1/2} W_{mat(k)}ᵀ x̃^k (any reuse and
  order of orientations), x̃^k_i = σ_k φ_k(g^0_i..g^{k−1}_i). Initial Gaussian vectors (any covariance) are G-vars of
  fresh matrices on constant inputs. φ_k, ψ Borel measurable.
- Classes: polynomially bounded |f(u)| ≤ C(1 + ‖u‖)^p; controlled as above; PL: |f(u) − f(u′)| ≤ L(1 + ‖u‖ + ‖u′‖)^p
  ‖u − u′‖.
- Limit: X^k = σ_k φ_k(Z^{<k}), Z^k = Ẑ^k + Ż^k; Ẑ centred Gaussian, Cov(Ẑ^j, Ẑ^k) = E[X^j X^k] within a class
  (matrix, orientation), independent across classes; Ż^k the element of span{X^t : t < k, opposite class} with
  E[X^t Ż^k] = E[Ẑ^t X^k] for all such t (defined for any square-integrable X; Yang's E ∂Z^x/∂Ẑ in Stein form).
  Z may be non-Gaussian, and Z (or a sub-vector) may be supported on a lower-dimensional set or have atoms.

### Take as given (proved; quote, do not re-derive)
- PL φ_k: for every PL ψ and ε > 0, P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| ≥ ε) ≤ C/n² for n ≥ 1, hence a.s. under every
  coupling of the widths.
- Exact resampling: Gram–Schmidt within each class (unit directions q_t, Cholesky coefficients L_ts of the empirical
  input Gram matrix; 0⁻¹ = 0 at a zero pivot); the executed array has the law of the program whose answer a_t =
  projection of W q_t/√n (or Wᵀ q_t/√n) off the earlier opposite-class directions is replaced by the projection of a
  fresh N(0, I_n) vector (0 at a zero pivot). The resampled G-var rows are G_i = F(θ̂_n, e_i), e_i the rows of an iid
  N(0, 1) n×K array, F a fixed row map, θ̂_n empirical parameters (Cholesky coefficients, pivots, projection
  coefficients); the limit is Z = F(θ*, ξ), ξ ~ N(0, I_K), and θ̂_n → θ* in probability.
- PL moment-free programs are exactly rank stable: a zero limit pivot gives an exact linear relation between the
  inputs at every n. First-of-class limit pivots are nonzero iff the limit input is not a.e. 0.
- Steps: for programs whose nonlinearities are built from PL maps and unit steps 1[κ > 0] (relu′ included), with no
  atom of the limit at any kink (P(κ(Z) = 0) = 0), the master theorem holds in probability; the proof replaces PL near
  θ* by local regularity |F(θ, e) − F(θ*, e)| ≤ D_j(e) for ‖θ − θ*‖ ≤ 1/(j+1), D_j → 0 a.e. under one polynomial
  envelope.
- TP I's own proof (core set, null-set avoidance, Gaussian smoothing) has a slip: its 𝖠-term bound E[𝖠^{2k} | 𝓑] ≤
  (D/n)U is not summable; counting index patterns gives n^{-k}U, summable for k ≥ 2.

### Target
1. For measurable polynomially bounded φ_k and ψ, with transposes: (1/n) Σ_i ψ(g_i) → E ψ(Z) a.s., preferably with
   P(bad) ≤ C/n² (complete convergence). Or a counterexample where a discontinuity of some φ_k or ψ meets an atom (or
   the lower-dimensional support) of the limit, and the strongest true replacement (e.g. discontinuities Z-null).
2. The same for controlled φ_k, ψ, at least without transposes (TP I); say whether transposes are possible.
