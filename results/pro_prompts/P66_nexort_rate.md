I need the rate statement of TP IVb's master theorem: scalars of a NE⊗OR⊤ program converge at Õ(n^-1/2). A Lean
formalisation has a non-asymptotic n^-1/2 rate (Chebyshev, astronomically large constants) only for NETSOR⊤⁺ programs
whose reused limit pivots are bounded below; programs with scalar moments can have zero limit pivots with nonzero
empirical ones, and there no rate is known. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit
hypotheses and constants. Write proofs at a level that can be formalised (explicit exponents, named lemmas). If the
target is false, give an explicit counterexample program with a complete verification and the strongest true
replacement.

### End goal (quoted)
TP IVb Thm 2.6.10 [TP4b:1219-1239]: "In either setup, if the initial scalars are all Õ(n^-1/2) then c − c̊ =
Õ(n^-1/2) as well." Defn 1.2.5 [TP4b:433]: c = Õ(n^k) if n^{-k-ε} c →a.s. 0 for every ε > 0. Remark 2.6.11: the
analogous Õ(n^-1/2) holds for vectors converging to kets.

### Setting
- NE⊗OR⊤ under Setup 2.6.3: width n; matrices with iid N(0, 1/n) entries; initial vectors iid N(0, 1); initial scalars
  𝐜⁰ = Õ(n^-1/2); instructions Avg c = (1/n) Σ_α x_α, MatMul Wx / Wᵀx, OuterNonlin y_α = n^{-r} Σ_{β_1..β_r}
  ψ(𝐱_α; 𝐱_{β_1}; …; 𝐱_{β_r}; 𝐜) with ψ pseudo-Lipschitz (PL) jointly: |ψ(u) − ψ(u′)| ≤ L(1 + ‖u‖ + ‖u′‖)^p ‖u − u′‖.
- Limits c̊ from the kets: |𝐱⁰⟩ = N(0, I); Avg c̊ = E|x⟩; OuterNonlin |y⟩ = E ψ(|𝐱⟩; iid copies; c̊); MatMul
  |Wx⟩ = Ẑ + Ż, hats centred Gaussian with Cov(Ẑ^{Wx}, Ẑ^{Uy}) = 1(W = U) E[|x⟩|y⟩], Ż^{Wx} the element of
  span{|y⟩ : Wᵀy earlier} with E[|y⟩ Ż^{Wx}] = E[Ẑ^{Wᵀy}|x⟩].
- Coupling-free rate form: c − c̊ = Õ(n^-1/2) means Σ_n P(|c − c̊| ≥ δ n^{-1/2+ε}) < ∞ for every ε, δ > 0 (implies the
  a.s. form under every coupling; equivalent to it under the product coupling).
- Gram–Schmidt pivots: within each class (matrix, orientation), the empirical pivot of a use is the ⟨·,·⟩_n-norm of the
  residual of its input against the earlier inputs of its class; the limit pivot is the same in L² of the kets.

### Take as given (proved; quote, do not re-derive)
- (Companion result, assume it.) The NE⊗OR⊤ master theorem in probability and with complete convergence (summable bad
  events) for every PL ψ of every order, no rank hypothesis.
- Non-asymptotic NETSOR⊤⁺ rate: for programs whose nonlinearities have the repo's regularity, whose reused-use limit
  pivots are ≥ λ > 0 and last-use pivots 0 or ≥ λ, and limit parameters ≤ Θ: P(|executed average − limit| ≥ t) ≤
  A/(n t²) + B/n for test averages and moments, A, B an explicit recursion (Chebyshev only, so polynomial in 1/δ).
- Moment-free programs are exactly rank stable (zero limit pivot ⇒ exact linear relation at every n).
- Exact resampling, the split g^k = Σ_s L_ks a_s + Σ_t ⟨a_t, x̃^k⟩_n q_t, and the executed-vs-frozen mean-square
  comparison (operator-norm event ‖W/√n‖ ≤ 8, probability ≥ 1 − (81e^{-8})^n).
- Rank-unstable phenomenon: x³ = relu(relu(m1)² − |m2|)·𝟏 has a nonzero empirical pivot with probability ≥ c/√n while
  its limit pivot is 0; a tent input z + max(0, δ − |z − 0.3|) with δ = |ms(z) − 1| has empirical pivot ≈ n^{-3/4}.

### Target
Prove c − c̊ = Õ(n^-1/2) (coupling-free form) for every scalar of every NE⊗OR⊤ program under Setup 2.6.3, and the
vector form of Remark 2.6.11, with no rank hypothesis. A sufficient route: for every p, sup_n E|√n (c − c̊)|^{2p} < ∞
(or the same off events of summable probability), then Markov. First missing piece: such a bound for NETSOR⊤⁺ scalars
when a reused use has a zero limit pivot and a nonzero empirical one. Or a counterexample: a program in this class with
a scalar whose fluctuation is not Õ(n^-1/2) (e.g. n^-1/4 from a degenerate pivot), and the hypothesis restoring the
rate.
