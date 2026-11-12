I need the master theorem for NE⊗OR⊤ programs, which add nonlinear outer products y_α = n^{-r} Σ_β ψ(x_α; x_β1..x_βr)
to NETSOR⊤⁺ (they express Adam and other entrywise optimizers acting on matrices). A Lean formalisation has an order-2
outer law of large numbers in probability for a restricted class and many instance programs (Adam, attention) but no
general theorem. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit
hypotheses and constants. Write proofs at a level that can be formalised (explicit constants, named lemmas, e.g.
Baranyai's theorem stated in full if used). If the target is false, give an explicit counterexample program with a
complete verification and the strongest true replacement.

### End goal (quoted)
TP IVb Thm 2.6.10 [TP4b:1219-1239]: "Consider a NE⊗OR⊤ program under Setup 2.6.3 (Gaussian) … Then as n → ∞, its
scalars satisfy c →a.s. c̊. … if the initial scalars are all Õ(n^-1/2) then c − c̊ = Õ(n^-1/2) as well." This prompt
asks the Gaussian setup, without the rate (a separate problem) and without the non-Gaussian L^p form.

### Setting
- Program (Defn 2.6.1 [TP4b:1020-1046]): width n; vectors 𝐱 (each in ℝ^n), scalars 𝐜, initial vectors 𝐱⁰ with iid
  N(0, 1) entries, initial scalars 𝐜⁰ → 0 a.s., matrices 𝒲 with iid N(0, 1/n) entries (Setup 2.6.3 [1058-1071]).
  Instructions: Avg: c = (1/n) Σ_α x_α; MatMul: Wx or Wᵀx; OuterNonlin of order r + 1 (r ≥ 0):
  y_α = n^{-r} Σ_{β_1..β_r} ψ(𝐱_α; 𝐱_{β_1}; …; 𝐱_{β_r}; 𝐜), 𝐱_γ the γ-th row of all vectors so far, ψ pseudo-Lipschitz
  (PL) jointly in all arguments: |ψ(u) − ψ(u′)| ≤ L(1 + ‖u‖ + ‖u′‖)^p ‖u − u′‖. (r = 0 is Nonlin.)
- Kets (Defn 2.6.5): |𝐱⁰⟩ = N(0, I), c̊⁰ = 0; Avg: c̊ = E|x⟩; OuterNonlin: |y⟩ = f(|𝐱⟩), f(𝐲) =
  E ψ(𝐲; |𝐱⟩^[1]; …; |𝐱⟩^[r]; c̊), |𝐱⟩^[i] iid copies independent of |𝐱⟩; MatMul: |Wx⟩ = Ẑ^{Wx} + Ż^{Wx}, hats jointly
  centred Gaussian, independent of |𝐱⁰⟩, Cov(Ẑ^{Wx}, Ẑ^{Uy}) = 1(W = U) E[|x⟩|y⟩] (W and Wᵀ distinct symbols);
  Ż^{Wx} the element of span{|y⟩ : Wᵀy earlier} with E[|y⟩ Ż^{Wx}] = E[Ẑ^{Wᵀy} |x⟩] (TP IVb's |𝐱⟩⟨∇_{Wᵀ𝐱}|x⟩).
- Integrated (frozen) program: replace each scalar by c̊ and each OuterNonlin by Nonlin with f; it is a moment-free
  NETSOR⊤ program with PL nonlinearities (f is PL of ψ's degree) and the same kets.
- In repo terms: a program g^k = n^{-1/2} W x̃^k / n^{-1/2} Wᵀ x̃^k (iid N(0, 1) entries) whose inputs x̃^k are any
  measurable functions of the earlier G-var array (the "input map"); an NE⊗OR⊤ program is one with nested outer
  nonlinearities and averages as its input map.

### Take as given (proved; quote, do not re-derive)
- (Companion results, assume them.) NETSOR⊤⁺ (inputs σ_k φ_k(m_{<k}; g^{<k}_i), moments m_b = (1/n) Σ_i ψ_b(m_{<b};
  g^{<b}_i), φ, ψ jointly PL), with no rank hypothesis: every PL average of every degree and every moment converges in
  probability and completely (summable bad events; a.s. under every coupling), and empirical moments of every order
  are bounded in probability.
- For any measurable input map: exact resampling (each answer replaced by the projection of a fresh N(0, I_n) vector),
  the exact split g^k = Σ_{s≤k} L_ks a_s + Σ_{t<k, opposite class} ⟨a_t, x̃^k⟩_n q_t, and bounded input mean squares
  plus bounded moments of the Ż terms ⟨a_t, x̃^k⟩_n q_t ⇒ bounded empirical moments of every order.
- Order-2 outer LLN: rows R_i ∈ ℝ^K whose degree-1 PL averages converge in probability to a law with finite second
  moment; Q with |Q(u, w)| ≤ B(1 + ‖w‖)², |Q(u, w) − Q(u′, w)| ≤ L‖u − u′‖(1 + ‖w‖)², Q(u, ·) PL of degree 1. Then
  y_i = (1/n) Σ_j Q(R_i, R_j) satisfies (1/n) Σ_i (y_i − F(R_i))² → 0 in probability, F(u) = E Q(u, R), and F is
  bounded and Lipschitz. Proof: a δ-net of a ball, union bound, Markov outside it.
- Executed vs frozen closeness: two programs on the same matrices whose inputs are the same row functional of their own
  rows and events have all G-vars close in mean square once each input is close whenever the earlier columns are
  (operator-norm event ‖W/√n‖ ≤ 8 with probability ≥ 1 − (81e^{-8})^n; closeness closed under sums, Lipschitz maps,
  products with a bounded close factor, and outer events whose read rows are close).
- Instances proved with no rank hypothesis: Adam (ε > 0) on MLPs, batches, attention; degree-1 tests.

### Target
1. In probability: every scalar c → c̊, and every PL average of every degree of the vector rows converges to its ket
   expectation, for OuterNonlin of every order r + 1 and every PL ψ, with no rank hypothesis. Missing pieces: the
   order ≥ 3 outer LLN uniform in the outer row (TP IVb uses Baranyai's theorem), ψ outside the class above (any PL
   degree in both rows), and outer outputs fed into later MatMuls with transposes.
2. Complete convergence of the same quantities (a.s. under every coupling).
   Or counterexamples and the strongest true replacements.
