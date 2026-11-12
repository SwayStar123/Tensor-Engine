I need to know whether the Tensor Programs master theorem without rank stability holds at every test degree. A Lean
formalisation reduced it exactly to bounded empirical moments of the executed G-vars and proved those under a partial
rank condition; the remaining case, a degenerate Gram–Schmidt direction read by a later use of the transposed matrix,
decides whether Yang's theorem (quoted below) is true as stated. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit
hypotheses and constants. Write proofs at a level that can be formalised: explicit constants and rates, every limit
interchange justified, standard lemmas named (Hölder, Markov, Gaussian moments, Borel–Cantelli, …). If the target is
false, give an explicit counterexample program with a complete verification (analytic, plus a numerical check you
describe precisely) and the strongest true replacement.

### End goal (quoted)
Tensor Programs III, `thm:PLNetsorT+MasterTheoremNoRS` [A:215-227], restated as TP IV Thm 7.4 [TP4:1536-1549]: "Fix a
Tensor Program initialized per Setup 7.2 and adopt `assm:MasterTheoremSmoothness`. Then (1) for any fixed k and any
pseudo-Lipschitz ψ : ℝ^k → ℝ, as n → ∞, (1/n) Σ_α ψ(h¹_α, …, h^k_α) →a.s. E ψ(Z^{h¹}, …, Z^{h^k}) for any vectors
h¹..h^k in the program; (2) any scalar θ in the program tends to θ̊ almost surely." The smoothness assumption: every
nonlinearity is pseudo-Lipschitz in all arguments, inputs and parameters (scalars). No rank stability. This prompt asks
only the in-probability form at every degree; the a.s. form is a separate problem.

### Setting
- Width n → ∞. M independent matrices W_1..W_M ∈ ℝ^{n×n} with iid N(0, 1) entries. ⟨a, b⟩_n = (1/n) Σ_i a_i b_i,
  ms(a) = ⟨a, a⟩_n. Norms on ℝ^d are sup norms.
- Program, K instructions. Instruction k uses matrix mat(k) in orientation tr(k) ∈ {F, T}:
  g^k = n^{-1/2} W_{mat(k)} x̃^k (F) or g^k = n^{-1/2} W_{mat(k)}ᵀ x̃^k (T); any reuse, any order of orientations. The
  class of k is (mat(k), tr(k)); its opposite class is (mat(k), other orientation). The g^k are the G-vars.
- Moments m_b = (1/n) Σ_i ψ_b(m_0..m_{b−1}; g^0_i..g^{b−1}_i); inputs x̃^k_i = σ_k φ_k(m_0..m_{k−1}; g^0_i..g^{k−1}_i).
  Initial Gaussian vectors are G-vars of fresh matrices on a constant input; there is no other randomness.
- f : ℝ^d → ℝ is pseudo-Lipschitz (PL) of degree p with constant L if |f(u) − f(u′)| ≤ L (1 + ‖u‖ + ‖u′‖)^p ‖u − u′‖.
  **JointPL**: every φ_a and ψ_b is PL (some L, p) jointly in (moments, row) ∈ ℝ^a × ℝ^a. Products m·g·g′ are JointPL;
  division by a moment is not.
- Limit (Yang's Z): X^k = σ_k φ_k(m*_{<k}; Z^0..Z^{k−1}), m*_b = E ψ_b(m*_{<b}; Z^{<b}), Z^k = Ẑ^k + Ż^k. The Ẑ are
  jointly centred Gaussian with Cov(Ẑ^j, Ẑ^k) = E[X^j X^k] for j, k in one class, independent across classes; Ż^k is
  the unique element of the L² span of {X^t : t < k in the opposite class of k} with E[X^t Ż^k] = E[Ẑ^t X^k] for all
  such t (Yang's Ż^{Wx} = Σ_y Z^y E ∂Z^x/∂Ẑ^{Wᵀy}, adjunction form; the repo's limit is proved equal to it).
- Gram–Schmidt (finite n, within each class, in instruction order, ⟨·,·⟩_n): res_t = x̃^t − Σ_{s<t, same class}
  ⟨x̃^t, q_s⟩_n q_s, empirical pivot π_t = ‖res_t‖_n, q_t = res_t/π_t (q_t = 0 if π_t = 0), L_ts = ⟨x̃^t, q_s⟩_n,
  L_tt = π_t. The limit pivot π*_t is the same quantity in L²(Z) for X^t.
- Answers: a_t = Π_t(W q_t/√n) (F) or Π_t(Wᵀ q_t/√n) (T), Π_t the orthogonal projection removing the Euclidean-unit
  directions q_s/√n of the opposite class, s < t.
- MomBdd: for every q, (1/n) Σ_i ‖(g^0_i..g^{K−1}_i)‖^q is bounded in probability (∀δ ∃B, eventually P(· > B) ≤ δ).
  ConvDeg p: for every PL f of degree p and ε > 0, P(|(1/n) Σ_i f(g_i) − E f(Z)| ≥ ε) → 0.
- ZdotMom: for all k, all t < k in the opposite class of k, and all r, (1/n) Σ_i (⟨a_t, x̃^k⟩_n q_{t,i})^{2r} is bounded
  in probability (the Ż terms).
- RankStableOpp: every use u followed (before K) by a use of the same matrix in the opposite orientation and with
  π*_u = 0 has P(π_u ≠ 0) → 0.

### Take as given (proved; quote, do not re-derive)
- Reduction: for JointPL φ, ψ and no rank hypothesis, (∀p ConvDeg p) ⇔ MomBdd; under MomBdd every moment m_b → m*_b in
  probability and every PL average of the G-vars and inputs (g_i, x̃_i) of every degree converges.
- Exact resampling: the executed G-var array has the law of the program in which, recursively, a_t is replaced by
  Π_t e_t (by 0 if π_t = 0), with e_t ∈ ℝ^n iid N(0, I_n) independent of everything earlier.
- Exact split, every n, zero pivots included: g^k = Σ_{s≤k, same class} L_ks a_s + Σ_{t<k, opposite class}
  ⟨a_t, x̃^k⟩_n q_t, and L_ks² ≤ ms(x̃^k).
- For any measurable input map (inputs any measurable functions of the earlier G-var array): bounded ms(x̃^k) and
  ZdotMom ⇒ MomBdd. For JointPL programs ZdotMom alone ⇒ every degree and every moment.
- ZdotMom holds when every q_t read this way has bounded moments (Cauchy–Schwarz on ⟨a_t, x̃^k⟩_n), when each matrix is
  used in one orientation only, and under RankStableOpp; hence MomBdd under RankStableOpp (all rank-stable programs
  included).
- Moment-free programs are exactly rank stable: π*_u = 0 ⇒ x̃^u lies in the span of the earlier inputs of its class at
  every n. So a zero limit pivot with a nonzero empirical one needs moments. The frozen program (moments replaced by
  m*, same matrices) is moment-free, has the same limit Z, and satisfies ConvDeg p for every p.
- Instance: one μP SGD step of an MLP (forward, Wᵀ, forward again) satisfies every degree with ℓ′(f*) = 0 allowed.
- Numerics (tent program): z ~ N(0, I_n), δ = |ms(z) − 1| (a moment → 0), y1 = z, y2 = z + max(0, δ − |z − 0.3|)
  (coordinatewise), h¹ = Aᵀy1/√n, h² = Aᵀy2/√n, g³ = A x³/√n with x³ = tanh(h¹)h¹ + h² + 20(h² − h¹),
  h⁴ = Aᵀ(relu(g³) h²)/√n. The use computing h² has limit pivot 0 and empirical pivot ≈ n^{-3/4}; its direction q
  has (1/n) Σ q_i⁴ ∝ n^{1/2}, yet √n ⟨a, x³⟩_n (a its answer, read by the forward use g³) stays O(1) and all G-var
  fourth moments match the frozen program's.

### Target
Prove MomBdd (equivalently ConvDeg p for every p) for every program with JointPL φ, ψ, with no rank or pivot
hypothesis. Routes: ZdotMom, or the two proposed sufficient conditions (M1) |⟨a_t, x̃^k⟩_n| ≤ B_n (π_t + n^{-1/2}) with
B_n bounded in probability, and (M2) bounded moments of res_t = π_t q_t; or any other route (e.g. Tensor Programs IVb's comparison with the integrated program, scalars replaced by their limits, which proves its NE⊗OR⊤ theorem without a rank hypothesis; check whether that argument closes this gap). Extension if the main target holds: deterministic or random initial scalars θ_n → θ̊ read by the φ_k, JointPL in them. If false: an explicit
JointPL program and an order q with (1/n) Σ_i |g^k_i|^q not bounded in probability (so TP3 NoRS / TP4 Thm 7.4 fail at
some degree), and the largest class beyond RankStableOpp on which MomBdd holds.
