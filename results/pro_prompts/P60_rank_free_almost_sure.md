I need the almost-sure Tensor Programs master theorem without rank stability, at every test degree. A Lean
formalisation has it in probability (assumed below) and almost surely only for degree-1 tests of a Lipschitz-stable
class; the missing piece is a summable rate for higher-moment closeness of the executed program and its frozen copy.
It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit
hypotheses and constants. Write proofs at a level that can be formalised: explicit constants and rates, standard
lemmas named. If the target is false, give an explicit counterexample program with a complete verification and the
strongest true replacement.

### End goal (quoted)
Tensor Programs III, `thm:PLNetsorT+MasterTheoremNoRS` [A:215-227] (= TP IV Thm 7.4 [TP4:1536-1549]): "all
nonlinearities pseudo-Lipschitz … Then (1) for any fixed k and any pseudo-Lipschitz ψ, (1/n) Σ_α ψ(h¹_α..h^k_α) →a.s.
E ψ(Z^{h¹}..Z^{h^k}); (2) any scalar θ →a.s. θ̊." No rank stability.

### Setting
- Width n; M independent n×n matrices with iid N(0, 1) entries; ⟨a, b⟩_n = (1/n) Σ_i a_i b_i; sup norms on ℝ^d.
- Program of K instructions: g^k = n^{-1/2} W_{mat(k)} x̃^k or n^{-1/2} W_{mat(k)}ᵀ x̃^k (any reuse, both orientations,
  any order); moments m_b = (1/n) Σ_i ψ_b(m_{<b}; g^{<b}_i); inputs x̃^k_i = σ_k φ_k(m_{<k}; g^{<k}_i).
- PL of degree p, constant L: |f(u) − f(u′)| ≤ L (1 + ‖u‖ + ‖u′‖)^p ‖u − u′‖. JointPL: each φ_a, ψ_b PL jointly in
  (moments, row).
- Limit Z (Yang): X^k = σ_k φ_k(m*_{<k}; Z^{<k}), m*_b = E ψ_b(m*_{<b}; Z^{<b}), Z^k = Ẑ^k + Ż^k; Ẑ centred Gaussian,
  Cov(Ẑ^j, Ẑ^k) = E[X^j X^k] within a class (matrix, orientation), independent across classes; Ż^k the element of
  span{X^t : t < k, opposite class} with E[X^t Ż^k] = E[Ẑ^t X^k] for all such t.
- Frozen program: the same instructions on the same matrices with every moment replaced by its limit, inputs
  x̃^k_F = σ_k φ_k(m*_{<k}; g^{<k}_F); rows F_i = (g^0_{F,i}..g^{K−1}_{F,i}), executed rows P_i.
- Complete convergence: X_n → c with Σ_n P(|X_n − c| ≥ ε) < ∞ for every ε > 0.

### Take as given (proved; quote, do not re-derive)
- (Companion result, assume it.) For every JointPL program with no rank hypothesis, every PL average of every degree
  and every moment converges in probability to its limit, and every empirical moment (1/n) Σ_i ‖P_i‖^q is bounded in
  probability.
- Coupling: complete convergence implies a.s. convergence under every coupling of the widths; under the independent
  product coupling a.s. convergence is equivalent to complete convergence.
- The frozen program is moment-free, has the same limit Z, and for every PL f of every degree and ε > 0,
  P(|(1/n) Σ_i f(F_i) − E f(Z)| ≥ ε) ≤ C/n² (C depends on the program, f, ε). Moment-free programs are exactly rank
  stable (a zero limit pivot gives an exact linear relation at every n).
- With summable zero-pivot events (every use of a reused matrix with zero limit pivot has Σ_n P(empirical pivot ≠ 0)
  < ∞) every PL average and moment converges completely.
- Without rank hypothesis, for the Lipschitz-stable class (inputs: |h(m; u) − h(m*; u′)| ≤ L (1 + ‖u‖ + ‖u′‖)^q
  (‖u − u′‖ + (1 + ‖u′‖)^p min(1, ‖m − m*‖ + ‖u − u′‖)) for ‖m − m*‖ ≤ r, q = 0 for inputs, q = 1 for moment maps):
  degree-1 averages and moments with P(bad) ≤ C/n². Proof used: off an event of probability ≤ (81e^{-8})^n (all
  ‖W/√n‖_op ≤ 8), ms(g^k − g^k_F) ≤ 64 ms(x̃^k − x̃^k_F), and ms(x̃^k − x̃^k_F) ≤ 2σ_k²L²(D + Δ W₂ + √W₄ √D), D the
  earlier G-var distance, Δ the moment error, W_j frozen averages of (1 + ‖u‖)^{jp}; induction over instructions.
- Why this stops at r = 1: the operator-norm bound controls only mean squares of W(x̃ − x̃_F)/√n; and running executed
  and frozen programs as one doubled program makes it rank unstable (paired inputs coincide in the limit).
- Witness: x³ = relu(relu(m1)² − |m2|)·𝟏 (m1, m2 averages of two iid N(0, 1) G-vars) has P(empirical pivot ≠ 0)
  ≥ c/√n (not summable) and still converges a.s.

### Target
For every JointPL program, with no rank hypothesis: every PL average of every degree and every moment converges
completely. First missing lemma (if this route works): for every r and ε, Σ_n P((1/n) Σ_i ‖P_i − F_i‖^{2r} ≥ ε) < ∞,
together with complete-convergence bounds on the executed moments (1/n) Σ_i ‖P_i‖^q. If false: an explicit JointPL
program where some average converges in probability but not completely (so TP3 NoRS (1) fails a.s. under the product
coupling), and the weakest extra hypothesis (e.g. a rated rank condition) restoring complete convergence.
