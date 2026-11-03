# Uniform-in-time width limit: gpt-6-pro proof (2026-11-01, unverified)

This is the external answer to `results/pro_prompts/P1_uniform_in_time.md` (task 57's question), kept as the
formalisation target. §3 and the order-one part of §8 are formalised (#80, claims area `UniformInTime`); the
rest is unverified. Labels are the source's. The setting is the μP two-hidden-layer
MLP of the prompt: tanh, a single input, squared loss, SGD at lr η. In the coordinates u = h¹, A = W², a = nW³, the
initial law is u, a ~ N(0, I) and A ~ N(0, 1/n).

## 1. Exact dynamics and norm
Write ⟨v, w⟩ₙ = vᵀw/n, x = φ(u), v = Ax, z = φ(v), f = ⟨a, z⟩ₙ, r = f − y, p = a ⊙ φ′(v), b = Aᵀp,
c = φ′(u) ⊙ b. The executed SGD step is exactly

  u⁺ = u − η r c,  A⁺ = A − η r p xᵀ/n,  a⁺ = a − η r z,

i.e. θ⁺ = θ − η r G(θ). Here G is the gradient of f in the Hilbert norm
‖(Δu, ΔA, Δa)‖² = ‖Δu‖ₙ² + ‖ΔA‖_F² + ‖Δa‖ₙ². The tangent coefficient is K = ‖G‖² = ‖c‖ₙ² + ‖p‖ₙ²‖x‖ₙ² + ‖z‖ₙ².

## 2. Deterministic lemmas (proved)
- **(8) Residual contraction with a path bound.** Suppose that on the ball of radius R around θ₀, ‖G‖ ≤ B and
  ⟨G(θ), G(θ̃)⟩ ≥ k > 0 for every pair of points, and that η ≤ B⁻² and |r₀| ≤ Rk/(2B). Then every iterate stays in the
  ball, |r_t| ≤ |r₀|(1 − ηk)^t, and the total path length is at most B|r₀|/k ≤ R/2. The proof uses the exact secant
  identity r_{t+1} = r_t(1 − η I_t), with I_t = ∫₀¹ ⟨G(θ_t − sηr_tG(θ_t)), G(θ_t)⟩ ds ∈ [k, B²], and an induction that
  keeps each proposed segment inside the ball.
- **(11) All-time from fixed time plus a uniform tail.** Suppose f_t(n) → f_t^∞ in probability for each fixed t, and
  |f_t(n) − y| ≤ Cq^t for all t on events E_n with P(E_n) → 1. Then sup_t |f_t(n) − f_t^∞| → 0 in probability.

## 3. The tanh instance (proved, explicit constants)
For 0 < η ≤ 1/784 and |y| ≤ 2⁻⁷⁹, with R = 2⁻⁵⁶, k = 2⁻¹⁵ and q = 1 − η2⁻¹⁵:
- there are events E_n with P(E_nᶜ) ≤ 2e⁻³ⁿ + 192/(169n) + 2e^{−n/512} + 2e^{−n2^{−159}};
- on E_n, |f_t − y| ≤ 2⁻⁷⁸ q^t for every t;
- hence sup_t |f_t(n) − f_t^∞| → 0 in probability.

E_n is the event that ‖A₀‖_op ≤ 8, ‖a₀‖₄,ₙ ≤ 2, ‖b₀‖₄,ₙ ≤ 16, ‖x₀‖ₙ² ≥ 2⁻⁷, ‖z₀‖ₙ² ≥ 2⁻¹⁴ and |f₀| ≤ 2⁻⁷⁹. Its bounds
come from:
- a 1/4-net for the operator norm;
- Chebyshev on Gaussian fourth moments, using Cov(X_i⁴, X_j⁴) = 72Σ_iiΣ_jjΣ_ij² + 24Σ_ij⁴;
- Hoeffding counting for the feature norms;
- the Gaussian tail of f₀.

The key step is the Hölder gradient modulus ‖G(θ)‖ ≤ 28 and ‖G(θ) − G(θ₀)‖ ≤ 128√s on ‖θ − θ₀‖ = s ≤ 1. It works
through ‖D(w) − D(w′)‖₄,ₙ ≤ √(2‖w − w′‖ₙ) for D = sech², and avoids a √(log n) max-coordinate factor.

**Feature learning (proved).** The first-layer activation change converges to
J(η, y) ≥ 2⁻²⁵η²y² > 0, through the row-conditioning identity
b₀ =d (⟨v₀, p₀⟩ₙ/q₁ₙ)x₀ + √mₙ P_x G. With probability → 1, the second-layer change is ≥ 2⁻¹⁷η|y|. Both are Θ(1) in
width, though tiny in constant. Formalised as a weaker lower bound: ‖x₁ − x₀‖ₙ² ≥ 2⁻³⁸η²y² with probability → 1
(`feature_learning`, for η|y| ≤ 1/98304).

**Caveat.** The constants are only sufficient. The event needs n ≫ 2¹⁵⁸ before its probability bound bites, so this
is an asymptotic statement only.

## 4. Why full-state contraction is the wrong requirement (proved)
At any interpolating state the GD map's derivative is I − ηG⊗G, which has eigenvalue 1 on ker DF. Distinct
interpolating fixed points exist (readout directions orthogonal to z, and the re-fitted readouts of (47)), so no strict
contraction of the whole state, or of the hidden features alone, is possible near interpolation.

## 5. Counterexample: failure at logarithmic time (proved)
Take φ = tanh(βs) with β = 12288, η = 1 and y = 0. Then f_t^∞ = 0 for every fixed t: the limit sits on an *unstable*
fixed point, since K₀ ≥ 8 > 2/η. Every finite-width output stays bounded, sup_t |f_t| ≤ ‖a₀‖ₙ, and tends to 0 as
t → ∞. But |f_{t+1}| ≥ 5|f_t| holds until the output reaches ε* = 1/(4·51³·307²·β¹²). With probability ≥ ½ − o(1),
max_{t ≤ ⌈log n/(2 log 5)⌉} |f_t(n)| ≥ ε*.

**Sharp threshold.** Let k_β = q₂ + (q₁ + m₁)m₂, a combination of Gaussian moments of φ_β, and λ = k_β − 1. Then
c* = 1/(2 log λ):
- for c < c*, max_{t ≤ c log n} |f_t| → 0;
- for c > c*, it stays ≥ ε_c with probability → 1.

## 6. Duration scaling (proved)
With lr η/√T on the scale s = t/T, the residual contracts by exp(−ηks√T). So F_{n,T}(s) → y for every s > 0 while
F(0) → 0: the trajectory collapses, and there is no uniform limit on [0, 1]. The non-collapsed window is t = Θ(√T).
Heuristically, η/T is the natural scaling for a nondegenerate deterministic trajectory on s = t/T. The engine's
√(B/D) rule comes from the noise-dominated SDE regime, not deterministic GD.

## 7. Conditional extensions (proved as stated)
- The same argument for bounded C² activations, with explicit B and N in terms of the bounds on φ, φ′, φ″, ‖A₀‖_op and
  the fourth norms.
- Several outputs or inputs, under λ_min(J₀J₀*) ≥ k₀ > 0.
- Weight decay λ > H, which gives true state contraction on an invariant region.
- The conditional horizon algebra: e_{t+1} ≤ L e_t + C/√n allows T ≤ c log n for any c < 1/(2 log L).
- **A precision note:** TP IVb's Õ(n⁻¹ᐟ²) means almost-sure n^{1/2−ε} convergence, not O_P(n⁻¹ᐟ²). A fixed C/√n bound
  with probability → 1 is impossible already at init, because √n f₀ ⇒ N(0, q₂).

## 8. Follow-up P1b: order-one targets, rates, Adam (2026-11-01, unverified)
The answer to `results/pro_prompts/P1b_followup.md` (full text `results/pro_answers/p1b.txt`; the first answer is
`p1.txt`). Labels are the source's.
- **Order-one targets (proved).** For every |y| ≤ 1 and 0 < η ≤ 2⁻³⁶⁰, on the init event ‖A₀‖_op ≤ 5/2,
  ‖a₀‖ₙ ≤ 5/4, ‖z₀‖ₙ² ≥ 4/25, n⁻¹Σe^{a₀ᵢ²/8} ≤ 2, |f₀| ≤ 2⁻¹⁰, with P(E_nᶜ) ≤ e^{−n/8} + e^{−n/20} + e^{−n/15488}
  + e^{−2n/600625} + 25/(96n) + 2e^{−n2⁻²¹} (small already at n ≈ 2²⁴): |f_t − y| ≤ |f₀ − y|(1 − η(15/16)2⁻³⁷)^t
  for all t, with all-time bounds ‖a_t‖ₙ ≤ 2¹⁹, ‖A_t‖_op ≤ 2⁵⁹, ‖z_t‖ₙ² ≥ 2⁻³⁷, K_t ≥ 2⁻³⁷; hence sup_t |f_t − f_t^∞| → 0.
  - Executed-step secant estimate (1.12): needs only a readout tail ‖a 1_{|a|>L}‖ₙ ≤ τ, not moved L⁴ bounds.
  - Discrete cubic invariant (1.21): ‖a‖ₙ²/f³ is nonincreasing while 0 < f ≤ f⁺ ≤ y.
  - Two phases: accumulated-step control up to an anchor f ≥ 2⁻¹², then the invariant.
  - Complements §3 rather than superseding it: order-one targets, but η ≤ 2⁻³⁶⁰ against §3's η ≤ 1/784.
  - **Formalised (#80, `UniformInTime/OrderOne*`, `Uniform`):** with constants re-derived for the net-provable
    ‖A₀‖_op ≤ 8 (the source's 5/2 needs Gordon's inequality): |y| ≤ 1, η ≤ 2⁻⁹⁶⁰, b* = 2⁻³², rate 1 − η(15/16)2⁻¹⁰³,
    all-time ‖a_t‖ₙ ≤ 2⁵², ‖A_t‖_op ≤ 2¹⁵⁸; P(E_nᶜ) ≤ … + 2⁶⁴/n, so the bound is vacuous below n ≈ 2⁶⁴. Single
    example.
- **Rates (proved).** An exponential prefix C e^{am} and a tail e^{−ρt} give exactly sup_t = O_P(n^{−ρ/(2(a+ρ))}), sharp as
  an implication; a polynomial prefix would give n^{−1/2}(log n)^p (conditional).
- **Adam (proved).** A fixed raw ε changes the width limit to momentum SGD. A local all-time theorem for bias-corrected
  Adam contracts W_t = |r_t| + ½|e_t| + (a*/16)ẑ_t, uniformly in β₂. The residual alone cannot contract (exact example).
  Local normal stability needs 0 < ηK/ε < 2(1+β₁)/(1−β₁).
- **y = 0, steep tanh (proved).** If ηk_β < 2, the error is O_P(n^{−1/2}) for all time; if ηk_β > 2, it escapes at log
  time with c* = 1/(2 log(ηk_β − 1)); ηk_β = 2 is open.

## 9. Adam (p8, formalised as `adam_uniform_in_time`): where η₀ and the width threshold come from
Script: `tools/adam_uniform_constants.py`. At ε = Y = 1, β₁ = 0.9: m* = 4, η₀ ≈ 2⁻⁵³¹³, 1 − λ ≈ 2⁻⁵⁶⁶⁴, init event
non-vacuous from n ≈ 2⁷³ (p8's own constants: m* = 12, 2⁻¹⁷⁰⁰⁴, 2⁸⁷). With M = 4(Y/α)^{m*} (log₂ M ≈ 140),
η₀ ∝ α²² M⁻³²:

| Factor | Proof step | Inherent to p8's route? |
|---|---|---|
| m* ≥ (1+θ_r)D_*/((1−θ_s)ε) in M = 4(Y/α)^{m*} | Lemma 8: ‖a‖ₙ/f^{m*} with readout preconditioner in [1/(ε+R), 1/ε]; θ_s, θ_r: fractions of progress / readout budget spent on secant errors | Inherent (exponential). p8: θ_s = 1/2, θ_r = 1 (m* = ⌈4D_*/ε⌉); here both 1/8 |
| α = 2⁻³³ε/D_* | Lemma 7 small path (‖Δh‖ₙ ≤ 146 S/ε ≤ Z₀/2), Phase I sum with Z ≥ 2⁻⁸ | Shape ε Z₀³/D_* inherent; Z₀² ≥ 2⁻¹⁴ is a crude Chebyshev constant (true ≈ 0.3). 2⁻⁴⁰ → 2⁻³³ here |
| ν = α/M | Phase II: Z ≥ f/‖a‖ₙ | Inherent |
| S̄ ∝ D_*Y/ν² (M²) | path length with worst-case Z = ν per step | Inherent (factor 4 slack: Z ≥ 2ν by (8.8)) |
| P ∝ M S̄/ε (M³), L ∝ S̄/ε (M²) | ‖A‖ and ‖a‖₄ by summing step norms | Slack: triangle inequality over all steps |
| C ∝ P³ M L (M¹²) | (5.18) first-layer Hölder error, √(P+1) ≤ P+1, d_* ≤ √d_* | Slack: P^{5/2} reachable |
| (·)² in Δ_* (M⁻²⁸ total) | √d_* from the Hölder modulus of D under ‖·‖₄ | Inherent to ‖·‖₄ control (no ‖a‖_∞) |
| 1 − β₁ (linear) | history age 2/(1 − β₁) | Mild |
| init width n ≳ 16/α² | Chebyshev on \|f₀\| ≤ α/4 (Gaussian tail: same order) | Inherent to the event |

**Gap for a practical version.** (G1) On E_n, for every n, every β₂ ∈ (0, 1) and 0 < η ≤ η₁ with
η₁ ≥ poly(ε, 1 − β₁, 1/Y): inf_t ‖z_t‖ₙ ≥ c(ε, Y) with c ≥ 1/poly(1/ε, Y), proved without the bound ‖a_t‖ₙ (feature
non-collapse under entrywise Adam), or sup_t ‖a_t‖ₙ ≤ poly(Y, 1/ε) directly. This removes (Y/α)^{m*} and makes η₀
polynomial in ε, 1 − β₁, 1/Y. (G2) A pre-anchor argument from |f₀| = O(n^{−1/2}) without the small-path
perturbation bound, so α no longer scales like ε Z₀³. (G3) A linear secant error (control of Δh beyond ‖·‖₂, or of
‖a‖_∞): η₀ ∝ α¹²M⁻¹⁸, log η₀ × ≈ 0.56. Even with G1–G3 η₀ is polynomially small; η = Θ(ε) needs a stability
argument (§8: local normal stability needs ηK/ε < 2(1+β₁)/(1−β₁)).
