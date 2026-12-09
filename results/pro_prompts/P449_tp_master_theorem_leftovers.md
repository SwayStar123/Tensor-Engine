# P449 — Tensor Programs Master Theorems: the open leftovers (normalised feedback, beyond-PL degrees, zero pivots, exact exponents)

Please give complete proofs or explicit counterexamples, with every key step. For each target give a verdict: **PROVED**
(with exactly the hypotheses used), **REFUTED** (with a concrete counterexample and the strongest true replacement), or
**OPEN** (with what you could show). Aim for the complete end-goal theorem of each target, not the next increment, and go
further where the mathematics leads: generalise, find the characterisation rather than a sufficient condition, and say
what the most valuable next result is. The givens in §2 are refereed: use them, do not re-derive them. The targets are
ordered by value; spend effort accordingly.

## 1. Setting

**Square NETSOR⊤⁺ programs (G5).** Width n. Matrices A_m = W_m/√n, W_m with iid N(0,1) entries, mutually independent;
each may be used any number of times in either orientation A or Aᵀ. G-var k: g^k = A_{m_k}^{τ_k} x_k with
x_{k,i} = φ_k(u_i^{(k−1)}; θ_{n,k}), the G-row u_i^{(k)} = (g^1_i, …, g^k_i). Interleaved scalar instructions: constants;
moments θ_{n,ℓ} = (1/n)Σ_i ψ_ℓ(u_i^{(k_ℓ)}; θ_{n,<ℓ}); scalar maps θ_{n,ℓ} = Φ_ℓ(θ_{n,<ℓ}) (Borel, continuous at the
limit θ*). φ, ψ are jointly Borel; the constant vector is φ ≡ 1.

**Limit.** Population regression recursion: x*_j(u) = φ_j(u^{(j−1)}; θ*_j); retained bases S_{X,k} = {j < k : same
matrix and orientation class as k, q*_j > 0}, S_{U,k} = {t < k : opposite orientation, q*_t > 0} with positive-definite
Grams C*_k, D*_k; c*_k = C*_k⁻¹ E[X x_k]; residual R*_k = x*_k − c*ᵀX, q*_k = E(R*_k)²;
d*_k = D*_k⁻¹ E[u_t R*_k] (0 if q*_k = 0); a*_k(u) = Σ c*_{k,a} u_a + Σ d*_{k,t} x*_t(u);
μ_k = Law(U, a*_k(U) + √q*_k N), N ~ N(0,1) independent; θ*_ℓ = E_{μ_k} ψ_ℓ(·; θ*_{<ℓ}). **Positive pivots**
P_k = {j ≤ k : q*_j > 0}; **zero pivots** Z₀ = {q*_j = 0}. μ_{P_k} is equivalent to Lebesgue measure and μ_k is its
pushforward under a linear embedding ι*_k. Prefix rank-stability event R_n := ∩_{m∈Z₀}{x_m ∈ span{x_a : a ∈ S_{X,m}}}.

**Hypotheses used below.**
- *(H1), L¹ parameter control at θ*:* F locally uniformly polynomially bounded (|F(u;θ)| ≤ A(1+‖u‖)^p for
  ‖θ − θ*‖ ≤ r₀) and Borel D_r ≤ A(1+‖u‖)^p with |F(u;θ) − F(u;θ*)| ≤ D_r(u) off a μ_k-null set for θ ∈ B̄(θ*, r),
  E_{μ_k} D_r → 0 (no continuity in u).
- *(H2)(a'-red):* at each zero pivot k, on the reduced space u_P and for θ near θ*_k, an exact relation
  x̂_k(u_P;θ) = Σ_a c_{k,a}(θ) x̂_a(u_P;θ) off a μ_{P_{k−1}}-null set, Borel coefficients (continuity and c_k(θ*) = c*_k are
  derived, not assumed). *(H1-comp):* the composed observable F(ι_k(θ)u_P; θ) satisfies (H1) at (μ_{P_k}, θ*).
- *(H2)(b):* an oscillation envelope in the zero-pivot coordinates only: with u = (u_P, u_Z) and surrogate
  u_Z* = A*_k u_P, Borel ω_r ≤ A(1+‖u_P‖)^p, E ω_r → 0, |F(u_P, v_Z; θ) − F(u_P, A*_k u_P; θ*)| ≤ ω_r(u_P) for
  ‖v_Z − A*_k u_P‖ ≤ r, θ ∈ B̄(θ*, r).
- *(H-cont) of degree p:* |F(u;θ)| ≤ A(1+‖u‖)^p near θ*, and Borel D_r ≤ A(1+‖u‖)^p, E D_r → 0, with
  |F(u';θ) − F(u;θ*)| ≤ D_r(u) for ‖u' − u‖ ≤ r, θ ∈ B̄(θ*, r), off a null set (joint continuity at a.e. u; covers
  thresholds 1{u > θ} with no atom at θ*, |u|^α, α < 1).
- *"Rate":* P(|(1/n)Σ_i f(u_i;θ_n) − E_{μ_K} f(·;θ*)| ≥ ε) ≤ C(ε, s) n⁻ˢ for every ε, s (hence a.s. under every
  coupling).

**VarDim (G9 and VarDim G5).** Classes c ∈ C with widths n_c; ν := min n, ρ_c = n_c/ν. An A_m from class d to class c is
n_c × n_d with iid N(0, σ_m²/n_d) entries, the same variance in both orientations. Balanced box
𝓑_R = {n : n_c ≤ R·ν ∀c}, K_R = {ρ ∈ [1, R]^C : min ρ = 1}. Ratio schedule: n_c(m)/w_m → ρ_c. **Complete convergence:**
Σ_m P(|dev_m| ≥ ε) < ∞ ∀ε. **PL(p):** |φ(x) − φ(y)| ≤ L‖x − y‖(1 + ‖x‖^p + ‖y‖^p). Program: D MatMuls
g^t = M_t h^{t−1}, M_t ∈ {A_{m(t)}, A_{m(t)}ᵀ}, inputs constant or Nonlin h^{t−1} = φ_{t−1}(g^s, s ∈ in(t−1); μ), moments
μ_j = (1/n_{c_j})Σ_α f_j(·; μ_{<j}) (feedback allowed). Test ψ jointly PL(p_ψ); p_out := max(p_ψ, p) if ψ reads
(transitively) a terminal moment depending on g^D, else p_ψ. dev(n) := Ave_c(n;ψ) − ℓ_c(n/ν;ψ), ℓ_c from Yang's Z
recursion (with Ż for transposes). **Exponent:** β(𝒫, ψ) is the supremum of β with
P(|dev(n)| ≥ ε) ≤ C exp(−c ν^β) for every ε on 𝓑_R, ν ≥ N₀; β*(𝒦) the same uniformly over a class.

**Per-program invariants.** S_t^= := {s < t : m(s) = m(t), σ_s = σ_t}, S_t^⊥ := the opposite-orientation reuses.
supp_h(t−1) := ∪_{s∈in(t−1)} supp_g(s); S̃_t^⊥ := {r ∈ S_t^⊥ : r ∈ supp_h(t−1)};
supp_g(t) := {t} ∪ ∪_{r∈S̃_t^⊥} supp_h(r−1). Spike degrees: d_h(t−1) := 0 if in(t−1) = ∅, else
(p_{t−1}+1)·max_{s∈in(t−1)} d_g(s); d_g(t) := max(1, max_{r∈S̃_t^⊥} d_h(r−1)).
β_graph := min(1, min_{t: d_h>0} 1/d_h(t−1), min_j 2/((q_j+1) d_g(in f_j)), 2/((p_ψ+1) d_g(in ψ))). The unconditional
degrees d̃ are the same except d̃_g(t) = 1 if S_t^⊥ = ∅, else max(1, max_{r∈S̃_t^⊥} d̃_h(r−1),
max_{k∈in(t−1), S_k^⊥≠∅} d̃_g(k)); β_uncond ≤ β_graph. **(MDT)**: ∀t with S_t^⊥ ≠ ∅, ∀k ∈ in(t−1) with S_k^⊥ ≠ ∅:
d_g(k) ≤ d_g(t). **(LND)**: for each (m, σ) the limit Gram (E[H^{r−1}(ρ)H^{r'−1}(ρ)])_{r,r'} is positive definite
for every ρ ∈ K_R.

## 2. Givens (refereed)

**G5 (square, any transposes, φ, ψ jointly Borel, Φ Borel and continuous at θ*):**
- **Thm 1.1B.** Under (H1-comp) for every φ_k and ψ_ℓ, (H2)(a'-red) at every zero pivot and Φ_ℓ continuous at θ*:
  every jointly Borel test f with (H1-comp) at (μ_K, θ*) converges at rate, and P(|θ_{n,ℓ} − θ*_ℓ| ≥ ε) ≤ C n⁻ˢ.
  (H1) + exact constant-coefficient zero-pivot relations imply (H2)(a'-red) + (H1-comp); (H2)(b) alone does not imply
  (H2)(a'-red).
- **Thm 1.2 (repaired).** Partition Z₀ = Z_ex ⊔ Z_dead. Assume: exact relations on Z_ex holding for **all** values of the
  dead coordinates; non-reuse: for k ∈ Z_dead, A_{m_k} is used by no later instruction in either orientation; joint
  (v_dead, θ)-oscillation envelopes ω_r(u_P) with polynomial bounds including ‖v_dead‖, E ω_r → 0, for every φ, ψ, f.
  Then rate for f and θ_n. (The condition is sufficient only; "iff no inexact zero pivot's matrix is reused" is false.)
- **Thm 1.3.** If every φ_k, ψ_ℓ satisfies (H2)(b), then for every (H2)(b) test
  P(R_n ∩ {|avg − limit| ≥ ε}) ≤ C n⁻ˢ; so rate if P(R_nᶜ) = O(n⁻ˢ) ∀s, and a.s. / in probability under any coupling
  with 1_{R_nᶜ} → 0 a.s. / in probability.
- **Thm 2.1 (moment-free, φ Borel polynomially bounded).** For Borel f ≥ 0 with E_{μ_K} f = 0,
  P(∃i : f(u_i) ≠ 0) ≤ C₀(𝒫, s) n⁻ˢ (C₀ independent of f); exact a.s. limit relations hold on every row at the same
  rate; ker and rank of empirical Grams equal the limit's.
- **Thms 3.1–3.3 (VarDim feedback on boxes).** Thm 1.1B's conclusion with local uniform tails K₀(min n)⁻ˢ near a
  ratio, continuity of θ*(r) and of the limit on B_R, uniform moving-centre tails on 𝓑_R, a.s. on summable schedules;
  under (H1)_r + (H2)(a)_r on all of B_R the zero-pivot pattern and c* are constant on B_R.
- **Thm 4.1.** Controlled envelopes A exp(B‖u‖^β), β < 2, with (H1-ctrl-comp) + (H2)(a'-red): square with one
  orientation per matrix, and unbalanced **forward** VarDim.
- **Thm 4.2 (rank-free).** Square or VarDim on 𝓑_R, arbitrary transposes, no rank stability, no (H2): every φ_k
  (H-cont) of degree ≤ 1, every ψ_ℓ and the test (H-cont) of degree ≤ 2, Φ continuous at θ* ⇒ rate (square), and
  continuity of θ*(r) with uniform K(min n)⁻ˢ tails (VarDim).
- **Prop 6.1.** Neither (H1-comp) nor (H2)(a'-red) is literally necessary: F(u;θ) = 1{u − θ ∈ ℚ} on g¹ = A1 fails (H1)
  but sup_θ |avg| ≤ 1/n a.s.; h² = 1 + m_n g¹ (m_n = mean g¹), g² = Ah², h³ = g¹, g³ = Ah³ fails (H2)(a'-red) but
  (g¹, g³) is moment-free. For g¹ = A1 alone a test survives every scalar extension θ_n → θ* at every rate iff it is an
  every-order local uniform Glivenko–Cantelli class.
- **Parameter-controlled class (later answer, refereed).** In probability on the square class: convergence iff uniform
  empirical moment bounds hold; one orientation per matrix (or opposite-orientation rank stability) gives every
  polynomial degree; and a mixed-growth rule: coordinates before any opposite-orientation use, or pivot-stable, may have
  high degree, the others linear inputs and quadratic moments.

**G9 (VarDim NETSOR⊤, constant initial vectors, any reuse, feedback allowed):**
- **Thm T2 (class exponent).** For p, p_ψ ∈ ℕ₀ and every D ≥ 1:
  P(|dev(n)| ≥ ε) ≤ C exp(−c ν^{β*}), β*(D, p, p_out) = min(1, (p+1)^{−⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D−1)/2⌋})), with
  matching witnesses, so β* is exact. **Thm T3:** on every ratio schedule, a.s. under every coupling ⇔
  Σ_m exp(−c w_m^{β*}) < ∞ ∀c > 0.
- **Per-program bounds.** β(𝒫, ψ) ≥ β_uncond unconditionally (proof sketched as a delta over the class proof);
  (MDT) ⇒ β_uncond = β_graph; β ≥ β_graph under (LND) (plausible, not fully written); β_graph = 1 is attained for every
  live topology; β_graph is attained when the critical refocusing chain, its support trees and the readout path use
  pairwise distinct matrices (one transpose readout of the spike-generating matrix allowed).
- **Thm 5 (L-layer MLP, forward + true backprop, D = 2L − 1), moment-free only.** p = 0 with φ′ bounded Lipschitz:
  β = min(1, 2/(p_out+1)) at every depth; p ≥ 1, φ′ ∈ PL(p−1), L ≥ 3:
  β ≥ min(1/(p_loss+1), 1/(2p+1), 2/((p_out+1)(p+1))). The claimed extension to LayerNorm / RMSNorm feedback is
  **wrong as stated**, the ResNet corollary unproved.
- **Modes (P444).** Bounded tests: "a.s. under every coupling" ⇔ product coupling ⇔ complete convergence; TP3's modes
  (exchangeability, L^r, uniform row means, conditional L¹ under every coupling and sub-σ-algebra sequence, iid limits of
  distinct rows) hold uniformly on 𝓑_R, and conditional a.s. holds when Σ w_m⁻ˢ < ∞, including along balanced sequences
  with non-converging ratios.
- **Normalisation, in probability only.** ε-free RMSNorm / LayerNorm feedback converges in probability under local PL
  at positive limiting denominators; singular normalisations x/m, x·m^{−½} converge on the square class by clamping m
  near m* > 0. No exponent is known for either.

## 3. Known counterexamples (refereed)

- **C2a.** g² = (1 + m_n)g¹, test 1{u₁ ≠ u₂}: θ-dependent zero-pivot coefficient with a discontinuous test.
- **C3.** Inexact zero pivot g² = g¹ + m_n A g¹, A reused at a positive pivot g³ = (1 + θ_{n,4}) A g¹, where a Borel
  scalar map θ_{n,4} = Φ(m_n, θ_{n,2}, θ_{n,3}) decodes the rows through a ℚ-linearly independent Borel code and steers
  every g³_i into a dense G_δ Lebesgue-null set B: the test 1_B(u₃) averages 1 against limit 0 although (H1), (H2)(b)
  and terminal rank stability hold.
- **Original Thm 1.2 counterexample** (A, B independent, no transposes): g¹ = A1, m = mean g¹, h² = 1 + m g¹,
  g² = Ah², g³ = B1, h⁴ = 1 + (g² − g¹), g⁴ = Bh⁴, test 1{u₄ ≠ u₃}: average 1, limit 0.
- **TP3's any-collection rank stability is not implied:** h² = θ_n 1 with θ_n = mean(A1), g² = Ah²: rank 1 a.s.
  against Z^{h²} = 0.
- **Counterexample 3.2 (beyond degree 1).** Square, A, B independent; m₁ = mean(A1) ~ N(0, 1/n);
  x² = ρ(g⁰ − t(m₁)) with ρ a C^∞ ramp and t(m) = √log(e + 1/m²) (a zero limit pivot, X² ≡ 0, with positive empirical
  energy); g³ = Aᵀ(sgn(g²)|g²|^{1/4}). Then (1/n)Σ(g³_i)⁴ → ∞ in probability while E(Z³)⁴ = 0; adding g⁴ = B(g³)² (a
  moment-free quadratic) makes the bounded test e^{−u²} average → 0 against limit 1. For any p > 2,
  φ₃ = sgn·|u|^γ with γ < (p−2)/p makes (1/n)Σ|g³|^p → ∞. It appears to satisfy Thm 4.2's (H-cont) hypotheses at uses
  0–3; check this.
- **C5 (unbalanced transposes).** Widths (N, N²), A of shape N² × N with variance 1/N, g¹ = Aᵀ1, test u₁: the average
  is exactly N(0,1) for every N.
- **C6, C7 (one bad ratio in a box).** R = 2, A of shape n₁ × n₀, variance 1/n₀; g¹ = A1, g² = Aᵀg¹,
  m_n = (1/n₀)Σg² → ρ, h³ = (m_n − 3/2)g², g³ = Ah³: q*₃(ρ) = (ρ − 3/2)²ρ, so with test 1{u₃ ≠ 0} the average is 1
  against limit 0 at widths (2k, 3k); with test 1{θ > 3/2} it tends to Bernoulli(½) in law.
- **The PL-graph bound is not sharp on every topology:** g¹ = A₀1, h¹ = φ(g¹), g² = Ah¹, g³ = Aᵀ1, ψ reads (g², g³):
  the graph gives d_g(3) = p + 1 but g³ is exactly iid N(0,1).

## 4. Targets, by value to the Master Theorems

**T1. Normalised feedback and residual networks (G9 Thm 5's missing half).** Extend the depth-independent MLP
forward + backward exponent to (a) LayerNorm / RMSNorm moment feedback, with **true** backprop including the backward
terms through the normaliser's statistics, and (b) ResNets, plain and pre-norm. x/√μ is not jointly PL near μ = 0: find
the route (a Borel or controlled-envelope argument, a localisation at a positive limiting denominator with a tail bound
on the event μ_n ≤ μ*/2, or another). Give the exact exponent with matching witnesses, or the best lower bound and why
matching fails. Ideally: an exponent for a pre-norm transformer-shaped program (normalisation, attention-free blocks,
residual stream, true backprop).

**T2. Rank-free convergence beyond degree 1 (G5).** Given Counterexample 3.2, find the right hypothesis under which the
rank-free theorem (no rank stability, no (H2)) holds for φ of polynomial degree > 1 and tests of degree > 2 with
transposes: a uniform empirical L^{2q} moment bound derived from a checkable program condition (pivot stability of the
coordinates feeding an opposite-orientation use?), with a proof, and a counterexample for each weaker condition. If
3.2 does not in fact meet Thm 4.2's hypotheses, say so and settle the naive statement.

**T3. Necessity and characterisation with zero pivots and transposes (G5).** Characterise the multi-step programs with
transposes and zero pivots for which every Borel test of u_P (or every every-order local-GC test) converges at every
rate under arbitrary continuous-at-θ* scalar extensions, extending Prop 6.1's one-step characterisation. Decide in
particular when (H2)(b) tests survive reuse of an inexact-pivot matrix (C3 is the obstruction; the suspected mechanism
is an O(n^{−½}) fresh Gaussian direction leaked by a θ- or n-dependent zero-pivot coefficient).

**T4. The per-program exponent when (MDT) and (LND) both fail (G9).** Prove β(𝒫, ψ) ≥ β_graph, or give a program with
β < β_graph. The obstruction: without (LND) the coefficient matrix is not invertible, Δh^{t−1} ≠ 0 enters
(1/√n)⟨G_s, Δh^{t−1}⟩, and Cauchy–Schwarz carries the remainder across a degree drop at a transpose step (a high-spike
g^r feeding, through a linear step, a transpose MatMul of lower degree that feeds a higher-degree Nonlin). Also give
sharp per-program degrees for non-isotropic Nonlins.

**T5. Attainment when the critical paths reuse a matrix (G9).** When β_graph < 1 and every minimising critical path
reuses one matrix at several stages (or along the readout path), prove attainment of β_graph or exhibit a
topology-forced cancellation; ideally characterise the attaining (topology, maps) pairs (the exponent depends on the
maps: generic PL maps attain (p+1)^{−2} on the MLP topology, backprop maps φ′(x)y give 1/(2p+1)).

**T6. VarDim versions of repaired Thm 1.2 and Thm 1.3 (G5).** On balanced boxes and ratio schedules. C6 shows the
zero-pivot pattern, the dead / non-dead partition and the rank event R_n can change with ρ: state the right uniform
hypotheses over B_R and prove the box-uniform rate.

**T7. Feedback with transposes on unbalanced widths (G5).** C5 refutes the naive form. Find the right hypothesis:
which width profiles (e.g. polynomial-ratio sub-lattices max n ≤ (min n)^D) and which matrix-usage graphs (e.g.
transposes only of matrices whose two widths are comparable, or a variance normalisation per orientation) admit
convergence with moment feedback, with proofs and counterexamples at the boundary.

**T8. Bounded-test equivalence (short).** A referee sketched: for bounded tests, conditional a.s. convergence under
every coupling and every sub-σ-algebra sequence ⇔ complete convergence, via
P(|E[X|B] − ℓ| ≥ ε) ≤ (4‖ψ‖_∞/ε)·P(|X − ℓ| ≥ ε/2) (⇐) and B_m = ℱ under the product coupling (⇒). Write the full
proof or find the flaw, and state the sharp unbounded-test version (the sufficient direction there needs
Σ P^{½} < ∞).

## 5. What to return

Per target: the verdict, the theorem with exact hypotheses, the proof with every key step, and for each hypothesis an
example showing it cannot simply be dropped. Then: which results are cleanly formalisable in Lean 4 + Mathlib as stated,
and the most valuable next result toward complete Tensor Programs Master Theorems for transformer-shaped programs.
