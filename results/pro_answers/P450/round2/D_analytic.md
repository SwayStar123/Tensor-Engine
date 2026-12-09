# P450 round 2 / D — analyticity off η = 0, quasi-analytic certificates, curved boundaries, relu discreteness

> **Status note.** Some verdicts here are superseded by later P450 parts; `../../P450.md` (§1 verdicts, §9 cross-check) is authoritative.

Givens used: T3 Thm 1.1, Cor 1.2, Prop 1.3, Lemma 1.4, Thm 1.5 (PROVED after referee); T1c Lemma G, Lemma P (PROVED
after referee); T1c Thm 3.3 and §4.5 weak form **in their GNA formulation, which was added after T1c's referee pass
(P450.md §8) and is not re-refereed**: Cor D4.1 and §5 inherit that status. Scripts: `scripts/round2/d/`
(`borel_check.py`, `pinch.py`, `silu_coeffs.py` with output `silu_coeffs.out`, `silu_fit.py`); the referee's
`scripts/round2/ref_d/` (`silu_phase_fit.py`, rerun by me, and `tanh_rate.py`). Every number below was computed by
these scripts.

## 0. Verdicts

| # | Item | Verdict |
|---|---|---|
| 1 | Smooth φ under SGD, analytic on {η ≠ 0} in general | **OPEN** in general. **PROVED** for the fixed-direction class 𝒟 (Thm D1): a fresh Gaussian may be read by any number of arguments, at any batch size, provided its slope vector is (analytic scalar in c) × (c-free direction); no smoothness of φ needed. Contains T3 Thm 1.5's rank-one cases, T3 Prop 1.3, and every scalar read at θ₁ of a two-layer net (input layer, biases, readout; iid centred Gaussian readout, per-neuron biases) after one SGD step, any B, any loss, **along every lr ray**, and jointly in (η_u, η_v) at η_b = 0 (or (η_b, η_v) at η_u = 0); **not jointly in all lrs** (the direction moves with η_b/η_u). Losses and ρ̄ are analytic functions of 𝒟 scalars. No counterexample: the obstruction is a moving direction (step ≥ 2; a hidden n×n matrix read at θ₁), §1.3 |
| 2 | Quasi-analytic substitute | **Gevrey / Denjoy–Carleman route REFUTED** (Prop D2.0: Prop 1.3's *lower* bound puts F in no quasi-analytic Denjoy–Carleman class at all; G^{3/2} contains e^{−1/η²}). **PROVED instead** (Thm D2, Borel–Laplace form): in 𝒟 along a ray η = tη̂, with tube-holomorphic integrands (tanh, SiLU, GELU, sigmoid, softplus, polynomials) and bounded slopes, every limit scalar is S_ev(t²) + t·S_od(t²) with S(τ) = τ⁻¹∫₀^∞e^{−u/τ}G(u)du, G real-analytic on a neighbourhood of [0, ∞). Hence the formal η-jet at 0 determines the scalar for every η: **jet ≡ 0 ⇔ scalar ≡ 0**, and a nonzero scalar has a discrete zero set in (0, ∞) bounded away from 0. The same holds for analytic functions of such scalars (losses, products, Prop D2.2), hence for ρ̄-numerators and losses. The jet certificate is two-way on 𝒟 even for tanh / SiLU. General: OPEN |
| 3a | SiLU non-analytic at η = 0 | **OPEN** (rigorous); reduced to one function: F analytic at 0 ⇔ the explicit Borel function B(u) = E[φ′(U)φ′(U + √(2u)φ′(U)C)] (C arcsine) is entire of exponential type (Prop D3). The endpoint pinch of B predicts singularities at u* = −4.2060 ∓ 5.4831i (rate 1/|u*| = 0.14471); the computed coefficients follow this rate and phase (odd and even j, to j = 30; the alias 0.292π is excluded) (§3). For tanh the same computation gives u* = −1.461825, rate 0.684076; the coefficients' rate extrapolates to 0.684076 (6 digits), so Prop 1.3's lower-bound constant 0.6829 is numerically within 0.2 % of the true rate (numerical, not proved) |
| 3b | GELU at η = 0 | **PROVED analytic** on 𝒟 along rays under (BS) and (Y) when every integrand is entire of order ≤ 2 and finite type in the tube variables (GELU, GELU′, erf gates, polynomials, products of these), radius ≥ 1/(2AΓ²) in τ = t² (Prop D3′; recovers T3's 0.8858). Deeper GELU compositions (GELU∘GELU, infinite order): **OPEN** |
| 4 | Curved boundaries, scale-invariant optimizers | **CONDITIONAL** on the imported theorems (CM1), (CM2) in the form quoted from memory (§4.1; the "distinct pairs" and strong-unit form of (CM2) are unverified and used in the α ≡ 0 step), for the semialgebraic class SA (Thm D4): Gaussian expectations of f(c, x)·1_{A(c)}(x), f and the defining polynomials of A(c) semialgebraic in x with coefficients analytic in c, are real-analytic off a closed null set; with GNA′ (and T1c Thm 3.3's non-re-refereed GNA induction) this gives the per-component dichotomy for Adam / Lion histories of any length and any batch size **on vector parameters** (input layers, biases, gains, readouts), ReGLU gates, square-root normalisers, and every PA member. Given (CM1), (CM2) as quoted, the proof is complete (referee). **OPEN**: hidden n×n matrices under entrywise optimizers at B > 1 or with history ≥ 2, where a kink argument contains an outer integral (a constructible but non-subanalytic function of the row variables) |
| 5 | relu / SGD exceptional set discrete | **OPEN**. **PROVED**: reduction to a Hardy-field property of one-sided germs at stage-j bad points (Prop D5.1); the instance E = ∅ for two-layer nets at k = 2 (iid centred Gaussian readout, per-neuron biases; necessary: T1c CE-3a). An earlier table entry "Prop D5.2" is **withdrawn** (absent from the text and false as phrased: e^{−1/x}sin(1/x) is exponentially flat with accumulating zeros). No accumulation example; the obstruction is closure of the germ class under Gaussian polyhedral integration with escaping vertices |

Engine consequences (§6): on class 𝒟 (along rays) the zero-jet test is a complete decision for k_S = ∞ at k = 2 (two-layer
nets; T3 §1's "not known to be sound" is lifted there); Adam / Lion vector-parameter cells get the dichotomy at every
k and B, conditional on (CM1), (CM2); hidden-matrix Adam / Lion cells beyond PA stay "undetermined off small η".

## 1. Item 1: analyticity on {η ≠ 0}

### 1.1 Class 𝒟 (fixed directions)
Data on an open U ⊂ ℝ^p of constants:
- Y ∈ ℝ^r with a c-free law having all moments, or with density N(y; m(c), Σ(c)), m and Σ ≻ 0 analytic (Lemma G form);
- V = (V₁, …, V_K) iid N(0, 1), independent of Y (the *fresh* Gaussians);
- slopes λ_k : U → ℝ analytic; directions g_k : ℝ^r → ℝ^m Borel with |g_k(y)| ≤ C(1 + |y|)^q, **c-free**;
- integrands H_l(y, z, v) = Σ_{|α|≤d} h_{lα}(y, z) v^α, h_{lα} Borel with |h_{lα}| ≤ C(1 + |y| + |z|)^q, c-free;
  prefactors p_l : U → ℝ analytic.

  s(c) = Σ_l p_l(c) E[H_l(Y, Σ_k λ_k(c) g_k(Y) V_k, V)].

Each fresh V_k may enter any number of arguments (the m coordinates of z), with the c-dependence of its slope vector
confined to one scalar λ_k(c). T3 Thm 1.5 needs Σ_jQ_kj ≻ 0 (one argument per fresh coordinate); 𝒟 allows the
rank-one conditional covariances λ_k²g_kg_kᵀ.

### 1.2 Theorem D1 — PROVED
s is real-analytic on U* := {c ∈ U : λ_k(c) ≠ 0 for every k}. (D1 is a statement about the expectation s. When s is
read as the TP limit of a program, the identification needs T1a Thm C, i.e. Tier 1 and KinksOK — no atoms of the kink
arguments — at each c; this is checked per instance, see §1.3.)

*Proof.* Fix c₀ ∈ U*. Substitute w_k = λ_k(c)V_k:
s(c) = Σ_{l,α} p_l(c) λ(c)^{−α} ∫ E_Y[h_{lα}(Y, Σ_k g_k(Y) w_k) w^α] Π_k N(w_k; 0, Λ_k(c)) dw, Λ_k := λ_k².
The integrand depends on c only through the densities (and, in the Gaussian-Y case, through N(y; m(c), Σ(c))).
Complexify c in a polydisc D around c₀ on which |Λ_k(c) − Λ_k(c₀)| ≤ Λ_k(c₀)/4. Then Re(1/Λ_k) ≥ 1/(2Λ_k(c₀)) and
|Λ_k|^{−½} ≤ 2Λ_k(c₀)^{−½}, so |N(w; 0, Λ_k(c))| ≤ 2√2 N(w; 0, 2Λ_k(c₀)); the Y-density is dominated the same way
(T1c Lemma G). The dominating function E_Y|h(Y, Σg_kw_k)||w^α| Π N(w_k; 0, 2Λ_k(c₀)) is integrable (polynomial growth,
all moments). The integrand is holomorphic in c for each (y, w), and λ^{−α}, p_l are holomorphic on D. Fubini and
Morera give holomorphy of s on D. ∎

Hypotheses: c-free directions *necessary for this proof* (§1.3); λ_k ≠ 0 *necessary* (Prop 1.3: non-analytic at
λ = 0 for tanh); polynomial growth *for convenience* (any growth integrable against N(0, 2Λ(c₀)) works); no smoothness
of φ is used (relu is covered).

### 1.3 Instances, and where the class ends
**Two-layer nets, one SGD step, any batch B (PROVED via D1).** f(ξ) = n⁻¹Σ_i v_iφ(u_i·ξ + b_i), u_i ∈ ℝ^d iid
N(0, σ_u²I), b_i iid N(0, σ_b²), v_i iid N(0, σ_v²), one SGD step with per-coordinate lrs η_u, η_b, η_v (μP),
loss Σ_bℓ(f(ξ_b), y_b), φ globally Lipschitz (Tier 1; T1a Thm C gives the limits). With Y = (U, B), the fresh
Gaussian V (readout init), χ̊_b = ℓ′(f̊₀(ξ_b), y_b) and h_b = U·ξ_b + B, the post-step preactivation and readout are
h′(ξ) = U·ξ + B − V·g_ξ(Y),  g_ξ(Y) = Σ_b χ̊_b φ′(h_b)(η_u ξ_b·ξ + η_b),  V′ = V − η_v Σ_b χ̊_b φ(h_b).
Every scalar read at θ₁ (outputs f₁(ξ), losses through an analytic ℓ, ρ̄-numerators of ΔU·ξ, Δv·φ(h), moments
n⁻¹Σψ(h′, V′)) is in 𝒟 with one fresh Gaussian and slope vector (g_ξ)_ξ over the read points. Conclusions:
- along every ray (η_u, η_b, η_v) = t(η̂_u, η̂_b, η̂_v): analytic in t ≠ 0 (λ = t);
- jointly in (η_u, η_v) when η_b = 0 (λ = η_u, η_v polynomial), or in (η_b, η_v) when η_u = 0; jointly in
  (η_u, η_v, y) at B = 1 when η_b = 0 (λ = η_uχ̊(y)), or for the single read point ξ = ξ₁ (λ = χ̊(η_u|ξ₁|² + η_b));
- **not** jointly in (η_u, η_b): the slope vector η_u a_ξ(Y) + η_b c(Y) changes direction with η_b/η_u as soon as
  there are ≥ 2 read points or B ≥ 2 (T3 Cor 1.6's obstruction);
- this includes relu: two-layer relu nets after one SGD step have no exceptional η in (0, ∞), refining T1c §4.5 there.
  KinksOK holds: h′(ξ) = U·ξ + B − Vg_ξ(Y) has no atom (given Y with g_ξ(Y) ≠ 0, V is continuous; on {g_ξ = 0},
  P(U·ξ + B = 0) = 0 when σ_b > 0 or ξ ≠ 0), so T1a Thm C identifies the limit at every η.
- *Necessary model hypothesis.* The c-dependence must ride on a fresh centred Gaussian (or polynomial prefactors).
  T1c CE-3a under SGD (frozen u, deterministic readout, shared scalar biases) is a two-layer relu net with a C² kink at
  η* = β₀/(χ₀P(Z > −β₀)) at k = 2. So "no exceptional η at k = 2" holds for the stated model (iid centred Gaussian
  readout, per-neuron biases; σ_v = 0 is trivially fine, all scalars are then polynomial in t) and is false without it.
- Losses ℓ(f₁(ξ), y), products of 𝒟 scalars and ρ̄ = N/√(q₁q₂) are analytic functions of 𝒟 scalars, so they are
  analytic on t ≠ 0 wherever the outer function is (energies q_i > 0); for the jet test see Prop D2.2.

T3 Prop 1.3 is the case d = 1, B = 1, η_b = η_v = 0, σ_b = 0.

**Where 𝒟 ends (the obstruction, made precise).** The proof needs, for each fresh Gaussian, a slope *direction*
independent of c. It fails in exactly two ways in SGD programs:
1. *Step ≥ 2.* After two steps the input-layer argument is U·ξ − V(t g₁(Y) + t² g₂(Y, …)) + …: the direction
   (g₁ + t g₂) moves with t, and at real t₀ where it vanishes for some Y the conditional variance leaves every sector
   for complex t near t₀ (T3 Cor 1.6's obstruction).
2. *Hidden matrices read at θ₁.* Ẑ^{W₀x₁} is a new Gaussian whose covariance with Ẑ^{W₀x₀} is E[Z^{x₀}Z^{x₁}](t), a
   non-affine function of t; no c-free change of variables makes its law c-free.
*Heuristic (not a proof).* In case 1 the complexified integral is not holomorphic: tanh's poles are reached on a
(U, V)-set whose ∂̄-mass at Im t = ε is ≍ exp(−a/ε²). The real function is still analytic wherever the density of
the vanishing locus t*(Y) is real-analytic, because the Cauchy transform of that ∂̄-measure then continues across ℝ;
the expected exceptional set is the set of critical values of t*(·), which is closed and null. So the conjecture of
T3 Cor 1.6 is plausible, and a counterexample would need a non-analytic distribution of vanishing slopes.

## 2. Item 2: a quasi-analytic substitute

### 2.0 Proposition D2.0 — the Gevrey / Denjoy–Carleman route is REFUTED
Prop 1.3 gives the *lower* bound |c_j| ≥ C j^{−b} j! κ^j for the coefficient of a^{2j+1}, so
|F^{(m)}(0)| ≥ C(m!)^{3/2}A^m for odd m: the best Gevrey class that can contain these TP limits is G^{3/2} = C{(m!)^{3/2}}. By Denjoy–Carleman, C{M_m}
is quasi-analytic iff Σ M_{m−1}/M_m = ∞; here Σ m^{−3/2} < ∞, so G^{3/2} is not quasi-analytic, and indeed
e^{−1/η²}·1[η > 0] ∈ G^{3/2} (standard: e^{−x^{−α}} ∈ G^{1+1/α}) is flat and nonzero. A Gevrey bound alone can
therefore never certify "zero jet ⇒ zero limit". The same holds for **every** Denjoy–Carleman class C{M} ∋ F:
its log-convex regularisation also satisfies M_m ≥ c(m!)^{3/2}A^m; μ_m = M_m/M_{m−1} is nondecreasing with
M_m ≤ M₀μ_m^m, so μ_m ≥ c′m^{3/2} and Σ1/μ_m < ∞, i.e. C{M} is not quasi-analytic. What works is analyticity in a half-plane of 1/τ (Watson–Nevanlinna–
Sokal type), which is what 𝒟 provides; it is proved directly below without citing Sokal.

### 2.1 Hypotheses (on top of 𝒟, along a ray λ_k = tλ̂_k; absorb λ̂_k into g_k; prefactors p_l polynomial in t)
- **(T) tube.** For each y, z ↦ h_{lα}(y, z) extends holomorphically to T_ρ = {z ∈ ℂ^m : |Im z|_∞ < ρ} with
  |h_{lα}(y, x + iw)| ≤ C(1 + |y| + |x|)^q on T_ρ. Holds with the stated ρ for tanh (ρ < π/2), sigmoid,
  SiLU and softplus (ρ < π), GELU and erf (any ρ), polynomials, their derivatives and products, with affine
  arguments; compositions (tanh∘SiLU, …) satisfy (T) for some smaller ρ > 0 (e.g. Im SiLU(x + iw) ≈ w·SiLU′(x)).
- **(BS) bounded slopes.** sup_y ‖A(y)‖_op ≤ Γ, A(y) := [g₁(y) … g_K(y)] ∈ ℝ^{m×K}.
- **(Y)** the law of Y is t-free.

ℒ := {S : S(τ) = τ⁻¹∫₀^∞ e^{−u/τ}G(u)du, G real-analytic on a neighbourhood of [0, ∞), with G and its derivatives
polynomially bounded on [0, ∞)}. ℒ is a vector space and τℒ ⊂ ℒ (τ·S_G = S_{G̃}, G̃(u) = ∫₀^uG, by one integration
by parts).

### 2.2 Lemma D2.1 (Borel–Laplace form) — PROVED
Under (T), (BS), (Y), s(t) := E[H(Y, tA(Y)V)] (no V-prefactor) equals S(t²) with S ∈ ℒ.

*Proof.* Let (V, V′) ∈ ℝ^{2K} iid N(0, 1), 2T := |V|² + |V′|² (T ~ Gamma(K, 1)) and ζ := V/√(2T); ζ is the first K
coordinates of a uniform point of S^{2K−1}, independent of T, with |ζ| ≤ 1 and ζ ↦ −ζ in law. So tV = √(2t²T)·ζ.
Put β(σ) := E[H(Y, σA(Y)ζ)]. For |Im σ| < ρ/Γ the argument lies in T_ρ (|Im(σAζ)| ≤ |Im σ|Γ), so by (T) and
dominated convergence plus Morera β is holomorphic on that strip, polynomially bounded on closed sub-strips, and even.
Hence b(u) := β(√(2u)) is well defined and holomorphic on the parabolic region N := {u : |Im √(2u)| < ρ/Γ} ⊃ [0, ∞)
(an even holomorphic function of σ is a holomorphic function of σ²). N contains a disc of fixed radius around every
u ≥ 0, so Cauchy's estimates bound b and its derivatives polynomially on [0, ∞). By Fubini, s(t) = E_T b(t²T), and
for τ > 0, with f(u) := u^{K−1}b(u)/(K−1)! (f^{(i)}(0) = 0 for i ≤ K − 2) and K − 1 integrations by parts,
S(τ) := E_T b(τT) = τ^{−K}∫₀^∞ f(u)e^{−u/τ}du = τ^{−1}∫₀^∞ e^{−u/τ} f^{(K−1)}(u) du, and G := f^{(K−1)} has the
required properties. ∎

### 2.3 Theorem D2 (jet uniqueness) — PROVED
Let s be a 𝒟 scalar along a ray under (T), (BS), (Y). Then:
(a) s(t) = S_ev(t²) + t·S_od(t²) with S_ev, S_od ∈ ℒ.
(b) Each S ∈ ℒ is C^∞ on [0, ∞) with S^{(j)}(0) = j!·G^{(j)}(0), holomorphic on {Re(1/τ) > 0} (so real-analytic on
    (0, ∞)).
(c) **If the formal η-jet of s at 0 vanishes, s ≡ 0 for every t ∈ ℝ.**
(d) If s ≢ 0, its zero set in ℝ is discrete in ℝ∖{0} and does not accumulate at 0.

*Proof.* (a) Stein's identity E[V_kφ(V)] = E[∂_{v_k}φ(V)] removes a prefactor V_k at the cost of a factor t and the
derivative g_k·∇_zh, which satisfies (T) on T_{ρ/2} with the same growth (Cauchy's estimate on polydiscs of radius
ρ/2). By induction s = Σ_j t^j s_j with s_j as in Lemma D2.1; collect even and odd j and use τℒ ⊂ ℒ.
(b) S(τ) = ∫₀^∞ e^{−x}G(τx)dx; differentiate under the integral (polynomial bounds). Holomorphy: the Laplace integral
converges absolutely and locally uniformly on Re(1/τ) > 0.
(c) The jets of the even part S_ev(t²) and of the odd part tS_od(t²) vanish separately, so by (b) every G^{(j)}(0)
vanishes for both G's. G is analytic on a connected neighbourhood of [0, ∞), so G ≡ 0, S ≡ 0, and s(±t) = 0.
(d) On t > 0 (and t < 0) s is real-analytic by (b). By (c) some jet coefficient a_m ≠ 0, so s(t) = a_mt^m(1 + o(1)). ∎

The jet coefficients in (c) are the formal derivatives of T3 Thm 1.1 (both equal j!G^{(j)}(0) by (b)).
Hypotheses: (T) *necessary* in kind (relu: non-smooth at t = 0, Ex 4.6's t^{3/2}; an integrand smooth but not
analytic in z, e.g. e^{−1/z²}1[z > 0], destroys the analyticity of G); (BS) *for convenience*: with Gaussian slopes
the strip of β shrinks like ρ/|A(Y)| and the proof gives no neighbourhood of [0, ∞) (whether D2 survives is OPEN);
(Y) *necessary for this proof* (it is what fails at step ≥ 2, §1.3).

### 2.4 Proposition D2.2 (analytic functions of 𝒟 scalars) — PROVED
Let s₁, …, s_r be scalars as in Thm D2 and Ψ real-analytic on an open W ⊂ ℝ^r containing s(0). If the formal jet of
Ψ∘s at t = 0 vanishes, then Ψ∘s ≡ 0 on the connected component of {t : s(t) ∈ W} containing 0. Hence the two-way jet
test applies to losses ℓ(f₁, y), products such as χ₁·(…), and ρ̄ (whose zero set is that of its numerator where the
energies are > 0).
*Proof* (the referee's argument, written out). Put L[f](τ) := ∫₀^∞e^{−u/τ}f(u)du. For S_G ∈ ℒ, integration by parts
gives S_G = G(0) + L[G′]; L[f₁]L[f₂] = L[f₁∗f₂] (Laplace convolution in p = 1/τ), and f₁∗f₂ is analytic on the convex
region N and polynomially bounded on [0, ∞). So 𝒜 := ℂ + L[·] is an algebra, and by Thm D2(a)
s_i(t) − s_i(0) = A_i(t²) + tB_i(t²) with A_i = L[a_i], B_i ∈ 𝒜, a_i analytic on N. Expand
Ψ(s(0) + x) = Σ_α c_αx^α, |c_α| ≤ Cδ^{−|α|}; then x^α = P_α(t²) + tQ_α(t²) with P_α, Q_α ∈ 𝒜 (t² = τ is absorbed by
τL[f] = L[∫₀^uf]). On every segment [0, u] ⊂ N with |a_i|, |b_i| ≤ M one has |f^{∗k}(u)| ≤ M^k|u|^{k−1}/(k−1)!, so the
Laplace-side series Σ_α c_α(·) converge locally uniformly on N to functions Φ_P, Φ_Q analytic on N with growth
≤ Ce^{C′|u|}. Fubini then gives Ψ(s(t)) = Ψ(s(0)) + L[Φ_P](t²) + t·(c + L[Φ_Q])(t²) for 0 < t² < τ₀. A vanishing jet
forces all Taylor coefficients of Φ_P, Φ_Q at 0 (and the constants) to vanish, so Φ_P = Φ_Q = 0 on N and Ψ∘s = 0 on
(0, √τ₀); Ψ∘s is real-analytic on t > 0 where s ∈ W (Thm D2(b)), so it vanishes on the component. Same for t < 0. ∎

**Consequence (two-layer nets, k = 2).** For every scalar of §1.3 along a ray, and every analytic function of such
scalars (Prop D2.2), with φ ∈ {tanh, SiLU, GELU, sigmoid, softplus}: the TP limit is ≡ 0 iff its η-jet at 0 is zero; otherwise (LA) at step 2 holds for every t > 0 off a
discrete set bounded away from 0. This makes T3 Cor 1.2's one-way certificate two-way on 𝒟, and answers T3 §1's
"deciding k_S = ∞ by jets is not known to be sound" positively on 𝒟. The jet test is decidable when the coefficients
are exact (T2 C5).

**Check (`borel_check.py`).** For the Prop 1.3 scalar S(τ) = E[φ′(U)φ′(U + √τφ′(U)W)] (K = 1, so
G(u) = B(u) := E[φ′(U)φ′(U + √(2u)φ′(U)C)], C = cos Θ arcsine): direct quadrature vs E_T B(T) agree to 10 digits at
τ = 0.3, 1.0 (tanh 0.4109878007, 0.3451039579; SiLU 0.3697650398, 0.3524533853; GELU 0.4281320261, 0.3885718955)
and to 2·10⁻⁹ at τ = 2.5; a polynomial fit of B near 0 returns c₀, c₁, c₂ = 0.4644, −0.2402, 0.3197 (tanh, T3's
values), 0.3795, −0.0353, 0.0100 (SiLU), 0.4559, −0.1089, 0.0618 (GELU).

## 3. Item 3: η = 0 for SiLU and GELU

### 3.1 Proposition D3 (Borel criterion) — PROVED
In the setting of Lemma D2.1 with K = 1, S(τ) = τ⁻¹∫₀^∞e^{−u/τ}b(u)du with b(u) = E[H(Y, √(2u)A(Y)C)], C = cos Θ
(arcsine on [−1, 1]). S is real-analytic at τ = 0 **iff b extends to an entire function of exponential type**; the
radius of S at 0 is then 1/σ, σ the type. For T3 Prop 1.3, F(a) = aS(a²) (Stein) and
**b = B(u) = E[φ′(U)φ′(U + √(2u)φ′(U)C)]**, with Taylor coefficients c_j/j!.
*Proof.* Lemma D2.1 gives the form (G = b at K = 1); by Thm D2(b) the Taylor coefficients of S at 0 are j!·b_j,
where b = Σb_ju^j near 0. If b is entire of type σ, limsup(j!|b_j|)^{1/j} = σ, so
Σ j!b_jτ^j converges for |τ| < 1/σ and equals S for small τ > 0 by termwise Laplace integration (dominated by
Σ|b_j|u^j ≤ Ce^{(σ+ε)u}). Conversely, if S is analytic at 0 with radius R, then |j!b_j| ≤ C(R′)^{−j}, so Σb_ju^j is
entire of type ≤ 1/R′ and equals b near 0, hence on the connected domain N of Lemma D2.1. ∎

So "F non-analytic at η = 0" ⇔ "B has a finite singularity", a statement about one explicit function.

### 3.2 SiLU — OPEN (rigorous), mechanism identified
*Singularity prediction.* B(u) = ∫∫ φ′(U)φ′(U + wφ′(U)C) dμ(U, C), w = √(2u). Its continuation becomes singular
where a pole p of φ′ pinches the (U, C)-contour. ∂_C(U + wφ′(U)C) = wφ′(U) ≠ 0, so the pinch sits at an endpoint
C = ±1 (Landau): U + wφ′(U) = p, 1 + wφ″(U) = 0, u* = w²/2 (`pinch.py`, nearest solutions):

| φ | pole p | u* | 1/|u*| | arg u* |
|---|---|---|---|---|
| tanh (φ′ = sech²) | iπ/2 | −1.461825 | 0.684076 | π |
| SiLU | iπ | −4.205958 ∓ 5.483146i | 0.144707 | ∓0.708282π |

- *tanh, check against a theorem.* Prop 1.3 proves |c_j| ≥ C j^{−b} j! 0.6829^j and T3 / its referee measured
  c_{j+1}/c_j ≈ −0.684j; the pinch gives exactly rate 0.684076 with sign (−1)^j (u* < 0). Prop 1.3's constant
  κ(μ) = 8e²μ²e^{−2μ²−2πμ} is a Laplace-method lower bound. The referee's independent computation (`ref_d/tanh_rate.py`, j ≤ 24) extrapolates
  |b_j/b_{j−1}| to 0.6840759–0.6840765, so the pinch gives the true rate to 6 digits and κ is 0.17 % below it. This is
  numerical: the pinch analysis is a Landau heuristic, not a proof.
- *SiLU, check against the coefficients* (`silu_coeffs.py`, exact Mittag-Leffler form
  φ^{(m)}(x) = −m! Σ_k z_k(x − z_k)^{−m−1}, z_k = iπ(2k+1), 50-digit quadrature). c₀ = 0.3794823516,
  c₁ = −0.03525015647, c₄ = −0.001578186105 (T3 / referee value), c₃₀ = 3307810.386. With the rate and the angle
  fixed at the pinch values, r_j := (c_j/j!)|u*|^j fits a j^{−g}cos(jθ* + φ₀) with a = 0.2610, g = −0.013, max residual
  0.0044 on |r_j| ≤ 0.269 (j = 8, 10, …, 30, `silu_fit.py`; e.g. r₂₄ = −0.0035 vs fit −0.0053, r₂₆ = −0.2625 vs
  −0.2620); angles 0.65π / 0.70π / 0.75π give residuals 0.271 / 0.068 / 0.258. Even j alone cannot separate
  θ* = 0.708π from its alias π − θ* = 0.292π (a right-half-plane singularity). With odd j included (referee's
  `ref_d/silu_odd.py`, j = 5 … 26, plus my 28, 30; `ref_d/silu_phase_fit.py`, rerun by me): θ = 0.708282π fits with
  max residual 0.0072 (a = 0.254, g = −0.02), the alias 0.291718π does not fit (0.269), 0.70π / 0.72π give 0.079 / 0.105.
  So c_j ≈ 0.26·j!·0.144707^j cos(0.708282πj + φ₀): divergent, rate and left-half-plane phase as predicted. T3's "≈ 0.155"
  was a cruder estimate of the same rate.
- *What is missing for a proof.* Show that the endpoint pinch at u* is reached on the principal sheet of B and has
  nonzero strength (equivalently, a lower bound |c_j| ≥ C j!ϱ^j on a subsequence, ϱ > 0). Prop 1.3's positivity trick
  is unavailable: tanh's weight sech^{4j+2}γ has positive Fourier transform, SiLU′^{2j+2}γ does not (SiLU′ is not
  even), and the even part of the integrand is killed by parity (SiLU″ is even, with Fourier transform
  π²ω²cosh(πω)/sinh²(πω) > 0, so φ^{(2j+1)} is odd). A rigorous saddle-point bound for the k = 0, −1 Mittag-Leffler
  terms of E[φ′^{2j+2}(U − iπ)^{−2j−2}] is the natural route.

### 3.3 GELU
**Proposition D3′ (finite-type integrands are analytic at η = 0) — PROVED** (on 𝒟 along rays, under (BS) and (Y)). In
the setting of Lemma D2.1, suppose each
h(y, ·) is entire with |h(y, x + iw)| ≤ C(1 + |y| + |x| + |w|)^q e^{A|w|²} (w ∈ ℝ^m, Euclidean norm). Then s(t) is
real-analytic on all of ℝ, and S has radius ≥ 1/(2AΓ²) at τ = 0.
*Proof.* β(σ) = E[H(Y, σA(Y)ζ)] is entire with |β(σ)| ≤ C′(1 + |σ|)^q e^{AΓ²|Im σ|²}; since |Im √(2u)|² ≤ 2|u|,
b(u) = β(√(2u)) is entire of type ≤ 2AΓ², and G = (u^{K−1}b)^{(K−1)}/(K−1)! has the same type. Apply Prop D3's
"if" direction (its proof does not use K = 1 beyond G = b). V-prefactors (Thm D2(a)'s Stein step) keep finite type:
Cauchy's estimate on radius r gives e^{A(|w|+r)²} ≤ e^{A(1+δ)|w|²+C_δ}, so the radius bound holds in the limit δ → 0. ∎
GELU′(z) = Φ(z) + zγ(z) has A = ½ (|γ(x + iw)| = γ(x)e^{w²/2}); in T3's example Γ = sup GELU′ = 1.1289, so the
radius in a = √τ is ≥ 1/Γ = 0.8858, T3's value. Covered: every 𝒟 scalar along a ray, under (BS), (Y), whose integrands are polynomials times
GELU, GELU′, erf of affine arguments (order 2, finite type), hence every scalar of §1.3 for GELU: two-layer GELU nets
are analytic in η at η = 0 at k = 2, along rays.
**Deeper GELU nets: OPEN.** GELU∘GELU is entire of infinite order (GELU(iy) grows like e^{y²/2}), so (D3′) fails, and
Cauchy's estimate with radius ≍ √(log j) bounds the coefficients of its heat series Σ_j τ^jψ^{(2j)}(x)/(2^jj!) only
by j!·C^j(log j)^{−j}, which leaves divergence (non-analyticity at η = 0) possible and expected, but no lower bound is
proved; and deeper nets are outside 𝒟 anyway (§1.3). Engine reading unchanged: jets are one-way for
GELU outside 𝒟, two-way on 𝒟 (Thm D2).

## 4. Item 4: curved boundaries (scale-invariant optimizers beyond PA)

### 4.1 Imported results (o-minimal geometry; quoted, not re-proved)
A *constructible* function on a globally subanalytic set X is a finite sum of finite products of globally subanalytic
functions and logarithms of positive globally subanalytic functions on X.
- **(CM1) Integration.** If f is constructible on X × ℝ^M and f(x, ·) ∈ L¹ for x ∈ X, then x ↦ ∫f(x, y)dy is
  constructible on X (Lion–Rolin, Ann. Inst. Fourier 48 (1998) for subanalytic integrands; Cluckers–Miller, Duke Math.
  J. 156 (2011) for constructible ones).
- **(CM2) Preparation.** For f constructible on X × ℝ there is a finite partition of X × ℝ into subanalytic cells such
  that on each cell A, with base B and a subanalytic center θ : B → ℝ whose graph is disjoint from A,
  f(x, y) = Σ_{i≤N} f_i(x)|y − θ(x)|^{r_i}(log|y − θ(x)|)^{s_i}u_i(x, y), with distinct pairs (r_i, s_i) ∈ ℚ × ℕ,
  f_i constructible on B, and strong units u_i = F_i(φ₁, …, φ_L), φ_l(x, y) = a_l(x)|y − θ(x)|^{ρ_l} bounded on A,
  F_i analytic and nonvanishing on a neighbourhood of the closure of the range of (φ_l) (Lion–Rolin's preparation
  theorem; Cluckers–Miller 2011 for constructible functions).
- **(S)** A globally subanalytic or constructible function on an open set is real-analytic off a closed nowhere dense
  subanalytic subset (standard; logs of positive analytic functions are analytic).
*Caveat.* The exact formulation of (CM2) (in particular "distinct pairs" and the form of the units) is quoted from
memory of these papers and must be checked against the sources before the theorem below is relied on.

### 4.2 Theorem D4 (semialgebraic boundaries) — CONDITIONAL on (CM1), (CM2) as quoted (from memory, unverified), and (S)
Let U ⊂ ℝ^p be open and g : U × ℝ^M → ℝ with |g(c, x)| ≤ C(1 + |x|)^q locally uniformly in c, such that for every
compact box K ⊂ U the restriction of g to K × ℝ^M is globally subanalytic after the compactification
x ↦ x/(1 + |x|²)^{½}. This holds when g is a finite sum of products of polynomials in x, indicators of sets
{P_i(c, x) > 0} (boolean combinations), and algebraic functions of such polynomials (√·, ratios, Q₀ = Σa_lg_l /
(Σb_lg_l²)^{½}), all with coefficients real-analytic on U (on K these coefficients are restricted analytic, and
homogenising in (1 − |y|²)^{½} makes everything semialgebraic in y). Then
I(c) := E[g(c, N)], N ~ N(0, I_M), is real-analytic on U∖Σ, where Σ := {c : I is not analytic near c} is closed and
Lebesgue-null.

*Proof.*
1. *Radial reduction.* I(c) = ∫₀^∞ e^{−ρ²/2}R(c, ρ)dρ, R(c, ρ) := (2π)^{−M/2}ρ^{M−1}∫_{S^{M−1}} g(c, ρθ)dθ. The family
   (c, ρ, θ) ↦ g(c, ρθ) is globally subanalytic on K × (0, ∞) × S^{M−1} (at ρ → ∞ use ρ ↦ 1/ρ and the
   compactification), so R is constructible on K° × (0, ∞) by (CM1), with |R| ≤ C(1 + ρ)^{q+M−1}.
2. *Prepare.* Apply (CM2) to R on K° × (0, ∞) and refine to a cylindrical decomposition. Let Σ_K be the union of
   (i) the base cells of dimension < p, (ii) the subsets of the open base cells where one of the finitely many
   functions f_i, θ, a_l, or a cell wall ζ (the walls over an open base cell are graphs 0 = ζ₀ < ζ₁ < … < ζ_L = ∞)
   is not analytic (closed nowhere dense by (S)), and (iii) for each band and each of its walls ζ, the zero set of
   ζ − θ where ζ − θ ≢ 0 on the component (analytic subset of positive codimension). Σ_K is closed in K°, of dimension
   < p, hence null.
3. *Analyticity off Σ_K.* Fix c₀ ∈ K°∖Σ_K in an open base cell B. The graphs ρ = ζ_i(c) are null in ρ, so
   I(c) = Σ_i ∫_{ζ_i(c)}^{ζ_{i+1}(c)} e^{−ρ²/2}R dρ. On band i, θ lies below the band or above it; take below (the
   other case is symmetric) and put ρ = θ(c) + σ, σ ∈ (α(c), β(c)), α = ζ_i − θ ≥ 0, α and β analytic near c₀,
   and by (iii) either α(c₀) > 0 or α ≡ 0 near c₀.
   - α(c₀) > 0, β < ∞: put σ = α + (β − α)v, v ∈ (0, 1). For complex c near c₀, σ stays in a small complex
     neighbourhood of the compact real segment [α(c₀), β(c₀)] ⊂ (0, ∞), where σ^{r}, log σ are holomorphic, and the
     unit arguments a_l(c)σ^{ρ_l} stay in a small neighbourhood of the closure of their real range, where F_i is
     holomorphic. The integrand is holomorphic in c and uniformly bounded; Morera.
   - α ≡ 0 (**this step uses exactly the unverified features of (CM2): distinct pairs (r_i, s_i) and term-wise
     strong units; without them terms with r_i < 0 could cancel at real c but not at complex c**): put σ = β(c)v. As v → 0 the unit arguments with ρ_l > 0 tend to 0 and those with ρ_l < 0 must have
     a_l ≡ 0 on B (boundedness), so u_i → F_i(…, 0, …) ≠ 0. R is bounded on the band (polynomial bound, finite ρ),
     the pairs (r_i, s_i) are distinct, so at each c the term with the most singular pair among those with
     f_i(c) ≠ 0 dominates as v → 0; boundedness forces r_i ≥ 0 for every term with f_i ≢ 0, so every
     v^{r_i}|log v|^{s_i} is integrable. The factors β(c)^{r_i}, log(β(c)v), a_l(c)β(c)^{ρ_l}v^{ρ_l}
     are holomorphic in c near c₀ with bounds uniform in v ∈ (0, 1); dominated convergence and Morera.
   - β = ∞ (last band): put σ = α(c) + w (or βv-type splitting at w = 1 when α ≡ 0). Bounded unit arguments force
     ρ_l ≤ 0 for a_l ≢ 0, so the units are holomorphic in c uniformly in w ≥ 1, and
     |e^{−(θ+α+w)²/2}| ≤ e^{−(w + Re(θ+α))²/2 + |Im(θ+α)|²/2} dominates the polynomial factors.
   So I is holomorphic near c₀.
4. *Globalise.* Σ ∩ K° ⊂ Σ_K for every box, so Σ is contained in a countable union of null sets; Σ is closed by
   definition. ∎

*Remarks.* No transversality is assumed: Σ absorbs tangencies, collisions of walls and degenerations at infinity
(CE-3b's c = 0 lies in Σ). Pointwise analyticity at a given c₀ needs c₀ ∉ Σ, which (ii)–(iii) make checkable only
through the preparation; the graph-level sufficient conditions of T1c Lemma P (PA: constant minor signs) and of the
shear corollary (one fresh pivot per kink, linear-growth shifts) remain the practical pointwise tests.

### 4.3 Corollary D4.1 (per-component dichotomy, class SA) — CONDITIONAL on (CM1), (CM2) as quoted, in Tier 1; uses T1c Thm 3.3's GNA induction (not re-refereed)
**Class SA.** Programs as in T1c Thm 3.3 (Tier 1; polynomial φ under (MB)) in which, after the analytic Cholesky
standardisation of the base Gaussians, every vector is a semialgebraic function of the base vector N whose
coefficients are earlier scalars, and every scalar is E[semialgebraic function of N]. Concretely:
- nonlinearities relu, leaky relu, |·|, sign, step, polynomials, ReGLU-type products, √ of positive moments (norms);
- updates: SGD / Muon (moments × vectors), sign(χ)sign(r)sign(s) at B = 1, and **Adam / Lion / sign with any history
  length and any batch size on vector parameters and on fan-in-d input layers** (per-coordinate gradients are
  semialgebraic in N — polynomials times step functions for relu; Q₀ and Lion's sign(β₁m + (1−β₁)g) are semialgebraic);
- hidden n×n matrices under entrywise optimizers **only when the outer function F(r) = E_s[Q₀(G(r, s))x(s)] is
  semialgebraic** (Gaussian columns with linear x: F(r) = √(2/π)Σ_s(χ∘r)/‖Σ_s^{½}(χ∘r)‖ at B ≥ 1, sign) **or enters
  later scalars only polynomially** (then the scalar is a joint Gaussian integral over (r, s) of a semialgebraic
  integrand, covered by Thm D4).

**GNA′ (hypothesis, as in Thm 3.3).** On each component of the current good set, every sign / step argument κ has
{N : κ(c, N) = 0} either Gaussian-null or a.s. equal to the zero set of an exact structural zero read identically at
finite n (dead rows, inactive gates).

**Statement.** For an SA program under GNA′ on a connected open U₀ of constants there is an open Ω ⊂ U₀ with closed
null complement on which every limit scalar and every ρ̄_k is real-analytic and NA holds; on each component of Ω each
such function is ≡ 0 or vanishes only on a relatively closed null set.

*Proof.* T1c Thm 3.3's induction with Lemma P replaced by Thm D4. Moments: Thm D4 on a box inside the current Ω_j.
MatMul: analytic Cholesky pivots, as there. Kinks: the atom mass m(c) = μ{κ(c, ·) = 0} is an SA integral, analytic off
a closed null set; GNA′ handles the components where it is ≢ 0, so NA (KinksOK) holds off a closed null set and T1a
Thm C identifies the limit with the recursion. Each stage removes a closed null set (Thm D4's Σ, the pivot and energy
zero sets); finitely many stages. For ρ̄_k = N/√(q₁q₂), also remove the zero sets of the energies q_i, which are
analytic and, where ≢ 0 on a component, closed and null (where ≡ 0, a factor is dead and the cell is structural). ∎

This settles T1c §4.6's "Adam histories of length ≥ 2", "Lion's bilinear sign arguments" and gated (ReGLU) nets for
vector parameters, at any B. It does not cover SwiGLU (SiLU is not semialgebraic; the smooth part is §1–2's problem).

### 4.4 OPEN: nested outer integrals
Hidden n×n matrices under Adam / Lion / sign at B > 1 (or history ≥ 2) with non-Gaussian columns (x = relu(h)) give
kink arguments h + ηF(r) with F(r) = E_s[Q₀(G(r, s))x(s)]. F is homogeneous in s, so F is a sphere integral of a
semialgebraic family: constructible by (CM1), typically with logarithms / solid angles, not subanalytic. The next
integrand contains 1[h + ηF(r) > 0], a sign condition on a constructible function: definable in ℝ_{an,exp}, but
(CM1) is not closed under sign conditions and no integration theorem is known for ℝ_{an,exp}-definable families. The
shear corollary would apply if each such kink has its own fresh pivot (true when the batch Gram of x₁ is nonsingular)
**and** F(c, r) extends holomorphically in c uniformly in r; the latter fails near directions χ∘r where the halfspace
{⟨χ∘r, s⟩ > 0} degenerates against the relu arrangement of s (a Lemma-P minor vanishing at an isolated direction), so
the dominated complexification breaks on a null set of r with no uniform control. Precise missing tool: a parametric
integration theorem for Gaussian integrals of indicators of {constructible > 0}, or a uniform-in-r complexification.

## 5. Item 5: relu under SGD — discreteness of the exceptional set

T1c §4.5 proves (under GNA) E = ∪_{j≤J}E_j closed, countable, of Cantor–Bendixson rank ≤ J, with E_j discrete in
(0, ∞)∖E_{<j}. Discreteness of E is **OPEN**. What is proved here:

**Proposition D5.1 (Hardy-field reduction) — PROVED.** Suppose that for every j and every η_s ∈ E_{≤j}, the one-sided
germs at η_s^± of all stage-≤j scalars lie in a Hardy field ℋ that also contains M∘(η, I₁, …, I_r) for the finitely
many semialgebraic maps M of the construction (pivots, minors, constant parts of kink arguments; e.g. ℋ = the germs
definable in one o-minimal expansion of ℝ_an, which contains these compositions because the M are semialgebraic).
Closure under composition with analytic maps would not suffice: a pivot formula with a vanishing denominator at η_s is
not analytic at the one-sided limit point. Then E is discrete in (0, ∞).
*Proof.* Induction on j. Stage-(j+1) bad points are zeros of finitely many functions m(η) = M(η, I₁(η), …, I_r(η))
with M semialgebraic (analytic where it is evaluated off E_{≤j}) and I_k stage-≤j scalars (Cholesky pivots, minors, constant parts of kink arguments), each ≢ 0 on its
component of (0, ∞)∖E_{≤j} (otherwise GNA makes it a structural zero and it creates no bad point). Off E_{≤j}, m is
analytic, so its zeros are isolated. At η_s ∈ E_{≤j}, the germ of m at η_s^+ lies in ℋ; it is not the zero germ
(m ≢ 0 on (η_s, η_s + δ), being analytic and ≢ 0 on that component), and a nonzero element of a Hardy field has
constant sign on some (η_s, η_s + δ′). Same on the left. So E_{j+1} does not accumulate at E_{≤j}, and
E_{≤j+1} is discrete. ∎

**Instance — PROVED.** Two-layer relu nets (input layer, per-neuron biases, iid centred Gaussian readout) after one
SGD step, any B: E = ∅ on (0, ∞) (Thm D1 with λ = t; the kinks sit in the c-free integrand; KinksOK in §1.3). The
model hypothesis is necessary: T1c CE-3a (shared scalar biases, deterministic readout) has a kink at η* > 0; so (LA) at step 2 holds on (0, ∞) off a discrete
set iff the limit ≢ 0. Not covered: deeper nets or later steps, where vertices of the Lemma-P polyhedra move with η
and stage-2 pivots involve stage-1 scalars.

**The obstruction, precisely.** Stage-1 germs at a stage-1 bad point are of two observed types: walls becoming
parallel (one-sided germ analytic, e.g. angles arccos of analytic functions) and a vertex escaping to infinity
(Φ̄(β/α(η)) with α(η_s) = 0: an exponentially flat germ with a divergent Mills-ratio expansion; T1c's Model D). Both
lie in the Hardy field of ℝ_{an,exp} extended by erf (contained in the Pfaffian closure of ℝ_an, which is o-minimal by
Speissegger's theorem; quoted from memory). Multi-dimensional Gaussian polyhedral integrals with several degenerating vertices
(bivariate-normal / Owen-T-type functions of η) are parametric integrals; their definability in a single o-minimal
structure, or any quasi-analytic class closed under these integrals, is the missing ingredient. No accumulation example
is known; constructing one would need an oscillating germ, which Gaussian polyhedral integrals with real-analytic data
have never produced in the computed cases. "Analytic plus exponentially flat" germs are **not** enough (an earlier
table entry claimed so as "Prop D5.2"; withdrawn): e^{−1/x}sin(1/x) is exponentially flat with zeros accumulating at 0.
What is needed is membership in one Hardy field (D5.1).

## 6. Engine consequences
- **Two-way jet certificate on 𝒟** (Thm D2): for two-layer nets at k = 2 with tanh / SiLU / GELU / sigmoid /
  softplus under SGD (no weight decay; along an lr ray), a zero η-jet at 0 of ρ̄₂'s numerator proves ρ̄₂ ≡ 0 for all η (k_S = ∞ at that
  cell is then a theorem, not an assumption), and a nonzero jet proves (LA) at k = 2 for every η > 0 off a discrete
  set. Outside 𝒟 (step ≥ 2, hidden matrices read after their input moved, decoupled or coupled wd on the input layer)
  the jet stays one-way (T3 Cor 1.2).
- **Generic cells for smooth φ** (Thm D1): two-layer cells at k = 2 (iid centred Gaussian readout, per-neuron biases)
  are analytic in every lr ray for any φ, relu included; record them as "generic, certified by one nonzero evaluation
  (or, for smooth φ, jet coefficient)". Shared scalar biases or a deterministic readout fall outside (T1c CE-3a).
- **Adam / Lion / sign on vector parameters and input layers** (Cor D4.1): the dichotomy holds at every k and every B
  under GNA′, conditional on the quoted o-minimal theorems (§4.1): one nonzero evaluation on a component certifies
  (LA) off a closed null set there. Hidden n×n matrices under these optimizers beyond PA (B > 1 with relu columns, or
  Adam history ≥ 2 feeding a later kink): keep "undetermined off small η" (§4.4).
- **Never** treat SiLU / tanh jets as complete outside 𝒟, and keep Σ (Thm D4) and E (§5) as possibly non-discrete
  exceptional sets in the reports.

## Changes after referee
All referee points accepted; I disagree with none.
- **MUST-FIX 1-i.** "All lrs jointly" removed: Thm D1's instance holds along every lr ray, jointly in (η_u, η_v) at
  η_b = 0 or (η_b, η_v) at η_u = 0; not jointly in (η_u, η_b) (moving direction). The B = 1 joint clause now needs
  η_b = 0 or a single read point.
- **MUST-FIX 4-i.** Thm D4 and Cor D4.1 are CONDITIONAL on (CM1), (CM2) as quoted from memory; the α ≡ 0 step is
  flagged as using the unverified "distinct pairs" and strong-unit features. Cor D4.1 also flags T1c Thm 3.3's
  non-re-refereed GNA induction; "Givens used" says the same for §5.
- **MUST-FIX 5-ii.** The table's "Prop D5.2" is withdrawn (absent from the text; false as phrased, e^{−1/x}sin(1/x)).
- **Thm D1.** States that identifying s with the TP limit needs Tier 1 and KinksOK, checked for the relu instance
  (no atom of h′(ξ)). The relu "no exceptional η at k = 2" is scoped to iid centred Gaussian readout and per-neuron
  biases, with T1c CE-3a as the necessity example.
- **Two-way jet test for losses, products, ρ̄.** New Prop D2.2 (the referee's ℒ-algebra / local Borel argument,
  written out); §6 now speaks of the jet of ρ̄₂'s numerator.
- **Prop D2.0** extended to every Denjoy–Carleman class; Prop 1.3's bound is called a lower bound.
- **SiLU fit** now includes odd j (referee's coefficients, fit rerun): 0.708282π fits (residual 0.0072), the alias
  0.292π does not (0.269). The tanh "0.2 % of sharp" is labelled numerical, with the referee's 6-digit extrapolation.
- **Prop D3′** scoped to 𝒟 along rays under (BS), (Y); one line on V-prefactors keeping finite type.
- **Prop D5.1** hypothesis narrowed to ℋ containing M∘(I₁, …) for the semialgebraic maps M of the construction.
- **Wording.** S_ev(t²) + tS_od(t²) in the table; (T) for compositions holds for some smaller ρ > 0; relu gradients
  are semialgebraic, not polynomial; energy zero sets removed for ρ̄_k in Cor D4.1; Speissegger remark marked
  "quoted from memory".

## Summary
1. Item 1 OPEN in general; Thm D1 PROVED for 𝒟 (fixed slope directions): two-layer nets at k = 2 are analytic along
   every lr ray (jointly in (η_u, η_v) at η_b = 0), relu included for the stated model (CE-3a shows it is needed).
2. Item 2: the Gevrey / Denjoy–Carleman route is REFUTED (no quasi-analytic DC class contains Prop 1.3's F).
3. Thm D2 PROVED: on 𝒟 along rays with tube-holomorphic φ and bounded slopes, scalars are S_ev(t²) + tS_od(t²) in
   Borel–Laplace form; the η-jet at 0 vanishes iff the limit is ≡ 0, also for losses, products and ρ̄ (Prop D2.2).
4. Item 3a SiLU at η = 0: OPEN; reduced to B(u) not entire (Prop D3); pinch rate 0.144707, phase 0.708π confirmed with
   odd and even j to 30; tanh pinch rate 0.684076 matches the coefficients to 6 digits (numerical).
5. Item 3b GELU: analytic at η = 0 on 𝒟 along rays (Prop D3′, radius ≥ 1/(2AΓ²), 0.8858 in T3's case); deeper
   compositions OPEN.
6. Item 4: Thm D4 / Cor D4.1 CONDITIONAL on (CM1), (CM2) as quoted from memory: dichotomy for semialgebraic boundaries,
   covering Adam / Lion of any history and batch on vector parameters, ReGLU, norms.
7. Item 4 nested outer integrals (hidden matrices, relu columns, B > 1 or history ≥ 2): OPEN.
8. Item 5 discreteness: OPEN; Hardy-field reduction PROVED (D5.1); E = ∅ for two-layer nets at k = 2; "D5.2" withdrawn.
9. Engine: two-way jet certificate on 𝒟; Adam / Lion vector-parameter cells generic (conditional); hidden-matrix
   Adam / Lion beyond PA stay "undetermined off small η".
10. All referee points accepted; no disagreements.

