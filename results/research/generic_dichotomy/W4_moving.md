# W4 — obstruction (O1), moving directions

Canonical model: Y ∈ ℝ^r (law μ, all moments), V ~ N(0,1) independent, h c-free Borel, |h(y,w)| ≤ C(1+|y|+|w|)^q,
a(y,c) = Σ_l λ_l(c) g_l(y), s(c) = E[V^m h(Y, V a(Y,c))] (m ≥ 0 a fixed integer; m = 0 is E_Yβ(Y,a)).
S⁺ := {a ∈ ℂ : Re a > 0, |Im a| < Re a}. Nothing below was run; every number is by hand.

## 1. Verdict table

| # | Claim | Verdict |
|---|---|---|
| F | β(y,·) real-analytic on a ≠ 0, even, holomorphic on S⁺ (in fact B(y,σ) holomorphic on Re σ > 0); y-analytic in a strip uniformly in a when h is; tanh-type: not analytic at 0 | **PROVED** (§3.0; non-analyticity re-proved for h = tanh² by jet divergence) |
| T1 | Cone theorem: g_l ≥ 0 Borel (any polynomial growth), λ_l(c₀) > 0 all of one sign, h Borel in (y,w), any law of Y with moments ⇒ s holomorphic near c₀ | **PROVED** (convenience: g_l ≥ 0 and same sign can be weakened a bit; same sign is *necessary*, T4) |
| T2 | 1-D theorem: r = 1, Gaussian Y, h = h(w), a polynomial in y (or analytic with controlled infinity), real roots of a(·,c₀) of locally constant multiplicity, leading coefficient ≠ 0 ⇒ s analytic near c₀; the exceptional set is closed, null (p ≥ 1 for generic Disc, p = 1: discrete) | **PROVED** (the lead's route (i)–(iii) made rigorous in 1-D) |
| P3 | Exact reduction, h = relu, λ = (1,c): s″ = 2(2π)^{-1/2}·(density of R_#(|g₂|μ)), R = −g₁/g₂. Dichotomy ⇔ analyticity of a pushforward density | **PROVED** |
| T4 | Dichotomy in the canonical model with entire bounded g_l: **FALSE**. Y ~ N(0,1), h = relu, a = c − (sin y + sin √2 y): s is C¹ and analytic at **no** point of a nondegenerate interval J₀ (non-analytic at a dense set of critical values; its "exceptional closure" has interior) | **REFUTED** |
| T5 | Lead's route (iii) "exceptional set = {c : 0 is a critical value of a(·,c)} is closed and null": null yes, closed **no** (T4: dense, closure has interior); closedness needs tameness (finitely many critical and asymptotic critical values) | **REFUTED** as stated; true statement in T2 |
| I1 | TP instance, two-layer net, one SGD step, jointly in (η_u,η_b) (the case D1 excludes), single read point, φ′ ≥ 0 (tanh, sigmoid, softplus, relu), λ_b = χ̊_b(η_uξ_b·ξ+η_b) all one sign | **PROVED** (T1) |
| I2 | same with mixed signs; r ≥ 2 | **OPEN** (obstruction §4) |
| I3 | two-layer net at k = 3 | **not in canonical form** (V re-enters φ′(h¹)); **OPEN** (§3.6) |
| I4 | Adam on an input layer | bounded-shift part **PROVED** by direct complexification for tube-analytic φ; the ratio-dependent Q₀ at k ≥ 3: **OPEN** |
| I5 | Realisability of T4 by a training program | **OPEN**, and unlikely for the engine's primitives (tame ⇒ finitely many critical values, §3.5) |
| G | General dichotomy in the canonical model for tame g_l, r ≥ 2 | **OPEN**; T4 proves a tameness hypothesis is *necessary* |

## 2. Statements

**F (facts).** For σ ∈ ℍ := {Re σ > 0} and principal √σ put B_m(y,a) := a^{-m}∫ w^m h(y,w) N(w;0,a²) dw, N(w;0,a²)
= (2π)^{-1/2}a^{-1}e^{−w²/(2a²)}, a ∈ S⁺. (a) B_m(y,·) is holomorphic on S⁺, equals E[V^m h(y,aV)] for a > 0, and
|B_m(y,a)| ≤ C_θ(1+|y|)^q(1+|a|)^q on {|arg a| ≤ θ}, θ < π/4. (b) E[V^mh(y,aV)] for a < 0 is (−1)^m B_m(y,−a);
for m = 0 β is even. (c) If h(·,w) is holomorphic in |Im y| < ρ with the growth bound there, β(y,a) is holomorphic in
y in that strip, uniformly in real a. (d) h = tanh²: β(a) = E tanh²(aV) is C^∞ with β^{(2j)}(0) = h^{(2j)}(0)(2j−1)!!, so
the Taylor series at 0 diverges and β is not analytic at 0.

**T1 (cone).** Assume: Y has a law μ with all moments; g_l : ℝ^r → [0,∞) Borel, g_l ≤ C(1+|y|)^q (l ≤ L); λ_l
real-analytic on a neighbourhood of c₀ ∈ ℝ^p with λ_l(c₀) > 0; h Borel with |h(y,w)| ≤ C(1+|y|+|w|)^q. Then
s(c) = E[V^m h(Y, V a(Y,c))] is real-analytic near c₀ (extends holomorphically to a polydisc). No regularity of h or
of g_l in y is used (relu, steps, sign allowed). (All λ_l(c₀) < 0: apply to −λ_l, using (b).)
Necessity of one sign: T4 below is of this form with g = (3−R, 1) ≥ 0, λ = (1, c−3): opposite signs for c < 3.

**T2 (1-D, tame at infinity).** r = 1, Y ~ N(0,1), V ~ N(0,1), h = h(w) c-free Borel polynomially bounded
(β = β(a), m = 0). Let a(y,c) = Σ_l λ_l(c) g_l(y) with g_l real-analytic on a strip |Im y| < ε₀, and at c₀:
- (T-inf) there are R₀, κ, and ε₁ > 0 such that for |u| ≥ R₀, |η| ≤ ε₁ and c in a polydisc Δ(c₀,R):
  a(u,c₀) ≠ 0, |a(u+iη, c) − a(u, c₀)| ≤ κ(|η| + |c−c₀|)|a(u,c₀)|, and |a(u+iη,c)| ≤ C(1+|u|)^q.
  (Polynomials with leading coefficient m_d(c₀) ≠ 0, d ≥ 1: take |a(u,c₀)| ≥ k|u|^d. Also sums such as
  λ₁sech²(y)+λ₂sech²(√2 y) with λ₁(c₀) ≠ 0: one term dominates at ∞ and g′/g is bounded.)
- (M) The real roots of a(·,c₀) are r_1..r_J with multiplicities m_i, and there are real-analytic r_i(c) near c₀ with
  (y−r_i(c))^{m_i} | a(·,c) (analytically: a = (y−r_i)^{m_i} q_i with q_i analytic, q_i(r_i,c₀) ≠ 0). Simple roots is
  the case m_i = 1. If there are no real roots, T2 is just analyticity of β on a ≠ 0.
Then s is real-analytic near c₀.

**T2′ (exceptional set).** For a polynomial in y with coefficients m_j(c) analytic on U ⊂ ℝ^p connected, define
Σ := {c : m_d(c) = 0} ∪ {c : (M) fails at c}. Then Σ is closed (the set where (M) and m_d ≠ 0 hold is open) and s is
analytic on U∖Σ. Σ is null: if Disc_y(a) ≢ 0 on U, Σ ⊂ {m_d·Disc = 0} (real-analytic, proper zero set; discrete if
p = 1). If Disc_y ≡ 0 on U (persistent repeated roots), Σ ⊂ {m_d = 0} ∪ {a subresultant coefficient of (a,a′) that is ≢ 0 vanishes}
(proof §3.3); also null. On each component of U∖Σ, s ≡ 0 or its zero set is closed null.

**P3 (exact reduction).** h = relu (so β(a) = |a|/√(2π)), p = 1, λ = (1,c), g₁,g₂ Borel with E|g_l| < ∞, Y with
a law μ. Let R := −g₁/g₂ on {g₂ ≠ 0}, μ_R := R_#(|g₂|μ), K := E[|g₁|1_{g₂=0}]. Then
s(c) = (2π)^{-1/2}(K + ∫|c−r|dμ_R(r)), and for every open J: s ∈ C²(J) ⇔ μ_R|_J has a continuous density f, and then
s″ = 2(2π)^{-1/2}f; s is analytic on J ⇔ f is.

**T4 (counterexample).** Y, V ~ N(0,1) independent, h = relu, R(y) := sin y + sin(√2 y), a(y,c) := c − R(y)
(g = (−R, 1), λ = (1,c): two non-proportional analytic λ's, g bounded entire, all derivatives bounded). Then
s(c) = (2π)^{-1/2}E|c − R(Y)| is convex and C¹, and there is a nondegenerate open interval J₀ (containing
(√2+√3)/2 ≈ 1.573) such that s is real-analytic at no c ∈ J₀. More precisely s is not C² on any neighbourhood of any
critical value v = R(y*), R′(y*) = 0, and these critical values are dense in J₀.

## 3. Proofs

### 3.0 Proof of F
(a) For fixed y, σ ↦ N(w;0,σ) = (2πσ)^{-1/2}e^{−w²/(2σ)} is holomorphic on ℍ and |N(w;0,σ)| = (2π|σ|)^{-1/2}
e^{−w² Re σ/(2|σ|²)}. With σ = a², a = re^{iθ}, |θ| ≤ θ₀ < π/4: Re(1/σ) = r^{-2}cos 2θ ≥ r^{-2}cos 2θ₀ =: r^{-2}κ₀ > 0. So
|B_m| ≤ r^{-m-1}C(1+|y|)^q∫|w|^m(1+|w|)^q e^{−κ₀w²/(2r²)}dw (2π)^{-1/2}; with w = ru this is
≤ C(1+|y|)^q ∫|u|^m(1+r|u|)^q e^{−κ₀u²/2}du ≤ C′(1+|y|)^q(1+r)^q. Holomorphy: the integrand is holomorphic in a, locally
uniformly dominated, so Morera + Fubini. Substituting w = aV (a > 0) gives E[V^m h(y,aV)]. (b) V ↦ −V.
(c) dominated holomorphic integrand in y. (d) β^{(k)}(a) = E[V^k h^{(k)}(aV)] with h^{(k)} bounded, so β ∈ C^∞ and
β^{(2j)}(0) = h^{(2j)}(0)E V^{2j}. tanh² = 1 − sech² has only the poles ±iπ/2 on its circle of convergence (radius
π/2), so its even Taylor coefficients h_{2j} satisfy |h_{2j}| ≥ c·j(2/π)^{2j} for all large j (Darboux). The coefficient of a^{2j}
in the would-be Taylor series is h_{2j}(2j−1)!! ≥ c(2/π)^{2j}(2j−1)!! → ∞ geometrically-times-factorially:
radius 0, so β is not analytic at 0 (an analytic β has a convergent Taylor series equal to its jets). ∎

### 3.1 Proof of T1
Fix ε = 1/4 and the polydisc Δ := {c ∈ ℂ^p : |λ_l(c) − λ_l(c₀)| ≤ ε λ_l(c₀) ∀l} ∩ Δ(c₀,R) (analytic, so nonempty open;
λ_l extend holomorphically). Let a₀(y) := a(y,c₀) ≥ 0 and G := {y : a₀(y) > 0}. Since λ_l(c₀) > 0 and g_l ≥ 0,
a₀(y) = 0 ⇔ g_l(y) = 0 ∀l, and then a(y,c) = 0 for every c.
On G, c ∈ Δ: Re a = Σ Re λ_l g_l ≥ (1−ε)a₀ and |Im a| ≤ εa₀, so |arg a| ≤ arctan(ε/(1−ε)) = arctan(1/3) < π/4,
i.e. a(y,c) ∈ S⁺, cos 2θ ≥ 0.8. On G^c: a ≡ 0.
Define Ŝ(c) := ∫_G B_m(y, a(y,c))μ(dy) + ∫_{G^c}E[V^m h(y,0)]μ(dy) (the second term is c-free: h(y,0)E V^m).
For each y ∈ G, c ↦ B_m(y,a(y,c)) is holomorphic on Δ (composition), measurable in y, and by F(a) with the uniform θ₀ = arctan(1/3):
|B_m(y,a(y,c))| ≤ C(1+|y|)^q(1+|a(y,c)|)^q ≤ C′(1+|y|)^{q+qq′} (|a| ≤ Σ|λ_l|g_l ≤ C(1+|y|)^{q′}), integrable.
By Fubini + Morera Ŝ is holomorphic on Δ; for real c ∈ Δ, Ŝ(c) = s(c) by F(a),(b). ∎

### 3.2 Proof of T2
Fix c₀ and (M). *Choices.* (1) The a(u,c₀) with |u| ≥ R₀ is ≠ 0; continuous, so a(·,c₀) has finitely many zeros on [−R₀,R₀]; the real
zeros are exactly r_1..r_J (assumed (M) lists the real roots). Around each r_i choose N_i = [r_i−θ, r_i+θ] disjoint, |q_i| ≠ 0 on N_i
(complexly, on a neighbourhood). (2) On N_i put σ_i := sgn q_i(r_i,c₀) and, for (y,c) near N_i × {c₀} (complex),
z_i(y,c) := (y − r_i(c))·(σ_i q_i(y,c))^{1/m_i} (principal branch near positive reals). Then a = σ_i z_i^{m_i}, ∂_y z_i ≠ 0 near
r_i at c₀, so (shrinking θ) y ↦ z_i is a biholomorphic coordinate, real and increasing for real (y,c); denote its inverse
Y_i(z,c), holomorphic for z in a complex neighbourhood of [−ζ,ζ] and c ∈ Δ(c₀,R), for ζ small (holomorphic implicit
function theorem with parameters, uniform on the compact [−ζ,ζ]×Δ̄). (3) Set δ' := min_i ζ^{m_i} and require
δ' < min_{y ∉ ∪N_i^°, |y| ≤ R₀}|a(y,c₀)|/2 (possible, shrinking ζ; this min is > 0 by (1)); outside windows
|a(·,c₀)| ≥ 2δ', and on N_i∖{|z_i|<ζ} we have |a| = |z_i|^{m_i} ≥ δ'. (4) Windows y_{i±}(c) := Y_i(±ζ,c) are holomorphic in c.
*Real c, split.* For real c near c₀ (so that the choices (1)–(4) persist: only a perturbation of size ≪ δ' on |u| ≤ R₀ and the
relative bound of (T-inf) at |u| ≥ R₀ are needed), the set {|z_i| < ζ} is the window W_i(c) := (y_{i−}(c), y_{i+}(c)),
and outside ∪W_i(c): |a(y,c)| ≥ δ'/2 (precisely: ≥ δ' − O(|c−c₀|) on N_i-edges, ≥ 2δ' − O(·) in between, and
≥ (1−κ|c−c₀|)|a(u,c₀)| for |u| ≥ R₀). So s(c) = I_in(c) + I_out(c),
I_in(c) = Σ_i∫_{W_i(c)}ρ(y)β(a(y,c))dy = Σ_i∫_{−ζ}^{ζ}β(σ_i z^{m_i})·ρ(Y_i(z,c))∂_zY_i(z,c) dz.
*I_in holomorphic.* On the fixed real interval z ∈ [−ζ,ζ], β(σ_iz^{m_i}) is a c-free bounded measurable function
(|β(a)| ≤ C(1+|a|^q), compact range) and ρ(Y_i)∂_zY_i is holomorphic in c with a bound uniform on [−ζ,ζ]×Δ̄ (ρ entire).
Differentiation/Morera under the integral: I_in holomorphic on Δ(c₀,R).
*I_out holomorphic.* Order the endpoints on ℝ for c = c₀: −∞ < y_{1−} ≤ y_{1+} < y_{2−} ≤ … ≤ y_{J+} < ∞. For complex c
define the contours Γ_0(c) = {y_{1−}(c) − t : t ≥ 0}, Γ_i(c) = segment [y_{i+}(c), y_{(i+1)−}(c)], Γ_J(c) = {y_{J+}(c) + t : t ≥ 0},
and Ĩ_out(c) := Σ_i ∫_{Γ_i(c)} ρ(y)β̃(a(y,c))dy with β̃(a) := B_0(a) (extended by evenness to the left component of
S := S⁺ ∪ (−S⁺)). Claim: for y ∈ Γ_i(c), c ∈ Δ(c₀,R) (R small), a(y,c) ∈ S, with |arg| ≤ θ₀ < π/4 uniformly.
Write y = u + iη, |η| ≤ Cε. (α) For |u| ≥ R₀ use (T-inf): |a(y,c) − a(u,c₀)| ≤ κ(|η|+|c−c₀|)|a(u,c₀)| ≤ 1/4·|a(u,c₀)|, and a(u,c₀) real
≠ 0, so a(y,c) lies in the cone around the real axis of half-angle arctan(1/3). (β) For |u| ≤ R₀ and u outside the open windows (real
parts), |a(u,c₀)| ≥ δ' − O(ε); analyticity of a in y on the strip gives |a(u+iη,c) − a(u,c₀)| ≤ C(|η|+|c−c₀|) =: Cε ≤
δ'/8 once R is chosen after ζ; again a is in the cone. (γ) At the endpoints y_{i±}(c) the value a = ±σζ^{m}-real, in S. Note
the order of choices: ζ (hence δ') first, then R.
Integrand: |ρ(u+iη)| = ρ(u)e^{η²/2} (ρ standard Gaussian); |β̃(a)| ≤ C(1+|a|)^q ≤ C′(1+|u|)^{qq′}; so the parametrised integrals
converge absolutely, locally uniformly in c; each is of the form ∫_0^1 f(y_s(c))(y_e(c)−y_s(c))ds or ∫_0^∞ f(y_{1−}(c)−t)dt with
holomorphic dependence on c through the endpoints and a(y,c); Morera gives holomorphy of Ĩ_out. For real c the contours are real and
Ĩ_out = I_out (β̃ = β on real a ≠ 0). Hence s = I_in + Ĩ_out near c₀ extends holomorphically. ∎

Remark. Roles of the three steps of the lead's route: (i) is the Ĩ_out part (sector holomorphy on S, uniform because of (T-inf)); (ii) is I_in (the
coordinate z with a = σz^m; the Gaussian density enters only through ρ(Y_i)∂Y_i, entire in c); (iii) is Σ below. T2 needs no
estimate beyond the strip because r = 1: the window integral is over a *fixed* real interval in the coordinate z, and the
complement is handled by moving endpoints (one-dimensional contour deformation).

### 3.3 Proof of T2′
Σ closed: (M) is an open condition since r_i(c) persist analytically; m_d ≠ 0 is open. Analytic on U∖Σ: T2 at each point (polynomial case:
(T-inf) from |a(u,c₀)| ≥ k(1+|u|)^d, |a(u+iη,c)−a(u,c₀)| ≤ C(|η|+|c−c₀|)(1+|u|)^d for |u| ≥ R₀ since the top coefficient m_d(c₀) ≠ 0 dominates).
Null: if Disc ≢ 0 on U, then off {m_d Disc = 0} all complex roots are simple, so real roots are simple and analytic (IFT): (M) holds with all
m_i = 1; {m_d Disc = 0} is a proper real-analytic subset, closed null (zero set of a ≢ 0 real-analytic function on a connected open set has
measure zero; discrete for p = 1). If Disc ≡ 0 on U, factor a = ∏_k F_k^k (squarefree/Yun decomposition over the field of meromorphic
germs); deg gcd(a,a′) and the degrees of the F_k are locally constant off the zero set of the subresultant coefficients of (a,a′) that are
≢ 0 (analytic, so closed null); there each F_k has simple roots (Disc F_k ≠ 0), hence analytic roots; real roots of F_k stay real (simple), complex
ones stay non-real. This gives (M). The component statement: analytic function on each component of U∖Σ is ≡ 0 or has a closed null zero set. ∎
(The Yun step is standard algebra; I use it without proving the local constancy of the degrees in detail — the claim only needs that the
set where a given subresultant coefficient vanishes is analytic, which is clear.)

### 3.4 Proof of P3
For g₂ ≠ 0: |g₁ + c g₂| = |g₂||c − R|. So E|a| = K + ∫|c−r|dμ_R(r) with μ_R finite (E|g₂| < ∞). F(c) := ∫|c−r|dμ_R(r) is continuous and,
for φ ∈ C_c^∞, ∫F φ″ = ∫dμ_R(r)∫|c−r|φ″(c)dc = 2∫φ dμ_R (Fubini; integrating by parts twice gives ∫|c−r|φ″ = 2φ(r)).
So F″ = 2μ_R in distributions. If F ∈ C²(J), then μ_R|_J = ½F″dc, continuous density. Conversely a continuous density f gives F″ = 2f.
Analytic ⇔ analytic density. ∎ (Consequence: for relu-type h with two c-dependent scalars the whole question is the regularity of
a Gaussian pushforward density; the sector method has nothing to say about it, which is why a tameness hypothesis must enter.)

### 3.5 Proof of T4
By P3 with g₁ = −R, g₂ = 1: s(c) = (2π)^{-1/2}∫|c−r|dν(r), ν := R_#N(0,1), supported on [−2,2], no atoms (R nonconstant analytic).
*Step 1 (critical points).* R′(y) = cos y + √2cos(√2 y), R″(y) = −sin y − 2sin(√2 y). Let Φ̃(θ) = cosθ₁ + √2cosθ₂ on 𝕋², C := {Φ̃ = 0}.
A real y is critical ⇔ (y, √2y) mod 2π ∈ C. ∇Φ̃ = (−sinθ₁, −√2 sinθ₂) ≠ 0 on C (else sin = 0 ⇒ cos = ±1 and Φ̃ = ±1 ± √2 ≠ 0), so C is a compact 1-manifold.
D(θ) := −sinθ₁ − 2sinθ₂ = d/dt Φ̃(θ + t(1,√2))|₀ = R″ along the orbit. D ≠ 0 on C: D = 0 gives sin²θ₁ = 4sin²θ₂, and on C cos²θ₁ = 2cos²θ₂,
so 1 = 4 sin²θ₂ + 2cos²θ₂ = 2 + 2sin²θ₂ ≥ 2, contradiction. Hence m := min_C|D| > 0 (compactness), every critical point is nondegenerate.
*Step 2 (critical values dense in S(C)).* S(θ) := sinθ₁ + sinθ₂, R(y) = S(y, √2y). Fix p ∈ C, η > 0 small so that |D| ≥ m/2 (constant sign) on the η-ball around p.
Kronecker: {(y,√2y) mod 2π} is dense in 𝕋² (1, √2 independent over ℚ). Take y₀ with θ⁰ := (y₀,√2y₀) within η′ := mη/16 of p. Then |Φ̃(θ⁰)| ≤ |∇Φ̃|_∞η′ ≤ 2.5η′.
On the orbit segment t ∈ [−τ,τ], τ = η/4, (stays in the η-ball since η′ + 2τ ≤ η), t ↦ Φ̃(θ⁰+t(1,√2)) is strictly monotone with slope ≥ m/2,
so its total variation over the segment is ≥ mτ = mη/4 > 2.5η′ = 0.156mη: there is a zero y_k = y₀+t*, a critical point with torus point within η of p. Hence
R(y_k) = S(that point) is within √2η of S(p) (|∇S| ≤ √2). So closure(V) ⊇ S(C), V := {R(y*) : R′(y*) = 0}.
*Step 3 (S(C) contains an interval).* p* = (3π/4, π/3) ∈ C (cos 3π/4 = −√2/2 = −√2cos π/3). Tangent to C at p*: T ∝ (√2 sinθ₂, −sinθ₁) = (√6/2, −√2/2);
∇S·T = −(√2/2)(√6/2) − (1/2)(√2/2) = −(2√3+√2)/4 ≠ 0. So S∘(arc through p*) is strictly monotone: S(C) ⊇ J₀, a nondegenerate interval around
S(p*) = (√2+√3)/2. Thus V is dense in J₀.
*Step 4 (non-C² at each v ∈ V).* Let R′(y*) = 0, R″(y*) = A ≠ 0, v = R(y*). Take A > 0 (A < 0 symmetric with left side). By Taylor choose r > 0 with
|R(y) − v − ½A(y−y*)²| ≤ ¼A(y−y*)² for |y−y*| ≤ r. Then for t ≤ ¾A r²: {|y−y*| < √(4t/(3A))} ⊂ {v ≤ R < v+t} (because R−v ≥ ¼A(y−y*)² ≥ 0 and
R−v ≤ ¾A(y−y*)² < t), so with ρ_min := min_{|y−y*|≤r}N(y;0,1) > 0:
ν([v,v+t)) ≥ 2ρ_min√(4t/(3A)) =: κ√t. If s ∈ C²(J) for an open J ∋ v, then by P3 ν|_J has a continuous density f, bounded by M on a smaller closed interval,
so ν([v,v+t)) ≤ Mt for small t; but κ√t > Mt for t < (κ/M)². Contradiction: s is not C² on any neighbourhood of v, hence not analytic at v.
*Step 5.* Let c ∈ int J₀ and a neighbourhood J of c. By density J contains some v ∈ V; s ∉ C²(J) (Step 4 applies since J ∋ v is a neighbourhood of v), so s is not analytic on J, hence not at c.
C¹: F′(c) = 2ν((−∞,c)) − ν(ℝ) is continuous (no atoms). ∎

Why this does not contradict D1/T2: λ = (1,c) is not a ray; g is not polynomial or tame (R has infinitely many critical values accumulating densely).
It is of cone form with g = (3−R, 1) ≥ 0, λ = (1, c−3): opposite signs on c < 3, so T1 is silent.

### 3.5′ What tameness buys (statement, not used above)
If R is definable in an o-minimal expansion of ℝ (polynomials, exp, hence tanh, sech², SiLU, relu′ as step), then the critical values of R form a finite set
(definable and null by Sard, so finite). The mechanism of T4 is therefore excluded for every composition of the engine's primitives; what is
*not* proved is that analyticity of the pushforward density then holds off the (finite) critical ∪ asymptotic-critical values: this needs a
Picard–Lefschetz/holonomic argument with uniformity at infinity. (From memory: for polynomial R, the pushforward of Gaussian×|polynomial| is a
holonomic function (Bernstein: direct images of holonomic D-modules are holonomic; integration over semialgebraic domains), a holonomic function of one
variable satisfies a linear ODE with polynomial coefficients, so is analytic off the zeros of its leading coefficient. I did not verify the
domain-of-integration clause; cited from memory.)

### 3.6 TP instances

**Two-layer net, k = 2, jointly in (η_u,η_b), any B.** After one step the read preactivation is h′(ξ_r) = Uξ_r + B − V a_{ξ_r}(Y) with
a_{ξ_r}(Y) = Σ_b χ̊_bφ′(h_b)(η_uξ_b·ξ_r + η_b) = Σ_b λ_b g_b(Y), g_b = φ′(h_b) (c-free), λ_b = χ̊_b(η_uξ_b·ξ_r + η_b) (c = (η_u,η_b)); the readout
V′ = V − η_vΣχ̊_bφ(h_b) contributes powers of V with analytic coefficients. Scalars read at this point have the form E[V^mh(Y,Va)]
with h(y,w) = ψ(y_1 − w, …) Borel (relu allowed), single read point (scalar a). Hence T1 applies whenever φ′ ≥ 0 (tanh, sigmoid, softplus, relu with
g_b = 1[h_b > 0]) and the λ_b(c₀) have one sign. SiLU/GELU have φ′ of both signs; T1 does not apply (this is the sign-mixed case I2).
With mixed λ-signs and tame g_b (Y = (U,B) ∈ ℝ^{d+1}): the zero set {a = 0} is a hypersurface; this is I2/G.
For r = 1 (d = 1, no bias, B inputs ξ_b distinct, φ = tanh): a(y,c) = Σ_bλ_b sech²(ξ_by); at c₀ with the term of smallest |ξ_b| having λ_b(c₀) ≠ 0 it
dominates at ∞ with g′/g bounded, and T2 applies: **analytic** jointly in λ at all c₀ for which the real roots of a(·,c₀) have locally constant multiplicities. (The
joint-in-(η_u,η_b) is then covered whenever the map (η_u,η_b) ↦ λ is a local diffeo and analytic; the exceptional set is the preimage of a closed null set.)
Multi-read points (vector a): T1/T2 as stated are scalar; for ρ̄ numerators with several ξ_r one needs the vector version (OPEN).

**Two-layer net at k = 3.** h¹ = h⁰ − κ₀V φ′(h⁰), κ₀ = analytic scalar in c; at step 2 the update uses v¹ = V − η_vχ⁰φ(h⁰) and φ′(h¹):
h² = h¹ − κ₁v¹φ′(h¹), with V appearing both linearly (explicitly) and inside φ′(h¹). So V is *not* a fresh Gaussian entering through a·V with c-free g_l(Y):
the canonical model of the brief is a simplification that drops the V-dependence of g^{(1)} = φ′(h¹). Absorbing V into the carrier X₁ := h¹ (Gaussian given h⁰
with variance κ₀²φ′(h⁰)², an analytic variance-form density by T3 Thm 1.5 where κ₀ ≠ 0 and φ′ > 0) leaves h² = X₁ − r(c)M₁(h⁰,X₁) + q(c)M₂(h⁰,X₁) with r = κ₁/κ₀,
M₁ = (h⁰−X₁)φ′(X₁)/φ′(h⁰), M₂ = φ(h⁰)φ′(X₁): analytic scalars sit as *slopes of c-free Borel (unbounded) functions of CF carriers inside φ*, with
|Im h²| ≲ |Im r|·|V|φ′(X₁) linear in V. For tanh the complexified integrand has poles on codimension-2 real sets (Im h² = π/2·odd, Re h² = 0) at |V| ≈ π/(2|Im r|),
integrable but not holomorphic — D_analytic §1.3's ∂̄-mass heuristic. So the pure "moving direction" structure is *the same obstruction one level up*:
the c-dependence is in an inner argument whose complexification leaves the analyticity tube of φ at Gaussian-large V. No theorem here.

**Adam, input layer.** With ε = 0 and history length 1, Q₀ = sign-type, bounded and c-free: argument Uξ + b₀ − ηS(Y,V), |S| ≤ C bounded Borel,
c enters only through the analytic scalar η as a shift of bounded size; for tube-analytic φ (tanh, sigmoid, SiLU, GELU) the real-Gaussian integral of
φ(x − ηS) is holomorphic in η for |Im η| < π/(2C): the tube width is c-free and the shift is bounded, so no moving direction arises (PROVED by direct
complexification and Morera; the density of x = Uξ+b₀ is c-free and is not complexified). Two shifts (U₀ with two Adam steps): shift
−η(Q¹ + Q²) with |Q^i| ≤ (Σa_l²/b_l)^{1/2} still bounded; the c-dependence of Q² through the *ratio* t = g¹/g⁰ = r(c)T(Y,V) (T c-free Borel, heavy-tailed)
is the genuine moving direction: s = ∫f(r t)dμ_T(t), a multiplicative convolution; analytic if μ_T has a density with analytic continuation in
the right sector, which holds when T is a ratio of Gaussian-analytic expressions — plausible, not proved (OPEN, equivalent to analytic structure of the pushforward density of T).
relu input layer: kink arguments with a bounded-but-c-dependent shift: PA/T1c Thm 3.3 territory, not W4.

## 4. What I could not do, and the most valuable next step

*Not done.* (1) The multi-dimensional version of T2. The obstruction is precise: write Y = (Y₁,Y′). Fibrewise application of T2 in Y₁ fails to be uniform in
Y′: the set {(y₁,y′,c) : a = ∂_{y₁}a = 0} projects to a *hypersurface* in (y′,c), so the radius of holomorphy in c of the fibre integral F(c,y′) shrinks to 0 as y′
approaches the fibre-collision locus; one must instead use a global coordinate x = a(y,c) (flow of ∇a/|∇a|²) with (i) global existence of the flow
(no escape to infinity in finite time), (ii) the Jacobian and Gaussian density along the flow holomorphic in c with growth ≤ linear in Im (otherwise E e^{δ|g|²} = ∞,
the T3 Cor 1.6 obstruction in y-space), (iii) closure of the exceptional set (critical ∪ asymptotic critical values). (2) The sign-mixed TP cases I2, I3, Adam-ratio: reduce to
analyticity of a Gaussian pushforward density of a tame map; T4 shows this is not a consequence of analyticity of g_l alone. (3) Realisability of T4: φ = sin gives
φ′ = cos and, with batch inputs ξ₁ = 1, ξ₂ = √2 (d = 1), h₂ = √2h₁ deterministically, so a = λ₁cos U + λ₂cos(√2U) has the quasi-periodic structure of R after dividing by the
second term (R̃ = −cos(√2y)/cos y, torus argument as in T4 gives dense critical values) — but the readout E|a|-type pure form requires a read argument independent of
Y (−Va alone), and the single-ξ_r read always correlates Uξ_r with Y or kills η_u. I did not find a TP scalar of exactly the form E h(aV) with two moving
c-scalars; so the canonical model is *not shown realisable*. Also sin is not an engine primitive.

*Most valuable next step.* (a) Decide the r ≥ 2 tame case through the holonomic/Picard–Lefschetz route for polynomial g_l (statement above: PROVED in 1-D; multi-D via
D-module direct image, citations to verify) and extend to the Pfaffian/exp class by a Khovanskii-type finiteness for critical *and* asymptotic critical values, then prove analyticity of the Gaussian pushforward
density off that finite set (a Gelfand–Leray theorem with Gaussian weight). (b) State the engine-level consequence as a hypothesis, not an assumption of truth: "the slope
functions g_l are definable (polynomial/exp/tanh/relu′ compositions)" and keep k ≥ 3 two-layer and Adam-ratio cells "undetermined off the cone of T1".
(c) Add T4 as a recorded counterexample (tests/references-style) to the dichotomy claims: any engine claim "analytic off a closed null set" for sign-mixed moving
directions must carry the tameness hypothesis, since without it the exceptional closure can have interior.
