# Literal Lemma G2 (absolute values inside the expectation)

Worker `literal`. Scripts and logs are in this directory (`zlit.py` is the shared implementation of gap 1's Z at
any size; `validate.py`, `change.py`, `lam.py`, `singular.py` with their `.log` files). Run from the repo root.

| item | status |
|---|---|
| Literal G2 exactly as posed (pointwise Z2 with a second moment, degree 2 in e, pathwise bound c2 ρ²(1+ρ) on G with c2 independent of C^) | **OPEN**. Within universally bounded functionals it is equivalent to K < ∞, a uniform second-order bound of the true change (Prop. U1); it would follow from a Haar small-ball bound (SB) for the channel-rotation average of Z (Prop. U3). Numerically change/ρ² stays bounded as λ_min → 0 (§4.3) |
| The literal display with Z2 = Z2^T (transport / Stein form; uses C^^{-1}X) | **PROVED** (Theorem T) under α < 1 only; two-sided; Z2^T = O(e²), moments of order < 64/3; pathwise bound on G is ρ²(1+ρ)·Ω(X; C^) with Ω unbounded on G; a constant c2(C^) = 286.4 √Λ N(C^, α) on G ∩ {all norms² ≤ Λ} |
| The literal display with Z2 = (Z^τ − Z) + Z2^τ (Price on the smoothed Z; no C^^{-1}) | **PROVED** (Prop. P(ii)) for every τ ∈ (0, 1]; pathwise bound on G of order ρτ + ρ²/τ with constants independent of C^ (they exist; not computed); not of degree 2 |
| Price applied to Z itself gives a pointwise Z2 | **REFUTED as a route** (Lemma S, Prop. P(iv)): the derivative has a surface term on the bracket zero sets; the smoothed functional has pathwise size ρ²/τ and L^p norm ≳ ρ² τ^{-(1-1/p)} for every p > 1 |
| Exponent of the τ-smoothing route | **PROVED**: ρ^{3/2} for the pathwise bound (attained, at τ = ρ^{1/2}); in mean, at fixed θ, θ^{4/5} ρ^{9/5} up to a logarithm (under H2); never c2 ρ² pathwise |
| Moment obstruction at \|k_a\| → 0 ("what would also settle it") | **None** (PROVED): inverse norms leave moments of order < 64/3 (transport) and < 64/6 (Price on the smoothed Z, fixed τ; corrected by the referee from 16) finite; what fails for Price on Z is every order p > 1 as τ → 0, by concentration on {bracket = 0} |
| A constant independent of C^ for Z2^T, for any velocity field, or from pathwise gradient bounds of Z alone | **REFUTED** (Prop. U2: at least c λ_min^{-1/2}) |
| Numerics | **NUMERICAL** (§4): the change is second order (|change|/ρ² ≤ 0.24 on generic C^, ≤ 2.3 on the degenerate families); E Z2^T exceeds the largest corner change by ×44 to ×225; at the reference operating points E Z2^T + θ L2 is ×2.7 to ×29 below A3(b)'s θ (E Z²)^{1/2} |

## 0. Notation

T positions (two rows), roles q_1..q_H, k, D channels (D = 64, H = 4, T = 64 in the lemma; κ := √D = 8).
X = (x^ρ_a ∈ R^D : role ρ, position a). For a T×T matrix M, (MX)^ρ_a := Σ_b M_ab x^ρ_b. Under E_C each
(role, channel) T-vector is N(0, C), independent; R := (H+1) D = 320 copies. U := {X : every x^ρ_a ≠ 0}; its
complement N is a union of (H+1)T linear subspaces of codimension D.
Z = Z_uv(e; X, C^) is gap 1's functional: Z = (1/H) Σ_h (Φ_h(u,v) + Φ_h(v,u)), Φ = T1 + T2 + T3 + T4 (gap 1,
"Conventions"), with γ_uavb := <g_ua, g_vb>, B_uv := Σ_{s,s'} C^_ss' <D_us, D_vs'>, S_u := Σ_s |D_us|.
r_a = κ/|k_a|, p_{h,u} = κ/|q_{h,u}|, x_a = e_a − A_u, y_b = e_b − A_v, facts F1–F3 of gap 1.
e ≥ 0 symmetric, zero diagonal, ρ = max e, |e|_F its Frobenius norm, λ := λ_min(C^) > 0, α := |e|_F/λ.
Box: symmetric C' with |C' − C^| ≤ e entrywise; Δ := C' − C^, C_t := C^ + tΔ. If α < 1 then ‖Δ‖_op ≤ ‖Δ‖_F ≤ αλ,
so every C_t is a correlation matrix with λ_min(C_t) ≥ (1−α)λ (Weyl; the diagonal of Δ is 0).
L_Δ := (1/2) Σ_roles Σ_{a≠b} Δ_ab <∇_{x^ρ_a}, ∇_{x^ρ_b}>, Q_Δ(ξ) := Σ_roles Σ_{a≠b} Δ_ab <ξ^ρ_a, ξ^ρ_b>,
Δ(ξ, η) := Σ_roles Σ_{a≠b} Δ_ab <ξ^ρ_a, η^ρ_b>. a_τ(x) := √(x² + τ²): |x| ≤ a_τ ≤ |x| + τ, |a_τ'| ≤ 1,
a_τ'' = τ²/(x²+τ²)^{3/2} ∈ (0, 1/τ], ∫ a_τ'' = 2. θ(α)² := exp((R/2) α²/(1−α²)) − 1.

**Lemma χ (chi-square transfer; PROVED; this is A3(b) for any f).** If α < 1, P = N(0, C^)^{⊗R},
Q = N(0, C_t)^{⊗R}, t ∈ [0,1], and f ∈ L²(P), then E_Q f ≤ E_P f + θ(α) (E_P f²)^{1/2}.
Proof. Let E := C^^{-1/2} tΔ C^^{-1/2} with eigenvalues ε_i; ‖E‖_F ≤ ‖Δ‖_F/λ ≤ α. In the eigenbasis of E, with
y = C^^{-1/2}x, one copy has dQ/dP = Π_i (1+ε_i)^{-1/2} exp(y_i² ε_i / (2(1+ε_i))), so
E_P (dQ/dP)² = Π_i (1+ε_i)^{-1} (1 − 2ε_i/(1+ε_i))^{-1/2} = Π_i (1−ε_i²)^{-1/2} ≤ exp(Σ ε_i²/(2(1−α²))) ≤ exp(α²/(2(1−α²))).
For R copies χ²(Q|P) + 1 ≤ exp(R α²/(2(1−α²))) = 1 + θ². Then E_Q f − E_P f = E_P[(dQ/dP − 1) f] ≤ χ (E_P f²)^{1/2}. ∎

## 1. Why Price on Z gives no pointwise Z2

### Lemma R (Price off a thin singular set; PROVED)
Let Σ_s = Σ + sΔ be positive definite on an open interval I, p_s the density of γ_s = N(0, Σ_s) on R^n,
L := (1/2) Σ_ij Δ_ij ∂_i ∂_j. Let N ⊂ R^n be a finite union of linear subspaces of codimension ≥ 5, U = R^n ∖ N,
f ∈ C²(U) with E_s f², E_s |∇f|², E_s |∇²f|² locally bounded in s ∈ I. Then s ↦ E_s f is differentiable on I and
d/ds E_s f = E_s[L f].
Proof. (i) ∂_s p_s = L p_s (characteristic function exp(−ξᵀΣ_sξ/2)), and |L p_s(x)| ≤ c (1+|x|²) p_s(x). For s in a
compact J ⊂ I around s_0, p_s ≤ c_J e^{ε|x|²} p_{s_0} with ε as small as wanted when J is short, so
|f L p_s| ≤ c |f| (1+|x|²) e^{ε|x|²} p_{s_0} ∈ L¹ (Cauchy–Schwarz with f ∈ L²(γ_{s_0})), and d/ds ∫ f p_s = ∫ f L p_s.
(ii) Let N = ∪ N_i, d_i(x) = dist(x, N_i) (smooth off N_i, |∇d_i| ≤ 1, |∇²d_i| ≤ c/d_i), η ∈ C^∞(R) with η = 0 on
(−∞, 1], η = 1 on [2, ∞), χ_ε := Π_i η(d_i/ε). Then f χ_ε ∈ C²(R^n), |∇χ_ε| ≤ c/ε and |∇²χ_ε| ≤ c/ε², both supported
in N_{2ε} := {min_i d_i ≤ 2ε}, and γ_s(N_{2ε}) ≤ c ε^m with m ≥ 5 the smallest codimension (the projection of X on
N_i^⊥ is a nondegenerate Gaussian in R^{codim}). Two integrations by parts on R^n (legitimate: all integrands are
in L¹ by the hypotheses, cut off at infinity with ζ(x/R)) give
∫ f χ_ε L p_s = ∫ χ_ε (L f) p_s + ∫ [Σ_ij Δ_ij ∂_i f ∂_j χ_ε + f L χ_ε] p_s. The last integral is bounded by
(c/ε) ‖∇f‖_{L²(γ_s)} γ_s(N_{2ε})^{1/2} + (c/ε²) ‖f‖_{L²(γ_s)} γ_s(N_{2ε})^{1/2} ≤ c' (ε^{m/2−1} + ε^{m/2−2}) → 0. The other
two integrals converge by dominated convergence. ∎

### Lemma S (the singular term of one bracket; PROVED, (d) under the stated hypothesis H2)
In the setting of Lemma R let φ, ψ ∈ C²(U) with φ, ψ and their first and second derivatives in L⁶(γ_s), locally
bounded in s (H1). Put f := ψ |φ|, f_τ := ψ a_τ(φ), Q(ξ) := Σ_ij Δ_ij ξ_i ξ_j, Δ(ξ, η) := Σ_ij Δ_ij ξ_i η_j,
R(s) := E_s[ |φ| Lψ + sign(φ) (ψ Lφ + Δ(∇ψ, ∇φ)) ] (sign 0 := 0), S_τ(s) := (1/2) E_s[ a_τ''(φ) ψ Q(∇φ) ].
(a) For τ > 0, d/ds E_s f_τ = E_s[L f_τ], and
    L f_τ = a_τ(φ) Lψ + a_τ'(φ) (ψ Lφ + Δ(∇ψ, ∇φ)) + (1/2) a_τ''(φ) ψ Q(∇φ).
(b) E_{s1} f − E_{s0} f = ∫_{s0}^{s1} R(s) ds + lim_{τ→0} ∫_{s0}^{s1} S_τ(s) ds (the limit exists).
(c) S_τ(s) = (1/2) ∫_R a_τ''(t) m_s(t) dt, where m_s(t) := ∫_{{φ = t} ∩ U} ψ (Q(∇φ)/|∇φ|) p_s dH^{n−1} (integrand := 0
    where ∇φ = 0) is defined for a.e. t and lies in L¹(R).
(d) If (H2) t ↦ m_s(t) is continuous at t = 0 for every s and bounded on a neighbourhood of 0 uniformly for s in
    compacts, then s ↦ E_s f is absolutely continuous and for a.e. s

        d/ds E_s[ψ |φ|] = E_s[ |φ| Lψ + sign(φ) (ψ Lφ + Δ(∇ψ, ∇φ)) ] + ∫_{φ=0} ψ Q(∇φ)/|∇φ| p_s dH^{n−1}.

Proof. (a) is the chain rule and Lemma R (by H1 and Hölder with three factors, f_τ, ∇f_τ, ∇²f_τ ∈ L²; a_τ, a_τ',
a_τ'' are bounded by |φ| + τ, 1, 1/τ). (b) |f_τ − f| ≤ τ |ψ|, so E_s f_τ → E_s f. Integrate (a) over [s0, s1]: the
first two groups converge to ∫ R by dominated convergence (a_τ' → sign pointwise, also at 0), so the third has a
limit. (c) is the coarea formula ∫ g |∇φ| dx = ∫_R ∫_{φ=t} g dH^{n−1} dt on U with
g = (1/2) a_τ''(φ) ψ Q(∇φ) |∇φ|^{-1} p_s 1[∇φ ≠ 0] (Q(∇φ) = 0 where ∇φ = 0; ∫ |g| |∇φ| < ∞ by H1). (d) (1/2) a_τ''
is an approximate identity of mass 1, so S_τ(s) → m_s(0) boundedly; insert in (b). ∎

Sign and size. |m_s(0)| ≤ ‖Δ‖_op ∫_{φ=0} |ψ| |∇φ| p_s dH^{n−1}; the sign is that of Q(∇φ) on the zero set, and Q is
indefinite (Δ has zero diagonal), so the term has either sign and flips with Δ → −Δ. For a product of brackets
ψ Π_j |φ_j| (the form of every term of Z) the same computation with each |φ_j| smoothed gives one surface term
per bracket, ∫_{φ_i=0} ψ Π_{j≠i}|φ_j| Q(∇φ_i)/|∇φ_i| p dH, plus regular terms.

**Example E (exact; PROVED).** φ(x) = <a, x>, ψ = 1. E_s|φ| = (2 aᵀΣ_s a/π)^{1/2}, d/ds = aᵀΔa (2π aᵀΣ_s a)^{-1/2}.
The regular part vanishes (Lφ = 0, Lψ = 0); m_s(0) = (aᵀΔa/|a|) · (2π aᵀΣ_s a/|a|²)^{-1/2} equals the whole
derivative. So the expectation of the pointwise second-derivative functional (here 0) misses the derivative
entirely, the term has the sign of aᵀΔa, and with Σ = [[1, c],[c, 1]], a = (1, −1), Δ_01 = δ it equals
−δ (π(1−c))^{-1/2}, unbounded as λ_min = 1 − c → 0 (used in Prop. U2).

**In Z.** Z has the brackets γ_uavb, m_uavb, n_uvab, B_uv (hypersurface kinks) and the norms |D_us|. For the
γ-bracket of T3 (both copies; for u = v, T4 adds to ψ): ψ = (2/H) e_ab A_ua A_vb (|m_uavb| + 4ρ) and
Q_Δ(∇γ) = 2Δ_ab <∇_{k_a}γ, ∇_{k_b}γ> + 2Δ_uv <∇_{q_u}γ, ∇_{q_v}γ> (second term only if u ≠ v), so its surface term is

    ∫_{γ_uavb = 0} ψ · 2 (Δ_ab <∇_{k_a}γ, ∇_{k_b}γ> + Δ_uv <∇_{q_u}γ, ∇_{q_v}γ>) / |∇γ| · p_{C_s} dH,

of size ≤ c ρ² (it carries e_ab from Z and Δ from L). It is the integral over a hypersurface, i.e. (density of
γ at 0) × (a conditional expectation on {γ = 0}); it is not the expectation of a pointwise functional of second
derivatives. Is it bounded by c ρ² with c the expectation of a pointwise functional under N(0, C^)? Yes, through
§2 only: |Σ surface terms| ≤ E Z2^T + E|regular part|, and Z2^T contains C^^{-1}X (integrating the delta by parts
against the Gaussian weight is the Stein form). A bound with c independent of C^ is the open problem of §3.
NUMERICAL (§4.4): the surface term is visible but small at rows of 2 (about 2% of the derivative for entry (1,3)).

### Proposition P (what τ-smoothing yields; PROVED, the constants c_i not computed)
Let Z^τ be Z with every bracket |x|, x ∈ {γ, m, n, B}, replaced by a_τ(x) and every norm |D_us| by a_τ(|D_us|)
(except at in-row position 0 of u, where D_us ≡ 0 and S_u stays 0), 0 < τ ≤ 1; gap_τ := Z^τ − Z;
Z2^τ := Σ_{a<b} e_ab |Σ_roles <∇_{x^ρ_a}, ∇_{x^ρ_b}> Z^τ| = sup_{|Δ| ≤ e} |L_Δ Z^τ|. Let P be the row length (32),
r* := max_a r_a and ξ_τ := (2/H) Σ_h [3 + (3/2)(r*² + τ) + 6ρ + ρ P (p_{h,u} + p_{h,v} + Pτ)].
(i) 0 ≤ gap_τ ≤ ρ τ ξ_τ on U.
(ii) Z^τ ∈ C^∞(U) and for α < 1, every C' in the box and s ∈ [0,1]:

    E_{C_s} Z ≤ E_{C^} Z + E_{C^} gap_τ + E_{C^} Z2^τ + θ(α) (E_{C^} (Z2^τ)²)^{1/2}.

So the display of Lemma G2 holds with Z2 := gap_τ + Z2^τ for every τ (no C^^{-1}; third derivatives of A).
(iii) (Corrected after the referee's counterexample `referee/t10_literal_p3.log`; the first version claimed degree 4
and p < 16.) There are constants c_i > 0 depending only on (T, D, H) with Z2^τ ≤ ρ² (1+ρ) (c_1 + c_2/τ) Π(r, p) on U,
Π a polynomial of degree ≤ 6 in the inverse norms with at most the cube of each vector (the cubes occur in the 1/τ
part only); so E (Z2^τ)^p < ∞ uniformly in C for p < 64/6 at fixed τ (for a fixed nonsingular C for p < 64/3).
(iv) At a regular zero x_0 ∈ U of one bracket (exactly one bracket φ vanishes at x_0, and ψ(x_0) Q_Δ(∇φ(x_0)) ≠ 0
for some Δ in the box; ψ > 0 its coefficient in Z): gap_τ(x_0) ≥ ψ(x_0) τ, Z2^τ(x_0) ≥ |ψ Q_Δ(∇φ)|(x_0)/(2τ) − c, and
for every p ≥ 1 and small τ, ‖Z2^τ‖_{L^p(γ_C)} ≥ c_p τ^{-(1−1/p)} with c_p > 0 (depending on C, x_0).
Existence of a regular zero in G is NUMERICAL and certified at reduced size only (rows of 2, D = 16, H = 1, entry
(1,1); `singular.log`, first block: γ = 0 exactly in float64 at a point with all norms² ≥ 4.69 ≥ D/4 = 4 and
<∇_{k_0}γ, ∇_{k_1}γ> = 9.0e-4 ≠ 0; τ L_Δ Z^τ(x_0) = 1.3724e-07 = ψ Δ_01 <∇_{k_0}γ, ∇_{k_1}γ> for τ = 1e-3, 1e-4, 1e-5). Entry (1,1) has
the same single-bracket form at every row length, so the construction is size-independent; not run at D = 64.

Proof. (i) a_τ(x) − |x| ∈ [0, τ]. T2: e_uv [a_τ(B) − |B| + ρ(S^τ_u S^τ_v − S_u S_v)] with S^τ_u ≤ S_u + Pτ and S_u ≤ p_u:
≤ ρτ [1 + ρ P (p_u + p_v + Pτ)]. T3: (a_τ(m) + 4ρ) a_τ(γ) − (|m| + 4ρ)|γ| ≤ τ(|γ| + τ) + τ(|m| + 4ρ), and with F1, F3a
the weighted sum is ≤ ρτ [r*² + τ + 1 + 4ρ]. T4 likewise with F3b: ≤ (1/2) ρτ [r*² + τ + 2 + 4ρ]. T1 has no bracket.
Sum the two copies and average the heads. NUMERICAL: max over samples of gap_τ/(ρτξ_τ) = 0.38 (`singular.log`, `singular_B.log`).
(ii) On U every building block (A, g, D, m, n, B) is of the form |k_a|^{-j} |q_u|^{-l} Ψ(k̂, q̂) with Ψ smooth on the
compact product of spheres (j, l ∈ {0, 1}); a derivative in k_a (q_u) maps this class to itself with j (l) raised
by one, and a_τ has bounded derivatives. Hence Z^τ ∈ C^∞(U) and its derivatives of order ≤ 2 are bounded by
c(τ) times a polynomial of degree ≤ 6 in the inverse norms, which is in L²(γ_C) for every correlation matrix C
(Hölder and E|k|^{-12} < ∞ for D = 64 > 12), uniformly in C. Lemma R (codimension D = 64 ≥ 5) applied to
Σ_s = C_s ⊗ I gives E_{C_s} Z^τ − E_{C^} Z^τ = ∫_0^s E_{C_t} L_Δ Z^τ dt ≤ sup_t E_{C_t} Z2^τ. Then Z ≤ Z^τ on the left,
E_{C^} Z^τ = E_{C^} Z + E_{C^} gap_τ on the right, and Lemma χ.
(iii) In L_Δ Z^τ each factor is differentiated at most twice; only a_τ'' is unbounded in τ, by 1/τ, and it occurs
linearly (each mixed second derivative of a product of a_τ's contains at most one a_τ''). Z^τ carries one factor
e_ab and (1 + ρ)-bounded coefficients; the outer sum another e. In the regular part the mixed derivative ∇_a ∇_b,
a ≠ b, raises the inverse power of each position vector by at most one above that of Z (≤ 1 each, total 2). The
chain-rule term a_τ''(γ) <∇_{k_a}γ, ∇_{k_b}γ> of a bracket γ = <g_ua, g_vb> has ∇_{k_a}γ ~ r_a² r_b and ∇_{k_b}γ ~ r_a r_b²,
i.e. r_a³ r_b³/τ: degree 6 with the cube of each (the referee's scaling test: factors c⁻⁶ exactly).
(iv) gap_τ ≥ ψ (a_τ(φ) − |φ|) = ψτ at x_0 (the other differences are ≥ 0). The term (1/2) a_τ''(φ) ψ Q_Δ(∇φ) of
L_Δ Z^τ equals ψ Q_Δ(∇φ)/(2τ) at x_0; all other terms are bounded uniformly in τ ≤ 1 near x_0 (they contain a_τ,
a_τ' of every bracket and a_τ'' only of brackets that do not vanish near x_0, where a_τ''(x) ≤ τ²/|x|³). On
{|φ| < τ} ∩ B(x_0, δ), a set of γ_C-measure ≥ cτ (∇φ(x_0) ≠ 0 because Q_Δ(∇φ(x_0)) ≠ 0), a_τ''(φ) ≥ 2^{-3/2}/τ and
|ψ Q_Δ(∇φ)| ≥ c, so ∫ (Z2^τ)^p dγ ≥ c τ · τ^{-p}. ∎

**Consequences (they answer question (1)). The first, third and fourth are PROVED from P given a regular zero
in G; the second is a derivation under an H2-type hypothesis with NUMERICAL support (§4.4).**
- Pathwise exponent 3/2. By (iv), any pathwise bound on G of gap_τ + Z2^τ is ≥ c (ρτ + ρ²/τ) − cρ² ≥ c' ρ^{3/2}; by
  (i), (iii) it is ≤ c ρ^{3/2}(1+ρ)² on G at τ = ρ^{1/2} (ρ ≤ 1), with constants independent of C^. So the τ-route gives the
  literal display with a C^-independent pathwise bound of order ρ^{3/2}, and cannot give c2 ρ²(1+ρ): the expected
  e^{3/2} is correct for the pathwise bound.
- Means. Where the weighted level integrals of the brackets are bounded near level 0 (H2-type; the constants are
  surface integrals, not shown independent of C^, §3): E gap_τ = Θ(ρ τ² log(1/τ)) (∫ (a_τ(x) − |x|) dx over a bounded
  range), E Z2^τ = O(ρ²) uniformly in τ, and (E (Z2^τ)²)^{1/2} = Θ(ρ² τ^{-1/2}) (lower bound (iv); upper bound from
  a_τ''² ≤ a_τ''/τ). The right side of (ii) exceeds E_{C^} Z by Θ(ρτ² log(1/τ)) + O(ρ²) + θ Θ(ρ² τ^{-1/2}). With θ treated
  as a fixed coefficient, as the lemma does, the minimum over τ is of order θ^{4/5} ρ^{9/5} (up to the logarithm), at
  τ ≍ (θρ)^{2/5}: not second order. It is second order only if θ itself is counted as small (τ ≍ θ²:
  O(ρ²) + O(ρ θ⁴ log(1/θ))).
- No limit functional: as τ → 0, Z2^τ is bounded in L¹ (under H2) and unbounded in every L^p, p > 1. A Z2 obtained
  from Price on Z is a measure with a part carried by the bracket zero sets, not a function with a second moment.
- Moment orders, as the problem's last paragraph asks: no singularity at |k_a| → 0 obstructs. For fixed τ the
  Price functional of the smoothed Z has every moment of order < 64/6 (uniformly in C; for a fixed nonsingular C
  < 64/3, since no single inverse norm exceeds the cube; corrected from 16 / 32), the transport functional of §2 every moment of order < 64/3. What fails
  for the Price-on-Z functional is every order p > 1 as τ → 0, at rate τ^{-(1−1/p)} (order 2: τ^{-1/2}), by
  concentration on {bracket = 0}.
- Price on Z needs third derivatives of A (Z already contains g, D), whereas the lemma's description
  ("first and second derivatives of the softmax weights") matches h = L²F + 2LF(Δ) of the Taylor form or ∇Z of §2.

## 2. The literal inequality by transport (Stein form)

### Lemma C (linear coupling; PROVED)
Let α < 1, Δ in the box, V_t := (1/2) Δ C_t^{-1} (t ∈ [0,1], continuous), M_t the solution of M' = V_t M, M_0 = I.
Then M_t is invertible and M_t C^ M_tᵀ = C_t. Proof. Both sides solve Γ' = V_t Γ + Γ V_tᵀ, Γ_0 = C^, because
V_t C_t + C_t V_tᵀ = Δ/2 + Δ/2 = C_t'. ∎  (Any V_t with V_t C_t + C_t V_tᵀ = Δ works: V = (Δ/2 + S) C_t^{-1}, S antisymmetric.)

### Proposition C' (transport identity for locally Lipschitz functionals; PROVED)
Let W be locally Lipschitz on U with E_{C_t}|W| < ∞ and ∫_0^1 E_{C_t} |<∇W(Y), V_t Y>| dt < ∞ (∇W the a.e. gradient,
<ξ, VY> := Σ_roles Σ_a <ξ^ρ_a, (VY)^ρ_a>). Then for s ∈ [0,1]

    E_{C_s} W − E_{C^} W = ∫_0^s E_{C_t} <∇W(Y), V_t Y> dt.

Proof. X ~ N(0, C^) per copy; M_t X ~ N(0, C_t) by Lemma C.
(1) For a.e. X the path t ↦ M_t X, t ∈ [0,1], stays in U: for a role ρ and position a, the set of X^ρ ∈ R^{T×D}
with (M_t X)^ρ_a = 0 for some t is the image of [0,1] × {Y : y_a = 0} under the C¹ map (t, Y) ↦ M_t^{-1} Y, a manifold
of dimension (T−1)D + 1 < TD, hence Lebesgue null.
(2) For such X, t ↦ W(M_t X) is Lipschitz on [0,1] (W is Lipschitz on compact subsets of U), hence absolutely
continuous. The set E of points of U where W is not differentiable is Borel and null (Rademacher), so
{(t, X) : M_t X ∈ E} has null t-slices and is null: for a.e. X, W is differentiable at M_t X for a.e. t, and there
d/dt W(M_t X) = <∇W(M_t X), V_t M_t X> (chain rule for a Fréchet-differentiable function along a C¹ path).
(3) W(M_s X) − W(X) = ∫_0^s <∇W(M_t X), V_t M_t X> dt for a.e. X; take E and use Fubini (integrability assumed). ∎

### Lemma M (majorant of the velocity; PROVED)
Let α < 1, |Δ| ≤ e, t ∈ [0,1], Y ∈ R^{T×D} (one role), w := C^^{-1} Y. Then for every position a

    |(Δ C_t^{-1} Y)_a| ≤ ω_a(e; Y, C^) := Σ_b e_ab |w_b| + (α/(1−α)) (Σ_b e_ab²)^{1/2} (Σ_b |w_b|²)^{1/2}.

Proof. C_t^{-1} = C^^{-1} − t C_t^{-1} Δ C^^{-1}, so Δ C_t^{-1} Y = Δ w − t Δ C_t^{-1} Δ w. |(Δw)_a| ≤ Σ_b e_ab |w_b|. Per
channel d, |(Δ C_t^{-1} Δ w^d)_a| ≤ |Δ_a·|_2 ‖C_t^{-1}‖_op ‖Δ‖_op |w^d|_2 ≤ |e_a·|_2 (αλ)/((1−α)λ) |w^d|_2; take the l² norm over
channels. ∎

### Lemma g (PROVED; sharp)
For y ∈ R^D fixed and f(k) := P_k y/|k|: |Df(k)[δ]| ≤ (2/√3) |y| |δ| / |k|² =: c_g |y||δ|/|k|².
Proof. With y = y_∥ k̂ + y_⊥, δ = δ_∥ k̂ + δ_⊥: Df[δ] = −(y_∥ δ_⊥ + δ_∥ y_⊥ + <δ_⊥, y_⊥> k̂)/|k|². Its squared norm times
|k|⁴ is ≤ (|y_∥||δ_⊥| + |δ_∥||y_⊥|)² + |δ_⊥|²|y_⊥|² = |y|²|δ|² [cos²(θ−φ) + sin²φ cos²θ] (angles of y, δ against k̂) ≤
|y|²|δ|² max_{x ∈ [0,1]} [1 − x² + (1+x)²/4] = (4/3)|y|²|δ|², x = |sin(θ−φ)|. NUMERICAL: the ratio 1.154700 is attained
(`validate.log` (4)). ∎

### Lemma D (pathwise gradient bounds for Z; PROVED; checked numerically)
Let X ∈ U at which Z = Z_uv(e; ·, C^) is differentiable (a.e.), ω_a ≥ 0 weights, 𝒮 := supp(u) ∪ supp(v) (the
positions s ≤ u of u's row and s ≤ v of v's row), r* := max_{a∈𝒮} r_a. Then

    Σ_a ω_a |∇_{k_a} Z| ≤ B^k := (1/H) Σ_h 2ρ ε { 2 + 2(2 + 1/κ)(1+ρ) p_{h,u} p_{h,v} [u≠v]
                                               + r*² (8 + 4c_g/κ + ρ(12 + 12c_g/κ)) },      ε := max_{a∈𝒮} r_a ω_a,
    Σ_a ω_a |∇_{q_{h,a}} Z| ≤ B^{q_h} := (1/H) ρ (ε_{h,u} + ε_{h,v}) { 2 + 2(2 + c_g/κ)(1+ρ) p_{h,u} p_{h,v} [u≠v]
                                               + r*² (8 + 4/κ + ρ(12 + 12/κ)) },             ε_{h,w} := p_{h,w} ω_w

(for u = v read ε_{h,u} + ε_{h,v} = 2 ε_{h,u}; ∇_{q_{h,a}} Z = 0 for a ∉ {u, v}).

Proof. Fix a role and a direction ζ in it with |ζ_a| ≤ ω_a; for a function F put
D̄F := limsup_{t→0} |F(X + tζ) − F(X)|/|t|. D̄ is subadditive, D̄(FG) ≤ |F| D̄G + |G| D̄F for continuous F, G,
D̄|F| ≤ D̄F (also for vector norms), and D̄F = |∂F| for C¹ F (∂ := derivative along ζ). At a differentiability
point, choosing ζ_a = ω_a ∇_a Z/|∇_a Z| gives Σ_a ω_a |∇_a Z| = ∂Z ≤ D̄Z, so it suffices to bound D̄Z. All of A, g, D, m,
n, B are C^∞ on U; only |·| is not, and D̄|F| ≤ |∂F| removes it. Fix a head.

Scores. ∇_{k_a} s_ua = g_ua (|g_ua| ≤ r_a, F1) and ∇_{q_u} s_ua = π_ua := P_{q_u} R_uᵀ k~_a/|q_u| (|π_ua| ≤ p_u; D_us =
A_us (π_us − π̄_u), π̄_u := Σ_j A_uj π_uj). So ∂s_ua =: t_ua with |t_ua| ≤ ε_u, where ε_u := ε in the k-role (both rows) and
ε_u := p_u ω_u in the q-role (row u only; ∂A_v involves ε_v). ∂A_ua = A_ua (t_ua − t̄_u). Since Σ_a A_ua (t_ua − t̄_u)² ≤ ε_u²:

    (CS-A)  Σ_a |∂A_ua| c_a ≤ ε_u (Σ_a A_ua c_a²)^{1/2}  for c_a ≥ 0;   in particular Σ_a |∂A_ua| ≤ ε_u and
            Σ_a |∂A_ua| (x_aᵀ C x_a)^{1/2} ≤ ε_u (F3: Σ_a A_ua x_aᵀCx_a ≤ 1);
    (CS-C)  ∂A_u = Σ_a A_ua (t_ua − t̄_u) x_a, hence |(∂A_u)ᵀ C y| ≤ ε_u (yᵀCy)^{1/2} for every y.

Brackets' factors. k-role: |∂g_ua| ≤ c_g r_a² ω_a/κ (Lemma g, |R_aᵀ q~_u| = κ) and ∂π_us = P_{q_u} R_uᵀ ∂k~_s/|q_u| with
|∂k~_s| ≤ κ|ζ_s|/|k_s|, so |∂π_us| ≤ p_u ε/κ. q-role: |∂q~_u| ≤ ε_u, so |∂g_ua| ≤ r_a ε_u/κ, and |∂π_us| ≤ c_g p_u ε_u/κ
(Lemma g with (k, y) := (q_u, R_uᵀ k~_s)). Therefore, with Γ_uv := 2c_g ε/κ (k), (ε_u+ε_v)/κ (q) and Γ_uu := 2c_g ε/κ (k),
2ε_u/κ (q): |∂γ_uavb| ≤ r*² Γ_uv, |∂γ_uaub| ≤ r*² Γ_uu. And with d := 2 + 1/κ (k), 2 + c_g/κ (q):

    Σ_s |∂D_us| ≤ Σ_s |∂A_us| |π_us − π̄_u| + Σ_s A_us |∂π_us − Σ_j A_uj ∂π_uj| + |Σ_j ∂A_uj π_uj| ≤ p_u ε_u d

(first and third by CS-A / Cauchy–Schwarz with Σ_s A_us |π_us − π̄_u|² ≤ p_u²; second ≤ max_s |∂π_us|).

Terms of Φ(u,v) (e_ab ≤ ρ, |γ| ≤ r*² by F1, S_u ≤ p_u by F2, |C^_ss'| ≤ 1):
- T1 = Σ e_ab A_ua A_vb: D̄ ≤ ρ (ε_u + ε_v).
- T2 = [u≠v] e_uv (|B_uv| + ρ S_u S_v): D̄ ≤ ρ(1+ρ)(p_v Σ_s|∂D_us| + p_u Σ_s'|∂D_vs'|) ≤ ρ(1+ρ) p_u p_v d (ε_u + ε_v).
- T3 = Σ e_ab A_ua A_vb (|m_uavb| + 4ρ)|γ_uavb|, m = x_aᵀ C y_b. Σ_{a,b} |∂A_ua| A_vb |m| ≤ Σ_a |∂A_ua| (x_aᵀCx_a)^{1/2} ≤ ε_u
  (Cauchy–Schwarz for C, Jensen, F3, CS-A), same for v; ∂m = −(∂A_u)ᵀ C y_b − x_aᵀ C ∂A_v, so Σ A_ua A_vb |∂m| ≤ ε_u + ε_v
  (CS-C, Jensen, F3); Σ A_ua A_vb (|m| + 4ρ) ≤ 1 + 4ρ (F3a). D̄T3 ≤ ρ r*² [(1+4ρ)(ε_u+ε_v) + (ε_u+ε_v) + (1+4ρ) Γ_uv].
- T4 = (1/2) Σ e_ab A_ua A_ub (|n_uvab| + 4ρ)|γ_uaub|, n = −(x_a + x_b)ᵀ C A_v. Σ_{a,b} |∂A_ua| A_ub |n| ≤ 2ε_u (CS-A,
  A_vᵀCA_v ≤ 1, F3); ∂n = 2(∂A_u)ᵀ C A_v − (x_a + x_b)ᵀ C ∂A_v, Σ A_ua A_ub |∂n| ≤ 2ε_u + 2ε_v (CS-C);
  Σ A_ua A_ub (|n| + 4ρ) ≤ 2 + 4ρ (F3b). D̄T4 ≤ ρ r*² [(2+4ρ) ε_u + (ε_u + ε_v) + (1+2ρ) Γ_uu].
Add Φ(u,v) and Φ(v,u). k-role (ε_u = ε_v = ε): 2ρε {2 + 2d(1+ρ)p_u p_v + r*²(8 + 4c_g/κ + ρ(12 + 12c_g/κ))}.
q-role: ρ(ε_u+ε_v) {2 + 2d(1+ρ) p_u p_v + r*² (8 + 4/κ + ρ(12 + 12/κ))}. Average over heads (the k-role enters every
head, q_h only head h). ∎

NUMERICAL (`validate.log` (3)): on 18432 (sample, entry) points at six sizes, norms rescaled by e^{±1.5σ} to leave
G, random weights ω: max of (left side)/(bound) = 0.144 (k), 0.129 (q). The bounds hold with a factor ≈ 7 to spare.

### Theorem T (literal inequality, transport form; PROVED)
Let C^ be a correlation matrix with λ = λ_min(C^) > 0, e as in §0 with α = |e|_F/λ < 1. For X ∈ U put
w^ρ := C^^{-1} X^ρ, ω^ρ_a := ω_a(e; X^ρ, C^) of Lemma M, and

    Z2^T_uv(e; X, C^) := (1/2) Σ_roles Σ_a ω^ρ_a(e; X, C^) |∇_{x^ρ_a} Z_uv(e; X, C^)|     (a.e.; ≥ 0).

Then for every symmetric C' with |C' − C^| ≤ e and every s ∈ [0,1]:

    (T1)  E_{C_s} Z = E_{C^} Z + ∫_0^s E_{C_t} <∇Z(Y), (1/2) Δ C_t^{-1} Y> dt,
    (T2)  |E_{C_s} Z − E_{C^} Z| ≤ ∫_0^s E_{C_t} Z2^T dt ≤ s · sup_{t ≤ s} E_{C_t} Z2^T
                                 ≤ s · ( E_{C^} Z2^T + θ(α) (E_{C^} (Z2^T)²)^{1/2} ),

in particular E_{C_s} Z ≤ E_{C^} Z + E_{C^} Z2^T + θ(α) (E_{C^} (Z2^T)²)^{1/2} (the display of Lemma G2 with Z2 := Z2^T).
Moreover:
(T3) Pathwise, a.e. on U: Z2^T ≤ (1/2)(B^k + Σ_h B^{q_h}) with B of Lemma D at ω = ω^ρ. For D = 64, H = 4, on G:

    Z2^T ≤ ρ [ (107 + 144ρ) ω^k_* + (13.3 + 17.8ρ) Σ_h (ω^{q_h}_u + ω^{q_h}_v) ],  ω^k_* := max_{a∈𝒮} ω^k_a,
         ≤ ρ² (1+ρ) [ 144 Ω^k + 35.6 Σ_h Ω^{q_h} ],  Ω^ρ(X; C^, α) := Σ_b |w^ρ_b| + (α/(1−α)) √(T−1) (Σ_b |w^ρ_b|²)^{1/2}.

Ω is not bounded on G (G bounds the norms from below only). On G_Λ := G ∩ {all |x^ρ_t|² ≤ Λ}:
Ω^ρ ≤ √Λ N(C^, α), N := Σ_{b,c} |(C^^{-1})_bc| + (α/(1−α)) √(T(T−1))/λ, so Z2^T ≤ c2(C^) ρ²(1+ρ) with
c2(C^) = 286.4 √Λ N(C^, α); with Λ = 176, P(G_Λᶜ) ≤ 320 (1.3295e-10 + 2.1415e-12) ≤ 4.33e-8.
(T4) Moments: E_C (Z2^T)^p < ∞ for every correlation matrix C with λ_min(C) > 0 and every p < 64/3; in particular
all moments of order < 16.
(T5) Degree in e: Z2^T(te) = O(t²) as t → 0, with t^{-2} Z2^T(te) → (1/2) Σ_roles Σ_a (Σ_b e_ab |w^ρ_b|) |∇_{x^ρ_a} Z^{(1)}|
(Z^{(1)} := Z without widenings); the rest is of degree 3 and 4 in e times powers of 1/(1−α) (widenings of Z, and
the α/(1−α) part of ω).

Proof. Z is locally Lipschitz on U (C^∞ functions composed with |·|, sums, products). By Lemma M, for the field
V_t = (1/2)ΔC_t^{-1}: |<∇Z(Y), V_t Y>| ≤ Σ_roles Σ_a |∇_a Z| |(V_t Y)^ρ_a| ≤ Z2^T(Y) for every Δ in the box and t. By
Lemma D, Z2^T ≤ (1/2)(B^k + Σ_h B^{q_h}) ≤ c ρ(1+ρ) (r* + r*³ + r* Σ_h p p + Σ_h (p_{h,u} + p_{h,v})(1 + p p + r*²)) max ω.
Under any correlation matrix C the inverse norms satisfy E r_a^m, E p^m < ∞ for m < 64 (χ²_64) and r* ≤ Σ_a r_a-type
bounds give E r*^m ≤ T E r^m; ω is a seminorm of the Gaussian vector C^^{-1}X with all moments finite. The highest
inverse degree is 3 (r*³, r* p p, p r*²), so Hölder gives (T4) and the integrability needed in Prop. C' (also
E|Z| < ∞ by gap 1 (★)). Prop. C' gives (T1); the pointwise bound gives the first inequality of (T2); Lemma χ applied
to f = Z2^T ∈ L²(N(0, C^)) and C_t (in the box, same α) gives the last. (T3): insert r*, p ≤ 2 and ε ≤ 2ω on G into
Lemma D: B^k ≤ ω^k_* ρ {204 + 8c_g + ρ(260 + 24c_g)}, B^{q_h} ≤ (ρ/2)(ω_u + ω_v){52 + c_g + ρ(70 + c_g)}, c_g = 2/√3;
ω_a ≤ ρ Ω because e_ab ≤ ρ and |e_a·|_2 ≤ ρ √(T−1). On G_Λ, |w_b| ≤ √Λ Σ_c |(C^^{-1})_bc| and
(Σ_b |w_b|²)^{1/2} ≤ √(TΛ)/λ. Tail: P(χ²_64 < 16) = 1.3295e-10 (gap 1 (c)), P(χ²_64 > 176) = 2.1415e-12 (`validate.log` (7)).
(T5): Z = Z^{(1)} + (widenings, each with an explicit factor ρ), ω = (degree 1) + α/(1−α) (degree 1), α of degree 1. ∎

Remarks.
1. Hypotheses compared with A3. Theorem T needs exactly α < 1, as A3(b). The entrywise Neumann majorant
   N := e|C^^{-1}| (I − e|C^^{-1}|)^{-1} ≥ |Δ C_t^{-1}| (entrywise; from ΔC_t^{-1} = Σ_{j≥0} (−t)^j (ΔC^^{-1})^{j+1}) needs the
   spectral radius ϱ(e |C^^{-1}|) < 1, which is implied by α < T^{-1/2} (ϱ ≤ ‖e‖_op ‖|C^^{-1}|‖_op ≤ |e|_F ‖C^^{-1}‖_F ≤ α√T) and is NOT implied
   by α < 1: NUMERICAL example (`validate.log` (6)), ϱ = 1.291 α at T = 8, so ϱ > 1 for α > 0.775. Its functional (1/2) Σ_a |∇_a Z| Σ_b N_ab |x_b|
   is also larger to leading order than Z2^T (Σ_b e_ab |w_b| ≤ Σ_b (e|C^^{-1}|)_ab |x_b|). Lemma M's form is preferable.
2. Z2^T is built from the a.e. gradient of Z, i.e. from second derivatives of the softmax weights (∂g, ∂D), as the
   lemma's wording asks; it also contains C^^{-1}X, which the lemma's wording does not allow for ("entries of e and C").
3. Other velocity fields. Any v_t with ∂_t p_t + div(p_t v_t) = 0 may replace V_t Y. Linear ones are
   (Δ/2 + S) C_t^{-1} Y with S antisymmetric; the symmetric (Bures / optimal transport) one solves V C_t + C_t V = Δ and
   minimises E|VY|² (in the eigenbasis of C_t: V_ij = Δ_ij/(μ_i + μ_j), against Δ_ij/(2μ_j) for S = 0). None removes the
   dependence on C^: see Prop. U2(b).
4. Size (NUMERICAL, §4.2). Z2^T bounds E|<∇Z, VY>| and more (supremum over Δ inside), while the true derivative
   E<∇Z, VY> is an integration by parts smaller: the absolute value costs ×7 to ×30, the supremum over the box and
   Lemma M another ×4 to ×8. Still, θ now multiplies a second-order term: at the reference operating points
   (rows of 32, layers 1–3, θ = 0.41, 0.94, 3.43) E Z2^T is 1% to 3% of E Z for within-row entries, and
   E Z2^T + θ L2(Z2^T) is ×24 to ×29 (within-row) and ×2.7 to ×11 (cross-row) below A3(b)'s θ (E Z²)^{1/2}.
5. Use a posteriori (not worked out). E Z2^T and E (Z2^T)² need confidence bounds. The pathwise constant of (T3)
   is far above the mean (layer 1: N = 118.4, c2(C^) = 4.5e5, c2 ρ²(1+ρ) = 0.243 against E Z2^T = 3.6e-6; `validate.log` (7)), so an empirical-Bernstein range
   term is unusable for the second moment; a truncation with the moment bound (T4), or a deterministic bound of
   sup_t E_{C_t} Z2^T through Lemma D and χ² moments (no θ at all), would be needed.
6. Cost. Z2^T needs one reverse-mode gradient of Z per sample and C^^{-1}; no second derivatives.

## 3. Universal constants

**Proposition U1 (reduction; PROVED).** Let
K := sup (E_{C_s} Z_uv(e; X, C^) − E_{C^} Z_uv(e; X, C^)) / (ρ²(1+ρ)(1+θ(α)))
over all admissible (C^, e with α < 1, C' in the box, s, (u,v)).
(a) If literal G2 holds with a Z2 ≥ 0 that satisfies a universal (★)-type bound Z2 ≤ ρ²(1+ρ) Π(r, p) on U (Π a fixed
polynomial of degree < 32 in the inverse norms, coefficients independent of C^) then K ≤ ‖Π‖_{L²} < ∞ (a bound that
depends only on the χ²_64 law of the norms).
(b) If K < ∞ then literal G2 holds with the constant functional Z2 := K ρ²(1+ρ) (not homogeneous of degree 2, not
built from derivatives, and K is not explicit).
Proof. (a) E Z2 + θ (E Z2²)^{1/2} ≤ ρ²(1+ρ)(1+θ) (E Π²)^{1/2}, and E Π² is bounded by Hölder and E y^p < ∞, p < 32,
whatever C^ is. (b) is immediate. ∎
So, within functionals with universal pathwise bounds, literal G2 is equivalent to K < ∞.

**Proposition U2 (the transport route cannot give a universal constant; PROVED).**
(a) For Lipschitz functionals the dependence on λ_min is real: Example E with one copy, Σ = [[1, c],[c, 1]], W = ρ|x_0 − x_1|
(ρ-Lipschitz up to √2, like Z in order of magnitude), Δ_01 = −ρ, α = √2ρ/(1−c) fixed:
(E_{C'} W − E_{C} W)/ρ² = (2/√π) (√(1−c+ρ) − √(1−c))/ρ ≥ (1/√π)(1+α/√2)^{-1/2} λ_min^{-1/2} → ∞ as λ_min = 1 − c → 0. Hence
no argument that uses only pathwise bounds on ∇Z (as Lemma D) can give a constant independent of C^.
(b) For any velocity field v_t with E_{C_t}|v_t|² < ∞ satisfying d/dt E_{C_t} f = E_{C_t}<∇f, v_t> for quadratic f, any copy c
and any unit n ∈ R^T: E_{C_t} <n, v_t^c>² ≥ (nᵀΔn)² / (4 nᵀC_t n). (Take f = <n, X^c>²: nᵀΔn = 2 E[<n, X^c><n, v^c>] and
Cauchy–Schwarz.) With n = (e_0 − e_1)/√2, Δ = ∓ρ(E_01 + E_10): ≥ ρ²/(4 nᵀC_t n), i.e. ‖v‖_{L²} ≥ ρ/(2 √(1 − C_t,01)) per copy.
(c) NUMERICAL (§4.3): E_{C^} Z2^T/ρ² grows like λ_min^{-1/2} along the four families, as (a), (b) predict.

**Proposition U3 (what would settle it: the channel-rotation average; PROVED as a conditional statement).**
𝒢 := O(D)^{H+1} acts on X by x^ρ_a ↦ O_ρ x^ρ_a (one rotation of the channel space per role, the same at all
positions). N(0, C)^{⊗R} is 𝒢-invariant for every C (covariance C ⊗ O Oᵀ = C ⊗ I). Put Z̄(X) := ∫_𝒢 Z(OX) dO (Haar).
(a) E_C Z = E_C Z̄ for every correlation matrix C (Fubini, Z ≥ 0); Z̄ depends on X only through the Gram matrices of
the roles; Z̄ ≠ Z because RoPE does not commute with 𝒢.
(b) Suppose (SB): Z̄ ∈ C¹(U) with locally Lipschitz gradient, and for a.e. X and all a ≠ b
|Σ_roles <∇_{x^ρ_a}, ∇_{x^ρ_b}> Z̄| ≤ ρ(1+ρ) Π(r, p) with Π a polynomial in the inverse norms of degree ≤ 4, coefficients
independent of C^. Then literal G2 holds with Z2 := Σ_{a<b} e_ab |Σ_roles <∇_{x^ρ_a}, ∇_{x^ρ_b}> Z̄| (a pointwise
functional, no C^^{-1}), Z2 ≤ (T(T−1)/2) ρ²(1+ρ) Π, all moments of order < 16 finite, bounded on G by a constant
independent of C^ times ρ²(1+ρ).
Proof of (b). Lemma R holds for f ∈ C¹(U) with locally Lipschitz gradient (its second weak derivatives are the
a.e. Hessian; the two integrations by parts against f χ_ε are unchanged). So
E_{C_s} Z − E_{C^} Z = E_{C_s} Z̄ − E_{C^} Z̄ = ∫_0^s E_{C_t} L_Δ Z̄ dt ≤ sup_t E_{C_t} Z2, and Lemma χ. ∎
(SB) is a statement about Haar measure only: writing Z as Σ ψ_B Π|φ_B|, the second derivative of Z̄ has the regular
part (bounded as above) and, per bracket, ∫_𝒢 ψ_B ∂φ_B ∂'φ_B δ_0(φ_B(OX)) dO, so (SB) reduces to the weighted
small-ball bounds (not proved)

    (1/2τ) ∫_𝒢 1[|φ_B(OX)| < τ] (ψ_B |∇φ_B|²)(OX) dO ≤ Π_B(r, p)   for all X ∈ U, 0 < τ ≤ τ_0, and all C^ (inside m, n, B),

uniformly over all configurations X (all Gram data, including all positions equal). The randomness that smooths
the kinks is then the rotation of the channel space, whose law does not depend on C^; this is why K < ∞ is
plausible although transport costs λ^{-1/2}.

**OPEN (U).** Is K < ∞? Equivalently in spirit: does (SB) hold? What I could show:
- Sufficient by Lemma S (under H2): a constant K' independent of C^ with
  Σ_brackets ∫_{φ_B = 0} ψ_B |Q_Δ(∇φ_B)| / |∇φ_B| p_C dH ≤ K' ρ² for all correlation matrices C ≻ 0; the regular part is
  universally bounded (a.e. second derivatives of Z are ≤ ρ(1+ρ) × a polynomial of degree 4 in the inverse norms
  with coefficients depending only on (T, D, H); proof of P(iii), regular part, |C^_ab| ≤ 1).
- Scaling heuristic (not a proof). Let C^ → C_0 singular with range-support V. A bracket that vanishes to order j
  on V (in the thin directions, scale √λ) has density at 0 of order λ^{-j/2}, gradient λ^{(j−1)/2} and
  Q_Δ ≲ αλ |∇φ|², so (surface term)/ρ² ≍ λ^{j/2 − 1}: unbounded only for j = 1 (a bracket vanishing linearly on V), as
  in Example E; bounded for j = 0 (generic) and j ≥ 2.
- For the brackets of Z, I found no j = 1 case: m_uavb = x_aᵀC^y_b and n vanish identically on V only when
  x_aᵀC_0 = 0 as a covector (then the gradient vanishes too and the bracket is O(√λ) small with its gradient);
  B_uv on duplicated rows and γ on duplicated keys and queries become nonnegative quadratic forms (j = 2); q and k
  are independent roles, so no relation inside V makes g_ua ⊥ g_vb. This is a case check, not a classification.
- Conditioning on all but one position only gives density ≤ c ((C^{-1})_bb)^{1/2} (again λ^{-1/2}); a uniform bound
  must use the channel rotations (U3), and then depends on the RoPE angles (for γ_uaub with k_a ≈ k_b the value on V
  is 64 q̂ᵀ S_{u−a}ᵀ P_k S_{u−b} q̂/|k|², S_j := rotation by j positions; its law near 0 is set by cos(jθ_i)).
- Evidence (NUMERICAL, §4.3): change/ρ² stays bounded as λ_min → 0 at α = 1/2 on four families (it converges in
  three; two radii shapes, both signs, three entries), a random search found nothing larger than 1.5 at rows of 2
  and 3, and the dup family reaches 2.2 at rows of 4.

## 4. Numerics (all NUMERICAL; float64, fixed seeds; `run_all.sh` regenerates every log)

### 4.1 Implementation checks (`validate.log`)
- `zlit.Z_entry` (gap 1's literal Z, any size) against refnum's `zsampler.Z_gap1` at full size on identical
  samples, 9 entries: max relative difference 4.2e-16. RoPE against the engine's `rotary`: 0.
- Lemma D: ratio (left side)/(bound) ≤ 0.144 (k), 0.129 (q) on 18432 points. Lemma g: ratio 1.154700 ≤ 2/√3.
- Rows of 2: Z_11 = (2/H) Σ_h e_01 σ_h(1−σ_h) [2 + (1 − C^_01 + 12ρ)|γ_h|], σ_h = A_{h,11}, γ_h = <g_{h,10}, g_{h,11}>
  (T1..T4 summed by hand): relative difference 4.9e-16. This entry has a single bracket.

### 4.2 The change is second order; Z2^T dominates (`change_1.log`, `change_2.log`, `change_3.log`, `refpoint.log`)
C^ generic (seeded, λ_min ≈ 0.4), e = ρ on every off-diagonal entry, Δ = ρ S at sign corners S: all +, all −,
random signs, ± sign(n nᵀ) (n the bottom eigenvector); X = Lξ, X' = L'ξ with the same ξ (Cholesky roots).
(E_{C^+Δ} Z − E_{C^} Z)/ρ² at the smallest ρ, the exact derivative E<∇Z, ½ΔC^^{-1}X>/ρ² ("Stein", corner +), and the
bound, all divided by ρ²:

| rows, D, H; ρ; α; θ | entry | +, −, rand, thin+, thin− (±s.e. ≤ 0.003) | Stein (+) | E Z/ρ | E Z2^T | L2(Z2^T) | E Z2^T + θ L2 | A3(b): θ (E Z²)^{1/2} | E Z2^T / max\|change\| |
|---|---|---|---|---|---|---|---|---|---|
| 4, 16, 1; 0.005; 0.090; 0.375 | (3,3) | +0.2050, −0.2043, −0.0070, −0.0176, +0.0177 | +0.2003 | 1.593 | 18.88 | 20.90 | 26.72 | 121.1 | 92 |
| | (2,3) | −0.1802, +0.1838, −0.0740, −0.0726, +0.0747 | −0.1856 | 1.794 | 14.81 | 17.04 | 21.20 | 135.4 | 81 |
| | (3,7) | +0.0769, −0.0751, −0.0637, +0.0163, −0.0136 | +0.0757 | 2.103 | 3.38 | 3.58 | 4.72 | 157.7 | 44 |
| 4, 16, 4; 0.005; 0.097; 0.676 | (3,3) | +0.2201, −0.2194, +0.1492, +0.0025, −0.0024 | +0.2223 | 1.575 | 13.91 | 14.44 | 23.67 | 213.7 | 63 |
| | (3,7) | +0.0319, −0.0303, +0.0273, −0.0052, +0.0073 | +0.0312 | 2.091 | 2.38 | 2.44 | 4.02 | 282.7 | 75 |
| 8, 64, 4; 0.003; 0.109; 2.417 | (7,7) | +0.1356, −0.1356, −0.0065, +0.0589, −0.0594 | +0.1346 | 1.867 | 30.45 | 32.88 | 109.9 | 1505 | 225 |
| | (7,15) | +0.0761, −0.0754, −0.0870, −0.0705, +0.0711 | +0.0754 | 2.065 | 4.27 | 4.30 | 14.66 | 1663 | 49 |

- Second order: the ratio is a + bρ (b from the widenings and the curvature in s), e.g. entry (3,7), corner +, rows
  of 4, H = 1: 0.1239, 0.0922, 0.0769 at ρ = 0.02, 0.01, 0.005; entry (3,3): 0.2208, 0.2102, 0.2050. The constant
  on these generic C^ is |change|/ρ² ≤ 0.24. The sign follows the corner (first order in Δ), as (T1) says, and
  the Stein form agrees with the finite difference (identity (T1)).
- Theorem T's bound holds with room: E Z2^T is ×44 to ×225 the largest corner change. The loss splits into the
  absolute value (E ½Σ_a |∇_a Z| |(ΔC^^{-1}X)_a| is ×7 to ×30 the derivative; `absdir` in the logs) and the supremum over
  the box with Lemma M (another ×4 to ×8).
- Against A3(b): E Z2^T + θ L2 is ×4.5 to ×70 below θ (E Z²)^{1/2} at rows of 4, and ×14 and ×113 at rows of 8.

Reference operating points (C^, e of `refnum/state_ld_l{1,2,3}.pt`; rows of 32, D = 64, H = 4; n = 200 samples; point
estimates, no confidence bounds; engine RoPE, gap 1's literal Z):

| layer; λ_min; ρ; α; θ | entry | E Z | E Z2^T | E Z2^T + θ L2 | A3(b): θ (E Z²)^{1/2} | ratio |
|---|---|---|---|---|---|---|
| 1; 0.279; 7.34e-4; 0.031; 0.411 | (31,31) | 3.29e-4 | 3.58e-6 | 5.09e-6 | 1.36e-4 | 26.7 |
| | (20,31) | 3.68e-4 | 3.74e-6 | 5.30e-6 | 1.52e-4 | 28.6 |
| | (31,63) | 1.06e-4 | 2.90e-6 | 4.09e-6 | 4.40e-5 | 10.7 |
| | (10,50) | 6.19e-5 | 3.39e-6 | 4.81e-6 | 2.62e-5 | 5.4 |
| 2; 0.356; 1.10e-3; 0.063; 0.937 | (31,31) | 9.31e-4 | 1.90e-5 | 3.69e-5 | 8.73e-4 | 23.7 |
| | (20,31) | 1.02e-3 | 1.83e-5 | 3.56e-5 | 9.58e-4 | 27.0 |
| | (31,63) | 1.73e-4 | 1.18e-5 | 2.29e-5 | 1.63e-4 | 7.1 |
| | (10,50) | 8.79e-5 | 1.19e-5 | 2.33e-5 | 8.49e-5 | 3.7 |
| 3; 0.382; 1.70e-3; 0.125; 3.428 | (31,31) | 2.08e-3 | 6.74e-5 | 3.00e-4 | 7.15e-3 | 23.8 |
| | (20,31) | 2.23e-3 | 5.85e-5 | 2.60e-4 | 7.64e-3 | 29.4 |
| | (31,63) | 2.40e-4 | 3.69e-5 | 1.64e-4 | 8.26e-4 | 5.0 |
| | (10,50) | 1.12e-4 | 3.26e-5 | 1.46e-4 | 3.92e-4 | 2.7 |

### 4.3 λ_min → 0 at fixed α = 1/2 (`lam_*.log`, `search_*.log`)
Rows of 2, D = 16, H = 1 (T = 4), entries (1,1), (1,3), (0,1). Families: merge (positions 0, 1 nearly equal),
dup (the two rows nearly identical), rank1 (C = (1−λ)11ᵀ + λI), defic (rank T−2 plus λI). Radii: e = ρ on all
pairs with Δ = ±ρ sign(n nᵀ), and e = ρ on the single pair maximising |n_i n_j| with Δ = ±e. Exact samples
X' = C'^{1/2} C^^{-1/2} X, antithetic in the thin eigen-directions, n = 4·10⁴ pairs. Largest |change|/ρ² over entries,
radii and signs, and largest E Z2^T/ρ²:

| λ | merge: change, Z2^T | dup: change, Z2^T | rank1: change, Z2^T | defic: change, Z2^T |
|---|---|---|---|---|
| 1e-1 | 0.498, 30 | 1.343, 41 | 0.452, 45 | 0.345, 50 |
| 1e-2 | 0.457, 68 | 1.782, 124 | 0.446, 129 | 0.407, 147 |
| 1e-3 | 0.450, 198 | 1.884, 392 | 0.447, 402 | 0.199, 461 |
| 1e-4 | 0.450, 612 | 1.907, 1239 | 0.446, 1270 | 0.301, 1456 |
| 1e-5 | 0.450, 1922 | 1.913, 3917 | 0.447, 4016 | 0.199, 4604 |

(standard errors ≤ 0.02; the defic column changes because the seeded C^ and the worst entry change with λ.)
- The change/ρ² converges to a finite limit in the merge, dup and rank1 families (merge 0.4495 ± 0.0033,
  dup 1.913 ± 0.020, rank1 0.447 ± 0.006) and stays bounded in defic: no sign of K = ∞.
- E Z2^T/ρ² grows by ×3.1 to ×3.2 per decade of λ, i.e. as λ_min^{-1/2} (Prop. U2).
- Rows of 4 (`lam_dup_4.log`, dup family, D = 16, H = 1, entry (3,7), corner +): −1.513, −2.137, −2.198, −2.203,
  −2.233 (s.e. 0.02 to 0.06) at λ = 1e-1 … 1e-5: convergent again; E Z2^T/ρ² = 105, 372, 1183, 3742, 11833.
- Random search (`search_2.log`, `search_3.log`): nearly singular C^ of random rank with random near-duplicates,
  λ ∈ {1e-2, 1e-3}, three radii shapes, four directions, every entry: largest |change|/ρ² = 0.846 ± 0.024 at rows
  of 2 (9 configurations × 10 entries × 4 directions) and 1.50 ± 0.09 at rows of 3 (6 × 21 × 4). Nothing above the
  dup family's value. The limit may grow with the row length (1.91 at rows of 2, 2.2 at rows of 4, e full), which
  a constant depending on (T, D, H) allows.

### 4.4 Price on Z: the singular term and the τ-family (`singular.log`, `singular_B.log`)
Rows of 2, D = 16, H = 1, λ_min = 0.652, ρ = 0.02, e = ρ on all pairs, one random sign corner. L_Δ Z^τ computed exactly
by double backward; at τ = 0 autograd returns the regular (a.e.) part. All values /ρ².

| entry | true d/ds (Stein) | finite difference (CRN) | regular part (τ = 0) | E L_Δ Z^τ, τ = 3e-3, 1e-3, 3e-4, 1e-4 | singular part, paired: E(L_ΔZ^τ − L_ΔZ^0) |
|---|---|---|---|---|---|
| (1,1) | −0.2722 ± 0.0039 | −0.2777 ± 0.0054 | −0.2693 ± 0.0021 | −0.2693 (τ = 3e-3) | not resolved (γ_h rarely changes sign here) |
| (1,3) | +0.1183 ± 0.0012 | +0.1171 ± 0.0016 | +0.1144 ± 0.0013 | +0.1181, +0.1168, +0.1163, +0.1162 | +0.0037 ± 0.0005, +0.0024 ± 0.0006, +0.0019 ± 0.0009, +0.0018 ± 0.0016 |

Entry (1,3), the τ-family (n = 12000; `singular_B.log`):

| τ | L2 of L_Δ Z^τ | max on G of \|L_Δ Z^τ\| | E Z2^τ | L2 of Z2^τ | E gap_τ | E gap_τ + E Z2^τ |
|---|---|---|---|---|---|---|
| 0 | 0.162 | 0.61 | 0.192 | 0.207 | 0 | (0.192, not a bound) |
| 3e-3 | 0.170 | 0.75 | 0.194 | 0.212 | 0.287 | 0.481 |
| 1e-3 | 0.180 | 1.74 | 0.199 | 0.227 | 0.070 | 0.269 |
| 3e-4 | 0.210 | 5.39 | 0.203 | 0.257 | 0.012 | 0.215 |
| 1e-4 | 0.267 | 8.49 | 0.204 | 0.307 | 0.002 | 0.206 |

- The derivative of E_{C_s} Z is the regular part plus a surface term: for (1,3) the paired difference is nonzero
  (+0.0024 ± 0.0006 at τ = 1e-3) and E L_Δ Z^τ tends to the Stein value; here the surface term is about 2% of the
  derivative.
- As τ → 0 the mean of Z2^τ stays bounded (0.19 to 0.20) while its L2 norm and its maximum on G grow
  ((L2)² − (L2 at τ=0)² = 0.003, 0.006, 0.018, 0.045: ∝ 1/τ), as Prop. P(iv) says. At the certificate point of
  `singular.log`, τ L_Δ Z^τ(x_0) = 1.3724e-07 for τ from 1e-3 to 1e-5, exactly ψ Δ_01 <∇_{k_0}γ, ∇_{k_1}γ>.
- E gap_τ decays as τ^{1.3} to τ^{1.6} over this range (towards τ² log(1/τ)); (i) holds with ratio ≤ 0.38.
- Prop. P(ii) is much tighter than Theorem T where it can be afforded: E gap_τ + E Z2^τ = 0.206 at τ = 1e-4 against
  the true 0.118 and E Z2^T = 1.24 (entry (1,3)); for (1,1): E Z2^τ = 0.385, E gap = 0.046 at τ = 0.01, against the
  true 0.272 and E Z2^T = 9.70. Its θ-term for (1,3) is θ × 0.31 against θ × 1.29. It costs T·D·(H+1) double
  backward passes per sample instead of one gradient.

## 5. Verdict (how to label the literal statement)

- Literal G2 exactly as posed (degree 2 in e, second moment, c2 ρ²(1+ρ) on G with c2 independent of C^): **OPEN**.
  Not refuted: the true change is second order with a bounded constant in every experiment, also as λ_min → 0.
  Not proved: it needs the C^-independent small-ball bound (SB) of Prop. U3 (then Z2 is the Price functional of the
  channel-rotation average of Z).
- The display itself is **PROVED** in two weaker forms, both under the lemma's hypothesis α < 1 only:
  (A) Theorem T, Z2 = Z2^T: leading degree 2 in e, moments < 64/3, first derivatives of Z only, but it contains
      C^^{-1}X and its constants grow like λ_min(C^)^{-1/2} (c2(C^) = 286.4 √Λ N(C^, α) on G_Λ; no constant on G).
  (B) Prop. P(ii), Z2 = (Z^τ − Z) + Z2^τ: no C^^{-1}, constants on G independent of C^ (not computed), but of order
      ρτ + ρ²/τ ≥ ρ^{3/2}, not ρ²; third derivatives of A.
- The route suggested in the problem (Price on Z, τ → 0) cannot give the literal statement: **PROVED** (surface
  term; pathwise exponent 3/2; θ^{4/5} ρ^{9/5} in mean at fixed θ; no L^p limit for p > 1).
- "No such Z2 exists because of a singularity at |k_a| → 0": **REFUTED** as a mechanism; all inverse-norm moments
  needed are finite (< 64/6 for the smoothed Price functional, < 64/3 for transport).
- A C^-independent c2 is impossible for transport-type functionals and for any argument using only pathwise
  gradient bounds of Z (**PROVED**, U2).
- Not verified: the constants c_1, c_2 of Prop. P(iii) (existence only); hypothesis H2 for the brackets of Z (the
  exact surface formula of Lemma S(d) for Z rests on it; Prop. P and Theorem T do not); (SB); an a-posteriori
  procedure for E Z2^T and E (Z2^T)² (Remark 5).
