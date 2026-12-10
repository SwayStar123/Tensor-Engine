# W1 — Lemma A (carrier-chain integrals are analytic): sharpest form, proofs, necessity

No code was run. Outside results are quoted from memory and marked "(memory)".

## 1. Verdict table

| Claim | Verdict | One line |
|---|---|---|
| Lemma A (single integral), as stated | **PROVED** | Explicit sector-type domination plus Schwarz lemma plus Gaussian tails of the c-free chain; constants explicit (Thm A, Cor A). |
| Outer closure (F(c,y), uniform bound) | **PROVED** | The radius ε₁ depends only on the chain, not on H, q₁, q₂ or y; bound C′(1+\|y\|)^{q₁}. |
| Sharpened hypothesis (C2′) | **PROVED** (Thm A*) | Only needed: E_ρ̃[G·exp(τΣM_j²)] < ∞. The c₀-shift m_j(c₀,·) may have any growth. |
| Several / nested / per-integral chains | **PROVED** | Concatenation of chains is a chain; nested integrals apply Lemma A twice (Prop C). |
| NA-independence | **PROVED** | ρ_c > 0 everywhere, so null sets are c-independent (Prop N). |
| Zero sets of real-analytic functions | **PROVED** (null, closed, countable cover by analytic hypersurfaces); stratification **cited (memory)** | Prop Z. |
| Necessity of (C1) | **PROVED** by example | E min(\|cN\|,1) at c=0; T3 Prop 1.3 (given) fits the same pattern. |
| Necessity of the growth bound in (C2) | **PROVED** by example, for this carrier | CE-3b chain (shift −c y², D=1, H c-free) is non-analytic at 0. |
| Necessity of H holomorphic in c | **PROVED** by example | CE-3a at β=0. |
| Is superlinear growth necessary for analyticity? | **REFUTED** (not necessary) | Toy I(κ)=E h(κY₁Y₂+N) is real-analytic on κ≠0 (Fourier proof), though the natural carrier has a quadratic shift. It is only a limit of the proof. |
| Toy at κ=0 | **PROVED** non-analytic for some bounded h | Branch points ±i/n accumulate at 0. |
| Uniformity of R in y (C2) | **OPEN** | Convenience; no counterexample found. |
| Lean formalisability | Assessed in §6 | Missing: several-variable Osgood / parameter integrals. |

## 2. Statements

**Conventions.** Δ(c₀,R) = {c ∈ ℂ^p : max_i |c_i − c₀,i| < R}, |c−c₀|_∞ is the sup norm. |·| is the Euclidean
norm on ℂ^K, ‖·‖ the operator norm. Blocks N_j ∈ ℝ^{K_j}, j ≤ J, K = ΣK_j, x = (x₁,…,x_J).

**Carrier chain data at c₀ (the strengthened form of C1/C2 that is actually used).**
- (C1) D_j: Δ(c₀,R) → ℂ^{K_j×K_j} holomorphic, real for real c, D_j(c₀) =: D_{j0} invertible. (A real-analytic
  matrix function near c₀ has such an extension after shrinking R: take its real power series.)
- (C2h) m_j(c,y): for every y ∈ ℝ^{K_{<j}}, holomorphic in c ∈ Δ(c₀,R), real for real c; Borel in y. (Joint
  measurability in (c,y) is automatic: Carathéodory function, continuous in c, measurable in y; Aliprantis–Border
  Lemma 4.51 (memory): separately measurable-in-one / continuous-in-other on a separable metrizable parameter space
  implies jointly measurable.)
- Real chain: X_j = D_j(c)N_j + m_j(c,X_{<j}) for real c near c₀; density ρ_c(x) = Π_j N(x_j; m_j(c,x_{<j}), D_jD_jᵀ(c)).
  X_j | X_{<j} ~ N(m_j, D_jD_jᵀ) because N_j is independent of N_{<j}, X_{<j} is a function of N_{<j}, and N_j ↦ X_j is
  an affine bijection; induction with Fubini gives the product density.

**Complexified density.** For c ∈ Δ(c₀,R₁) (R₁ below) put s_j := sgn det D_{j0} (= sgn det D_j(c) for real c near c₀) and

  ρ_c(x) := Π_j (2π)^{−K_j/2} · s_j/det D_j(c) · exp(−½ u_jᵀu_j), u_j := D_j(c)^{−1}(x_j − m_j(c,x_{<j})).

Note uᵀu, not u*u: (x−m)ᵀ(DDᵀ)^{−1}(x−m) = uᵀu. This is holomorphic in c for each x, and equals the real density for
real c. **No branch of det^{−1/2} is needed**: the holomorphic choice s_j/det D_j(c) is used directly (it equals
|det D_j|^{−1} on the reals). The principal branch of (det S)^{−1/2} would be a different, possibly discontinuous, choice.

**Dominating chain (c-free).** ρ̃(x) = Π_j N(x_j; m_j(c₀,x_{<j}), 3 S_{j0}), S_{j0} = D_{j0}D_{j0}ᵀ; this is the density of
X̃_j = m_j(c₀,X̃_{<j}) + √3 D_{j0}Ñ_j. It is a probability density for any Borel m_j(c₀,·), whatever its growth.

**Shift envelope.** M_j(y) := sup_{c∈Δ(c₀,R₁)} |m_j(c,y) − m_j(c₀,y)|. This is Borel (sup over a countable dense set,
by continuity in c) and finite under (C2h′) below. Λ := max_j ‖D_{j0}^{−1}‖².

**Theorem A\* (sharp form).** Assume (C1), (C2h), and
- (C2′) M_j(y) < ∞ for every j, y.
Let H: Δ(c₀,R₁)×ℝ^K → ℂ, Borel in x, holomorphic in c for each x, G(x) := sup_{c∈Δ(c₀,R₁)}|H(c,x)| (Borel).
Assume
- (E) ∃ τ > 0: E_ρ̃[ G(X̃) · exp(τ Σ_j M_j(X̃_{<j})²) ] < ∞.

Then with ε₁ := min(R₁, R₁·√(τ/Λ)), the function I(c) = ∫H(c,x)ρ_c(x)dx converges absolutely, is holomorphic on
Δ(c₀,ε₁) and real-analytic near c₀ in ℝ^p. Here R₁ ≤ R is any radius with sup_{Δ(c₀,R₁)} ‖D_j(c)−D_{j0}‖ ≤ 1/(8‖D_{j0}^{−1}‖)
for all j; the Schwarz step uses M_j with the same R₁, so |δ_j| ≤ M_j|c−c₀|_∞/R₁.
(Hypothesis (E) with the c-dependence only through ε: for |c−c₀|_∞ ≤ ε₁ one has ΛΣ|δ_j|² ≤ ΛΣM_j² ε₁²/R₁² ≤ τΣM_j².)

**Corollary A (Lemma A as stated, with explicit constants).** Assume (C1), (C2h) and the uniform linear growth
|m_j(c,y)| ≤ C_m(1+|y|) on Δ(c₀,R), and |H(c,x)| ≤ C_H(1+|x|)^q on Δ(c₀,R). Put R₁ as above, J blocks, K = ΣK_j,
β = √3 max_j‖D_{j0}‖, A = (1+C_m)^J max(1, β√J), Λ′ = 4ΛC_m²J/R₁², s = 1/(8A²). Then I is holomorphic on
Δ(c₀, ε₁) with ε₁ = min(R₁, (8A²Λ′)^{−1/2}), and sup_{Δ(c₀,ε₁)}∫|H||ρ_c| ≤ B with B explicit (below).

**Corollary A′ (outer closure).** Let H(c,y,x) be Borel in (y,x), holomorphic in c on Δ(c₀,R) for each (y,x), with
|H(c,y,x)| ≤ C_H(1+|y|)^{q₁}(1+|x|)^{q₂}. With the same ε₁ (it depends only on the chain, not on H, q₁, q₂, y),
F(c,y) := ∫H(c,y,x)ρ_c(x)dx is holomorphic on Δ(c₀,ε₁) for every y, jointly Borel in (c,y), and
|F(c,y)| ≤ C_H B_{q₂}(1+|y|)^{q₁} on Δ(c₀,ε₁), with B_{q₂} independent of y.

**Hypotheses status.**
- (C1) *necessary* in the sense of §4(a): without invertibility of D_j(c₀) analyticity can fail.
- Holomorphy of m_j in c, realness: *necessary for the statement* (they define the complexified density).
- (C2′)+(E) replace "linear growth": *sufficient, sharp for the method* (§4: for Im c ≠ 0 the absolute integral
  ∫|ρ_c|dx genuinely equals E e^{(Im shift)²…}, infinite beyond this), not necessary for analyticity (§4(d)).
- Uniform polynomial bound on H: *for convenience*; Thm A* needs only (E).
- Uniform R in y: *convenience* (OPEN whether needed).
- Scalar c-free slope: *an allowed extension* (Remark 2.1).

**Remark 2.1 (scalar slope).** For a block with K_j = 1 and D_j(c,y) = D_j(c)M_j(y), M_j Borel with M_j ≠ 0, the proof
works verbatim with ρ̃ built from √3 D_{j0}M_j(x_{<j}) and η = δ/(D_{j0}M_j(y)): the shift envelope in (E) is divided by |M_j(y)|. For K_j > 1 a y-dependent slope needs a
condition-number bound on M_j(y); not treated. This is how T3 Prop 1.3 is covered for a ≠ 0 (§4(a)).

## 3. Proofs

### 3.1 One-block domination (Lemma D)
Let D = D(c) = D₀ + E with D₀ real invertible, γ := ‖D₀^{−1}E‖ ≤ 1/8, S₀ = D₀D₀ᵀ, K the block size. Let m₀ real,
m ∈ ℂ^K, δ := m − m₀, N_C(x) := (2π)^{−K/2} s/det D · exp(−½ uᵀu), u = D^{−1}(x−m). Then for every real x

  |N_C(x)| ≤ (8/7)^K 3^{K/2} · N(x; m₀, 3S₀) · exp(‖D₀^{−1}‖² |δ|²).

*Proof.* D = D₀(I+G), G = D₀^{−1}E, ‖G‖ ≤ γ ≤ 1/8.
(i) |det D| = |det D₀|·Π|1+λ_i(G)| ≥ |det D₀|(1−γ)^K ≥ (7/8)^K|det D₀|, because every eigenvalue satisfies |λ_i| ≤ ‖G‖.
(ii) Put w := D₀^{−1}(x−m₀) ∈ ℝ^K, η := D₀^{−1}δ, a := w − η. Then u = (I+G)^{−1}a. Since (I+G)^{−1} = I − G(I+G)^{−1},
u = a − r with |r| ≤ γ′|a|, γ′ = γ/(1−γ) ≤ 1/7.
(iii) uᵀu = aᵀa − 2aᵀr + rᵀr and |aᵀr| ≤ |a||r| (Cauchy–Schwarz for the bilinear form), so
Re uᵀu ≥ Re aᵀa − ν|a|², ν := 2γ′+γ′² ≤ 15/49.
(iv) Re aᵀa = |Re a|² − |Im a|² (a = p + iq: aᵀa = |p|²−|q|²+2ip·q) and |a|² = |Re a|²+|Im a|². Hence
Re uᵀu ≥ (1−ν)|w−Re η|² − (1+ν)|Im η|².
(v) For reals, |w−Re η|² ≥ ½|w|² − |Re η|² (from 2|p||q| ≤ ½|p|²+2|q|²). Therefore
Re uᵀu ≥ ½(1−ν)|w|² − [(1−ν)|Re η|² + (1+ν)|Im η|²] ≥ ½(1−ν)|w|² − (1+ν)|η|².
(vi) |exp(−½uᵀu)| = exp(−½Re uᵀu) ≤ exp(−¼(1−ν)|w|² + ½(1+ν)|η|²). With 1−ν ≥ 34/49: ¼(1−ν) ≥ 17/98 > 1/6, and
½(1+ν) ≤ 32/49 < 1. So ≤ exp(−|w|²/6) exp(|η|²).
(vii) N(x; m₀, 3S₀) = (2π)^{−K/2}3^{−K/2}|det D₀|^{−1}exp(−|w|²/6), and |s/det D| ≤ (8/7)^K/|det D₀|. Combine. |η| ≤ ‖D₀^{−1}‖|δ|. ∎

(Remark: this replaces T3 Lemma 1.4 for the "sector" part; the argument works because only |Im η|² and the real
displacement |Re η| enter, and the c-dependence of the covariance enters only through ν. Lemma 1.4 is not needed.)

### 3.2 Chain domination
For c ∈ Δ(c₀,R₁) (so every block satisfies γ_j ≤ 1/8), x ∈ ℝ^K, apply Lemma D blockwise with m = m_j(c,x_{<j}),
m₀ = m_j(c₀,x_{<j}), δ_j = δ_j(c,x_{<j}) := m_j(c,x_{<j}) − m_j(c₀,x_{<j}):

  |ρ_c(x)| ≤ C₀ ρ̃(x) exp(Λ Σ_j |δ_j(c,x_{<j})|²), C₀ = Π_j (8/7)^{K_j}3^{K_j/2}.   (★)

**Schwarz step.** For c ∈ Δ(c₀,R₁), u := (c−c₀)/|c−c₀|_∞ (|u|_∞ = 1), g(ζ) := m_j(c₀+ζu, y) − m_j(c₀,y) is holomorphic
for |ζ| < R₁, g(0)=0, |g| ≤ M_j(y) (the sup defining M_j covers the complex line). The Schwarz lemma on the disc of
radius R₁ gives |g(ζ)| ≤ M_j(y)|ζ|/R₁. At ζ = |c−c₀|_∞:

  |δ_j(c,y)| ≤ M_j(y) |c−c₀|_∞ / R₁.   (Sch)

(In Cor A: M_j(y) ≤ 2C_m(1+|y|), whence |δ_j| ≤ 2C_m(1+|y|)|c−c₀|_∞/R₁.)

### 3.3 Proof of Theorem A*
For |c−c₀|_∞ < ε₁ ≤ R₁: by (★),(Sch), |H(c,x)ρ_c(x)| ≤ C₀ G(x)ρ̃(x) exp(τ Σ_j M_j(x_{<j})²) =: g(x), since
ΛΣ|δ_j|² ≤ Λ(ε₁/R₁)²ΣM_j² ≤ τΣM_j². By (E), g ∈ L¹(dx). The integrand f(c,x) = H(c,x)ρ_c(x) is holomorphic in c on
Δ(c₀,ε₁) for each x (H holomorphic; det D_j(c)^{−1}, D_j(c)^{−1}, m_j(c,·) holomorphic; exp ∘ holomorphic) and Borel
in x, so Lemma P below applies. ∎

**Lemma P (holomorphic parameter integrals).** Δ ⊂ ℂ^p an open polydisc, (X,μ) σ-finite, f: Δ×X → ℂ with f(·,x)
holomorphic for every x, f(c,·) measurable for every c, |f(c,x)| ≤ g(x) with g ∈ L¹(μ). Then F(c) = ∫f(c,x)dμ is
holomorphic on Δ, and real-analytic on Δ∩ℝ^p.
*Proof.* (1) F is continuous: c_n → c, f(c_n,x) → f(c,x) pointwise, dominated by g (DCT). (2) f is jointly measurable
(Carathéodory). Fix i and the other variables; for a closed triangle T in the c_i-disc, Fubini (|f| ≤ g integrable on
∂T × X, ∂T of finite length) gives ∮_{∂T}F dc_i = ∫_X ∮_{∂T} f(·,x)dc_i dμ = 0 (Cauchy–Goursat for f(·,x)). Morera:
F is holomorphic in each variable separately. (3) Osgood's lemma (continuous + separately holomorphic ⇒ holomorphic;
e.g. Hörmander, *Introduction to complex analysis in several variables*, Thm 2.2.8 (memory)). (4) A holomorphic
function on a polydisc has a convergent power series at every point; restricted to real points it is a convergent real
power series. ∎

### 3.4 Proof of Corollary A
**Gaussian tails of ρ̃.** |m_j(c₀,y)| ≤ C_m(1+|y|). With t_j := 1+|X̃_{≤j}|, t₀ = 1: |X̃_{≤j}| ≤ |X̃_{<j}| + |X̃_j| ≤
|X̃_{<j}| + C_m(1+|X̃_{<j}|) + β|Ñ_j|, so t_j ≤ (1+C_m)t_{j−1} + β|Ñ_j|. By induction
t_J ≤ (1+C_m)^J + βΣ_j(1+C_m)^{J−j}|Ñ_j| ≤ (1+C_m)^J(1 + β√J |Ñ|) (Cauchy–Schwarz, Σ|Ñ_j|² = |Ñ|²) ≤ A(1+|Ñ|).
Thus (1+|X̃|)² ≤ A²(1+|Ñ|)² ≤ 2A²(1+|Ñ|²), and for 4rA² < 1,

  E exp(r(1+|X̃|)²) ≤ e^{2rA²} E exp(2rA²|Ñ|²) = e^{2rA²}(1−4rA²)^{−K/2} < ∞.   (T)

**Integral bound.** By (★),(Sch): ΛΣ_j|δ_j|² ≤ Λ(4C_m²ε²/R₁²)Σ_j(1+|x_{<j}|)² ≤ Λ′ε²(1+|x|)², ε = |c−c₀|_∞
(Σ_j over J terms). For any s > 0, (1+|x|)^q ≤ c_{q,s}e^{s(1+|x|)²}, c_{q,s} = sup_{u≥0}u^qe^{−su²} < ∞. Hence

  |H ρ_c| ≤ C_H C₀ c_{q,s} ρ̃(x) exp((s + Λ′ε²)(1+|x|)²).

Take s = 1/(16A²) and ε₁ := min(R₁, (16A²Λ′)^{−1/2}), so s + Λ′ε² ≤ 1/(8A²) < 1/(4A²). By (T) with r = 1/(8A²),
B := C₀ C_H c_{q,1/(16A²)}·E exp((1/(8A²))(1+|X̃|)²) < ∞, constants explicit. Lemma P applies with g = the envelope
above, giving holomorphy on Δ(c₀,ε₁) and ∫|Hρ_c| ≤ B there. ∎ (This is a direct instance of Theorem A*.)

### 3.5 Proof of Corollary A′ (outer closure)
Fix y. Then x ↦ H(c,y,x) satisfies the hypotheses of Cor A with C_H replaced by C_H(1+|y|)^{q₁}, q = q₂. The radius
ε₁ and all constants other than C_H(1+|y|)^{q₁} are independent of y, so F(·,y) is holomorphic on Δ(c₀,ε₁) and
|F(c,y)| ≤ C_H(1+|y|)^{q₁}·C₀c_{q₂,s}E exp(…) =: C′(1+|y|)^{q₁}. Joint Borel measurability of F in (c,y): F is
continuous in c (holomorphic), and for fixed c Borel in y by Fubini–Tonelli (split H into Re/Im and positive/negative
parts, each jointly Borel). Carathéodory then gives joint measurability. ∎

### 3.6 Prop C (several blocks, nested, per-integral chains)
(i) *Independent chains.* Chains (D_j, m_j)_{j≤J} and (D′_i, m′_i)_{i≤J′} concatenated as blocks (N_1..N_J,N′_1..N′_{J′}),
with m′_i depending only on earlier primed coordinates, form one carrier chain: density ρ_c(x)ρ′_c(x′); (C1),(C2h)
hold with R = min. Cor A applies to H(c,x,x′) with growth in (x,x′). ✓.
(ii) *Dependent (conditional) chains.* If an inner chain's shifts depend on outer-variable y, put y's blocks first; Cor A
applies to the joint chain.
(iii) *Nested integrals (per-integral chains).* I(c) = ∫ρ^{(2)}_c(y)[∫H(c,y,x)ρ^{(1)}_c(x)dx]dy where the two chains
are *different carriers* with different (D, m) data. By Cor A′ with chain (1), F(c,y) is holomorphic on Δ(c₀,ε₁⁽¹⁾),
|F| ≤ C′(1+|y|)^{q₁}. Apply Cor A to H₂(c,y) = F(c,y) on chain (2): I is holomorphic on Δ(c₀, min(ε₁⁽¹⁾,ε₁⁽²⁾)).
Finitely many nested levels shrink the radius finitely many times. Also the analytic-coefficient scalars computed
earlier enter H as holomorphic factors, not in non-polynomial arguments. ✓ (Cor A′ is exactly the statement that the
inner output is again "CH_poly".)

## 4. Necessity and counterexamples (checked by hand)

**(a) D_j(c₀) singular — scale degeneracy.** Example: I(c) = E min(|c||N|, 1), N ~ N(0,1). Chain X = cN (D = c, D(0)=0),
H(x) = min(|x|,1) c-free. I is even. For c>0: I(c)/c → E|N| = √(2/π) as c ↓ 0 (monotone: min(c|N|,1)/c ↑ |N|).
So I′(0⁺) = √(2/π) and, by evenness, I′(0⁻) = −√(2/π); I is not differentiable at 0, a fortiori not analytic. Every other
hypothesis holds (D = c is entire; no shifts; H bounded c-free). **T3 Prop 1.3 (given)** is the same mechanism in
an interacting form: F(a) = E[Vφ(U + aVφ′(U))] with carrier X₁ = U, X₂ = U + aVφ′(U) | X₁ ~ N(x₁, a²φ′(x₁)²):
the scalar block has D₂ = aφ′(x₁) (a *c-free scalar slope* φ′(x₁) ≠ 0 times D₂(a) = a, Remark 2.1), m₂ = x₁ is c-free
(M₂ ≡ 0), and V = (X₂−X₁)/(aφ′(X₁)), so H(a,x) = (x₂−x₁)φ(x₂)/(aφ′(x₁)), holomorphic for a ≠ 0, with
|H| ≲ (1+|x|)cosh²x₁/|a|: *not* polynomially bounded but of exponential growth, covered by Thm A* since ρ̃
has Gaussian tails and shifts are c-free (E holds: E_ρ̃[G] < ∞). So Theorem A* reproduces the analyticity on a ≠ 0
(given) and C1 fails at a = 0 (D₂(0) = 0), where Prop 1.3 shows non-analyticity.
*Note:* this is the cleanest example showing that exponential-growth H are admissible and that the failure at 0 is
exactly (C1). I did not verify T3's coefficient bounds (given).

**(b) Superlinear shift — CE-3b.** θ(c) = P(Z₁ > cZ₂²).
- *Carrier chain at c₀ = 0 that isolates (C2).* Blocks X₂ = Z₂ (D = 1, m = 0), X₁′ = Z₁ − cZ₂² (D = 1, shift
  m(c,y) = −cy², quadratic). Then θ(c) = P(X₁′ > 0) = E[H(X)], H = 1{x₁′ > 0} c-free, bounded Borel. (C1) holds
  (D ≡ 1), H is c-free so holomorphic, bounded. **Only the linear growth of the shift fails.** And θ is not analytic at 0:
  θ(c) − ½ = −E[Φ(cZ²) − ½], Φ(s) − ½ = Σ_k a_k s^{2k+1}, a_k = (−1)^k/(√(2π) 2^k k!(2k+1)); derivatives at c=0 are
  d^j/dc^j θ(0) = E[Φ̄^{(j)}(0)Z^{2j}] (differentiation under E justified: Φ̄^{(j)} bounded, E Z^{2j} < ∞, dominated
  convergence), so the formal Taylor coefficient of c^{2k+1} in θ is a_k(4k+1)!! (E Z^{2m} = (2m−1)!!, m = 2k+1).
  Stirling: (4k+1)!!/(2^k k!(2k+1)) ~ (4k)!/(2^{2k}(2k)!)·1/(2^k k!) grows like k!·C^k, so the Taylor series has radius 0,
  and a real-analytic θ would equal its (convergent) Taylor series. Contradiction. So θ is not analytic at 0 (C^∞ is
  the given CE-3b).
  *Why domination fails:* E exp(ε²Z₂⁴) = ∞ for every ε ≠ 0 (Thm A*'s (E) fails; M(y) = ε-independent·y²).
- *Different carrier rescues c₀ ≠ 0.* X₂′ := |c|^{1/2}Z₂ (D₂(c) = |c|^{1/2}, analytic and invertible near c₀ ≠ 0), X₁ = Z₁,
  no shifts; H(x) = 1{x₁ > sgn(c₀)x₂²} c-free bounded Borel. Cor A ⇒ analytic near any c₀ ≠ 0. At c₀ = 0 this carrier
  fails (C1) and the quadratic-shift carrier fails (C2): both degeneracies are at the same point.

**(c) c inside a non-holomorphic map — CE-3a.** g(β) = E[relu(Z+β)relu(β−Z)] = E[(β² − Z²)₊] (product nonzero only when
|Z| < β, where it equals (β+Z)(β−Z)). So g ≡ 0 for β ≤ 0, and g(β) = ∫_{−β}^{β}(β²−z²)φ(z)dz = (4/(3√(2π)))β³ + O(β⁵) for
β > 0. g ≡ 0 on a half-line but g ≢ 0 ⇒ not real-analytic at 0 (identity theorem); g ∈ C², g‴(0⁺) = 8/√(2π)… ≠ 0.
Carrier failure: X = Z+β has c-shift m = β (linear growth ✓, D = 1 ✓) but the second argument is 2β − X, which equals
2c − x: H(c,x) = relu(x)relu(2c−x) is not holomorphic in c. No other carrier helps: any carrier X = D(c)Z + m(c) makes
at most one of the two arguments CF (a single Gaussian coordinate with two different c-shifts, obstruction (O1)). Here the
hypothesis "H holomorphic in c" is *necessary*.

**(d) Is linear growth necessary for analyticity? No.** Toy: Y₁, Y₂, N iid N(0,1), h bounded Borel,
I(κ) = E h(κY₁Y₂ + N). Natural carrier (Y₁, Y₂, N): X₃ = N + κ·X₁X₂ has quadratic shift, (C2) fails, (E) fails
(the shift is κy₁y₂, M ~ |y₁y₂|; E e^{sY₁²Y₂²} = ∞ for every s > 0: given Y₁, E_{Y₂}e^{sY₁²Y₂²} = ∞ whenever 2sY₁² ≥ 1, an event of positive probability).

**Claim T:** I is real-analytic on {κ ≠ 0}, for every bounded Borel h. **PROVED.**
Proof. W := Y₁Y₂, E e^{isW} = E e^{−s²Y₁²/2} = (1+s²)^{−1/2}. So κW + N has char. function
ψ_κ(ξ) = (1+κ²ξ²)^{−1/2}e^{−ξ²/2}, in L¹(dξ), hence density f_κ(t) = (2π)^{−1}∫e^{−itξ}ψ_κ(ξ)dξ and I(κ) = ∫h f_κ dt
(κ real, κ > 0 first). *Extension to complex κ in the right half-plane P = {Re κ > 0}:* write A(κ,ξ) = 1 + κ²ξ².
κ² ∈ ℂ∖(−∞,0] for κ ∈ P, so κ²ξ² ∉ (−∞,0] for ξ ≠ 0 and A ∉ (−∞,0]: the principal branch A^{−1/2} is holomorphic in κ.
Lower bound: κ = ρe^{iφ}, |φ| < π/2, a := ρ²ξ² ≥ 0: |A|² = 1 + 2a cos 2φ + a² ≥ 1 if cos 2φ ≥ 0, and ≥ sin²2φ
otherwise (minimise over a). On a compact K ⊂ P, |φ| ≤ φ_K < π/2, so |A| ≥ a_K := min(1, sin(π−2φ_K)) > 0.
ψ_κ is smooth in ξ and ∂_ξ^kψ_κ is a finite sum of (polynomial in ξ,κ)·A^{−j/2}e^{−ξ²/2} (j ≤ 2k+1), so ‖∂_ξ^kψ_κ‖_{L¹}
is bounded locally uniformly on P. Integrating by parts twice (boundary terms vanish): t²f_κ(t) = −(2π)^{−1}∫e^{−itξ}ψ_κ″dξ,
so |f_κ(t)| ≤ c_K min(1, t^{−2}) uniformly on K. Also f_κ(t) is holomorphic in κ ∈ P for each t (Lemma P in ξ). Hence
|h f_κ| ≤ ‖h‖_∞c_K min(1,t^{−2}) ∈ L¹(dt) uniformly in κ ∈ K, and Lemma P gives I holomorphic on P. For κ < 0:
I(−κ) = I(κ) (substitute Y₁ → −Y₁). So I is real-analytic on ℝ∖{0}. ∎

*Same result by a carrier change.* Condition on Y₁: S = κY₁Y₂ + N | Y₁ ~ N(0, 1 + κ²Y₁²): variance form of T3 Thm 1.5
(Σ = λ₀Q₀ + λ₁(κ)Q₁, λ₀ = 1, Q₀ = 1, λ₁ = κ², Q₁ = y₁²; λ₁(κ₀) > 0 for κ₀ ≠ 0 ✓ (T3's requirement)). This shows the pair
(carrier, c₀) matters: the quadratic shift disappears when Y₂ is integrated out.

**Claim T0:** I can be non-analytic at κ = 0. **PROVED.** Take h(t) = Σ_{n≥1}2^{−n}cos(nt) (bounded, continuous). Then
I(κ) = Σ2^{−n}ψ_κ(n) for real κ, and the series converges locally uniformly on P (bounds above). Suppose I were real-analytic at 0:
there is a holomorphic F on a disc Δ(0,r) equal to I on (0,r); by the identity theorem F = I on the connected half-disc
P ∩ Δ(0,r). Take n > 1/r. Along κ_t = t + i/n, t ↓ 0 (in P ∩ Δ(0,r) for small t): A_n(κ_t) = 1+n²κ_t² = n²t² + 2int, so
|A_n| ~ 2nt → 0 and |2^{−n}ψ_{κ_t}(n)| ≳ t^{−1/2}. For m ≠ n, A_m(κ_t) → 1 − m²/n² ≠ 0, with |A_m| bounded below uniformly in
m and small t (for m ≥ 2n: |Re A_m| ≥ 2 once t < 1/(2n); for m < 2n, m ≠ n: |1−m²/n²| ≥ (2n−1)/n² minus m²t²), and the weights
2^{−m}e^{−m²/2} sum. So Σ_{m≠n} stays bounded while the nth term blows up: I is unbounded as κ_t → i/n inside
P ∩ Δ(0,r) while F is continuous at i/n. Contradiction. ∎ (This is the toy's analogue of T3 Prop 1.3, "degeneracy at the
point where the alternative carrier's D vanishes".)

**What (d) says about (C2).** Linear growth of the shift is a hypothesis for the *absolute-integrability route*; it is
sharp for that route: with H ≡ 1 (so I ≡ 1, analytic!), ∫|N_C(x; m(c), 1)|dx = exp((Im m)²/2) in one block, so if
m(c,y) = c y² then E_ρ̃[∫|N_C|] = E exp((Im c)²y⁴/2) = ∞ for Im c ≠ 0 although I ≡ 1 is trivially analytic. Therefore
(C2) cannot be dropped from *Lemma A's proof*, and cannot be repaired by cleverer domination of |ρ_c|; the toy (Claim T)
shows analyticity may nonetheless hold, via a different carrier (variance form). Consequence for the engine: a
superlinear shift is a reason to look for another carrier, not by itself an obstruction; obstructions are when *every*
carrier fails (CE-3a), or the pair (carrier, c₀) degenerates (CE-3b, Prop 1.3, T0 at the carrier's D = 0 point).

## 5. Companion lemmas

**Prop N (NA-independence).** Let D_j(c) be invertible for real c ∈ V (V ⊂ ℝ^p open), m_j real Borel, so X has the chain
density ρ_c. (i) ρ_c(x) > 0 for every x. (ii) For every Borel A ⊂ ℝ^K (c-free or c-dependent) and every c ∈ V:
P_c(X ∈ A) = 0 ⟺ Leb(A) = 0. In particular for c-free A, "P_c(X∈A) = 0 for one c ∈ V" ⟺ "for all c ∈ V" ⟺ Leb(A) = 0.
*Proof.* (i) each factor N(x_j; m_j, D_jD_jᵀ) is a positive Gaussian density (D_jD_jᵀ ≻ 0). (ii) P_c(X∈A) = ∫_Aρ_c dx;
if Leb(A) = 0 this is 0; if ∫1_Aρ_c = 0 then 1_Aρ_c = 0 a.e., ρ_c > 0 ⇒ 1_A = 0 a.e. ∎
Consequence for NA: the discontinuity set of a map whose arguments are c-free Borel functions g(X) pulls back to a c-free set
A = g^{−1}(Disc); NA (P(g(X)∈Disc) = 0) holds on the whole real nbhd or fails on the whole of it. If Disc itself moves
with c (A_c) the equivalence holds pointwise in c but the "constant in c" statement is not automatic.

**Prop Z (zero sets).** Let Ω ⊂ ℝ^p be open connected, f: Ω → ℝ real-analytic, f ≢ 0, Z = f^{−1}(0). Then
(1) Z is closed. (2) Z is Lebesgue-null. (3) Z ⊂ ∪_β S_β, a countable union of embedded real-analytic hypersurfaces
S_β = {g_β = 0, ∇g_β ≠ 0}, g_β = ∂^βf. (4) (cited, memory) Z is a locally finite disjoint union of connected
real-analytic submanifolds of dimension ≤ p−1: Łojasiewicz's stratification of closed analytic subsets (Łojasiewicz,
*Ensembles semi-analytiques*, IHES notes 1965; also Krantz–Parks, *A Primer of Real Analytic Functions*, Ch. 5, exact
theorem number not recalled). Mityagin (2015, arXiv:1512.07276, memory) proves (2) by induction on p.
*Proof of (1)–(3).* (1) continuity. (3) Let Z_∞ := {x : ∂^αf(x) = 0 ∀α}. It is closed (continuity of the derivatives)
and open (the Taylor series at x converges to f near x, so f ≡ 0 near x and all derivatives vanish nearby). Ω connected ⇒
Z_∞ ∈ {∅, Ω}; Z_∞ = Ω would give f ≡ 0, excluded. So for every x ∈ Z there is a minimal k ≥ 1 and α, |α| = k, with
∂^αf(x) ≠ 0 (k ≥ 1 since f(x) = 0). Write α = β + e_i, |β| = k−1 minimal, so g_β(x) = ∂^βf(x) = 0 and ∂_ig_β(x) ≠ 0,
i.e. x ∈ S_β. (Each S_β is an embedded C^ω hypersurface by the analytic implicit function theorem.) (2) A hypersurface
S_β is locally a graph over a coordinate hyperplane, hence null by Fubini; a countable union of null sets is null. ∎
(*Dimension:* a stratum of dimension p would be a nonempty open subset of Z, impossible since then f vanishes on an open
set and Z_∞ ≠ ∅.)
**Use for Theorem B:** N analytic on a connected component, not ≡ 0 ⇒ zero set closed and null, and by Prop N, c-free
events built from it are null.

## 6. Lean formalisability (Mathlib ingredients, from memory of the library; names not re-checked)
Available:
- One-variable complex analysis: `DifferentiableOn ℂ`, `AnalyticOnNhd`, Cauchy integral formula, Cauchy estimates
  (`Complex.norm_deriv_le_of_forall_mem_sphere_norm_le`), the Schwarz lemma on discs
  (`Complex.dist_le_div_mul_dist_of_mapsTo_ball`-type statement), Morera-type results.
- Measure theory: DCT (`MeasureTheory.tendsto_integral_of_dominated_convergence`), parameter integrals
  (`hasFDerivAt_integral_of_dominated_of_fderiv_le`, over 𝕜 = ℂ), Fubini, Carathéodory-type measurability
  (`measurable_uncurry_of_continuous_of_measurable`).
- Gaussians: 1-D `gaussianReal`, `integral_gaussian`, complex Gaussian integrals; kernels/compositions
  (`ProbabilityTheory.Kernel.compProd`) for chain densities; `Complex.norm_exp`.
- Linear algebra: operator norms, determinant of I+G via spectrum (|det| ≥ (1−‖G‖)^K) — needs a small lemma.
Missing / to build:
1. Several-variable Osgood / "Fréchet-holomorphic ⇒ analytic" on ℂ^p (Mathlib's `DifferentiableOn.analyticAt` is one
   variable to my knowledge). Workaround: prove a power-series statement for parameter integrals directly (multi-variable
   Cauchy estimates on a polydisc plus Fubini on coefficients) — nontrivial.
2. Several-variable Cauchy estimates on polydiscs and the Schwarz step along complex lines (1-variable restriction is
   available; assembling it is routine).
3. Multivariate complex bilinear Gaussian algebra (Lemma D steps (iii)–(vi)) — elementary but finite-dimensional
   bookkeeping; no existing support for `uᵀu` complex.
4. The chain tail bound (T) (induction, Cauchy–Schwarz) and the Gaussian MGF E e^{r|Ñ|²} = (1−2r)^{−K/2} for the
   standard Gaussian on EuclideanSpace (multivariate Gaussian MGF may exist in recent Mathlib; unsure).
5. Prop Z: analytic implicit function theorem and the identity theorem in several variables: `AnalyticOnNhd` identity
   theorem exists on connected domains (over general fields, via `AnalyticOnNhd.eqOn_zero_of_preconnected_of_...`); the
   stratification (4) is not in Mathlib; (1)–(3) are.
Recommendation: formalise Lemma D and Theorem A* with the *pure Lean statement* "∫ f(c,x)dμ is `AnalyticAt ℝ`" given a
power-series/Cauchy-estimate hypothesis on f(·,x); the envelope (E) is a plain integrability hypothesis, so the engine-side
verification of (E) reduces to a growth check on the chain (linear growth ⇒ (T)), which can be a Lean-executable decision.

## 7. What I could not do, and the next step

- **Uniformity of R in y.** Not shown to be necessary; no counterexample found (attempted m(c,y) = y/(1+c²y²) with poles at
  c = ±i/y; no analytic obstruction found because real-imaginary c still gives bounded shifts). Marked OPEN.
- **Matrix-valued y-dependent slopes** (K_j > 1 with M_j(y)) need a condition-number bound; only the scalar case is in Remark 2.1.
- **Variance-form carriers** (T3 Thm 1.5, used in the toy) are outside Lemma A as stated. A unified Lemma A for carriers with
  X_j | X_{<j} ~ N(m_j, Σ_j(c, x_{<j})) with Σ_j = Σ_i λ_{ji}(c)Q_{ji}(x_{<j}) and Re Σ_j ≻ 0 on a complex nbhd is T3's
  theorem; merging it with the shift hypothesis (E) is a natural next step but not done here. It would let Theorem B
  admit toy-type quadratic shifts at c₀ ≠ 0 (the "variance repair").
- **Characterisation of when some carrier works** (is every analytic scalar of the TP recursion analytic via some carrier?) is
  OPEN and is the real content of Theorem B. Counterexample-driven reading: CE-3a fails for every carrier (two shifts of one
  coordinate); toy T has a carrier; CE-3b/Prop 1.3 have carriers away from the degenerate point only.
- **Most valuable next step:** (i) state Theorem B's admissibility directly as "(E) holds for the c₀-chain" (executable test:
  linear growth, or the tail integrability of ρ̃ against the envelope), (ii) add variance-form carriers (toy T) as a second
  admissible type with the T3 Thm 1.5 domination, so superlinear gate-type shifts after integrating out their Gaussian
  factor are covered, and (iii) prove the multi-variable Osgood-type parameter-integral lemma in Lean first (the sole genuinely
  missing library item).
