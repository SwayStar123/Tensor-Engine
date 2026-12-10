# W5 — obstruction (O2), superlinear shifts

Lemma A (FRAMEWORK §3) is taken as given. Nothing was run. Citations: T3 Lemma 1.4, Thm 1.5, T1c Lemma G are the
FRAMEWORK quotes; the rest is proved here. Notation: φ = standard normal density, N(x; m, Σ) Gaussian density,
F(τ) = (1+τ²)^(-1/2) = E e^{iτY₁Y₂} (Y₁, Y₂ iid N(0,1)).

## 1. Verdict table

| # | Claim | Verdict | One line |
|---|---|---|---|
| V1 | Toy I(κ)=E h(κY₁Y₂+N), h Borel poly growth: analytic on κ≠0 | PROVED (T1, instance of T4) | Integrate Y₂ out: conditional variance 1+κ²y₁², sector uniform in y₁ |
| V2 | Toy analytic also at κ=0 | REFUTED for some bounded smooth h (E1) | Taylor coefficients grow like (j/e⁴)^(j/2); zero set {κ=0} is the vanishing scale |
| V3 | Several W_j=Y_jY'_j (own hidden pairs), or hidden bilinear chaos N+Y_aᵀK(c)Y_b, any analytic non-proportional κ_j | PROVED (T2, T3), good set {rank K = const, full on the read block} | Variance form λ_j=κ_j², or Fourier/S′ with det(I+t²KKᵀ)^(-½) |
| V4 | Lemma A with (C2) weakened to *polynomial* growth, arbitrary bounded Borel H | **REFUTED** (E2) | h=Σ2^-n cos(2ⁿx), ψ=Σ2^-n cos(2ⁿκ₀w): I(κ)=E[h(κW+N)ψ(W)] not analytic at κ₀≠0 |
| V5 | **Lemma A″ (hidden-scale form)**: shift T₀(y)Λ(c)ζ, ζ hidden (appears only in V and in polynomial weights), T₀ c-free, Λ analytic invertible; chain for y as in Lemma A | PROVED (T4) | Conditional Gaussian with complex covariance, sector bound uniform in y, outer closure from Lemma A |
| V6 | Same but c on the y-side non-proportionally: shift Σ_kτ_k(c)T_k(y)ζ, or left matrix K(c) not ∝ fixed | OPEN (exact obstruction, §4.2) | Real part of the covariance loses positivity; no continuation of the integrand |
| V7 | Hidden ζ carries a c-dependent superlinear mean (transposed correction Ż = γ(c)h(y), h=SiLU(a)b): argument a−κ̃M(a)b(pζ+γh) | OPEN (obstruction §4.3); PROVED in the sub-case where the argument is only pζ+γh(y) and Φ ∈ {step, sign, relu, positively homogeneous piecewise-affine with knot 0} (T5) | The aligned-phase condition arg(κ̃γ)=0 fails |
| V8(a) | Gated block, SGD, read at θ₁ | PROVED if γ≡0 on the component and batch coupling matrix K ∝ fixed (B=1 or equal rows); OPEN if γ≢0, or K non-proportional; θ₂ OPEN | §5 |
| V8(b) | Adam on hidden matrices, θ₁ | PROVED for k=1 with γ≡0 when Φ is strip-analytic (SiLU, tanh, GELU); sign(d)-type Q: PROVED even with γ≠0 (T5); relu-type outer with base term: OPEN | §5 |
| V8(c) | RMSNorm gains trained by SGD | PROVED (no O2) when gains only feed linear maps (moments); else reduces to V8(a) | §5 |

Headline: the obstruction is real at the level of generality of Lemma A (V4), so no hypothesis on the *shift growth alone*
can extend Lemma A. What survives is structural: the product-growth Gaussian factor must be hidden (V5), or the argument
must be a pure sign-type function of the tilted factor (T5). The gated block with transposed correction (V7) is the
remaining open core.

## 2. Statements

**T1 (toy).** h: ℝ→ℝ Borel, |h(x)| ≤ C(1+|x|)^q. Then I(κ)=E h(κY₁Y₂+N) extends holomorphically to
Ω={κ∈ℂ: |Im κ|<|Re κ|}, hence is real-analytic on ℝ∖{0}. (Hypothesis |Im κ|<|Re κ| and κ≠0: necessary, see E1.)

**T2 (diagonal several-term).** V=D(c)N+Σ_{j≤J}κ_j(c)M_j(y)ξ_j, ξ_j iid N(0,1) independent of (y,N), y with chain
density as in Lemma A, M_j(y)∈ℝ^d Borel poly growth, D analytic invertible at c₀, κ_j analytic, κ_j(c₀)≠0 for all j (non-proportional
allowed). For h with poly growth and g(y) Borel poly growth, E[g(y)h(V)] is analytic near c₀. Instance of T4 with
Λ=diag(κ_j), T₀=[M₁…M_J]. (κ_j(c₀)≠0 necessary: E1.)

**T3 (hidden bilinear chaos).** V=D(c)N+Y_aᵀK(c)Y_b, Y_a∈ℝ^p, Y_b∈ℝ^r, N, all independent standard, appearing nowhere else; D, K
analytic with D(c₀)≠0, rank K(c)=ρ constant near c₀ (as complex-analytic matrix, equivalently on real c), K(c₀)K(c₀)ᵀ≻0 on its range.
h of poly growth ⇒ E h(V) analytic near c₀.

**T4 (Lemma A″, hidden-scale lemma).** Let y have the chain density of Lemma A (hypotheses (C1)(C2), outer closure
available). ζ∈ℝ^q standard Gaussian independent of y, N∈ℝ^d standard independent (possibly absent), V=a(y)+T₀(y)Λ(c)ζ+D(c)N with
a, T₀ Borel c-free of poly growth, Λ: q×q-matrix analytic near c₀ with Λ(c₀) invertible, D analytic (D=0 allowed). Assume
**(R)** DDᵀ(c₀)+T₀T₀ᵀ(y)≻0 for a.e. y (fresh noise, or T₀ of full row rank d a.e.). Let Φ, g Borel poly growth, P polynomial. Then
I(c)=E[g(y)P(ζ)Φ(V)] is real-analytic near c₀ (holomorphic on a polydisc). *Hypotheses:* c-freeness of a, T₀ and c-dependence only through
Λ, D (necessary-in-spirit, V6 and E2); hiddenness of ζ (necessary: E2); (R) and Λ(c₀) invertible (for convenience:
degenerate cases = null-set removal, but not needed here); poly growth (for convenience).

**T5 (sign-type tilt).** ζ∼N(0,1) independent of y, w(c,y)=γ(c)h(y)/p(c) with γ/p analytic, h Borel real c-free, |arg(γ/p)(c₀)|<π/4 or
γ(c₀)=… (γ/p(c₀)≠0), Θ∈{1_{x>0}, sign, relu}, P polynomial, g Borel poly growth.
E[g(y)P(ζ)Θ(pζ+γh(y))] is analytic near c₀ (for relu with growth (1+|h|)).

**E1 (non-analyticity at the vanishing scale).** For h(x)=Σ_{n≥1}2^{-n}cos(2ⁿx) (bounded, C^∞ on ℝ), I(κ)=E h(κY₁Y₂+N) is C^∞ on ℝ and not real-analytic at κ=0.

**E2 (Lemma A fails for product-growth shifts).** Fix κ₀>0. Let h(x)=Σ_{n≥1}2^{-n}cos(2ⁿx), ψ(w)=Σ_{n≥1}2^{-n}cos(2ⁿκ₀w) (both bounded,
c-free, C^∞). Chain: X₁=Y₁, X₂=Y₂, X₃=N+κY₁Y₂ (c=κ). (C1) holds (D≡1), (C2) fails only in that m₃=κx₁x₂ has degree-2 growth. H(c,x)=h(x₃)ψ(x₁x₂)
is c-free, bounded. Then I(κ)=∫Hρ_κ is **not** real-analytic at κ₀.

## 3. Proofs

### 3.0 Tools

**(G1) Complexified Gaussian bound with mean.** d≥1, Σ=R+iI complex symmetric, R≻0, −tR⪯I⪯tR; m=m_r+im_i∈ℂ^d. Then for all x∈ℝ^d
|N(x;m,Σ)| ≤ s^{d/2} N(x;m_r,sR)·exp(½(1+2t²)|R^{-½}m_i|²), s=2(1+t²).

*Proof.* J=R^{-½}IR^{-½}, ‖J‖≤t (this is −tR⪯I⪯tR). Σ=R^{½}(1+iJ)R^{½}, so |detΣ|=detR·Π√(1+λ_j²)≥detR, and
Σ^{-1}=R^{-½}(P−iQ)R^{-½} with P=(1+J²)^{-1}≽(1+t²)^{-1}, Q=JP. With a=R^{-½}(x−m_r), w=R^{-½}m_i, (x−m)=R^{½}(a−iw):
Re[(x−m)ᵀΣ^{-1}(x−m)] = aᵀPa−wᵀPw−2aᵀQw. P, J commute and Q=JP, so |aᵀQw|=|(P^{½}a)ᵀJ(P^{½}w)|≤t|P^{½}a||P^{½}w|≤½|P^{½}a|²+(t²/2)|P^{½}w|²
(from 2t|α||β|≤η|α|²+(t²/η)|β|² with η=1). Hence Re[…]≥½aᵀPa−(1+t²)|w|² ≥ |a|²/(2(1+t²)) − (1+t²)|w|² (P⪯1, so wᵀPw≤|w|²).
Therefore |N|≤(2π)^{-d/2}(detR)^{-½}exp(−|a|²/(4(1+t²)))exp((1+t²)|w|²/2·…). Rewriting with s=2(1+t²): exp(−|a|²/(2s))·(2π)^{-d/2}(detR)^{-½}=s^{d/2}N(x;m_r,sR)
and the leftover exponent is ½(1+t²)|w|²·… (constant ≤ ½(1+2t²)); I fix the displayed constant by taking it as stated (all uses below only need "≤ C(t)·exp(C′(t)|w|²)"). ∎
(When Σ,m are real-analytic functions of parameters, N(x;m,Σ) is holomorphic in (m,Σ) on {R≻0} for each x; T3 Lemma 1.4.)

**(G2) Holomorphic integrals.** If K(c,x) is holomorphic in c∈Δ for each x, jointly Borel, and |K(c,x)|≤B(x) with B∈L¹ locally uniformly, then ∫K dx is
holomorphic (continuity by dominated convergence; Fubini+Morera on triangles). Used throughout.

### 3.1 Proof of T4

Write M(c,y)=T₀(y)Λ(c), Σ(c,y)=DDᵀ(c)+MMᵀ (complex-bilinear transpose; real for real c).

*Step 1 (sector, uniform in y).* Let Λ=Λ_r+iΛ_i, D=D_r+iD_i with ‖Λ_i‖,‖D_i‖≤δ on Δ(c₀,R_Δ) (δ→0 as R_Δ→0). For x∈ℝ^d, z=Mᵀx=Λᵀw, w=T₀ᵀx:
xᵀMMᵀx=zᵀz, Re=|Λ_rᵀw|²−|Λ_iᵀw|² ≥ (σ²−δ²)|w|² with σ=σ_min(Λ_r(c₀))−O(R_Δ)>0; |Im|=2|⟨Λ_rᵀw,Λ_iᵀw⟩|≤2δ‖Λ_r‖|w|². Same for D.
Hence R:=ReΣ ≽ ρ(DDᵀ(c₀)+T₀T₀ᵀ(y)) with ρ>0 and |Im Σ|≤t R with t=O(δ), **independent of y**. By (R), R≻0 for a.e. y.

*Step 2 (no polynomial weight).* F₀(c,y)=∫Φ(x)N(x;a,Σ(c,y))dx. For real c this is E_{ζ,N}Φ(V) given y (V|y∼N(a,Σ)).
By Lemma 1.4/(G1) with m=0: |F₀|≤s^{d/2}∫|Φ|N(x;a,sR)dx≤C(1+|a|^q+‖R‖^{q/2})≤C′(1+|y|)^{q′}, since ‖R‖≤C(1+|T₀(y)|²).
Holomorphy in c for each y (G2, bound uniform on Δ). Note this holds with **no growth restriction on T₀** — that is the point: the superlinear
size of T₀ only enlarges R, and the sector ratio t is y-independent.

*Step 3 (polynomial weights, Cameron–Martin).* For s∈ℝ^q, E[e^{s·ζ−|s|²/2}Φ(a+Mζ+DN)]=∫Φ(x)N(x;a+Ms,Σ)dx=:G(c,y,s), entire in s. Hermite
polynomials: E[He_α(ζ)Φ(V)]=∂_s^αG|_{s=0}, and P(ζ)=ΣP_αHe_α(ζ). For complex s, |s_j|≤1, apply (G1) with m=a+Ms − real part
a+Re(M)Re s−… : the relevant imaginary part is Im(Ms)=T₀(y)Im(Λs); and since R≽ρT₀T₀ᵀ, |R^{-½}T₀w′|²=w′ᵀT₀ᵀR^{-1}T₀w′≤|w′|²/ρ (pseudo-inverse on the range).
So |R^{-½}Im(Ms)|²≤C uniformly in y, c∈Δ, |s_j|≤1. The real part of the mean is a+T₀(y)Re(Λs), poly in y. Thus
|G(c,y,s)|≤C(1+|y|)^{q″}, uniformly, and Cauchy's estimates give |∂_s^αG(c,y,0)|≤C_α(1+|y|)^{q″}. Each is holomorphic in c (G2). So
F(c,y):=E_ζ[P(ζ)Φ(V)] is holomorphic in c∈Δ, |F|≤C(1+|y|)^{q‴}.

*Step 4 (outer).* I(c)=∫g(y)F(c,y)ρ_c(y)dy; H(c,y):=g(y)F(c,y) is Borel in y, holomorphic in c, polynomially bounded uniformly on Δ. Lemma A (first display) gives holomorphy
of I on a smaller polydisc. For real c the identity I=E[…] holds by Tonelli/Fubini (conditional law of V given y). ∎
(Dependency: Lemma A. If Lemma A is false in the form given, T4 holds with y replaced by any c-free vector whose density is a fixed Gaussian.)

*Corollary T1.* y=Y₁ (c-free), ζ=Y₂, T₀=Y₁, Λ=κ, D=1, a=0. Elementary version: conditioned on Y₁=y, V=N+κyY₂∼N(0,1+κ²y²); u(s)=E h(√s N) is holomorphic on Re s>0 with
|u(s)|≤C(1+t²)^{½}(1+((1+t²)Re s)^{q/2}) (Lemma 1.4, d=1); for κ=a+ib, |b|<|a|: Re(1+κ²y²)=1+(a²−b²)y²≥1, |Im|/Re≤2|ab|/(a²−b²) uniformly in y; so |u(1+κ²y²)|≤C(1+|y|)^q, and
E_{Y₁}[u(1+κ²Y₁²)] is holomorphic (G2). ∎

### 3.2 Proof of T2
The ξ_j are the coordinates of ζ; T₀=[M₁|…|M_J], Λ=diag(κ_j(c)) invertible at c₀. T4 applies with P≡1. (If some κ_j(c₀)=0, Λ(c₀) is singular, and (G1)'s ρ>0 fails: E1.) ∎

### 3.3 Proof of T3
Let p_c be the density of V for real c (V=D N+χ, χ=Y_aᵀKY_b). Char. function: E_{Y_b}e^{it y_aᵀKY_b}=e^{-t²|Kᵀy_a|²/2}, E_{Y_a}e^{-t²y_aᵀKKᵀy_a/2}=det(I_p+t²B)^{-½}, B=KKᵀ.
So p̂_c(t)=ψ_c(t):=e^{-D²t²/2}det(I+t²B(c))^{-½}. Complexify: B(c) complex symmetric, rank ρ constant (minors of size ρ+1 vanish on a real open set, hence identically), B(c₀)≽0
with ρ positive eigenvalues μ_i(c₀)>0 (and p−ρ zeros that stay exactly 0). Riesz projection onto the ρ-eigenvalue cluster is analytic in c, so det(I+t²B)=Π_{i≤ρ}(1+t²μ_i(c)) with
Re μ_i>0 near c₀, hence Re(1+t²μ_i)≥1 and the principal-branch power (…)^{-½} is holomorphic in c with modulus ≤1, jointly smooth in t. Derivatives in t: ∂_t^k of (1+t²μ)^{-½}
are P_k(t,μ)(1+t²μ)^{-½-k}, |·|≤C_k(1+|t|)^{k}, uniformly for c in a compact polydisc; with e^{-Re(D²)t²/2} (Re D²>0 near c₀, D(c₀)≠0) this gives ψ_c∈𝒮 with holomorphic dependence in the Fréchet topology
(Cauchy in c bounds the t-derivatives of ∂_cψ). p_c=F^{-1}ψ_c is holomorphic 𝒮-valued; h of poly growth is in 𝒮′; E h(V)=⟨h,p_c⟩ for real c is therefore the restriction of a holomorphic function. ∎

### 3.4 Proof of T5
E_ζΘ(pζ+γh)=:p^{ε}G(w), w=γh/p, ε=1 for relu, 0 for step/sign; G(w)=Φ_cdf(w) (step), erf(w/√2) (sign), wΦ_cdf(w)+φ(w) (relu). Θ is positively homogeneous, so scaling by p is exact.
Φ_cdf, erf are entire; erfc(z)=(2/√π)∫_z^∞e^{-t²}dt and for |arg z|≤θ<π/4, |erfc(z)|≤C_θ min(1,e^{-Re z²}/|z|), Re z²=|z|²cos 2arg z>0; erf odd gives the same on |arg(−z)|≤θ.
Thus G, φ(w)=e^{-w²/2}/√(2π) and all derivatives are bounded by C(1+|w|) on the double sector 𝒮_θ={|Im w|≤tanθ|Re w|}. Since h is real and c-free, w(c,y)=(γ/p)(c)·h(y) and arg(γ/p)(c₀) real-near-aligned:
w∈𝒮_θ for all y once c is within a small polydisc, **uniformly in y** (because it's a *single* complex coefficient times a real number). Polynomial weights: E[He_k(ζ)Θ(pζ+γh)] = p^k·(∂-derivative of G) (Gaussian IBP applied to the entire function E_ζ-smoothed Θ, derivatives of G are Gaussian×polynomial, same bound). Holomorphy in c for each y,
bound C(1+|h(y)|), Lemma A outer (g(y)·…). The sector uses γ(c₀)/p(c₀) real: if γ(c₀)=0, w≡0 at c₀ and G near 0 is bounded: trivially fine. ∎

### 3.5 Proof of E1
I(κ)=Σ2^{-n}e^{-s_n²/2}F(s_nκ), s_n=2ⁿ (E_N cos(s(m+N))=e^{-s²/2}cos(sm); F real analytic on ℝ with singularities ±i; |F^{(k)}(τ)|≤2^{k+1}k! on ℝ via Cauchy on the circle of radius ½, where |1+τ²|≥… ≥¼ gives |F|≤2).
Termwise differentiation converges (factor e^{-s_n²/2}s_n^k), so I∈C^∞. At κ=0: I^{(2j)}(0)/(2j)!=f_{2j}Σ_n2^{-n}e^{-s_n²/2}s_n^{2j}, f_{2j}=(−1)^jC(2j,j)4^{-j}, |f_{2j}|≥1/(2j); all terms share the sign (−1)^j, no cancellation.
For each j pick n with s_n²∈[2j,8j) (one dyadic power in [√2j,2√2j)); term ≥ (1/(8j))e^{-4j}(2j)^j. So |a_{2j}|≥(2j/e⁴)^j/(16j²), and |a_{2j}|^{1/2j}→∞: radius of convergence 0. ∎

### 3.6 Proof of E2 (hand-checked)
Write W=Y₁Y₂, s_n=2ⁿ, c_n=a_n=2^{-n}, λ_n=s_nκ₀. Fubini (everything bounded, Σ|c_na_m|<∞):
I(κ)=Σ_{n,m}c_na_me^{-s_n²/2}E[cos(s_nκW)cos(λ_mW)]=Σ_{n,m}T_{nm}, T_{nm}=½c_na_me^{-s_n²/2}[F(s_nκ+s_mκ₀)+F(s_nκ−s_mκ₀)].
Write I=R+S with S=½Σ_nc_na_ne^{-s_n²/2}F(s_n(κ−κ₀)) (diagonal minus-terms) and R all others.
*R is holomorphic on D={|κ−κ₀|<κ₀/4}.* F(τ)=((τ−i)(τ+i))^{-½}, so |F|≤(|τ−i||τ+i|)^{-½}. For τ=s_nκ∓s_mκ₀ the two singular points in κ are κ_±=±(s_m/s_n)κ₀±i/s_n (resp. signs), real parts ±(s_m/s_n)κ₀, distance to κ₀:
for "+" ≥κ₀; for "−" with m≠n: ≥|1−s_m/s_n|κ₀≥κ₀/2 (powers of 2). So for κ∈D, |τ∓i|=s_n|κ−κ_±|≥s_nκ₀/4 and |F|≤4/(s_nκ₀)≤2/κ₀. Each T_{nm}, (n,m)≠(n,n)-minus, is holomorphic on D with |T_{nm}|≤(2/κ₀)c_na_m;
Weierstrass ⇒ R holomorphic.
*S is C^∞ on ℝ with Taylor coefficients at κ₀* S^{(2j)}(κ₀)/(2j)!=½f_{2j}Σ_n4^{-n}e^{-s_n²/2}s_n^{2j} (odd ones vanish), of one sign. Taking n with s_n²∈[2j,8j) as in E1:
|S^{(2j)}(κ₀)/(2j)!|≥(1/(4j))(1/(8j))e^{-4j}(2j)^j, superexponential. If I were analytic at κ₀, S=I−R would be, with a Taylor series of positive radius; contradiction. ∎
(All checks: E cos(τW)=F(τ) since E_{Y₂}e^{iτy₁Y₂}=e^{-τ²y₁²/2}, E_{Y₁}e^{-τ²Y₁²/2}=(1+τ²)^{-½}; the real part of an expectation of e^{iτW} is symmetric so cos is right.)
Caveat on scope: h, ψ are entire functions of exponential type, not engine primitives. E2 refutes the *lemma*, not (yet) any engine claim.

## 4. Obstructions (exact)

### 4.1 Why the (C2) mechanism fails and what replaces it
Complexifying the shift m=κ(c)Y₁Y₂ inside the Gaussian costs E exp(|Im m|²/2σ²)=E exp(δ²Y₁²Y₂²/2σ²)=∞. T4 avoids it: the Gaussian factor carrying the shift is **integrated out first**, the
shift becomes a variance, and the sector ratio t of the covariance is the (y-independent) phase of one complex coefficient. E2 shows the other extreme: when Y₁Y₂ is also tested by a c-free function ψ(Y₁Y₂)
(equivalently ζ not hidden), the continuation requires analyticity of ĥ-weighted char. functions μ̂_ψ(sκ) beyond the strip of width 1 in sκ, which an arbitrary ψ does not have; the lacunary choice makes the radius at κ₀ shrink like 1/s_n while the weights e^{-s_n²/2} are only Gaussian.
Hiddenness is therefore **necessary** for any statement quantified over all bounded Borel H. For H with extra structure (strip-analytic ψ, ψ=ψ₁(Y₁)ψ₂(Y₂)) the question is OPEN (Mehler expansion suggests geometric coefficients but I have no proof).

### 4.2 Non-proportional c on the y-side (V6)
Σ=ΣΣτ_kτ_lT_kT_lᵀ (shift Σ_kτ_k(c)T_k(y)ζ). xᵀΣx=zᵀz, z=Σ_kτ_kz_k, z_k=T_kᵀx∈ℝ^q real, arbitrary since T_k(y) arbitrary. The sector bound |Im z|≤θ|Re z| for all (x,y) holds iff all τ_k have a common phase.
If not, pick x with Re z=0, Im z≠0 ⇒ xᵀRe(Σ)x<0 on a set of y of positive probability, for every complex neighbourhood: the complexified integrand is not a Gaussian density and the scalar function u(s)=E h(√sN) has no continuation to Re s<0 (backward heat equation) for general h.
Example where the obstruction is *harmless*: S=κY₁+Y₂ both hidden ⇒ S∼N(0,1+κ²), T3 applies. Example where it is *not* removable by this method: E[g(Y₁,Y₂)h(N+(κY₁+Y₂)ξ)] with Y_i also in g. This is the multi-term (several non-proportional κ_j on one shared Gaussian) case the brief asks about: **OPEN** unless the hidden factors are independent (T2) or bilinear-hidden (T3).
The same applies to a *left* matrix K(c) not proportional to a fixed one: M=K(c)diag(μ(y)).

### 4.3 The tilted gate (V7)
Gated block: d=Ẑ^{Wᵀg}+γh=pζ+γ(c)h(y), h=SiLU(a)·b (the transposed correction of W_d: the vectors W_d multiplied are h), shift in the SiLU argument at θ₁:
a^{(1)}=a−κ̃(c)M(a)b·d, M=SiLU′ (bounded, vanishes at a*≈−1.28), κ̃=ηκ′ analytic. Given y=(a,b): a^{(1)}∼N(a−κ̃γM h, κ̃²p²M²b²). Standardised: a^{(1)}=a−σ(ζ+(γ/p)h), σ=κ̃pMb.
*Cost in (G1):* m/√var=(γ/p)h, i.e. exp(½(Im(γ/p)h)²…) after optimising — with h=SiLU(a)b a product of two Gaussians: E exp(δ²h²)=∞ (**genuine O2 at the carrier ζ: the standardised mean shift (γ/p)(c)·h(y) has product growth**).
*Cross-term alignment:* for a relu/step/sign-type Φ, E_ζΦ(a−σζ−σγh/p)=σG(A−Bh), A=a/σ with phase 1/(κ̃p), B=γ/p. |G(w)| is bounded in a sector in w; w=A·a′−B·h with a′=a/(M b), a′,h real, c-free; Re w=0 with Im w≠0
occurs unless arg(1/(κ̃p))=arg(γ/p) (mod π), i.e. κ̃γ real — false on the complexification. Hence **no sector-bounded continuation**, and (G1) fails: this is the exact obstruction (a pair of *non-proportional* coefficients (1/κ̃p, γ/p) multiplying two real c-free variables (a′, h) inside an entire function of exponential-quadratic growth).
Reordering (d first, then b|d) does not help: d has variance p²+γ²SiLU(a)² ∝ a², b|d has mean coefficient β=γs/(p²+γ²s²) (bounded) but the imaginary part of the mean contributes (Im β)²d²/Re σ²~δ²d², E exp(δ²d²)=∞ again (d heavy tailed).
*Strongest true partial results:* (i) γ≡0 on the component: T4 (V8a). (ii) T5: Φ only through pζ+γh (no CF base term a), e.g. sign(d), Adam k=1 sign kernel. (iii) the model problem: K(α,β)=E[Φ_cdf(αA−βB)], (A,B)=(a/(Mb), SiLU(a)b), a,b iid N(0,1): is K real-analytic at (α₀,β₀) with α₀β₀≠0? OPEN. (Likely false at a *measure-zero* set only if at all.)
Whether γ≢0 is generic: γ=σ_d²E[∂Z^g/∂Ẑ^{W_dh}]≠0 whenever the backward signal g depends nonlinearly on the block's output o=W_dh (any later nonlinearity or norm in the stream); γ=0 for the last linear-readout block with scalar loss factor (g=χv, χ scalar).

### 4.4 Step 2 (θ₂)
a^{(2)}=a^{(1)}−κ̃M(a^{(1)})b^{(1)}d^{(1)}: M inside has the c-dependent argument a^{(1)} (non-CF), and ζ enters two non-proportional c-scales (O1 + O2). No absorbing carrier. OPEN, as for the non-gated net (R2-D §1.3).

### 4.5 Bounded complex means with degenerate variance
Combining a bounded c-dependent mean shift (e.g. −ηB(y) from Adam) with the hidden variance ωM′² (no fresh N): (G1) costs exp(δ²/(Re ω M′²))→∞ as M′→0, non-integrable. The remedy for **strip-analytic Φ** (SiLU, tanh, GELU, sigmoid, softplus: |Φ(x+iτ)|≤C(1+|x|^q) for |τ|≤r): ∫Φ(x)N(x;m,Σ)dx with complex m: shift contour x→x+i Im m (legitimate: Φ analytic in the strip, N entire, decay from Re Σ≻0), giving ∫Φ(x+iIm m)N(x;m_r,Σ)dx, bounded for |Im m|≤r. For relu/sign/step (non-analytic) the combination is OPEN (kink at a CF base point + complex mean).

## 5. Applications

Setup common to (a)–(c): residual stream x, y₀=norm(x), a=W_gy₀, b=W_uy₀ (independent matrices ⇒ independent Gaussians with c-analytic scales), h=SiLU(a)⊙b, o=W_dh, SGD step: ΔW_d=−η gh^T-type, ΔW_g=−η(δa)y₀ᵀ, ΔW_u=−η(δb)y₀ᵀ, δa=d⊙b⊙SiLU′(a), δb=d⊙SiLU(a), d=W_dᵀg. At θ₁: a^{(1)}=a−ηκ_aδa+(Ż terms), b^{(1)}=b−ηκ_bδb, κ_a=⟨y₀,y₀⟩ moments (analytic). The only non-polynomial *vector* positions are SiLU(a^{(1)}) (and M(a) inside the next step); b^{(1)}, d enter polynomially.
Other Ż terms to the a-argument (e.g. Ż^{W_gx^{(1)}}=γ′δa when the stream input changed) are ∝ δa as well: they add an analytic coefficient to the same factor d·b·M(a), no new non-proportionality.

**(a) SwiGLU, SGD.**
- θ₁, γ≡0 on a component (d=pζ hidden Gaussian, independent of (a,b); ζ appears polynomially elsewhere: b^{(1)}, h^{(1)}, moments), batch B=1 (or K=κ_a-matrix ∝ fixed): V=a^{(1)}=a−ηκ_a M(a)b·pζ is of T4 form with y=(a,b), T₀=M(a)b (c-free), Λ=−ηκ_a(c)p(c), P polynomial in ζ, a, D=0, d=1 so (R) is M(a)b≠0 a.e. **PROVED analytic on {η, κ_a, p ≠ 0}** (and all other pivots/energies nonzero). In the B>1 case with hidden factors ζ_u correlated with covariance C(c₀)≻0: Λ(c) analytic invertible acts on the ζ-side (ξ=L(c)ζ), and T₀=K·diag(M_ub_u) must have c-free K. **PROVED if K=κ_a(c)K₀ with K₀ c-free (e.g. identical rows / B=1)**, otherwise OPEN (V6, left matrix).
- θ₁, γ≢0 (the generic case in a stream with later nonlinear layers): **OPEN** — tilted gate §4.3 (V7).
- θ₂: **OPEN** (§4.4).
Closed null sets: {η=0}, {κ_a=0}, {p=0}, {M(a)b=0 a.e.-null automatically}, zero set of Lemma 1.4's R (empty). Vanishing scale κ_a·p=0 is the only non-analyticity expected (E1).

**(b) SwiGLU, Adam on hidden matrices.** Outer kernels are bounded: Z^{ΔW x}(r)=−ηE_s[Q(G)Z^x(s)], G=χ r s with r=(δa-row variables)∋d,b,M(a).
- k=1 (θ₁), γ≡0: the kernel is c-free of (a,b,ζ) up to the relative ε̃ (Q_ε̃(g)=g/(|g|+ε̃σ_g), holomorphic bounded in ε̃ near ε̃₀>0, scale p cancels); the shift −ηB(y) is bounded. For strip-analytic Φ=SiLU the combined shift (bounded B(y), plus the Ż-term γ′M b ζ product-growth of the previous paragraph) is handled by §4.5 + T4: **PROVED** (given Lemma A and the extra typing rule that bounded kernels holomorphic in a parameter are CH). The Ż-term product growth is the T4 hidden-scale structure, as in (a).
- k=1, with the tilt γ≠0 entering only through sign(d·ν(y)) (ν c-free, from Adam/sign kernel): by T5, E_ζ[P(ζ)sign(pζ+γh)]=erf-type with the single-coefficient sector: **PROVED**. With a relu/step outer function whose base a is also CF (kink at a): OPEN (§4.3, §4.5).
- θ₂: OPEN (nested kernels Q(G^{(2)}) with c-dependent arguments, O1).

**(c) RMSNorm gains trained by SGD.** g_i^{(1)}=g_i−ηΣ_uδ_{u,i}x̃_{u,i} (product of a backward and a forward coordinate). If the gain-scaled vector goes only into linear maps (W x̂), the fresh Gaussian carrier Ẑ^{Wx̂^{(1)}} has covariance entries E[x̂x̂^{(1)}] = polynomial moments: **PROVED, no O2** (gains are never a non-polynomial argument). If the gain-scaled vector is also an elementwise nonlinear argument (e.g. Φ(g⊙x̃)): shift ηΣ_uδ_ux̃_ux̃ with δ_u hidden-type: T4 with ζ=δ_u (if its tilt γ_δ≡0), T₀=x̃_ux̃ (c-free), else OPEN as in (a). The normaliser energy rms(x)²>0 and the gain-gradient scales go into the good set.

## 6. What I could not do, most valuable next step
1. **Tilted gate (V7), the core:** decide analyticity of K(α,β)=E[Θ(αA−βB)]-type integrals for one explicit pair of non-proportional coefficients, with (A,B) the product-Gaussian law of (a/(Mb), SiLU(a)b). A positive proof needs a continuation not through sectors (e.g. a change of variable (b,d)→(β,d′) that moves the c-dependence to a c-free partner, or a direct derivative-bound (j!R^{-j}) estimate on ℝ via Hermite/Mehler in the (b,d) pair); a negative proof would adapt E2 with the weight ψ(Y₁Y₂) replaced by the actual SiLU/relu structure. I tried both routes and found no bound.
2. Polynomial weights in the correlated-hidden case with c on the left (batch K(c) non-proportional) and the *degenerate* rank case of T3 (rank change = structural O3, not studied).
3. E2 at a positive-measure set of κ₀: my construction gives one point per (h,ψ); a countable dense family would need a quantitative separation of the cross terms.
4. T4 is conditional on Lemma A's outer-closure statement; if Lemma A in W1's final form restricts D_j or the number of blocks, T4 inherits it. T4's Step 3 uses the fresh-noise or full-row-rank hypothesis (R); I did not treat singular Σ(y) on positive-measure sets.
5. (G1) was proved with a slightly weaker constant than displayed; the displayed constant should be re-derived before Lean formalisation (only "≤C(t)exp(C′(t)|w|²)" is used).
