# A1 — O2 (product-growth shifts), SwiGLU gate: exact route

Nothing was run. Citations: T3 Lemma 1.4, T1c Lemma G (FRAMEWORK §2 quotes), W1 Thm A*/Cor A′ (RESULT §2), W5 E2/E1/T4.
Everything else is proved here. No web source was needed (K0 facts are proved below).
Notation: gate pair g=(b,ζ) iid N(0,1) independent of the chain y; a=a(y) CF carrier; S,M Borel c-free poly-growth
(SiLU, SiLU′ in the release model); λ(c)=κ̃p, r(c)=γ/p, so that a^(1) = a − λM(a)·b(ζ + rS(a)b)  (X := the shift).

## 1. Verdict table

| # | Claim | Verdict | One line |
|---|---|---|---|
| L | Lead's variance-gamma computation (density, K0, sector, uniformity, K0 log singularity) | VERIFIED, with two repairs | Formula correct; needs the sign normalisation w̃=sgn(λ₀)/(λ|M|) and r₀≠0; proves only the weight-free integral |
| T-Q | **Theorem Q (rescaling / congruence):** hidden Gaussian, argument a+gᵀQ(c,y)g+ℓᵀg with Q=PᵀQ⁰(y)P, P(c) y-independent holomorphic | **PROVED** | Move c onto the hidden covariance Σ=PPᵀ; T3 Lemma 1.4 only. Polynomial growth in g is free |
| G1 | **Theorem G (gate, θ₁, SGD, B=1 and sequence length P=1, one gate read per integral, any γ, polynomial weights with y-dependent coefficients, optional fresh noise)** analytic near every c₀ with λ₀r₀≠0, under hypothesis (H) | **PROVED** | P=diag(p₁,p₂), p₁²=λr/(λ₀r₀), p₂=λ/(λ₀p₁): both coefficients realised by separate rescalings of b and ζ. W5 V7 was an artefact of rescaling ζ only. **Not the release P≥2 transformer** (X1): there only (CS)+(G-Γ) |
| G1r | r≡0 on a component | PROVED (T4) | |
| G1z | r≢0, zero set {r=0} | removal needed in a model: **REFUTED analyticity at r=0** for M≡1,S=id,Φ=cos (E-G3); for SiLU **OPEN** | Taylor coefficients ~ √j! |
| S | Lemma S: spectrum of ΣQ₀ lies in a double sector, uniformly in y | PROVED | Rayleigh quotient with Σ⁻¹ |
| Q-nec | Necessity side of Lemma Q | hiddenness: REFUTED without it (W5 E2); joint reads with non-constant ratio λ_r(c)/λ_r′(c): REFUTED for Borel Φ (E2 instance, E-G4); congruence-failure for a single form: OPEN (method fails, §5.3(d)) | |
| G2 | B≥2, γ=0 | PROVED iff-for-the-rule: K(c)=K(c₀)·diag(θ_u(c)) (column scaling, covers diagonal K and K∝K₀); otherwise E2-type obstruction | |
| G3 | B≥2, γ≠0 | PROVED under (G-Γ) (explicit compatibility); B=1 always; generic B≥2 OPEN | count: B unknowns vs B(B+1)/2 equations |
| G4 | read points ≠ training | PROVED if (CS) for jointly read points; Schur-complement absorption otherwise only when a_r is not used elsewhere | |
| A♮ | Chain lemma for non-Gaussian conditional densities | PROVED but vacuous packaging (all content is the domination hypothesis) | |
| θ₂ | SwiGLU second SGD step | OPEN, exact obstruction (§6.1) | six coefficient identities vs one free scale |
| N | SGD-trained RMSNorm gains (pre-norm, gains feed only matrices) | PROVED at θ₁ for B=1, P=1 only (steps (3),(5) asserted, not argued; B≥2, attention, θ₂ not covered) | no product-growth shift of their own; only rescales λ via Ż∝δa |
| Ad | Adam/sign/Lion on hidden matrices at θ₁ (B=1,P=1) | PROVED with fresh noise (any Borel Φ) or Φ analytic and polynomially bounded on a strip |Im|≤τ₀, τ₀<π for SiLU (poles at iπ(2k+1)); without noise and Borel Φ: expected to fail (heuristic, no counterexample) | bounded kernel shifts are holomorphic-bounded |

Headline: the superlinear shift is *not* an obstruction when it is quadratic chaos in hidden Gaussians whose c-dependence is
a y-independent congruence. Round 1's route (complexify the mean, pay E exp(δ²h²)=∞) is replaced by complexifying the
**covariance of the hidden coordinates**, which costs only polynomial moments.
**Scope (referee X1):** G1/G2/G3 hold per integral with ONE gate read (or reads sharing a congruence class). A transformer with P≥2 positions has the positions as gate batch, tilt γ≠0 generic, K_{ru}=⟨ŷ₀^r,ŷ₀^u⟩ not column-scaled beyond the first block, Γ not diag-congruent: the release SwiGLU transformer at θ₁ is NOT covered by G1; it needs (CS)+(G-Γ) and joint reads are §8.

## 2. Statements

**Conventions.** Δ(c₀,R)⊂ℂ^p polydisc; "holomorphic, real on reals". Lemma 1.4 (T3, quoted in FRAMEWORK §2): Σ=R+iI complex symmetric,
R≻0, −tR⪯I⪯tR ⇒ N(x;0,Σ) holomorphic in Σ and |N(x;0,Σ)| ≤ (1+t²)^{d/2} N(x;0,(1+t²)R). Lemma P (W1 §3.3): dominated holomorphic
parameter integrals.

**Theorem Q.** y∈ℝ^m a parameter (Borel variable, integrated later). Ψ:ℝ^m×ℝ^q→ℂ Borel with |Ψ(y,u)|≤C(1+|y|)^k(1+|u|)^k.
P:Δ(c₀,R)→ℂ^{q×q} holomorphic, real on reals, P(c₀) invertible. For real c put F(c,y)=E_g Ψ(y,P(c)g), g∼N(0,I_q). Then there are
R′>0, C′ (depending on P,k,q only, not on y) such that F(·,y) extends holomorphically to Δ(c₀,R′) and |F(c,y)|≤C′C(1+|y|)^k.
More generally Ψ may depend holomorphically on c: Ψ(c,y,u) Borel in (y,u), holomorphic in c on Δ(c₀,R), |Ψ|≤C(1+|y|)^k(1+|u|)^k.
*Hypotheses:* c-freeness (or holomorphy) of Ψ in c, hiddenness of g (necessary: E2); P y-independent (necessary for the method, §5.3);
P(c₀) invertible (necessary: W1 E min(|cN|,1)); polynomial growth in u of any degree (convenience; Gaussian integrability is all that is used).

**Hypothesis (H) (hidden, stated, not derived from the IR).** (b,ζ)∼N(0,I₂) independent of y and of N_new, and b,ζ occur in the program at θ₁ only (a) inside V and (b) polynomially. Consumer list in the pre-norm SwiGLU transformer at θ₁, B=1, P=1: b enters h=S(a)⊙b (read by W_d: a Gaussian-family covariance entry E[h²], a moment polynomial in b; Ż^{W_dᵀ…} regressions on h), δb=d⊙S(a) and b^(1)=b−ηκ_bδb (polynomial), h^(1)=S(V)b^(1) (S(V) is the one non-polynomial read of the pair); ζ enters d=pζ+γS(a)b, hence δa=d⊙b⊙M(a), δb, the W_d update and Ż coefficients (all polynomial in (b,ζ), the only non-polynomial factor being M(a),S(a) c-free of y and M(V),S(V)); the norm sees the stream only through RMS scalars (moments); attention logits are TP scalars only if d_head∝n (X6, hypothesis); readout is a moment. No consumer applies a non-polynomial map to b, ζ, h, δa or δb except through V. (H) fails if any later elementwise nonlinearity reads h or d: then a second shared read appears (§8).
Chain y as above; analytic scalars λ,r,A,π:Δ→ℂ (real on reals). Let
 V = A(c)a − λ(c)M(a)·b(ζ + r(c)S(a)b) + π(c)N_new,
with either (i) A≡1, π≡0, or (ii) π(c₀)≠0 (A arbitrary analytic, A(c₀)≠0 not needed). Let Φ(·,y), g Borel poly growth, T(c,y;b,ζ) a polynomial
in (b,ζ) whose coefficients τ_α(c,y) are holomorphic in c with |τ_α|≤C(1+|y|)^k. Assume (H), one gate read V per integral. If λ(c₀)≠0 and r(c₀)≠0, then
 I(c)=E[g(y) T(c;b,ζ) Φ(V,y)] is real-analytic near c₀,
and the conditional version F(c,y) is holomorphic with |F|≤C(1+|y|)^k (so it nests via Cor A′). Several non-polynomial arguments sharing (b,ζ)
(Φ(V_1,…,V_s)) are covered only under Rule G (common congruence class); this excludes generic P≥2.
*Hypotheses:* λ₀≠0 necessary (E1 / T3 Prop 1.3 type); r₀≠0 necessary in the model (E-G3), SiLU: OPEN; M,S arbitrary Borel poly growth
(convenience: no a.e. condition on M(a)≠0 is needed — M(a)=0 just gives Q⁰=0); hiddenness necessary (E2).

**Rule G (typing rule for Theorem B).** *An argument tuple V=(V_s)_s of a non-polynomial map is admissible on Ω if, on a hidden
standard Gaussian vector g independent of the chain (fresh noises included as coordinates of g, with their analytic scales),*
 V_s = a_s(y)[+A_s(c)·a′_s(y) only if a fresh noise of V_s has scale ≠0 at c₀] + gᵀQ_s(c,y)g + ℓ_s(c,y)ᵀg,
*and there is a holomorphic invertible P(c), independent of y, with Q_s(c,y)=P(c)ᵀQ_s(c₀,y)P(c), ℓ_s(c,y)=P(c)ᵀℓ_s(c₀,y) for all s and all
y, the shared hidden g occurring elsewhere only through polynomials with analytic coefficients. Removal functions: det P(c₀) (≡1 by
normalisation) and the scalars whose vanishing makes the congruence unsolvable (below: λ, r, and the Cholesky coefficient A(c) of a^(1) on a, analytic only on the good set, with π and λ_eff; for B≥2 the θ_u, s_u, Γ-entries). Scope: one read per integral, or (CS)+(G-Γ).*
Then every integral E[g(y)T Φ(V)] is analytic (Theorem Q + Cor A′; with fresh noise via Thm A*, §4.2). Rule G for the gate:
V−a=−λM(bζ + rSb²) is admissible with P=diag(p₁,p₂) as in §3.1.

**Lemma S (sector).** Σ=Θ⁻¹ complex symmetric with Θ=Θ_r+iΘ_i, Θ_r≻0 real symmetric parts. For every real symmetric Q₀ every eigenvalue e of ΣQ₀
satisfies |Im e|≤τ|Re e|, τ=‖Θ_i‖/λ_min(Θ_r).

**Lemma A♮ (chains with non-Gaussian conditional densities).** Blocks X_j with conditional densities p_j(c,x_j|x_{<j}) Borel in x, holomorphic in c∈Δ for
each x, with |p_j(c,x_j|x_{<j})| ≤ B_j(x_{<j}) q_j(x_j|x_{<j}), q_j a c-free probability density in x_j and Π_jB_j(X̃_{<j}) (1+|X̃|)^k ∈ L¹ for the c-free
chain Π q_j for every k. Then for H Borel in x, holomorphic in c, |H|≤C(1+|x|)^k, I(c)=∫Hρ_c is holomorphic on Δ and real-analytic on Δ∩ℝ^p
(ρ_c=Πp_j is a probability density for real c).

**Theorem G2 (batch, γ=0).** Batch U (|U|=B), hidden β,ξ∈ℝ^B iid standard, b=L(c)β, d=p(c)ξ (analytic Cholesky-type matrices, L(c₀),p(c₀) invertible),
reads r∈R: V_r=a_r−Σ_{u∈U}K_{ru}(c)M(a_u)b_ud_u. If K_{ru}(c)=K_{ru}(c₀)θ_u(c) for all r∈R, u∈U (θ_u analytic, θ_u(c₀)=1; K_{ru}≡0 where
K_{ru}(c₀)=0), then the joint argument (V_r)_{r∈R} satisfies Rule G and E[gΦ((V_r)_r)T] is analytic. If K_{ru}(c)/K_{ru}(c₀) is not
independent of r for two jointly read r,r′ then Rule G fails (§3.7) and for general Borel Φ the conclusion is false (E-G4).

**Theorem G3 (batch, γ≠0).** As G2 plus d_u=Σp_{uu′}ξ_{u′}+Σγ_{uu′}S(a_{u′})b_{u′}. Rule G holds iff (CS) and (G-Γ): ∃ analytic s_u,s_u(c₀)=1 with
θ_u(c)Γ_{uu′}(c)=s_u(c)s_{u′}(c)Γ_{uu′}(c₀) for all u,u′ (Γ≡0 where Γ(c₀)=0). For B=1 (G-Γ) always has the solution s=√(θΓ/Γ₀) near c₀ if Γ(c₀)≠0.

**Proposition N (gains; B=1, P=1, θ₁ only; backward step and W_q,W_k not argued).** In pre-norm blocks whose RMSNorm gains feed only linear maps (W_q,W_k,W_v,W_g,W_u, LM head), SGD training of the
gains introduces no product-growth carrier shift: forward and backward effects of Δγ enter non-polynomial arguments only through Ż-terms
Σγ̃_yZ^y whose y are the backward vectors Wᵀ already multiplied; for W_g,W_u these are ∝ δa=d⊙b⊙M(a), so only the analytic coefficient λ changes.

**Proposition Ad (Adam / sign / Lion, hidden matrices, θ₁).** a^(1)=A(c)a + πN_new + [−λM b(ζ+rSb) from the Ż term] + β(c;a,g), β bounded,
holomorphic in c on a complex neighbourhood for each (a,g) in the rescaled variables, c-free sign patterns. Then Theorem G holds
(with fresh noise π(c₀)≠0 for arbitrary Borel Φ; without fresh noise for Φ analytic and polynomially bounded on |Im|≤τ₀ with τ₀<π (SiLU: poles at iπ(2k+1)); same scope B=1, P=1).

## 3. Proofs

### 3.1 Theorem Q, Theorem G (case (i)), Rule G for the gate
*Proof of Q.* Real c: u=P(c)g∼N(0,Σ(c)), Σ=PPᵀ invertible, so F(c,y)=∫Ψ(y,u)N(u;0,Σ(c))du. Σ(c)=P(c)P(c)ᵀ (plain transpose) is holomorphic, real symmetric
≻0 on the reals near c₀, with R₀=Σ(c₀)≽ρ₀I. Choose R′ with ‖Σ(c)−R₀‖≤ε:=ρ₀/4 on Δ(c₀,R′) (continuity of Σ): then R:=ReΣ≽(3/4)ρ₀I, ‖ImΣ‖≤ε, so
−tR⪯ImΣ⪯tR with t=4ε/(3ρ₀)=1/3, 1+t²≤5/4, and ‖R‖≤‖R₀‖+ε. Lemma 1.4: N(u;0,Σ(c)) is holomorphic in c (composition of holomorphic maps) and
|N(u;0,Σ(c))|≤(5/4)^{q/2}N(u;0,(5/4)R). Hence for c∈Δ(c₀,R′)
 |Ψ(y,u)N(u;0,Σ(c))| ≤ C(1+|y|)^k(1+|u|)^k(5/4)^{q/2}N(u;0,(5/4)R) ≤ C(1+|y|)^k·g_k(u),
with g_k(u)=(1+|u|)^k(5/4)^{q/2} sup_{R}N(u;0,(5/4)R) integrable: N(u;0,(5/4)R)≤(2π)^{-q/2}det((5/4)R)^{-1/2}e^{-|u|²/(2·(5/4)‖R‖)}, uniform in c. Lemma P (Ψ(y,·)
Borel, holomorphy of the density in c, domination) gives holomorphy of F(·,y) with the stated bound. For Ψ holomorphic in c with |Ψ|≤C(1+|y|)^k(1+|u|)^k use the
same domination. For real c the integral is the expectation (change of variables), so F restricted to reals is the original F. ∎

*Proof of Theorem G(i).* Fix c₀, λ₀=λ(c₀), r₀=r(c₀)≠0. For c near c₀ set
 p₁(c)=(λr/(λ₀r₀))^{1/2} (principal root, →1), p₂(c)=λ/(λ₀p₁), P=diag(p₁,p₂)
(holomorphic since λr/(λ₀r₀) is near 1 and p₁≠0; p_i>0 for real c near c₀). With u=Pg:
 λ₀(u₁u₂ + r₀S u₁²) = λ₀p₁p₂ bζ + λ₀r₀p₁² S b² = λ bζ + λ r S b².
So V−a=−λM b(ζ+rSb)=Q-form in u with the **c-free** coefficients λ₀,r₀: V=a−λ₀M(a)(u₁u₂+r₀S(a)u₁²)=:a+uᵀQ⁰(a)u, Q⁰=−λ₀M[[r₀S,½],[½,0]].
‖Q⁰(a)‖≤C(1+|a|)^{k₀}. The weight T(c;b,ζ)=T(c;u₁/p₁,u₂/p₂) is a polynomial in u with coefficients holomorphic in c. Therefore
 E[g(y)TΦ(V,y)|y]=∫Ψ(c,y,u)N(u;0,Σ(c))du, Ψ=T(c;u₁/p₁,u₂/p₂)Φ(a(y)+uᵀQ⁰(a)u, y),
|Ψ|≤C(1+|y|)^{k}(1+|u|)^{k′}. Theorem Q gives F holomorphic with |F|≤C′(1+|y|)^{k}, c-uniformly. The outer integral E_y[g(y)F(c,y)] is holomorphic by
Cor A′/Lemma A (H(c,y)=g(y)F(c,y) holomorphic in c, polynomially bounded). ∎
(The hypothesis r₀≠0 enters exactly in p₁: for r₀=0 the second coefficient cannot be normalised, and indeed λr/(λ₀r₀) is undefined.)

*Several arguments / joint reads sharing (b,ζ):* V_s−a_s=−λ_sM(a)b(ζ+rSb)· requires λ_s(c)/λ_s(c₀)=p₁p₂ common to all s: ratio condition of G2.

### 3.2 Verification of the lead's computation (Prop L)
*(a) Law of X.* Given a (M=M(a), S=S(a) real), U=b²∼χ²₁, N′=sgn(b)ζ∼N(0,1) independent of (|b|,sgn b): P(N′∈·|b)=N(0,1) because ζ⊥b. X=−λM√U·N′−λrMS·U, so
X|U∼N(μU,σ²U), σ=λM, μ=−λrMS. Density: f(x)=∫N(x;μu,σ²u)(2πu)^{-1/2}e^{-u/2}du=(2π|σ|)^{-1}e^{μx/σ²}∫₀^∞u^{-1}exp(−x²/(2σ²u)−(μ²+σ²)u/(2σ²))du.
With ∫₀^∞u^{-1}e^{−A/u−Bu}du=2K₀(2√(AB)) (K₀(t):=∫₀^∞e^{−t cosh s}ds; the integral equals 2K₀ by u=e^{s}·√(A/B): ∫_{-∞}^{∞}exp(−2√(AB)cosh s)ds ✓) we get
 f(x)=(1/(π|σ|))e^{μx/σ²}K₀(|x|√(μ²+σ²)/σ²). ✓ lead's formula. In (λ,r): μ/σ²=−rS/(λM), √(μ²+σ²)/σ²=√(1+z²)/|λM|·(sgn), z=rS. ✓
*(b) Normalisation (repair 1).* The sign of w=1/(λM) varies with a. Put ε=sgn(λ₀M(a)), w̃=1/(λ|M|)·sgn λ₀ (holomorphic, =|w| on reals), z̃=ε rS(a)=r·s, s real c-free.
Then f(x)=(w̃/π)e^{−z̃w̃x}K₀(w̃√(1+z̃²)|x|) (the reflection x→−x absorbs ε).
*(c) Sector (repair 2: r₀≠0 is needed).* On a small Δ, |arg r|≤θ_r, |arg(sgnλ₀/λ)|≤θ_λ, θ:=θ_r+θ_λ<π/2 and 2θ_r<π/2 (the latter gives Re(1+z̃²)≥1). z̃=rs: arg z̃∈[−θ_r,θ_r]∪[π−θ_r,π+θ_r] for all real s —
only because r₀≠0 real. (For r₀=0 arg r is arbitrary and z̃=±i, a branch point of √(1+z̃²), is reached at |s|=1/|r|.) 1+z̃² lies in the cone spanned by 1 and z̃²
(arg ≤2θ_r), Re(1+z̃²)≥1, so √(1+z̃²) (principal) is holomorphic with |arg|≤θ_r and |√|≥1.
*(d) K0 modulus.* K₀(ζ)=∫₀^∞e^{−ζcosh s}ds for Re ζ>0 ⇒ |K₀(ζ)|≤K₀(Re ζ). Also K₀(t)≤5(1+|ln t|)e^{−t}, t>0: for t≥1, cosh s−1≥s²/2 gives K₀≤e^{−t}√(π/2t)≤1.3e^{−t};
for t<1, cosh s≥e^s/2 gives K₀(t)≤∫_{t/2}^∞e^{−v}dv/v ≤ ln(2/t)+e^{−1}≤(1.1+|ln t|)·e·e^{−t}.
*(e) Rates.* ζ:=w̃√(1+z̃²)|x| has Re ζ=ρ|x|, ρ=Re(w̃√(1+z̃²))≥|w̃|cosθ. |e^{−z̃w̃x}|=e^{−Re(z̃w̃)x}. Heavy side (x with −Re(z̃w̃)x>0): total exponent
−|x|Re(w̃(√(1+z̃²)−z̃))=−|x|Re(w̃/(√(1+z̃²)+z̃)); for Re z̃≥0 the sum has arg in [−θ_r,θ_r] and modulus ≤1+2|z̃|, so the rate is ≥L:=|w̃|cosθ/(1+2|z̃|)
(Re z̃<0: use x→−x, z̃→−z̃, f(x;z̃)=f(−x;−z̃)). Light side: rate Re(w̃(√+z̃))≥|w̃|cosθ≥L. (No second-order loss: both factors are real parts of linear forms
in x — the loss feared in the brief occurs only when |∫u^{-1}e^{−A/u−Bu}du| is bounded by the integral of moduli; using K₀ directly avoids it.)
*(f) Bound.* ∫|Φ(a+x)||f(x)|dx ≤ C(1+|a|)^q(|w̃|/π)·2∫(1+|x|)^q·5(1+|ln(ρ|x|)|)e^{−L|x|}dx; |ln(ρ|x|)|≤|ln(L|x|)|+ln(ρ/L), ρ/L≤(1+|z̃|)(1+2|z̃|)/cos²θ.
Substituting v=L|x|: ≤C′(1+|a|)^q(|w̃|/L)(1+ln(ρ/L))·L^{−q}∫(1+v)^q(1+|ln v|)e^{−v}dv. |w̃|/L=(1+2|z̃|)/cosθ, L^{−1}=(1+2|z̃|)/(|w̃|cosθ)≤(1+2|r||S|)|M|/(|ω|cosθ).
All polynomial in a; **uniform as M(a)→0** (w̃→∞ cancels) and as |S|→∞. The log singularity at x=0 is integrable and dominated by a c-uniform function (replace ρ,L by their
inf/sup over the polydisc). Holomorphy in (λ,r): K₀ holomorphic on Re>0, √ holomorphic, e^{…} entire, Lemma P. ∎ So the lead's claim holds for weight 1 and
any Borel Φ; it proves Theorem G(i) for T≡1 independently, with the same hypothesis r₀λ₀≠0. For weights Theorem Q is simpler (no Bessel families, no Cameron–Martin tilts: the weight is a polynomial in u).
(Consistency: p₁⁻²,p₂⁻² of §3.1 are the rates 2α⁻¹… of the gamma-difference representation X=α₊G₁−α₋G₂ with α₊α₋=−λ²M²/4.)

### 3.3 Theorem G(ii), fresh noise (Thm A*)
Chain: y; block X_g=P(c)N_g (D=P(c), m=0, (C1) ok since P(c₀) invertible); block X_V=V with D_V=π(c) (π(c₀)≠0) and
m_V(c,y,x_g)=A(c)a(y)+x_gᵀQ⁰(y)x_g. (C2h): m_V is affine in A(c), holomorphic. The c₀-part m_V(c₀,·) has product growth, allowed by Thm A* (no growth condition on m_j(c₀,·)).
Shift envelope M_V=sup_c|A(c)−A(c₀)||a(y)|≤C|a|: linear. (E): E_ρ̃[G exp(τΣM_j²)]<∞ for small τ because under the dominating chain ρ̃ (built from m(c₀,·) and √3D) the
y-block has Gaussian tails (Cor A) and the remaining factors G(x)=sup_c|g(y)T(c;P⁻¹x_g)Φ(v)| are polynomial in (y,x_g,v) times |Φ| of polynomial growth; moments are finite. Thm A*: holomorphic. ∎
(Without noise, π≡0, A≡1: case (i). With π≡0, A≢1: A(c)a is in a non-polynomial position with a non-linear shift: not covered; this is the O1 pattern.)

### 3.4 Lemma S
ΣQ₀x=ex, x∈ℂ^q∖0 ⇒ Q₀x=eΘx ⇒ x*Q₀x=e·x*Θx. x*Q₀x=:n∈ℝ (Q₀ real symmetric), x*Θx=A+iB with A=x*Θ_rx≥λ_min(Θ_r)|x|², B=x*Θ_ix real, |B|≤‖Θ_i‖|x|².
n=0⇒e=0. Else e=n(A−iB)/(A²+B²), |Im e|/|Re e|=|B|/A≤τ. ∎
(Use: for Σ=I+E, ‖E‖≤δ small, Θ=Σ⁻¹ has Θ_r≽(1−2δ), ‖Θ_i‖≤2δ: τ=O(δ) uniformly in Q₀ and thus in y. This is the "zeros of det(I−2itΣQ) stay
in phase-controlled sectors" condition from the brief: it holds for covariance-type (congruence) perturbations, with no condition on Q₀(y). It also gives
|1−2ite|²=1+4t Im e+4t²|e|²≥(Re e)²/|e|²·… ≥(1+τ²)^{-1} for all real t (minimise the quadratic in t), so the characteristic function det(I−2itΣQ₀)^{-1/2} is bounded by 1+τ²-powers.
Not needed for the proofs above, which use Lemma 1.4 directly.)

### 3.5 Lemma A♮ (packaging) and the carrier V
*Proof of A♮ (vacuous: the hypothesis is the content).* ρ_c=Πp_j is holomorphic in c for each x, |Hρ_c|≤C(1+|x|)^kΠB_j(x_{<j})q_j=:g(x)∈L¹ by hypothesis; Lemma P. For real c ρ_c is a probability density by assumption. ∎
*Application.* With fresh noise π(c₀)≠0 the conditional density of V given (y) is p_c(v|y)=∫N(v;A(c)a+uᵀQ⁰(y)u,π(c)²)N(u;0,Σ(c))du. Lemma D (W1 §3.1) on the
v-factor (complex shift (A−A₀)a, complex scale π) and Lemma 1.4 on the u-factor give |p_c(v|y)|≤C exp(Λ′|A−A₀|²|a|²)q(v|y) (Λ′=π₀⁻² up to constants), q(v|y)=∫N(v;A₀a+uᵀQ⁰u,3π₀²)N(u;0,(5/4)R)du a c-free probability density
in v, B(y)=Ce^{τ′a²}. So V is a legitimate carrier in the sense of A♮ although its conditional law is not Gaussian: that is the form in which "a^(1) becomes a carrier" (target 4).
What A♮ does *not* give is independence of the hidden g from V: given V, g is non-Gaussian (see §6.1).

### 3.6 Theorem G2 and G3 (batch)
*G2.* Write b_u=(L(c)β)_u, d_u=(p(c)ξ)_u, so b_ud_u=βᵀL(c)ᵀe_ue_uᵀp(c)ξ=:βᵀB_u(c)ξ with B_u(c)=L(c)ᵀe_ue_uᵀp(c). V_r−a_r=−Σ_uK_{ru}(c)M(a_u)βᵀB_u(c)ξ
=−Σ_uK_{ru}(c₀)M(a_u)θ_u(c)βᵀB_u(c)ξ. Since θ_u sits between L(c)ᵀe_u and e_uᵀp(c), take
P_βᵀ:=L(c)ᵀΘ(c)(L(c₀)ᵀ)^{-1} (Θ=diag(θ_u)), P_ζ:=p(c₀)^{-1}p(c). Then
P_βᵀ[L(c₀)ᵀe_ue_uᵀp(c₀)]P_ζ=L(c)ᵀΘe_ue_uᵀp(c)=θ_uB_u(c). With B_u⁰:=B_u(c₀): θ_uB_u(c)=P_βᵀB_u⁰P_ζ, hence
V_r−a_r=−Σ_uK_{ru}(c₀)M(a_u)(P_ββ)ᵀB_u⁰(P_ζξ): in the variables u=(P_ββ,P_ζξ) the form is c-free, i.e. Q_r(c,y)=PᵀQ_r(c₀,y)P with P=diag(P_β,P_ζ), for all r,y.
P(c₀)=I (θ_u(c₀)=1), invertible near c₀. Theorem Q with Ψ=Φ((a_r+uᵀQ_r⁰u)_r,y) of polynomial growth; weights are polynomials in (β,ξ)=P⁻¹u. ∎
*Necessity of the rule.* If the congruence holds for all y with M(a_u) free positive numbers, testing y with a single M(a_u)≠0 gives P_βᵀB_u⁰P_ζK_{ru}(c₀)=K_{ru}(c)B_u(c)
for every r; for u fixed this forces K_{ru}(c)/K_{ru}(c₀) independent of r (B_u(c) has nonzero entries). Hence (CS) is exactly the solvability of the rule.
For symmetric K on R=U, K=K(c₀)Θ ⇒ K(c₀)Θ=ΘK(c₀) ⇒ Θ constant on connected components of the graph of K(c₀)≠0: K∝K₀ per block, or K diagonal (then Θ free).
Examples: first block after the embedding with distinct tokens (y₀ orthogonal) K=I·κ(c): covered. Deeper blocks: K_{ru}(c)=⟨y₀^r,y₀^u⟩ varies non-proportionally: not covered.
*G3.* Add the quadratic part: Q_γ,r(c,y)=−βᵀL(c)ᵀD_r^{KM}(c)Γ(c)D^SL(c)β, D_r^{KM}=diag(K_{ru}(c)M(a_u)). Insert K_{ru}=K_{ru}(c₀)θ_u: =−βᵀL(c)ᵀD_r⁰Θ Γ(c)D^SL(c)β.
The bilinear part is realised by P_βᵀ=L(c)ᵀdiag(s)(L(c₀)ᵀ)^{-1}, P_ζ=p(c₀)⁻¹diag(s′)p(c) for any split θ_u=s_us′_u (the split is the free datum). The quadratic part then requires
diag(s)D_r⁰Γ(c₀)D^Sdiag(s)=D_r⁰ΘΓ(c)D^S for all diagonal D_r⁰,D^S (M, S arbitrary), i.e. s_us_{u′}Γ_{uu′}(c₀)=θ_uΓ_{uu′}(c): (G-Γ). Sufficiency: Theorem Q. Necessity of (G-Γ) for the rule: the diagonal
D's range over a spanning family. B=1: s²γ₀=θγ. B=2, Γ with all four entries ≠0 at c₀: unknowns s₁,s₂ (θ₁,θ₂ given), four equations; consistency requires e.g. θ₁Γ₁₂(c)/Γ₁₂(c₀)·θ₂Γ₂₁(c)/Γ₂₁(c₀)=θ₁Γ₁₁/Γ₁₁⁰·θ₂Γ₂₂/Γ₂₂⁰ …
generically false for Gram-type Γ(c): **precise obstruction**, B(B+1)/2 or B² equations versus B unknowns. ∎

### 3.7 Reads outside the batch (G4)
For r∉U the argument is V_r=a_r−Σ_uK_{ru}(c)M(a_u)b_ud_u. Joint reads (V_r)_{r∈R} satisfy the rule iff (CS) holds for the rows r∈R. Alternative when (CS) fails for r∉U: Schur-complement
absorption V_r=K_{rU}K_{UU}^{-1}(V_U−…)+ν_rξ′_r, where a_r−K_{rU}K_{UU}^{-1}a_U=ν_rξ′_r is a fresh coordinate (ν_r²=σ²(K_{rr}−K_{rU}K_{UU}^{-1}K_{Ur})≠0). But V_r=θ_r(c)V_u+ν_rξ′ puts the analytic
coefficient θ_r(c) in front of the superlinear CF variable V_u (shift envelope |θ_r−θ_r(c₀)||V_u|, E exp(τV_u²)=∞): the same obstruction in different clothes (E-G4). Hence reads outside the batch are covered iff (CS); a_r may not
occur elsewhere in a non-polynomial position unless it is absorbed in the same chain.

### 3.8 Proposition N (gains)
Pre-norm block: y₀=ĝ⊙x̂ (gain ĝ, normalised stream x̂), only linear maps W act on y₀. SGD: Δĝ_i=−ηΣ_u g̃_i^ux̂_i^u (g̃ the backward coordinate at y₀; Hadamard product of a backward and a forward coordinate).
(1) Forward at θ₁: y₀^(1)=ĝ^(1)⊙x̂^(1). For each W multiplying y₀ the TP rule gives Z^{Wy₀^(1)}=Ẑ^{Wy₀^(1)}+Ż^{Wy₀^(1)}; Ẑ is a Gaussian coordinate with covariance entries σ_W²E[Z^{y₀^(1)}Z^{y}], i.e.
moments of a *polynomial* of program variables (the Hadamard product is never an argument of a non-polynomial map; the map is linear in it): analytic scalars by Lemma A (CF×CH_poly rule). Its pivot is a new carrier. (2) Ż=Σ_yγ_{y₀^(1),y}Z^y over the
y that Wᵀ multiplied before: for W_g it is δa=d⊙b⊙M(a), for W_u it is δb=d⊙S(a), for W_d it is g. So the a-argument receives (−ηκ̃+γ̃(c))·δa_i=:−λ_eff(c)M b d_i — same c-free factor, analytic coefficient changed
(γ̃ is a Gram/regression moment). Theorem G applies with λ_eff, provided λ_eff(c₀)≠0 (removal). (3) Backward at θ₁: backward vectors through the norm are ĝ^(1)⊙(…) and contain Δĝ-products, but they are read only by linear maps Wᵀ (Gaussian + Ż over forward vectors multiplied before: h,
y₀,…) and enter non-polynomial positions only through M(a^(1)) and S(a^(1)) of the already treated argument. (4) Therefore there is no product-growth shift generated by the gains themselves, forward or backward, at θ₁; at θ₂ they enter through the same
directions and the obstruction is that of §6.1, not an extra one. (5) The attention scores' backward vectors (W_q,W_k) have their own structure; they are W3's domain (not re-examined). ∎

### 3.9 Proposition Ad (Adam / sign / Lion)
Row variables of W_g's gradient are r=(a,b,d,…); G=χ·δa(r)y₀(s) (B=1), δa=M b d. In the rescaled variables of §3.1, δa=ν̃(c)·M(a)(u₁u₂+r₀S u₁²)=ν̃(c)u⁰ with ν̃=pλ₀/λ=λ₀/κ̃ analytic, u⁰ c-free (uses
γp₂/(pp₁)=rp₂/p₁=r₀ from p₁p₂=λ/λ₀, p₁²=λr/(λ₀r₀)). Kernels Q: sign/Q₀ (c-free); Q_ε̃(G)=G/(|G|+ε̃σ_G) with σ_G>0 analytic equals sgn(u⁰)·x/(x+ε̃), x=κ_ν(c)|u⁰|, κ_ν:=ν̃/σ_G analytic: rational in κ_ν with
denominator of positive real part near c₀ (|x/(x+ε̃)|≤1/cos(arg) bounded): bounded and holomorphic in c for each (a,u). Hence β(c;a,u)=−ηE_s[Q(G)y₀(s)] is bounded, holomorphic in c, with c-free sign pattern.
With fresh noise (y₀ changed ⇒ pivot≠0): V is a carrier with mean m_V=A(c)a+uᵀQ⁰u+β(c;a,u)·: the c-dependent part A(c)a+β has |Im|≤C(1+|a|) ⇒ Thm A* (E) fine; arbitrary Borel Φ. Without fresh noise (y₀ unchanged, then no Ż term and
Q-form is absent unless it comes from B≥… ): V=a+β(c;a,u): Φ strip-analytic (|Φ(x+iτ)|≤C(1+|x|)^q, |τ|≤τ₀) ⇒ Ψ(c,y,u)=Φ(a+β(c;a,u)) holomorphic in c pointwise, bounded, Theorem Q (holomorphic Ψ) gives analyticity. For Borel Φ without noise:
E[Φ(a−η|β̄|sgn M(a)·σ̃)] has the moving discontinuity of ε(a)=sgn M(a) at a*: derivative contains Φ(a*∓δ(c)) — for Borel Φ not even differentiable: **expected to fail for Borel Φ (derivative heuristic, no Borel counterexample constructed); holds for strip-analytic Φ**. (relu: non-analytic only on the discrete set δ(c)∈{knot−a*}: a closed null removal.)
Caveat: kernels whose argument mixes two non-proportional c-scales (Adam history k≥2) are not covered (O1, W2 §1.3).

## 4. Model results

### E-G3 (non-analyticity at r=0 in a model)
Model: λ>0 fixed, a∼N(0,1), b,ζ∼N(0,1) iid, M≡1, S(a)=a, X=−λb(ζ+ra b), G(r):=E cos(a+X).
**Claim:** G∈C^∞(ℝ), G is not real-analytic at r=0.
*Proof.* Given a, U=b²∼χ²₁, N′=sgn(b)ζ: X|U∼N(μU,λ²U), μ=−λra. E[e^{iX}|U]=e^{iμU−λ²U/2}; E e^{−sU}=(1+2s)^{-1/2} (Re s>−½), s=λ²/2−iμ gives
E[e^{iX}|a]=(A+Bra)^{-1/2}, A=1+λ², B=2iλ (principal branch; |A+Bra|≥A for real r). So G(r)=Re E[e^{ia}(A+Bra)^{-1/2}]. ∂_r^j(A+Bra)^{-1/2}=(−½)(−3/2)…(−½−j+1)(Ba)^j(A+Bra)^{−½−j},
modulus ≤C_j|a|^jA^{−½−j}, Gaussian-integrable: differentiation under E is legitimate, G∈C^∞, and with c_j=G^{(j)}(0)/j!:
 c_j=binom(−½,j)A^{−½−j}Re[B^jE(a^je^{ia})]. Since E[e^{ita}]=e^{−t²/2}, E[a^je^{ia}]=(−i)^j∂_t^je^{−t²/2}|_{t=1}=i^jHe_j(1)e^{−½} (∂^je^{−t²/2}=(−1)^jHe_je^{−t²/2}) and B^ji^j=(−2λ)^j: 
 c_j=binom(−½,j)A^{−½}e^{−½}(−2λ/A)^jHe_j(1), He_j(1)=j![t^j]e^{t−t²/2}.
|binom(−½,j)|=C(2j,j)4^{-j}≥1/(2j+1). The entire function e^{t−t²/2} has order exactly 2 (≤2: Re(t−t²/2)≤|t|+|t|²/2; ≥2: value e^{r²/2} at t=ir). By the coefficient formula for the order
(textbook: ρ=limsup n ln n/ln(1/|a_n|), a_n=[t^n]), there are infinitely many n with |a_n|>n^{−2n/3}, hence |He_n(1)|=n!|a_n|≥e^{−n}n^{n/3}. Along these n, |c_n|^{1/n}→∞: the Taylor series at 0 has radius 0, so G is not
analytic at 0. ∎ (Textbook order formula quoted from memory — Boas, *Entire Functions* Thm 2.2.2 — marked unverified; the order claim itself is proved above.)
*Scope.* M≡1,S=id corresponds to a bilinear (identity-gate) layer followed by cos on the gate pre-activation: not an engine program. It shows the removal {r=0} is not an artefact of the method and that "r₀=0 with r≢0" must be
excluded in any statement quantified over Borel Φ and g. For SiLU the same mechanism acts at large a>0 (S≈a, M≈1 up to e^{−a}); the oscillatory moments E[e^{ia}(MS)^j…] cancel as He_j(1) does, so exponentially small corrections could
dominate: not proved. **OPEN for the real gate.** (Dichotomy compatible: the zero set of r(c)≢0 is closed null and goes into the good-set removal list, like pivots.)

### E-G4 (non-constant ratio between jointly read points: instance of W5 E2)
Data: Rule-G data with chain y trivial, a_s≡0, M≡1: V_u=−κ₀bζ, V_r=−κ(c)bζ+N_new (π=1), κ(c₀)=κ₀>0, κ analytic non-constant at c₀ (K_{ru}(c)/K_{uu}(c) ratio). Φ(V_u,V_r)=ψ(V_u/κ₀)·h(V_r) with
h,ψ the bounded C^∞ lacunary functions of W5 E2. Then E[Φ]=E[h(κ(c)W+N)ψ(κ₀^{-1}…)] is W5's I(κ) (up to the sign convention W→−W and rescaling of ψ's frequencies), not real-analytic at κ₀ (W5 §3.6, hand-checked there). So for general Borel Φ, (CS) cannot be dropped.
Caveat: h,ψ lacunary ⇒ not engine primitives; for SiLU-type Φ (strip-analytic) OPEN. W5 §4.1 gives the mechanism (Mehler/geometric coefficients conjectured).

## 5. Where the sufficient condition is sharp / structural condition for Lemma Q (target 2)

**5.1 What is proved.** The right structural condition is the *congruence form* (Theorem Q): all c-dependence of the quadratic and linear parts of the argument sits in a y-independent holomorphic invertible P(c), equivalently in the covariance of
the hidden coordinates, which then enters only through Lemma 1.4. Equivalent algebraic form for forms Q_s(c,y)=Σ_kτ_{sk}(c)m_{sk}(y)E_k with fixed symmetric E_k and *independent* c-free m_{sk} ("generic in y"): congruence by a
**diagonal** P=diag(π_i) iff (the E_k are monomials e_ie_jᵀ+e_je_iᵀ and) log(τ_{sk}(c)/τ_{sk}(c₀)) = log π_i+log π_j for the type (i,j)=k, the same π for all s. Solvable iff the vector of log-ratios lies in the span of the
characters ε_i+ε_j. Gate: types (1,1),(1,2): characters 2ε₁, ε₁+ε₂ independent ⇒ always solvable (λ,r free). Adding ζ² (type (2,2)): solvable iff τ₁τ₃/τ₂² is c-constant. For a first coefficient family with
zero patterns (as here: no ζ² term) P is forced diagonal.
**5.2 Lemma S** shows the eigenvalue/sector condition ("zeros of det(I−2iθΣQ) stay in phase-controlled sectors uniformly in y") holds for the covariance-type perturbation of any Q₀(y). It is the char-function twin of the rule.
**5.3 Weaker conditions fail (what is shown).** (a) *Hiddenness dropped:* REFUTED for Borel Φ (W5 E2). (b) *Non-constant ratio across jointly read arguments (a CS-failure):* REFUTED for Borel Φ (E-G4). (c) *r₀=0 (a coefficient allowed to vanish):* REFUTED in the model (E-G3).
(d) *One argument, three independent coefficients (non-congruent family):* Q=m(y)[[τ₁,τ₃],[τ₃,τ₂]], D=τ₁τ₂−τ₃²≢0. For c with Im D≠0 and y with m large the complexified Q has an eigenvalue m e₋, e₋≈D/(τ₁+τ₂), outside every
fixed sector; with e₋=iε/2: 1−2it·m e₋=1+tmε vanishes at a real t=−1/(mε): the continued "law" has a pole on the Fourier axis, so no tempered continuation exists, with radius →0 as m→∞ (not uniform in y). This kills the *method*;
whether the real function E[Φ(a+gᵀQg)] is non-analytic **OPEN** (same status as W5 V6).

## 6. Targets 4-6 summary and obstruction for θ₂

### 6.1 θ₂ (target 4)
Chain lemma A♮ is proved and gives V₁=a^(1) as a carrier (π₁(c₀)≠0). It does not remove the obstruction. a^(2)=V₁−λ₂M(V₁)𝒬₂, 𝒬₂=b^(1)d^(1), b^(1)=(1−ηκ_bγS²)b−ηκ_bpSζ, d^(1) a linear form in (b,ζ,fresh ζ₂,…) with analytic coefficients.
Ψ(y,u)=Φ(V₁(u),V₂(u)) is c-free in the rescaled variables u=Pg only if Q₂(c,y)=PᵀQ₂(c₀,y)P with the **same** P. Step 1 forces P (derivation: Q₁⁰ has free S-term, so PᵀE₁₁P∝E₁₁ ⇒ first row (p₁,0); PᵀσP∝σ ⇒ P lower-diagonal ⇒ P=diag(p₁,p₂) with
p₁,p₂ as in §3.1), up to one free scale p₃ for each fresh hidden coordinate. Q₂ has up to six independent monomial coefficients (b²,bζ,ζ²,bζ₂,ζζ₂,ζ₂²) times c-free functions of (a,V₁): six identities in c against one free scale p₃. Not satisfied generically.
Using V₁ as carrier and complexifying the second shift fails: shift λ₂M(V₁)𝒬₂ has product growth in the hidden coordinates, E exp(δ²𝒬₂²)=∞. **θ₂ OPEN** (exact obstruction = the identities above). Consistent with W5 §4.4 and R2-D §1.3 (moving direction O1).

### 6.2 Items 5, 6: see Proposition N and Proposition Ad; verdicts in the table.

## 7. What I could not do; most valuable next step
1. **r₀=0 for the real SiLU gate** (E-G3 is a model). A proof needs asymptotics of E[e^{ia}T(a)^j] with T=MS/(1+λ²M²)-type including the e^{−a} corrections; or avoidance: a statement "analytic on {r≠0}" (proved) plus {r=0} removal suffices for Theorem B, so the open question is only whether the removal can ever be dropped.
2. **B≥2 with non-column-scaled K and non-diagonal-congruent Γ** and **θ₂**: both need a genuinely new idea (the sector-continuation of a *non-congruent* family of quadratic chaos, or a counterexample with an engine Φ). E2-type lacunary Φ refutes only Borel Φ. The most valuable single step: decide for strip-analytic (SiLU) Φ whether E[ψ₁(V)ψ₂(θV+νξ)], V=bζ, is analytic in θ (W5 §4.1 Mehler question): it decides whether (CS) is needed for the release model.
3. T4-style polynomial weights with Φ strip-analytic were not separately needed (Theorem Q covers weights).
4. Constants in Lemma 1.4 and Lemma D are quoted from the round-1 files (T3, W1), not re-derived here; the Lean statement should import them as given lemmas.
5. Attention (W_q,W_k backward vectors) not examined for product-growth Ż terms.

## 8. Round-2b: joint reads (P≥2, tilt γ≠0)

Verdicts. **J1** REFUTED: V=bζ, ψ₁,ψ₂ bounded, analytic on a strip of ANY width (even entire of order 2): E[ψ₁(V)ψ₂(θV+νξ)] non-analytic at θ₀≠0. **J3** REFUTED (rigorous, model gate M≡1,S=id, any r≠0): two single-frequency trigonometric reads with non-constant ratio are non-analytic; so band-limited Φ does not help when γ≠0. **J2** PROVED only for γ≡0 with M bounded and the second read of exponential type (SiLU is not). Contour-shift route: cannot work in the stated class. SiLU itself (meromorphic): OPEN, Mehler-type evidence for analyticity, no proof. Net: joint reads at P≥2 with γ≠0 are covered only by (CS)+(G-Γ) (Rule G); otherwise UNDETERMINED.

### 8.1 Which scalars are joint reads
At θ₁ the stage integrals E[S(V_r)S(V_{r′})], E[M(V_r)·…], the covariance of Ẑ^{W_dh_r},Ẑ^{W_dh_{r′}} contain two non-polynomial arguments V_r=a_r−Σ_uK_{ru}(c)M(a_u)b_ud_u sharing the hidden pair of every training position u. Rescaling u=Pg moves c onto the covariance only if all K_{ru}(c)/K_{ru}(c₀) coincide (CS); the second read is then c-dependent through θ=K_{r′u}/K_{ru}.

### 8.2 J1 (answers my own next step, strip class)
**Statement.** Fix κ₀>0, Y>0. h(x)=Σ_{n≥1}c_ncos(2ⁿx), ψ(w)=Σa_ncos(2ⁿκ₀w) with c_n=a_n=e^{−Y2ⁿ} (analytic and bounded on a closed strip, width Y/κ₀≥π for Y large; times n^{-2} for boundedness up to the boundary), or c_n=a_n=e^{−4ⁿ} (entire). Then I(κ)=E[h(κW+N)ψ(W)], W=Y₁Y₂, N fresh (this is E[ψ₁(V)ψ₂(θV+νξ)], V=W, ν=1, ψ₁=ψ, ψ₂=h), is C^∞ and not real-analytic at κ₀.
**Proof.** W5 §3.6 verbatim; weights enter in exactly two places. (1) R holomorphic on D: needs only |T_{nm}|≤(2/κ₀)c_na_m and Σ_nc_n·Σ_ma_m<∞ ✓. (2) S=½Σc_na_ne^{−s_n²/2}F(s_n(κ−κ₀)), s_n=2ⁿ: even Taylor coefficients ½f_{2j}Σ_nc_na_ne^{−s_n²/2}s_n^{2j}, one sign, |f_{2j}|≥1/(2j) (W5). Choose n with s_n²∈[2j,8j): c_na_n≥e^{−2Y√(8j)} (strip) or e^{−16j} (entire), so |coef_{2j}|≥(1/8j)(1/4j)e^{−2Y√(8j)−4j}(2j)^j (resp. e^{−20j}(2j)^j) and |coef_{2j}|^{1/2j}→∞ ✓. ∎
So (i) strip-analyticity of any width, (ii) even entire order-2 growth, are insufficient for joint reads with non-constant ratio, even without a (γ=0, M≡1). W5 §4.1's question is answered negatively for this class; it remains open for the specific SiLU.

### 8.3 J3 (the gate itself, tilt r≠0: rigorous model)
**Model.** λ>0, r≠0, a,a′ iid N(0,1) independent of (b,ζ) iid N(0,1), X=−λb(ζ+rab) (M≡1, S=id), V_u=a+X, V_r=a′+θX, θ(c) analytic, θ(c₀)=θ₀>0. Φ(v₁,v₂)=cos(Ωv₁)cos(ωv₂), Ω=ωθ₀>0. **Claim:** F(θ)=E Φ is C^∞ but **not real-analytic at θ₀**.
**Proof.** (1) E_{a′}cos(ωa′+β)=e^{−ω²/2}cosβ, and cosA cosB=½[cos(A+B)+cos(A−B)], so F(θ)=½e^{−ω²/2}[G(Ω+ωθ)+G(Ω−ωθ)], G(t):=E cos(Ωa+tX).
(2) Given a: X|U∼N(μU,λ²U), μ=−λra, U=b²∼χ²₁ (§3.2), so E[e^{itX}|a]=D^{−1/2}, D=1+λ²t²+2iλrta, Re D=1+λ²t²>0. With D^{−1/2}=π^{−1/2}∫₀^∞s^{−1/2}e^{−sD}ds and Tonelli (|integrand|≤s^{−1/2}e^{−s}e^{−a²/2}), E_a e^{iΩa−2iλrtsa}=e^{−(Ω−2λrts)²/2}:
 G(t)=e^{−Ω²/2}π^{−1/2}∫₀^∞s^{−1/2}exp(−sD₀(t)−2λ²r²t²s²)ds, D₀(t)=1+λ²t²−2λrΩt. (E)
(3) Analytic for t near any t₁≠0: for complex t with |arg t₁… |, Re t²>0, |exp(…)|≤exp(s C−2λ²r²Re(t²)s²) integrable ⇒ Lemma P. So G(Ω+ωθ) is analytic at θ₀ (t₁=2Ω≠0).
(4) At t=0: with φ(t)=2λ²r²t²/D₀(t)² and g(z):=π^{−1/2}∫₀^∞s^{−1/2}e^{−s−zs²}ds (z≥0), substituting s→s/D₀ (D₀>0 near 0) gives G(t)=e^{−Ω²/2}D₀(t)^{−1/2}g(φ(t)). g∈C^∞[0,∞), g^{(m)}(0)=(−1)^mπ^{−1/2}Γ(2m+½) (differentiation under the integral, dominated by s^{2m−1/2}e^{−s}). If G were analytic at 0 then g(φ(t)) is analytic at 0; w(t):=√2λr t/D₀(t) is an analytic local coordinate with w²=φ, so z↦g(z) would satisfy: w↦g(w²) analytic and even near 0, hence g(z)=Σb_mz^m with positive radius, b_m=g^{(m)}(0)/m!=(−1)^mΓ(2m+½)/(√π m!), but |b_m|^{1/m}→∞ (Γ(2m+½)/m!≥(2m)!/(2·m!·(2m)^{1/2})≥ (m!)·c^m). Contradiction. Hence G, and therefore θ↦G(Ω−ωθ), is not analytic at θ₀, while the other summand is. ∎
**Consequences.** (a) This is the analogue of E-G3 for two reads: no condition on r beyond r≠0 and Φ is band-limited, so exponential type does not rescue joint reads with tilt. (b) Mechanism: the unconditional law of X (a mixed in) has stretched-exponential tails e^{−c√|x|}: its characteristic function is not analytic at 0 (take Ω=0, θ₀: E cos(tX)=g-composition, same proof). (c) Model status: M≡1,S=id, not SiLU; for SiLU the same large-a mechanism exists (M→1,S≈a for a→∞) but trig Φ is not the engine's Φ.

### 8.4 J2 (what does hold: γ≡0)
**Statement.** r≡0 (γ=0), M bounded, V_u=a_u−λ(c)M(a_u)bζ, V_r=a_r−θ(c)λ(c)M(a_u)bζ+π(c)N (π(c₀)≠0; a_r,a_u chain carriers, a_r not used elsewhere), λ₀θ₀≠0, ψ₁,g Borel poly growth, ψ₂ entire with |ψ₂(x+iy)|≤C(1+|x|)^qe^{A|y|}. Then E[g(y)ψ₁(V_u)ψ₂(V_r)T] is analytic near c₀ for polynomial weights T (coefficients of poly growth in y).
**Proof.** u=(b,p₂ζ,πN), p₂=λ/λ₀, covariance Σ(c)=diag(1,p₂²,π²)→c-free X₀:=−λ₀M u₁u₂ for V_u. V_r=a_r+θ(c)X₀+u₃. Ψ(c,y,u)=T·ψ₁(a_u+X₀)ψ₂(a_r+θ(c)X₀+u₃) is holomorphic in c with |Ψ|≤C(1+|y|)^k(1+|u|)^kexp(AIm|θ|·1.1λ₀|u₁u₂|)≤C(1+|y|)^kexp(η|u|²) with η=A|Imθ|·0.55λ₀+… small near c₀. This is Gaussian-dominated by N(u;0,(5/4)R) for η<1/(4‖R‖): Theorem Q with the enlarged growth class (domination only needs ∫e^{η|u|²}N(u;0,(5/4)R)du<∞). Lemma P + Cor A′. ∎ **Why γ≠0 fails:** X₀ contains r₀S(a)u₁²: the exponent becomes η|S(a)||u₁|², uniformity in a is lost (flat region |S(a)|>1/η) — and J3 shows it is not an artefact. Not applicable to SiLU as second read (poles).

### 8.5 The contour-shift route in the strip class
For ψ strip-analytic, bounded on |Im|≤τ₀: shifting the second read by iτX (|X|=|λM b(ζ+rSb)|) stays in the strip iff |τ||X|<τ₀. With X given a conditionally N(μU,σ²U)-mixture the region |X|>τ₀/|τ| has probability e^{−c(a)τ₀/|τ|} and there the integrand ψ̃₂(θX)=E_ξψ₂(θX+νξ) (entire) grows like exp((|τX|−τ₀)²/2ν²) (Fourier: ψ̂ ~e^{−τ₀|ω|}, Gaussian damping e^{−ν²ω²/2}); this beats the tail e^{−c|X|} for every τ≠0. So the shift must grow with |b||S(a)| and no bound closes; J1 says no bound exists for the class. The route can only succeed with extra structure of ψ (Fourier transform meromorphic with controlled poles).

### 8.6 Strongest rule (Rule J) and what it gives for SwiGLU
**Rule J.** A joint argument (V_s)_{s≤S} sharing hidden g is admissible if (a) Rule G (common congruence class; the ratio condition (CS)+(G-Γ) is exactly its solvability), or (b) γ≡0 on the component, M bounded, one read Borel (any growth) and every other read entire of exponential type, with a fresh noise of nonzero scale in each other read (J2), or (c) all other reads are polynomial. For general Borel Φ (J1), for strip-analytic or entire Φ (J1), and for band-limited Φ with γ≢0 (J3) no further rule exists. Removal functions: those of Rule G plus π.
**Release model at θ₁, P≥2, B≥1, γ≠0:** the stage integrals with two gate reads are admissible only under (CS)+(G-Γ) (fails in all blocks after the first except diagonal-K, diagonal-Γ cases, e.g. first block with orthogonal token inputs and no attention coupling). Everywhere else they are UNDETERMINED: not proved analytic, not refuted for SiLU. The theory therefore cannot yet certify P≥2 SwiGLU at θ₁; Theorem B should report them as undetermined (Rule J not satisfied).
**Remaining question (SiLU).** Decide analyticity at θ₀≠0 of F(θ)=E[S(a+X)S(a′+θX)], or its SiLU′ analogue. Fourier: F=∬ψ̂(Ω)ψ̂(ω)e^{−ω²/2}Ĝ_{Ω,ω}(θ)dΩdω with each pair non-analytic at θ=Ω/ω by (E); evidence for analyticity is that the singular parts are Hermite-type polynomials of degree j weighted by e^{−Ω²/2}, and a smooth superposition over Ω against a Gaussian has Hermite coefficients of the smooth weight (decaying fast); obstacle: SiLU is not integrable (ψ̂ has a 1/ω² singularity at 0) and the weights ψ̂(Ω)ψ̂(ω) must be taken on the line Ω=θ₀ω. A proof or a SiLU-specific counterexample decides P≥2 SwiGLU.
