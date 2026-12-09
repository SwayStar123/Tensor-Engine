# Referee report on P450 / T3 (`T3.md`)

Independent scripts: `scripts/ref3/` (`tanh_jet.py`, `lb.py`, `Fcheck.py`,
`silu_jet.py`, `m2check.py`, `gamma.py`, `onset2.py`). Every number below was computed by me unless marked "author's".

## Verdict table (corrected)

| item | author | referee |
|---|---|---|
| 1a C^∞ in all constants incl. η = 0, jets = formal derivatives | PROVED | **OK** (two SHOULD-FIX scope notes) |
| 1b Thm 3.5 for smooth φ, every k | PROVED | **OK**. The "necessary" claim for coupled wd / β = 0 is true but only sketched; explicit example below |
| 1c non-analyticity at η = 0 (tanh) | REFUTED (rigorous) | **OK, confirmed independently**. No conflict with P2 |
| 1d analyticity on {η ≠ 0}, variance-form class | PROVED; general OPEN | **OK** |
| 2 m₂ identity, jet coefficient M, minimal-model genericity | PROVED | **OK** (SHOULD-FIX: σ_W² factor, wd remark) |
| 3 γ at init | PROVED, "exact dichotomy" | **MUST-FIX**: the error term in the μ = 0 case is false. γ = ½ still holds in probability. Deeper layers are conditional |
| 4 Θ(log n) onset, finitely closed programs | PROVED | **OK** (eigenvalue sign) |
| 5 row-sum θ; Perron root alone insufficient | PROVED / REFUTED | **OK**. A stronger, uniform-deficit counterexample and a sharper conjecture below |

---

## 1a: Lemma 1.A, Theorem 1.1

**OK: Lemma 1.A.** Checked line by line.
- X_s = √(1−s)X + √sX′ has covariance Σ + s(Σ′−Σ).
- Differentiation under E on [δ, 1−δ] is dominated by poly(|X|, |X′|).
- The Gaussian IBP E[X′_i g] = Σ_j Σ′_ij E[∂_j g] holds for singular Σ′ (write X′ = Σ′^{½}ξ′ and integrate by parts in ξ′; the two square-root factors recombine to Σ′). The chain-rule factor √s cancels the 1/(2√s), and likewise for X. This gives ½tr((Σ′−Σ)E∇²H(X_s)).
- The FTC step is valid: the function is continuous on [0,1] and differentiable inside, and its derivative extends continuously.
- Whitney-type C¹ on S₊ × Θ is all the chain rule needs, because Σ(c) stays in S₊. The induction on derivative order (∂²H, ∂_θH ∈ 𝓕) is correct.
- Ż coefficients E[∂_jF_x] are of Γ-type, so transposes are covered.
- No nonsingular Gram is needed: correct.

**OK: Theorem 1.1** given Lemma 1.A and closure of 𝓕 under Faà di Bruno.

**SHOULD-FIX (1a-i), Thm 1.1 statement.** "C^∞ in all constants" needs the init variances parametrised by σ (Σ ∝ σ² stays PSD), or one-sided at σ² = 0. With σ² as the coordinate, a neighbourhood of σ² = 0 leaves S₊ and Lemma 1.A does not apply. 𝒪 should say so.

**SHOULD-FIX (1a-ii), wording.**
- The growth exponent p_K in 𝓕 may depend on (α, β); say so.
- "SGD/Muon-type ‖A‖_F²" sits under (H-smooth)(iii), which is SGD only. Drop "Muon" or add the Muon reduction.
- "Polynomial growth *for convenience*" contradicts the next clause ("some growth bound is needed"). Mark it "*for convenience* in its polynomial form; some integrability is necessary (e^{z²})".

## 1b: Corollary 1.2

**OK** for vector–vector contractions and for SGD-type matrix–vector ρ̄. The first-order displacement is −tΩ_k(η̂∇L + λ̂θ₀), with the same Ω_k for every tensor. The numerator is tΩ_kN_Y + O(t²) and the squared norms are t²Ω_k²‖Y‖² + O(t³). These are C^∞ by Thm 1.1, so Ω_k cancels. The one-way jet certificate follows.

**SHOULD-FIX (1b-i): give the necessity example; the claim is true but only asserted.** The rules require an example. Use this one:
- **Setup.** Frozen features x (B = 1, test = train), readout v trained by heavy ball β with *decoupled* wd λ. Take S = Σ_i Δv_i x_i (the output change), so ρ = cos(Δv, x).
- **Limit.** Δv_{k−1} = −t(Ω_kη̂χ₀x + (k−1)λ̂v₀) + O(t²), with v₀ ⊥ x in the limit. Hence ρ̄_* = Ω_k|χ₀|‖x‖ / (Ω_k²χ₀²‖x‖² + (k−1)²λ̂²‖v₀‖²)^{½}.
- **Numbers.** At β = ½, λ̂ = η̂ = |χ₀| = ‖x‖ = ‖v₀‖ = 1: k = 2 gives 1/√2 = 0.7071; k = 3 (Ω₃ = 2.5) gives 2.5/√10.25 = 0.7809. So ρ̄_* depends on k.
- **Coupled control.** With coupled wd, ρ̄_* = |χ₀|‖x‖/(χ₀²‖x‖² + λ̂²‖v₀‖²)^{½} for every k.

So the hypothesis is necessary for the k-independence part of Thm 3.5, not for existence of the t → 0⁺ limit at each k. State it that way.

**SHOULD-FIX (1b-ii): wd on hidden matrices.**
- With wd, A = W_{k−1} − W₀ contains −tΩ_kλ̂W₀. This is not of the SGD form n⁻¹Σα c dᵀ that the ρ̄ formula assumes.
- At fixed λ: n·rms(λW₀) = λ√n → ∞, so ρ_k → 0 for every t, and "ρ̄ with T replaced by Y" is not the right limit.
- Fix: state the wd width scaling (λ ∝ n^{−½} for hidden matrices, so decay ≍ update, as the engine does). Then add the Θ(1) term λ̂²σ_W² (plus cross terms, which are TP scalars) to ‖A‖_F². The conclusion, including k-independence under coupling, survives.

## 1c: Proposition 1.3, non-analyticity at η = 0 (headline)

**Model check: OK.**
- U = u_i is the first-layer (vector) weight, which equals the preactivation since ξ = 1. V = v_i is the readout weight. They are iid N(0,1) and independent.
- One SGD step on u with lr ηn gives f₁ → F(ηy), F(a) = E[Vφ(U + aVφ′(U))].
- F is odd (V ↦ −V). F^{(m)}(0) = E[V^{m+1}]E[φ′^mφ^{(m)}(U)], and since (2j+1)!/(2j+1)!! = 2^j j!, c_j = E[φ′^{2j+1}φ^{(2j+1)}(U)]/(2^j j!). Correct.

**Independent recomputation: OK.** I used a different method: tanh^{(m)}(x) = (−1)^m m! Σ_{k≥0} 2Re(x − iπ(k+½))^{−(m+1)} (Mittag-Leffler pole sum, checked against `mpmath.diff` to 15 digits), followed by mpmath quadrature at 40 digits.
- c₀..c₄ = 0.464402902448, −0.240159645734, 0.319726749256, −0.652472034984, 1.78147013608.
- c₈ = 653.307418, c₁₄ = 1.44542189·10⁸. Extrapolating gives c₁₅ ≈ −1.483·10⁹, the author's value.
- |c_j|/(j!·0.6829^j) = 0.4644, 0.3517, 0.3428, 0.3415, 0.3413, 0.3415, …, 0.3451 (j = 12), 0.3456 (j = 14): flat.
- So |c_j| ≍ j!·κ^j with κ ≈ 0.683. The lower-bound constant κ = 8e²μ²e^{−2μ²−2πμ} = 0.6829 (μ = 0.2714) is essentially the true rate.
- The signs alternate exactly, (−1)^j, as the Fourier formula predicts.
- Cross-check of the Taylor formula itself (`Fcheck.py`): F(a) by 200² Gauss–Hermite at a = 0.05, 0.1, 0.2 agrees with partial sums with the residual pattern of an asymptotic series. At a = 0.1, the errors after 1..5 terms are 2.4e−4, 3.1e−6, 6.4e−8, 1.7e−9, 5.8e−11.

**"Positive, so no cancellation": valid.**
- c_j·2^j j! = (−1)^j A_j, with A_j = ½∫Ŵ_j(ω)ω^{2j+1}/sinh(πω/2)dω.
- Ŵ_j = (2π)⁻¹Ŝ_p ∗ e^{−ω²/2}, a convolution of two strictly positive functions. Ŝ_p(ω) = 2^{p−1}|Γ((p+iω)/2)|²/Γ(p) > 0. I checked it against direct quadrature at (p, ω) = (6, 1.7), (18, 5), (58, 20) to 15 digits.
- ω^{2j+1}/sinh is even and positive. So the integrand of A_j is pointwise positive and any window gives a lower bound.

**Chain of inequalities: OK.**
- Gamma product ≥ exp(−y²(x⁻² + x⁻¹)).
- ∫sech^p ≥ √(2π/p) ≥ 2e^{−½}p^{−½}.
- 1/sinh ≥ 2e^{−πω/2}, and ω^{2j+1} ≥ (μp)^{p/2}.
- Stirling both ways reproduces κ exactly.
- Numerically (`lb.py`), the explicit window bound is below the true A_j: A_j/LB = 16.9, 26.8, 35.9, 46.6 at j = 0, 4, 8, 14 (polynomial loss only).

**Conclusion.** f₁'s limit is C^∞ but not real-analytic in η at η = 0 for y ≠ 0. This is rigorous.

**Conflict with P2? None.** P2 (SGD with softmaxes, normalisers, CE) is stated for polynomial φ, with "smooth non-polynomial φ: OPEN" immediately after. In P2 every non-polynomial map acts on width-averaged *scalars*: softmax over fixed positions or over depth, θ^{−½} normalisers, CE ℓ′. Gaussian expectations of polynomials in Ẑ composed with analytic scalar maps stay analytic. The refutation needs a non-entire φ applied entrywise to a Gaussian whose variance moves with η. It also does not touch Thm 3.1.

**Consistency with 1d: yes.**
- F(a) = aG(a²), G(τ) = E[φ′(U)(P_{τφ′(U)²}φ′)(U)], with P the heat semigroup.
- G is holomorphic on Re τ > 0 (Thm 1.5, Lemma 1.4) and Gevrey-1 at the boundary point τ = 0.
- This is Kowalevski's heat-equation phenomenon (data with poles at ±iπ/2 give a divergent t-series). Analyticity on η ≠ 0 together with non-analyticity at 0 is consistent.

**SHOULD-FIX (1c-i), mechanism remark.**
- "P_τ analytic in τ at 0 iff φ is entire of order ≤ 2" should read "entire of order < 2, or order 2 of finite type". The radius is tied to the type.
- It is a pointwise-in-u heuristic: here τ = a²φ′(U)² varies with U. Label it heuristic.
- The GELU bound (Cramér) and the radius 1/sup GELU′ = 0.8858 are fine, including the Taylor remainder, by the same uniform bound.

**SiLU (author: numerical only).** I reproduced c₄ = −0.001578186105 with an independent pole-sum implementation (identical to the author's −0.0015781861). The author's j = 28, 32, 36 claims were not re-verified within my time budget: the run was too slow. The label "numerical only, not proved" is correct.

**Consequence statement: OK.** Jets are one-way certificates for non-entire φ. "Deciding k_S = ∞ by jets is unsound" should read "not known to be sound". No flat nonzero example is exhibited, only the possibility.

## 1d: Lemma 1.4, Theorem 1.5, Corollary 1.6

**OK: Lemma 1.4.**
- Re(R + iI)⁻¹ = (R + IR⁻¹I)⁻¹, via R^{−½}(1+iK)⁻¹R^{−½} with real part (1+K²)⁻¹ ⪰ (1+t²)⁻¹.
- |det Σ| = det R·Π|1+iκ_j| ≥ det R.
- The comparison N(x;b,C) ≤ κ^{d/2}N(x;b,κA) for A ⪯ C ⪯ κA is correct (C⁻¹ ⪰ (κA)⁻¹, det C ≥ det A).
- The branch of det^{−½} exists on the convex set {Re Σ ≻ 0}.

**OK: Theorem 1.5.** The sector condition propagates through Σ_jλ_kjQ_kj with Q ⪰ 0. Domination by a c-free chain is integrable because b, Q and T are polynomially bounded; this is needed and is listed. Morera then applies.

Instances (a) (Stein: F = aE[φ′(U)φ′(X₂)], X₂|U ~ N(U, a²φ′(U)²)) and (b) (T3.2 model after Stein in V) check out. Instance (c) is a loose sketch; label it so.

**OK: Corollary 1.6.** It is correctly scoped: PROVED only for the class, OPEN in general. The stated obstruction (several c-dependent slopes on one fresh Gaussian at B > 1 or step ≥ 2; non-Gaussian mean shifts) is the right one.

## 2: Mean-type sums at θ₂

**OK: Theorem 2.1.**
- W₂ = W₀ − η((1+β)g₀ + g₁) is right for heavy ball.
- E Ẑ = 0. W₀ᵀ has been applied only to dh_{0,u} and dh_{1,u} before x₂.
- E[Z^{dh₀}] = 0 because dh₀ is linear in the zero-mean independent readout, which suffices (L1 / L3.10).
- So only the l = 1 terms survive.

**SHOULD-FIX (2-i).**
- Yang's Ż carries σ_W²: Ż^{W₀x} = σ_W²Σ_y Z^y E[∂Z^x/∂Ẑ^{W₀ᵀy}]. Put σ_W² into β_u or say it is absorbed.
- "Weight decay multiplies β_u by (1−λη)²" is not right as stated. Decay also rescales W₁ᵀdh₁ and the K-terms (the l = 0 decay of W₀ enters h₂ as (1−λη)²W₀x₂, and W₁ = (1−λη)W₀ − …). Either derive it or drop it.

**OK: Corollary 2.2.** The jet bookkeeping is correct. In the minimal model ε = y(η̂_WqA₁ + η̂_vA₀), β̂ = 0 and K̊ = q, which reproduces M.

**OK: Theorem 2.3 and the sign claim.**
- D via Stein in V is correct.
- M = η̂_Wqy²(η̂_WqA₁ + η̂_vA₀) with A₁ = E[Gψ′²]/(2s²) = E[Gψ′ψ″] and A₀ = E[Gψ²]/(2s²) = E[ψψ′] (Stein).
- For ψ = xσ(x) with σ(x) + σ(−x) = 1 and σ increasing: ψ′(x) + ψ′(−x) = 1, so A₁ = E[G(ψ′−½)]/(2s²) > 0 because ψ′ ≥ σ ≥ ½ on x > 0. Also A₀ = E[G³(2σ−1)]/(4s²) > 0. Both hold for SiLU and GELU.
- Polynomial ψ = z + βz²: A₁ = 2β and A₀ = 3βs², so M = βqy²(2q + 3s²). This matches the sympy t²-coefficient, which I re-ran: the m₂ factorisation printed is exactly the stated one.
- The genericity argument holds: real-analytic on each sign component, with a ray of nonzero M inside each component; with η̂_v = 0, M = η̂_W²q²y²A₁ > 0 also for η_W < 0.
- Mixed parity is necessary, with valid involutions.

**Numerics re-run (independent code, `m2check.py`).**

| quantity | referee | author |
|---|---|---|
| A₁ | 0.1754227 (scipy quad; identical via the ψ′−½ form) | — |
| A₀ | 0.2787332 | — |
| M | 0.4541559 | 0.454 |
| m₂/t² at t = 0.1, 0.05, 0.025 | 0.42039, 0.43736, 0.44578 (→ M) | — |
| m₃/t² | 1.26389, 1.31279 (→ 3M = 1.362) | — |
| limit m₂ at t = 0.4 | 0.31615·0.16 = 0.05058 | 0.0506 |
| network m₂, n = 8000, 8 fresh seeds | 0.0476 ± 0.0126 sd (se 0.0044) | 0.0500 ± 0.0101 sd |
| network m₂, n = 2000, 12 seeds | 0.0509 ± 0.0222 sd | — |
| network m₁ | 0 within noise | — |

The network values are consistent with the limit 0.0506, but the check has about 8–10% precision. The author quotes sd, not se. Say so.

**Scope note (OK as written, keep it visible).** k_S = 3 is a theorem for the minimal model (frozen features, B = 1). For general networks the result is the identity plus the certificate M ≠ 0. Nonvanishing of M and genericity for SiLU/GELU in deep nets are not proved.

## 3: Growing P = n^c

**MUST-FIX (3-i): Prop 3.1, μ = 0 case.**
- **The claim.** "rms(h̄)² = σ²(V̄/P)(1 + O_P(n^{−½} + P^{−½}))" is false.
- **Why.** ‖x̄‖²/n = P⁻¹·(avg ‖x_u‖²/n) + P⁻²Σ_{u≠u′}x_uᵀx_{u′}/n. With d fixed, the feature covariance E_ξ x xᵀ has Θ(1) off-diagonal entries, so the off-diagonal sum has sd ≍ P⁻¹, the same order as the diagonal term. Example: ξ = ±1 with an odd net gives x̄ = (P⁻¹Σs_u)x(1), so P‖x̄‖²/n is ‖x(1)‖²/n times a χ²₁ variable.
- **Numerics** (`gamma.py`: first layer, d = 2, ν = N(0, I), tanh, no bias, so μ ≡ 0). P‖x̄‖²/(nV̄) over 20 seeds:
  - n = P = 1000: mean 0.87, sd 0.58, range 0.05–2.19.
  - n = P = 4000: mean 1.16, sd 1.20, range 0.03–4.68.
  - The relative fluctuation does not shrink.
- **Correct statement.** P·rms(h̄)²/σ² → Σ_k λ_kZ_k² in law (λ_k the eigenvalues of the kernel operator K on L²(ν); a degenerate U-statistic plus its diagonal). This limit is a.s. positive and tight, so **γ = ½ still holds in probability**. The verdict survives; the stated rate does not. The same correction applies to the weight-gradient "γ = ½ if it vanishes exactly" case.

**SHOULD-FIX (3-ii): table verdict.**
- "PROVED at init (exact dichotomy γ ∈ {½, 1})" holds for the first layer only. Deeper layers assume uniform kernel convergence.
- At deeper layers a third case exists: M = 0 in the limit with an O(n^{−½}) finite-n kernel drift, the author's own crossover γ_eff = max(½, 1 − 1/(2c)). There the dichotomy is not exact.
- Restate as "PROVED (layer 1, and deeper layers under assumed uniform kernel convergence, in the exact-symmetry or M > 0 cases)".

**Value-sum score term and trained programs:** correctly labelled sketch / heuristic / OPEN.

## 4: Θ(log n) onset

**OK** for finitely closed programs. The proof is the given finite-dimensional escape lemma plus r_n = r + O_P(n^{−½}), which gives an O_P(n^{−½}ln n) shift.

**SHOULD-FIX (4-i).** In the instance, the unstable eigenvalue is 1 − ηλ_max = −r < −1, not +r. State the proposition with a simple real eigenvalue of modulus r (the sign alternates and the conclusion is unchanged).

**SHOULD-FIX (4-ii).** Say plainly that the PROVED part adds only the random-K_n perturbation to the given finite-dimensional result. The network case (the actual question) is OPEN, and its obstruction (quantitative NETSOR⊤ with C^k n^{−½} error) is well stated.

## 5: θ > 1 components

**OK: Props 5.1 and 5.2.** Comparison arguments check out. With constant row sums, Π_jx_j^{A_ij} ≤ (max x)^θ and ≥ (min x)^θ.

**OK: Example 5.3.**
- x₁³ − x₂³ is conserved, and T/n → ∫₁^∞(u³−1)^{−2/3}du = (1/3)B(1/3, 1/3) = 1.766639 (mpmath).
- My ODE run gives T/n = 1.7366, 1.7636, 1.7663 at n = 10², 10³, 10⁴. The author reports 1.737, 1.764, 1.766.
- κ₁ = min((A−I)d) = min(3, 0) = 0 is correct.

**SHOULD-FIX (5-i): use a stronger counterexample.** The author's refutation uses a non-uniform deficit, where dependence on d is unsurprising. The Perron rule fails even at uniform deficit:
- **Example.** A = [[0,3],[1,0]] (Perron root √3) with x(0) = (n^{−2}, n^{−2}). The Perron rule predicts T ≍ n^{2(√3−1)} = n^{1.464}.
- **Numerics.** Computed: T/n = 2.1666, 2.2011, 2.2045, 2.2048 at n = 10²..10⁵; log–log slopes 1.007, 1.0007, 1.00007. So T = Θ(n¹).

**Conjecture to replace "tropical cascade".** It is consistent with every case above.
- **Formula.** T = Θ(n^{min_i d_i/α_i}), with α = (A−I)⁻¹1 > 0 the self-similar blow-up exponents (x_i ~ (T−t)^{−α_i}). The scaling x^λ_i(t) = λ^{α_i}x_i(λt) leaves ẋ_i = c_iΠ_jx_j^{A_ij} invariant iff (Aα)_i = α_i + 1.
- **Agreement with known cases.**
  - Constant row sums: α_i = 1/(θ−1), giving n^{(θ−1)d_min}, the *lower* bound of Prop 5.2.
  - Ex 5.3: α = (1, 1), giving n¹.
  - A = [[0,3],[1,0]]: α = (2, 1).
    - d = (2,2) predicts 1; measured 1.000.
    - d = (1,2) predicts 0.5; measured slopes 0.512, 0.504.
    - d = (2,1) predicts 1; measured 1.0008, 1.0001.
    - d = (1,3) predicts 0.5; measured 0.512, 0.504.
- **Open conditions.** Irreducibility and α > 0 are needed; this is unproved.

## Lean section and next results

OK. The jet-certificate recommendations agree with 1b/1c.

---

## Summary (10 lines)
1. 1a OK: Lemma 1.A (Price's rule on PSD segments, singular-covariance IBP, FTC at the endpoints) and Thm 1.1 are correct. SHOULD-FIX: parametrise variances by σ; minor wording.
2. 1b OK for SGD ± momentum; Ω_k cancels. "Coupled wd or β = 0" is necessary only for k-independence. Example: ρ̄_* = 0.7071 vs 0.7809 at k = 2, 3 (β = ½). Hidden-matrix wd needs its n^{−½} scaling stated.
3. 1c headline CONFIRMED independently with pole-sum derivatives and mpmath. c_j matches (0.4644, −0.2402, 0.3197, …) and |c_j|/(j!·0.6829^j) ≈ 0.34 stays flat to j = 14. The Fourier/Gamma positivity argument (Ŵ = positive ∗ positive) and the explicit window bound are valid (A_j/LB = 17–47).
4. No conflict with P2 (polynomial φ; non-polynomial maps only on scalars). Analyticity on η ≠ 0 with a Gevrey-1 divergent series at 0 is consistent (Kowalevski-type).
5. 1d OK: Lemma 1.4, Thm 1.5 and Cor 1.6 are correctly scoped. The "entire of order ≤ 2" mechanism needs "finite type" and a heuristic label.
6. T3.2 OK: m₂ identity, M formula and A₀, A₁ > 0 for SiLU/GELU verified. Re-run: M = 0.45416, limit 0.0506, n = 8000 net 0.0476 ± 0.0044 se. Missing σ_W² in β_u; the wd remark is wrong as stated.
7. T3.3 MUST-FIX: in the μ ≡ 0 case, rms(h̄)²·P/σ² has Θ(1) random fluctuations (sd/mean ≈ 0.7–1.0 at n = P = 1000, 4000), not 1 + o(1). The limit is Σλ_kZ_k². γ = ½ survives in probability.
8. T3.3 SHOULD-FIX: the "exact dichotomy" is proved for layer 1 only. Deeper layers are conditional, and accidental zeros give a third case.
9. T3.4 OK (the eigenvalue is −r; the general network case is correctly OPEN). T3.5 OK; Ex 5.3 confirmed, T/n → (1/3)B(1/3, 1/3) = 1.76664.
10. A stronger T3.5 counterexample at uniform deficit: A = [[0,3],[1,0]] gives T ≍ n¹, not n^{1.46}. Conjecture: T ≍ n^{min_i d_i/α_i} with α = (A−I)⁻¹1, matching all tested cases.
