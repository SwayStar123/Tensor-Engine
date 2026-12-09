# Referee report on P450 round 2 / D (`round2/D_analytic.md`)

Referee scripts: `scripts/round2/ref_d/` (`laplace_check.py`, `tanh_rate.py` → `tanh_rate.out`, `tanh_extrap.py`,
`silu_odd.py` → `silu_odd_a.out`, `silu_odd_b.out`, `silu_phase_fit.py`, `gelu_radius.py`, `silu_fourier.py`). Every
number below was computed by me unless marked "author's". I reran all four author scripts (`scripts/round2/d/`); their
outputs reproduce the numbers quoted in the answer.

## Verdict table (corrected)

| # | author | referee |
|---|---|---|
| 1 Thm D1 (class 𝒟) | PROVED; "all lrs jointly" | **OK for D1 itself.** **MUST-FIX:** the table's "all lrs jointly" is not proved; the B = 1 joint clause needs η_b = 0 or a single read point. **SHOULD-FIX:** losses and ρ̄ are functions of 𝒟 scalars, not 𝒟 scalars; name the CE-3a necessity example |
| 2a Prop D2.0 (Gevrey / DC route) | REFUTED | **OK.** SHOULD-FIX: one line extending the argument from G^{3/2} to every Denjoy–Carleman class |
| 2b Lemma D2.1, Thm D2 | PROVED | **OK, checked step by step; identity rerun (K = 1 and K = 2).** SHOULD-FIX: in the table, s = S_ev(t²) + tS_od(t²), not S(t²); the ℒ-algebra closure is needed for the "every scalar of §1.3" consequence; (T) for compositions needs a smaller ρ |
| 3a SiLU at η = 0 | OPEN (numerics) | **OK as OPEN.** Rate and phase confirmed independently, odd j included. The tanh "within 0.2 % of sharp" is numerical, not proved; label it so |
| 3b Prop D3, Prop D3′ (GELU) | PROVED | **OK.** SHOULD-FIX: "on all of 𝒟" should read "on 𝒟 along rays under (BS), (Y)" |
| 4 Thm D4, Cor D4.1 | PROVED (table) / "PROVED, given (CM1), (CM2), (S)" | **MUST-FIX: CONDITIONAL**, not PROVED. It rests on (CM1) and (CM2) quoted from memory, and the proof uses exactly the unverified features of (CM2): distinct pairs (r_i, s_i) and the unit form. Given (CM1)–(CM2) as quoted, the proof is correct. Cor D4.1 also rests on T1c Thm 3.3's GNA version, which was not re-refereed |
| 5 Prop D5.1 | PROVED (reduction) | **OK** with one hypothesis repair (SHOULD-FIX) |
| 5 "Prop D5.2" (table) | PROVED | **MUST-FIX: no such proposition exists in the text.** As phrased ("analytic plus exponentially flat terms") it is false: e^{−1/x}sin(1/x) is exponentially flat and has accumulating zeros. Delete it, or state it as the Hardy-field special case of D5.1 |
| 5 two-layer relu instance | PROVED | **OK** (by D1; KinksOK checked below) |

---

## 1. Theorem D1 and the two-layer instance

**OK: the definition of 𝒟 and the proof.**
- After w_k = λ_k(c)V_k, c enters only through Π_k N(w_k; 0, λ_k(c)²), the factors λ(c)^{−α} and p_l(c), and (in the
  Gaussian-Y case) N(y; m(c), Σ(c)).
- Domination: for |Λ − Λ₀| ≤ Λ₀/4, the Möbius image of the disc gives Re(1/Λ) ≥ 0.8/Λ₀ (stronger than the 1/(2Λ₀)
  claimed) and |Λ|^{−½} ≤ 1.155Λ₀^{−½}. So |N(w; 0, Λ)| ≤ 2√2·N(w; 0, 2Λ₀) holds.
- The product with Lemma G's Y-domination is integrable against polynomial growth of h(y, Σg_k(y)w_k)·|w|^α.
- The holomorphic branch of the density normaliser is sign(λ(c₀))/λ(c), well defined near c₀.
- No smoothness in (y, z) is used, so relu is covered.

**OK: the post-step formulas.** Re-derived:
- Δu_i·ξ + Δb_i = −v_iΣ_bχ_bφ′(h_ib)(η_uξ_b·ξ + η_b), with lr η_u·n under the 1/n readout;
- Δv_i = −η_vΣ_bχ_bφ(h_ib);
- χ_b → χ̊_b = ℓ′(0, y_b) deterministically, since f̊₀ = E[Vφ(h)] = 0.

So along a ray the slope vector over read points is t·ĝ(Y) with ĝ t-free, one fresh Gaussian V.

**KinksOK for the relu instance (needed for T1a Thm C at θ₁; the author does not check it).** h′(ξ) = U·ξ + B − Vg_ξ(Y)
has no atom:
- given Y with g_ξ(Y) ≠ 0, V is continuous;
- on {g_ξ = 0}, P(U·ξ + B = 0) = 0 whenever σ_b > 0 or ξ ≠ 0.

Add this line.

**MUST-FIX (1-i): "all lrs jointly" (verdict table, item 1).**
- §1.3 proves analyticity only along rays, and jointly in (η_u, η_v) at η_b = 0.
- With η_u, η_b both free, the slope vector is η_u a_ξ(Y) + η_b c(Y). Its direction moves with (η_u, η_b) whenever
  there are ≥ 2 read points, or B ≥ 2. That is T3 Cor 1.6's obstruction, and D1 does not apply.
- Replace with: "along every lr ray; jointly in (η_u, η_v) at η_b = 0 (or (η_b, η_v) at η_u = 0)".

**SHOULD-FIX (1-ii): the B = 1 joint clause.** With several read points ξ, the slope vector is
χ̊φ′(h₁)(η_uξ₁·ξ + η_b)_ξ. "λ = η_uχ̊(y)" is right only at η_b = 0, or for the single read point ξ = ξ₁ (then
λ = χ̊(η_u|ξ₁|² + η_b)). State which.

**SHOULD-FIX (1-iii): losses and ρ̄ are not in 𝒟.**
- ℓ(f₁(ξ), y), products χ₁·(…) and ρ̄ = N/√(q₁q₂) are analytic functions of 𝒟 scalars. For D1's conclusion
  (analytic on t ≠ 0) this is harmless.
- For D2's two-way jet test (§2.3 Consequence, §6) it needs an extra argument. Here is one that works.
  - ℒ is an algebra: S_G = G(0) + L[G′] with L[f](τ) = ∫₀^∞e^{−u/τ}f, and L[f₁]L[f₂] = L[f₁∗f₂].
  - The convolution of functions analytic on a convex neighbourhood of [0, ∞) (the parabolic region N is convex) is
    analytic there and polynomially bounded. L[f] = τS_f ∈ ℒ.
  - For analytic ℓ: Σa_k(G′)^{∗k} converges for every u (|(G′)^{∗k}| ≤ M^ku^{k−1}/(k−1)!), with exponential growth. So
    ℓ∘S is Borel–Laplace summable for small τ, and is analytic on (0, ∞).
  - Hence zero jet ⇒ ≡ 0 on (0, τ₀) ⇒ ≡ 0.
- Add this, or restrict the consequence to 𝒟 scalars and ρ̄-numerators.

**SHOULD-FIX (1-iv): necessity of the fresh-Gaussian carrier.**
- D1 needs every c-dependence to ride on a fresh centred Gaussian (or on polynomial prefactors).
- T1c CE-3a under SGD has frozen u, a deterministic readout and shared scalar biases. It has a C² kink at
  η* = β₀/(χ₀P(Z > −β₀)) at k = 2: a two-layer relu net with an exceptional η in (0, ∞).
- So "two-layer relu has no exceptional η at k = 2" holds for the stated model (iid centred Gaussian readout,
  per-neuron biases) and is false without it. List this as the necessity example.
- σ_v = 0 (zero-init readout) is trivially fine: the scalars are polynomial in t.

**OK:** the "heuristic" paragraph of §1.3 is correctly labelled.

## 2. Prop D2.0, Lemma D2.1, Thm D2

**OK: D2.0.**
- From Prop 1.3, |F^{(2j+1)}(0)| = (2j+1)!|c_j| ≥ C(m!)^{3/2}A^m.
- G^{3/2} is not quasi-analytic (Σm^{−3/2} < ∞), and e^{−1/η²} ∈ G^{3/2}.

**SHOULD-FIX (2-i).** "Refuted route" should cover every Denjoy–Carleman class, not only G^{3/2}. One line suffices:
- if C{M} ∋ F, its log-convex regularisation also has M_m ≥ c(m!)^{3/2}A^m;
- then μ_m = M_m/M_{m−1} is nondecreasing with M_m ≤ M₀μ_m^m, so μ_m ≥ c′m^{3/2} and Σ1/μ_m < ∞;
- so no quasi-analytic DC class contains F.

Also "the Gevrey bound of Prop 1.3" is a *lower* bound; say so.

**OK: Lemma D2.1, checked step by step.**
- 2T = |V|² + |V′|² ~ χ²_{2K}, so T ~ Gamma(K, 1). ζ = V/√(2T) is the first K coordinates of a uniform point of
  S^{2K−1}, independent of T. For K = 1, ζ = cos Θ (arcsine).
- β is even and holomorphic on |Im σ| < ρ/Γ, since |Im(σAζ)|_∞ ≤ |Im σ|‖A‖_op|ζ|.
- b(u) = β(√(2u)) is holomorphic on the parabola interior N = {x > y²/(2r²) − r²/2}. N is convex and the distance from
  u ≥ 0 to ∂N is ≥ r²/2 (≈ r√(2u) for large u). So Cauchy gives polynomial bounds on all derivatives.
- f = u^{K−1}b/(K−1)! vanishes to order K − 1 at 0, so the K − 1 integrations by parts have no boundary terms.
- τℒ ⊂ ℒ holds (N convex, so G̃ = ∫₀^uG is well defined).

**OK: Thm D2.**
- (a): the Stein step costs a factor t and a derivative with Cauchy on half the tube; each s_j is even in t, so the
  decomposition holds for t of both signs.
- (b): S^{(j)}(0⁺) = j!G^{(j)}(0) by dominated differentiation; S is holomorphic on Re τ > 0.
- (c): the even and odd jets vanish separately, G ≡ 0 on the connected (convex) domain, so s ≡ 0.
- (d): s = a_mt^m(1 + o(1)) at 0, and s is real-analytic on t ≠ 0. Zeros may accumulate only at ±∞, consistent with
  "discrete in ℝ∖{0}".

The result is sound and is the key new result of the round.

**Laplace identity rerun (independent quadrature: 160-node Hermite, 600-node arcsine, scipy `quad` in u):**

| case | quantity | direct | Laplace | difference |
|---|---|---|---|---|
| K = 1, tanh | S(τ), τ = 0.2, 0.7, 1.5 | — | — | ≤ 1.4·10⁻¹³ |
| K = 1, tanh | S(3.0) | 0.26468203306 | 0.26468203292 | 1.4·10⁻¹⁰ |
| K = 1, SiLU and GELU | S(τ), τ = 0.2 … 3.0 | — | — | ≤ 1.1·10⁻¹⁶ |
| K = 2 (tests the integrations by parts) | s(t), t = 0.3 / 0.8 / 1.5 | 0.17225574313 / 0.14160217880 / 0.10627725752 | identical, both via E_T b(τT), T ~ Gamma(2, 1), and via τ⁻¹∫e^{−u/τ}(ub)′du | — |

- K = 1 uses the Prop 1.3 scalar.
- The K = 2 test is s(t) = E[sech²Y tanh(0.4 + Y + t(sech²Y·V₁ + ½cos Y·V₂))]. It uses that the 2-coordinate projection
  of the uniform measure on S³ is uniform on the disc.
- Author's numbers: identical to all printed digits; τ = 2.5 differs by 1.2·10⁻⁹ (claimed ≤ 2·10⁻⁹).

**Hypotheses in the stated instances.**
- (Y) holds: Y = (U, B) at init.
- (BS) holds: tanh′, σ′, SiLU′ (max ≈ 1.10), GELU′ (max 1.1289) and softplus′ are bounded, so
  ‖ĝ‖ ≤ Σ_b|χ̊_b|·sup|φ′|·|η̂_uξ_b·ξ + η̂_b|.
- (T) holds for each single function with the stated ρ (checked: |cosh(x + iw)|² ≥ cos²ρ; |1 + e^{−z}| ≥ sin ρ;
  softplus stays off the log cut for |Im z| < π; GELU/Φ bounded on strips).
- **SHOULD-FIX (2-ii):** for compositions (tanh∘SiLU, …) the admissible ρ shrinks (e.g. Im SiLU(x + iw) ≈ w·SiLU′(x)).
  Say "some ρ > 0".
- **SHOULD-FIX (2-iii):** table item 2 writes "every limit scalar is S(t²)". It is S_ev(t²) + tS_od(t²).
- **SHOULD-FIX (2-iv):** §6 "a zero η-jet at 0 proves ρ̄₂ ≡ 0" should read "a zero jet of ρ̄₂'s numerator".

## 3. Prop D3, SiLU, tanh, Prop D3′

**OK: Prop D3.** Both directions are correct:
- type σ = limsup(j!|b_j|)^{1/j} (Lindelöf for order 1);
- termwise Laplace integration is dominated by Ce^{(σ+ε)u};
- conversely, j!|b_j| ≤ CR′^{−j} gives an entire function of type ≤ 1/R′, equal to b on the connected N.

The identification b = B with B's coefficients c_j/j! is right (F(a) = aS(a²)).

**tanh rate, independent recomputation (`tanh_rate.py`, Mittag-Leffler pole sum, 30 digits, j ≤ 24).**
- c₁ … c₄ = −0.24015960873, 0.319726749254, −0.652472034984, 1.78147013608; c₁₄ = 1.44542188608·10⁸ (T3 / its
  referee's values).
- |b_j/b_{j−1}| = 0.683820 (j = 9), 0.683971 (14), 0.684041 (24).
- Extrapolation R + a/j + b/j² (+ c/j³) gives **R = 0.6840759 / 0.6840765**, against the pinch value 1/|u*| = 0.684076.
- r_j = (−1)^jb_j|u*|^j = 0.33896 (j = 4) → 0.33710 (j = 24): flat, sign (−1)^j exact.

So the endpoint pinch gives the true rate to 6 digits, and Prop 1.3's κ = 0.6829 is 0.17 % below it. **SHOULD-FIX
(3-i):** "within 0.2 % of sharp" is numerical (the pinch analysis is a Landau heuristic); label it so.

**SiLU (`silu_odd.py`, all j ≤ 26, odd j included; `silu_phase_fit.py`).** The author's fit uses even j only. For even
j, cos(jθ) cannot distinguish arg u* = 0.708π from its alias π − 0.708π = 0.292π, a right-half-plane singularity. With
both parities (j = 5 … 26, plus the author's 28, 30):

| θ | max residual |
|---|---|
| 0.708282π | **0.0072** (a = 0.254, g = −0.02) |
| 0.291718π (alias) | 0.269 (no fit) |
| 0.70π | 0.079 |
| 0.72π | 0.105 |

So rate 1/|u*| = 0.144707 and the left-half-plane phase are confirmed. My even-j values reproduce the author's exactly
(e.g. c₂₄ = −15.2187406291, c₂₆ = −15756.8016578). The SiLU″ Fourier transform π²ω²cosh(πω)/sinh²(πω) checks at
ω = 0.5, 1, 2 to 12 digits.
- **OK:** item 3a stays OPEN. The missing step (principal sheet, nonzero strength) is correctly identified.
- **SHOULD-FIX (3-ii):** add odd j to the fit.

**OK: Prop D3′.**
- |β(σ)| ≤ C(1 + |σ|)^qe^{AΓ²|Im σ|²} and |Im√(2u)|² ≤ 2|u|, so b has type ≤ 2AΓ².
- The Stein derivatives keep finite type: Cauchy on radius r gives e^{A(|w|+r)²} ≤ e^{A(1+δ)|w|²+C_δ}, so the radius
  bound survives as δ → 0. Say this in one line.
- GELU has A = ½ (|Φ(x + iw)| ≤ 1 + |w|γ(x)e^{w²/2}).
- Numerics (`gelu_radius.py`; GELU^{(m)} = (−1)^m(He_{m−2} − He_m)γ, sympy-verified):
  - c₁, c₂ = −0.1088834699, 0.0618495626 (author's c₁, c₂);
  - |c_j|^{1/j} = 0.747, 0.942, 0.988, 1.067 at j = 8, 16, 20, 30, all below Γ² = 1.2744.

  Consistent with radius ≥ 1/Γ² in τ (0.8858 in a).
- **SHOULD-FIX (3-iii):** the table's "analytic on all of 𝒟" should read "on 𝒟 along rays, under (BS) and (Y)".

## 4. Thm D4, Cor D4.1

**Citations (from my memory, not browsed; unchecked).**
- Lion–Rolin, *Ann. Inst. Fourier* 48 (1998), "Intégration des fonctions sous-analytiques et volumes des
  sous-ensembles sous-analytiques": parametric integrals of globally subanalytic functions are constructible (sums of
  products of subanalytic functions and logs). I believe this matches (CM1) for subanalytic integrands.
- Cluckers–Miller, *Duke Math. J.* 156 (2011), "Stability under integration of sums of products of real globally
  subanalytic functions and their logarithms": the constructible class is stable under parametric integration. This
  matches (CM1) as quoted, and I believe the paper contains a preparation theorem for constructible functions of the
  quoted shape.
- I cannot confirm from memory that the pairs (r_i, s_i) can be taken **distinct with separate strong units**. The
  integrability-locus results (Cluckers–Miller, IMRN 2012) suggest some asymptotically separated form exists.
- I also cannot confirm the exact strong-unit definition. The author flags the same caveat.

**Proof given (CM1), (CM2), (S) as quoted: OK.** I checked:
- the radial reduction, with the sphere measure handled by subanalytic charts;
- Σ_K closed of dimension < p: the lower-dimensional base cells form the complement of the union of open cells;
- the case α(c₀) > 0, by a compactness argument for the unit arguments;
- the case α ≡ 0 (domination argument):
  - boundedness of R on the band forces a_l ≡ 0 when ρ_l < 0;
  - with distinct pairs, the most singular live term dominates, so r_i ≥ 0 for every f_i ≢ 0;
  - v^r|log v|^s is integrable for r ≥ 0;
- the unbounded band: Gaussian domination of any power;
- globalisation: U₀∖Ω_{j+1} = (U₀∖Ω_j) ∪ Σ is closed.

But the α ≡ 0 case uses exactly the unverified features. Without distinct pairs and term-wise units, terms with r_i < 0
can cancel at real c and not at complex c, and the term-wise domination fails.

**MUST-FIX (4-i).** Table item 4 says **PROVED**. Change it to "**CONDITIONAL** on (CM1), (CM2) in the quoted form
(from memory, unverified)". §6 already says "conditional"; the table and the §4.3 header must agree. Cor D4.1 likewise.

**SHOULD-FIX (4-ii).**
- Cor D4.1's induction is T1c Thm 3.3's, whose GNA formulation is listed in P450.md §8 as added after the referee
  (not re-refereed). Say so.
- GNA′ is a hypothesis, correctly labelled.
- "Per-coordinate gradients are polynomials in N" is false for relu (φ′ = step). Write "semialgebraic in N".
- "Every ρ̄_k is analytic" needs the zero sets of the denominators' energies removed (analytic, ≢ 0 ⇒ closed null). One
  line.

**OK:** §4.4 (nested outer integrals) is correctly OPEN. The Speissegger / Pfaffian remarks in §5 are from memory and
sit in non-PROVED text; mark them "(quoted from memory)".

## 5. Prop D5.1, "D5.2", instance

**OK: Prop D5.1 as a reduction**, with one hypothesis repair (SHOULD-FIX 5-i).
- The proof composes the stage-≤j germs with the maps M (pivots, minors, constant parts).
- "Closed under composition with real-analytic functions" only helps if M is analytic at the one-sided limit point. A
  pivot formula with a vanishing denominator at η_s is not.
- Replace with "ℋ contains M∘(I₁, …, I_r) for the finitely many algebraic maps M of the construction". This holds when
  ℋ is the germ field of an o-minimal expansion of ℝ_an, since the M are semialgebraic.
- The rest is correct: E_{≤j} discrete by induction; nonzero Hardy germs have eventually constant sign; isolated zeros
  off E_{≤j}.

**MUST-FIX (5-ii).** The verdict table claims "**PROVED** … discreteness for programs whose stage-j bad points are all
regular (one-sided germs analytic plus exponentially flat terms, Prop D5.2)".
- There is no Prop D5.2 in the text.
- As phrased it is false: m(η) = e^{−1/(η−η_s)}sin(1/(η−η_s)) is an "analytic (≡ 0) plus exponentially flat" germ whose
  zeros accumulate at η_s.
- Delete it, or restate it as "stage-j germs in a fixed Hardy field (e.g. analytic + e^{−β²/2α(η)²}× Hardy germs)",
  which is then a special case of D5.1.

**OK: the instance** (two-layer relu, one SGD step, any B: analytic on (0, ∞) by D1). KinksOK is verified in §1 above.
The relevant necessity example is CE-3a (SHOULD-FIX 1-iv).

## 6. Use of givens

- T3 Thm 1.1, Prop 1.3, Lemma 1.4, Thm 1.5 and T1c Lemma G, Lemma P were PROVED after referee; used correctly.
- T1c Thm 3.3 / §4.5 "under GNA": the GNA part is post-referee (P450.md §8). Flag it in "Givens used" (SHOULD-FIX).
- No OPEN or sketch result is used as proved.
- No conflict with §3.4:
  - Ex 4.6 (relu non-analytic at η = 0) is consistent with D1 (t ≠ 0 only) and with D2's (T) being necessary;
  - Ex 3.6 / 6.1 are isolated zeros, consistent with the dichotomy.

## Corrected verdicts

1. Thm D1: **PROVED** (along rays; jointly in (η_u, η_v) at η_b = 0). "All lrs jointly": **not proved**.
   Two-layer relu, k = 2, no exceptional η: **PROVED** for the stated model (iid centred Gaussian readout, per-neuron
   biases). CE-3a shows the hypothesis is necessary.
2. D2.0: **REFUTED route, OK** (extend to all DC classes). Lemma D2.1 / Thm D2: **PROVED**. The two-way jet test for
   losses and products needs the ℒ-algebra / local Borel argument (supplied above).
3. SiLU at η = 0: **OPEN** (numerics confirmed: rate 0.144707, phase 0.708π with odd j). tanh pinch rate 0.684076:
   **numerically confirmed to 6 digits**, not proved. Prop D3: **PROVED**. Prop D3′ (GELU, along rays under (BS),
   (Y)): **PROVED**.
4. Thm D4 / Cor D4.1: **CONDITIONAL** on (CM1), (CM2) as quoted from memory (distinct pairs and unit form unverified),
   plus GNA′ and the non-re-refereed GNA version of T1c Thm 3.3.
5. Prop D5.1: **PROVED** (reduction, with the composition hypothesis repaired). "Prop D5.2": **WITHDRAWN** (absent; false
   as phrased). Discreteness in general: **OPEN**.
