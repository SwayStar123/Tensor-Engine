# P82 referee report: Newton–Schulz susceptibility

Scripts: branch `cl-referee-p82`, `referee/p82/` (numpy, float64, the executed quintic (3.4445, −4.7750, 2.0315) with K = 5).
Units: j·rms, where rms = √tr Σ, and ε₀ = ε/rms.

**Summary.** The answer is honest about target 1 and delivers none of it: positivity under two-sided Kronecker or independent-entry noise is still unproved. Everything it labels proved checks out, including the exact-integer certificate for Theorem 9, re-run in 51 s. Its certificates for general Σ (targets 2 and 3) are vacuous at the engine's operating point. The referee's numerics add four facts that matter more for #249 than the answer does:
- **N1.** Generic low-rank laws are counterexamples. A random rank-2 law has an indefinite J at every tested shape (exact quadrature). Near every generic rank-one ray, J is indefinite, with a log divergence.
- **N2.** Damping hurts. On Theorem 9's family the sign change moves from κ ≈ 846 at ε = 0 to κ ≈ 20–25 at ε₀ ≈ 0.5.
- **N3.** A new 4×4 counterexample: the quaternion subspace, negative at κ ≈ 101.
- **N4.** The engine's rank-31 surrogate law reads positive at 8×8 and 16×16. It is not evidence about the full-rank law.

| claim | label given | verdict | evidence |
|---|---|---|---|
| L1: q(t) ≥ (17/25)t on [0,1]; ΦGᵀ ⪰ c₀GGᵀ/(R+ε) | proved | CORRECT | Follows from the supplied band. On a 2·10⁶-point grid the minimum of q − c₀t is 0, at t = 0. |
| L2: weighted Jensen bound | proved | CORRECT | Re-derived. |
| §2.1: independent entries ⊋ Kronecker | proved | CORRECT | V_ij = a_i c_j is the separable case. |
| §2.2: h = 1, any Σ, any ε: λ_min ≥ c₀/(√(S+2λ₊)+ε) | proved | CORRECT | E[Z_i²R²] = S + 2λ_i re-derived. Φ is O(d)-equivariant on vectors. |
| §2.3 / (2.3): one-sided Kronecker, any κ, any ε | proved | CORRECT | Monte Carlo at ratios down to 10⁻⁸: j/bound = 1.11–1.28 on the dominant row (nearly tight) and up to 690 on small rows. The bound always holds. |
| §2.4: no ratio-uniform lower bound on V_ij j_ij | proved | CORRECT | Trivial from ‖Φ‖_op ≤ 1.21. |
| Target 1: two-sided Kronecker / independent entries | unproved (stated) | GAP | Not delivered. Referee numerics found no negative entry: the diagonal-dominant limit j₁₂ ≈ 0.87√n stays positive up to n = 4096; all 39 support-pattern limits on 2×2, 2×3 and 3×3 are positive, though weakly resolved (least z = +1.5); a random search over 12 decades was low-powered and found nothing significant. |
| Thm 3: block formula for the symmetric Jacobian | proved | CORRECT | Matches central differences to 2·10⁻⁹ at 2×2, 3×3 and 3×5, for ε = 0 and 0.3. |
| §3.1: indefinite iff q′ is non-constant on positive t; the 1/R factor and the positive-support correction (t³ at diag(1,0) is PSD) | proved | CORRECT | Eigenvalues at the t³ example: (0, 0, 1, 1). |
| (3.3): for ε > 0, PSD iff α(1+√(μν)) ≤ 2; DΦ_ε(0) = a⁵/ε·I | proved | CORRECT | Agrees on 20 000/20 000 random cases; the derivative at 0 deviates by 2·10⁻⁴. |
| §3.3: no open PSD set at ε = 0, h ≥ 2; every rank-one G is PSD | proved | CORRECT | q′(1) = −1.029. The iterate enclosures and the p′ roots (0.5545, 1.0501) check. Rank-one least eigenvalue ≥ −3·10⁻¹². |
| L4: L_q = 4.3⁵ = 1470 | proved | CORRECT (3× loose) | Numerically max |q′| on [0,1] is a⁵ = 484.9, at t = 0. |
| L5: J = E DΦ (ε > 0, or d ≥ 2) | proved | CORRECT | — |
| Thm 6 / Cor 6.1 / (5.7): score comparison | proved | CORRECT | E f² = det(2T−T²)^{−1/2} and E f²ZZᵀ re-derived. At scale the neighbourhood is useless: around a 1000×1000 one-sided anchor with a_min = 10⁻³ it is δ_F < 1.2·10⁻³, and with a_min = 10⁻⁶ it is < 5·10⁻⁵. |
| (5.8)–(5.11), Thm 7: ‖Σ/v − I‖_F ≤ ¼ suffices (2 ≤ h ≤ 1000, ε = 0) | proved | CORRECT, very loose | The integer step checks. At the boundary, in six orientations including Theorem 9's, the least eigenvalue is 0.84–0.85, the same as at isotropy. (5.15) allows only κ ≤ 1 + 1/(2√d), which is 1.0005 at d = 10⁶. |
| Thm 8 / (6.8) / (6.9): spectral-residual certificate | proved | CORRECT inequality; target 2: GAP (vacuous) | Best margin over a₀ is negative for every ε₀ ≤ 30 at 2×2 (−6.5), 4×4, 8×8 (−29.6) and 4×16. It turns positive only at ε₀ = 310, where Theorem 12 already applies. Proof that it is vacuous: for e ⊥ u, eᵀsym((T−a₀)Π)e = eᵀTe − a₀, so ℓ ≥ (a₀ − λ_min(T\|u⊥))₊ and margin ≤ E[(λ_min(T\|u⊥))₊/L]. T\|u⊥ is PSD in 0.000 of draws at 8×8. The Hoeffding count in (6.9) is 5·10²² draws at ε₀ = 10⁻⁷, and B is infinite for a rank-deficient Σ. |
| (6.5)–(6.7): derivative-dispersion term; radial integration | proved | CORRECT | — |
| Thm 9: Σ_δ, δ = 1/1000, j₊ ∈ [−0.17172, −0.031784], signature (2,2) | proved (exact integers) | CORRECT | The certificate's asserts hold. Quadrature gives I = −1.7049·10⁻³ and j₊ = −0.1014. Pathwise MC gives −0.092 ± 0.011, Stein MC −0.103, and J is diagonal in the H basis. Sharper: j₊ → √(π/2)·q′(1/√2) = −2.357 as δ → 0, and the sign change is at κ* ≈ 846. |
| §7: "the eigenvalue list cannot characterise positivity"; not Kronecker | proved | CORRECT | — |
| Thm 10: J^P ≻ 0 for every Σ ≻ 0; (8.1) | proved | CORRECT | Re-derived via the distributional Hessian of E‖·‖_*. |
| Thm 11, (8.5)–(8.8): polar comparison | proved | CORRECT; target 3: hopeless off isotropy | Non-vacuous only at isotropy, which is already proved. (8.9) j₊ᴾ = √π/(2√δ)·[1 − (1+δ)^{−3/2}]: formula 0.04198 vs Stein MC 0.0408 ± 0.0027. So j₊ᴾ → 0 exactly where j₊^Φ < 0. |
| Thm 12: ε ≥ 310·√(E‖G‖²) gives J ≻ 0 for any law | proved | CORRECT, irrelevant to the engine | A⁵ = 484.88, D₀ = 4.553·10⁷. (9.3) is 0.96-tight. The engine runs at ε₀ ~ 10⁻⁷. There is no modest-ε replacement: j₊ is non-monotone in ε (N2). |
| Thm 13: EMA susceptibility = (c_t/√v_t)·J_{Σ, ε/√v_t} | proved | CORRECT | Simulated with 60-step EMA and Nesterov (the engine's Muon filter) at β = 0.5 and 0.95, ε₀ ∈ {0, 0.03}: all within 5σ. Holds for any linear filter with c = Σw and v = Σw². |
| §11 engine rule | — | CORRECT as far as it goes | Items 3–7 never fire at the engine's scale (rows above). |

No WRONG items.

## Failing steps and corrected statements (GAPs)

**G1 (target 1).** No proof is given for two-sided Kronecker or independent-entry noise. The corrected statement is the answer's own:
- **Proved:** J ≻ 0 for h = 1 (any Σ) and for one-sided Kronecker Σ = A ⊗ I or I ⊗ C (any κ, any ε), with the bounds (2.1)–(2.3).
- **Numerical only:** two-sided Kronecker and independent entries. A heuristic for why it should hold: weak-direction responses in their degenerate limits are averages of q′, or of divided differences, against unimodal densities.

**G2 (target 2).** Theorem 8 is a valid inequality, but its margin is at most E[(λ_min(T_G|u⊥))₊/(R+ε)], which is 0 whenever the per-draw spectral Jacobian is indefinite on u⊥. At ε = 0 that is almost sure for h ≥ 3 (Theorem 3.3's mechanism). Any certificate built on a pointwise residual is vacuous for the same reason. A useful certificate has to keep the averaging (follow-up Q3).

**G3 (target 3).** The route is hopeless beyond isotropy, as the answer half-concedes: (8.9) sends the polar gap to 0 while the quintic's response is negative.

## Referee findings beyond the answer

- **N1 — generic low rank.** At ε = 0 a rank-k law vec G = Fw factorises: J = E[1/χ_k]·E_ŵ[DΦ(Fŵ)].
  - k = 2, random F (exact quadrature, two grids agree to 10⁻³):
    - 2×2: −2.0, −0.89, +0.69, +0.08
    - 4×4: −1.4, −0.67, −0.26, −7.2
    - 8×8: all of −4.3 to −2.6
    - 16×16: −13.5 to −3.7
  - k = 1: sym DΦ(Â) restricted to Â⊥ at a random full-rank Â has least eigenvalue between −0.06 and −145 (positive in only 1 of 24 draws). Near-rank-one laws along generic directions are therefore indefinite as δ, ε → 0. The prompt's "rank-one A gives none" is the exception, not the rule.
  - k = 8 and k = 31 read positive, with stable split halves: +1.3 and +1.5 at 8×8, +2.1 and +2.5 at 16×16.
  - **Positivity therefore needs effective rank, not a bounded condition number.**
- **N2 — damping.** Σ_δ family, j₊·rms (pathwise MC, confirmed by Stein at κ = 25 and 1000):
  - κ = 1000: ε₀ = 0.1 gives +3.37, ε₀ = 0.4 gives −1.02, ε₀ = 1.0 gives +0.52.
  - κ = 25: −0.12 at ε₀ = 0.5 (Stein: −0.106).
  - κ = 20: −0.044 ± 0.019, borderline.
  - κ = 10: positive at every ε₀ tested.
  - Damping moves t = s/(R+ε) across the decreasing branches of q.
- **N3 — new counterexample.** At 4×4, take the span of left multiplications by quaternions: every nonzero element is a scaled orthogonal matrix, and q′(1/2) = −5.44. With Σ = Π_L + δI:
  - κ = 11: +1.00
  - κ = 101: −0.61
  - κ = 1001: −3.44

  The mechanism (equal singular values at a shape where q′(1/√h) < 0) exists at 2298 of the h ≤ 4096. It includes h = 512 and 768 (q′ ≈ −24.7), in every square shape with a Hurwitz–Radon subspace.
- **N4 — the 16×16 identity line + δI is still positive at δ = 10⁻⁴** (+2.35), although q′(1/4) < 0. Its log divergence needs a far smaller δ.

## Consequences for #249

- **Kronecker cannot be derived.**
  - Derivable now: h = 1 (any Σ, any ε, (2.1)) and one-sided Kronecker (2.2).
  - Two-sided Kronecker, the K-FAC form E[δδᵀ] ⊗ E[xxᵀ] of real layer gradients, stays a stated premise with numerical support only.
  - The `QUINTIC_MONOTONICITY` premise text should say so.
- **The premise text needs corrections:**
  - Replace τ_{m,n} with Theorem 7: ‖Σ/v − I‖_F ≤ ¼ for some v, with 2 ≤ h ≤ 1000 and ε = 0.
  - Record the κ = 1000 rigorous counterexample, plus N1–N3.
  - The "no band" sentence should read: at ε = 0, the symmetric diagonal block (1/R)[D − ½(Dttᵀ + ttᵀD)] is indefinite iff q′ is non-constant on the positive t_i. At ε > 0 it is PSD iff α(1+√(μν)) ≤ 2, so the linear branch ‖G‖ ≪ ε is monotone.
- **What `mean_susceptibility` should check:**
  1. **The surrogate's rank.** The surrogate is the sample covariance of B = 32 batches (rank ≤ 31). That puts κ = ∞ in exactly the regime where N1 lives. Rank 31 read positive here, but a positive reading at rank 31 says nothing about a full-rank law whose top 1–2 principal directions dominate. Report the participation ratio tr(Σ)²/tr(Σ²). Treat a dominant subspace of dimension ≤ ~3 as high risk.
  2. **Ray-averaged probes on the dominant subspace.** For the top-k principal subspace W (k ≤ 3), compute E_{ŵ∈S^{k−1}}[DΦ(Fŵ)] on W⊥ by deterministic quadrature: a circle for k = 2, a sphere grid for k = 3. Lanczos it, rather than probing single rays (`_ray`). By N1 this average is the J restricted to W⊥ in the δ → 0 limit, and it can be negative even when single rays are mixed.
  3. **Read J at the executed damping, and flag ε₀ ∈ [0.1, 2].** Use the filter's effective ε₀ = ε/(√v·rms): Nesterov at 0.95 has √v_∞ = 3.49, while the fresh-state reading uses c = 1.95. The sign is not monotone in ε. In that window, κ ≈ 25 already fails.
  4. **No proof-side shortcut.** Theorems 6, 7, 8, 11 and 12 are all vacuous at d ~ 10⁶. One draw costs an SVD (≈ 6 s, contended) and an h×h eigenproblem (≈ 7 s). Hoeffding needs ≥ 10²² draws.
  5. **Momentum.** Theorem 13 settles the sign: it is the sign at ε/√v. It does not explain the 0.95 slope (0.73 vs ½). One heuristic lead: the filter raises the mean-to-noise ratio by c/√v (5.49 for Nesterov 0.95, 1.31 at 0.5). So the linear-response regime that the √(B/D) slope assumes is about 4.2× narrower, consistent with the slope appearing only at large K. Q4 asks for the proof.

## Lean candidates tied to the engine

1. `quintic_deriv_rational`: q′(1/√h) as an exact rational. q′ is a polynomial in t², so h = 2, 4, 512 need no surds. This gives q′(1/√2) < 0 and q′(1/2) < 0, the counterexample mechanism, next to `QUINTIC_DECREASING_AT`.
2. `diag_block_psd_iff`: for D ≻ 0 diagonal, unit u and α ∈ [0,1], D − (α/2)(Duuᵀ + uuᵀD) ⪰ 0 ↔ α(1+√(μν)) ≤ 2. At α = 1 the block is indefinite iff Du ∦ u. This verifies the "no band" sentence in `QUINTIC_MONOTONICITY`.
3. `quintic_ge_linear`: q(t) ≥ (17/25)t on [0,1], from claim `newton_schulz_band`. Then the row-sum positivity Σ_j E[Φ_ij G_ij] > 0 for independent entries.
4. `one_sided_kron_susceptibility_pos` (2.2), with L2. It extends `post_filter_muon_susceptibility_trace` and is what lets the engine derive the h = 1 and one-sided cases.
5. `linear_filter_susceptibility` (10.1): any linear filter w gives (Σw/√Σw²)·J_{Σ,ε/√Σw²}. It rests on `post_filter_muon_scale` and backs `executed_step`'s fresh-state reading.

## Follow-up prompts for gpt-6-pro (new chats, in dependency order)

**Q1 — positivity for independent entries.**
- **Setting.** p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), q = p∘p∘p∘p∘p. For G ∈ ℝ^{m×n} with thin SVD U diag(s) Vᵀ and ε ≥ 0, Φ(G) = U diag(q(s_i/(‖G‖_F+ε))) Vᵀ.
- **Facts you may use:**
  - q > 0 on (0,1], q(t) ≥ (17/25)t on [0,1], q′(0) = a⁵ ≈ 484.9.
  - q′ takes both signs; for example q′(1/√2) ≈ −1.88 and q′(1/2) ≈ −5.44.
  - Φ is odd, bi-orthogonally equivariant, and 0-homogeneous with ε co-scaled.
- **Law.** G has independent entries G_ij ~ N(0, V_ij), V_ij > 0. Sign flips make J = d/dμ E Φ(μ+G)|₀ diagonal in the E_ij basis, with j_ij = E[Φ(G)_ij G_ij]/V_ij = E[DΦ(G)]_{ij,ij}.
- **Numerics (no negative found):**
  - V_ii = 1, V_ij → 0 on n×n: j₁₂·√n ≈ 0.87√n, positive up to n = 4096.
  - Every 0/1 support-pattern limit on 2×2, 2×3 and 3×3 is positive.
  - Random arrays over 12 decades: nothing significant.
- **Already proved:** n·v_i·j_i ≥ c₀ E[W_i/(R+ε)] for row sums. Hence positivity for one-sided Kronecker (V_ij = a_i) and for vectors.
- **Ask:**
  - Prove j_ij > 0 for all m, n, V and ε ≥ 0, or at least for V_ij = a_i c_j.
  - Give an explicit lower bound on √(ΣV)·j_ij in terms of m, n and ε/√ΣV.
  - Suggested route: as the variances separate in scale, j_ij tends to E over the support-pattern law of a divided difference of t·q(t) in t², or of q′ / q(t)/t, against unimodal densities. Prove positivity of every such limit, then interpolate.
  - Otherwise, give a counterexample with rigorous enclosures.

**Q2 — exact characterisation for near-degenerate laws.**
- **Setting.** Same Φ. Σ = F Fᵀ + δI with rank F = k, and ε = ε₀√tr Σ.
- **Ask:**
  1. Prove that as δ → 0 at ε = 0, J restricted to range(F)⊥ → E[1/χ_k]·E_{ŵ∈S^{k−1}}[sym DΦ(Fŵ)]|_{⊥} for k ≥ 2, and diverges like log(1/δ) times DΦ(Â) for k = 1. Give rates.
  2. **Generic negativity.** Numerically, random rank-2 F gives a negative least eigenvalue at 4×4 through 16×16 (−0.3 to −13.5 rms), and rank-8 or rank-31 F gives a positive one.
     - Prove or refute: for generic F, the limit is indefinite for k ≤ k₀(m,n) and positive definite with high probability for k ≥ k₁(m,n).
     - Find k₀ and k₁ explicitly or asymptotically.
  3. **Hurwitz–Radon subspaces** (every nonzero element a scaled orthogonal matrix, e.g. the 4-dim quaternion one at 4×4). The limit is negative iff q′(1/√h) < 0 combined with the share of symmetric directions: 4×4 is negative at κ ≈ 101. Prove this with the exact constant.
  4. **Damping.** On the 2×2 family with dominant plane = traceless symmetric matrices, the sign change is at κ ≈ 846 at ε₀ = 0 and κ ≈ 20–25 at ε₀ ≈ 0.5, with positivity again at ε₀ = 1. Characterise the set of (κ, ε₀) where J ≻ 0. Also find the infimal ε₀* above which J ≻ 0 for every law; a rigorous one is 310, and a heuristic is ≈ 1/t*, where t* is q′'s first zero.

**Q3 — a computable certificate at scale (needs Q2's decomposition).**
- **Setting.** Same Φ. The law is Σ = FFᵀ + λP, with F an (mn)×k factor (k ≤ 64) and P a known projector or the identity; m, n ~ 10³ and ε₀ ∈ [10⁻⁷, 1].
- **Known:** certificates of the form λ_min(J) ≥ a₀E[1/(R+ε)]·(…) − E[pointwise residual] are vacuous whenever sym DΦ(G) is indefinite on G⊥ for almost every G. That is almost sure at ε = 0, h ≥ 3.
- **Ask:**
  - Give a certificate for λ_min(sym J) > 0 that keeps the averaging. Example: split J into the range(F) block, the ⊥ block (a ray average over S^{k−1}) and their coupling.
  - Give explicit bias and variance bounds, using variance or Bernstein rather than Hoeffding with range L_q/ε.
  - It must be computable with O(k) SVDs of m×n matrices per quadrature node, plus Lanczos on the ⊥ block.
  - Say what it costs at m = n = 1000, k = 31.

**Q4 — momentum, beyond linear response (independent).**
- **Setting.** Same Φ. Gradients g_t ~ iid N(μ, Σ). The update reads Φ(Σ_j w_j g_{t−j}) for a linear filter w; Muon uses Nesterov: w₀ = 1+β, w_j = β^{j+1}. Write c = Σw and v = Σw². The exact law is c·μ + √v·G.
- **Ask:**
  - Quantify the cubic term of E Φ(cμ + √v G) in μ: an explicit constant C₃(Σ, ε) with ‖E Φ − (c/√v)J_{ε/√v}μ‖ ≤ C₃(c‖μ‖/√v)³.
  - Give the resulting window of signal-to-noise ratio ‖μ‖/√trΣ in which the linear (√(B/D)) regime holds within 10%.
  - Compare β = 0.5 (c/√v = 1.31) with β = 0.95 (5.49).
  - Allow a slowly drifting μ_t (linear drift over the 1/(1−β) window) and give the bias it adds.
