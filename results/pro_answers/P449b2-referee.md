# P449b2 referee (native Opus, 2026-12-09): T2, T3 retry, answer P449b2-neon.md (final draft, lines 373–1148)

The answer holds four concatenated drafts (lines 1, 169, 254, 373); the final one is refereed. Spot-checked Lean names exist: `newCoord_eq_zdot`, `mom_gvar_le_zdot`, `tight_mom_ansR`, `stdPi_projected_le`, `gaussian_product_ineq_R_le_2I`.

## Disagreements with earlier drafts (not certified)
- Draft 1 L19: transposed "Regime I + II" at a single-exponential floor (∃C); the final T3.4-tr needs the floor for every c (c₀ = κ/(2d_K) depends on f).
- Draft 1 L20: "in probability, tightness of (1/n)log₊(1/L̂) is the exact boundary": absent from the final draft.
- Draft 2 L195 (Thm T3.7: Regime II with Aᵀ before and after k, "Golden Identity") and Draft 3 L276 (T3.4-Tr, pre- and post-collapse transposes): broader than the final T3.4-tr.
- Presentation: "— wait, we check the constant" (Lemma II.2 proof) and exclamation marks in T3.4-tr.

## T2
- Lemma T2.1: ACCEPT (B_{s,r} = s^{2r−1}((2r−1)!! + s); mom(a_s) ≤ mom(ã_s) handles {L̂_ss = 0}).
- Reduction Lemma T2.2: ACCEPT (square and in probability; VarDim sketch; mask answer columns outside class windows).
- Thm T2.3 repaired: ACCEPT (square); VarDim sketch. (iv)(4) transitive independence makes x̌_k, ǧ^{t0}, θ_{n,k}, W_{<t0}, g^j (t0 < j < k) F_{−t0}-measurable; (iv)(1) DirFlatFast for s < t0, (iv)(2) removes t ∈ (t0, k); {π = 0} split present; conditional Gaussian step v² ≤ ‖x̌‖²/n, ‖q‖_{2r,n} ≤ n^{1/2−1/2r}; Lipschitz part via pure-S growth + DirFlatFast. Both earlier counterexamples excluded.
- Corrections to T2.4 hierarchy: ACCEPT WITH FIXES (strict inclusions "RankStableOppFast+pure-S ⊊ DirFlatFast", "DirFlatFast ⊊ ZdotMomFast" unwitnessed; witnesses: x³ = 1 + m₁g² flat inexact pivot; spiky q_t followed by an opposite-class input uncorrelated with a_t). T2-F arithmetic checks (3/40 > 1/20; 1/500 > 1/600; π₃² ≥ 3/1600; |q₃,i*| ≥ √n/1200).
- Thm T2.4 (locally jointly PL φ, ψ; locally Lipschitz Φ; any degree; any transposes): ACCEPT WITH FIX. Clamping reduction to G9 Thm T2 sound (clamp 1-Lipschitz, Φ̃ constant-in-g moment, clamped program globally PL(p)). Gap: E_clamp needs the G9 (Yang Ż) scalar limit of the clamped program to equal θ* of the §1 regression recursion — asserted, not proved; Part (1) survives without it (M = G9 limit + 1); clamp step and Part (2) need it (Gaussian integration by parts for PL φ, or a citation). VarDim continuity-coupling lemma plausible sketch.
- Cor T2.4b: ACCEPT.
- Thm T2.5 (locally jointly Lipschitz φ; arbitrary (H-cont) ψ; continuous Φ): ACCEPT (square; VarDim parenthetical sketch). W ↦ g^k(W; ϑ) C₁-Lipschitz (Frobenius → ℓ²) on E_op incl. transposes; McShane extension + Gaussian concentration give exp(−n^{1/r}) tails for ‖g‖_{2r,n}; ϑ-Lipschitz C₃√n, δ_n-net O(n^{L/2}); bypasses Ż^sum, so T2-F does not apply.
- CE T2-G: ACCEPT WITH FIXES ((2πe)^{−5/2} ≈ 8.3·10⁻⁴ < 2⁻¹⁰, use 2⁻¹¹; "|φ₇(u;θ) − φ₇(u;θ*)| ≤ 2|θ| ∀θ" fails for |m₁| > 2, state locally; m₁'s integrand degree 1). Recomputed ⟨a₇, x⁸⟩ ≥ 2⁻¹⁶n^{−1/5}, ‖q₇‖₄ ≥ n^{1/4}/25, mom₄(g⁸) ≳ n^{1/5}.
- Thm T2.6 (all-u identities at opposite-class zero pivots): ACCEPT (program level; L̂_tt = 0 exactly near θ*, discharges T2.3(ii)). Wording: "arbitrary (H-cont)" → "(S,·)-admissible as in T2.3".
- CE T2-H: ACCEPT, relabel: refutes a μ-a.e. identity on the full space, not an (H2)(a′-red)-type weakening (its reduced composition 1{m ≠ 0}ρ(u₁ − t(m)) is not a.e. zero); reduced-space version of T2.6 OPEN.
- "Pure growth-degree budget refuted" (via T2-A): ACCEPT (T2.4 shows PL programs need no budget for rate; budgets affect only the exponent).
- "Most valuable next" overclaims (forward ReLU is PL(0), the obstruction is its backward 1{u > 0}; Adam's m/(√v + ε) is not jointly PL).

## T3
- Lemma II.1: ACCEPT WITH FIX (constant 4M, not 2M(σ₂ − σ₁)/σ₂). Lemma II.2: ACCEPT (tail 2e^{−nη²/(4M²)}, matches `stdPi_projected_le`). Lemma II.3: ACCEPT.
- T3.1: ACCEPT. Cor T3.1b: ACCEPT (constant c* on Z_ex; B_null via (P-rate); Θ-free majorant).
- Example (c): ACCEPT (E W² = 17 + 6c − c², range [3/11, 3/5]; Hermite variant [6/7, 1]).
- T3.3 repaired: ACCEPT (unmasked ã_s identity even when L̂_mm = 0; (4s+4)-moment event; tower identity; leverage P_ii ≤ √(M₄/n)). "Strictly generalises 1.1B restricted to (H1)+(H2)(b)" unproved — remark only.
- Prop T3.3-exp: ACCEPT. Necessity witnesses: ACCEPT (Hyp-4: q*₃ = 1, |g²|^{1/4} ~ n^{−1/16}, L̂₄₄ ≥ χ²_{n−2}/n).
- T3.4-exp (C3 family, ∃C floor, any σ(g¹, g²) decoder): ACCEPT (g³ = ζ₁g¹ + ζ₂a₂ + σa₃, a₃ ⫫ (g¹, a₂); net e^{3C′n}; Chernoff exponents; KL < 10r², TV ≤ √5 r).
- T3.4-gen (OneOrientation, multi-step, ∃C_k floor): ACCEPT (telescoping F_k = h, F₀ ≤ δ₀, minimal crossing; conditional means at m ∈ P with TV ≤ C₁e^{2C_sum n}δ_n and at m ∈ Z_inex exact; net e^{2k²C_sum n} vs Chernoff e^{−2Λn}; OneOrientation used exactly where rows of E_{:,m} must be independent and unprojected).
- Lemma II.4: ACCEPT WITH FIX (enlarge K₀ by σ₀R; causal Pythagoras correct).
- T3.4-tr (terminal step only): ACCEPT WITH FIXES. E_{:,K} independent of E_{<K}; post-leak transposes scaled by L̂_KK, ‖s_K‖ ≤ Σ‖ã_t‖; pre-leak transposes through finite-dimensional ξ. Fixes: Region B conditional mean off by ≤ σ₀S₀ + o(1), choose σ₀ with (2M/√(q*/2))·2σ₀S₀ < η; κ min over M and 4MR; allow exact zero pivots in U^pre; Ω_{r₁} leaves the leak split (β, σ) free (Schur variance and mean invariant).
- Repaired T3.5 Φ: ACCEPT.
- T3.5-sharp: ACCEPT WITH FIXES. Must fix: selector θ̂^{(k)} uses min_i dist(…) < δ/2, must be max_i (as written the counterexample fails). a^{(n)} = Ag¹ = m g¹ + s₂a₂ is not N(0, I_n): redo Step 2 conditionally on g¹ (entries N(m g¹_i, s₂²), s₂ ∈ [1/2, 2]; bounds unchanged). τ̂_m = 2 sin²(πmδ/2)/(π²m²δ) (only upper bounds used). Part (3) needs a decoder at every n. Rest checks (γ(U) ≤ 6/800; Paley–Zygmund P ≥ 1 − 3/(2n); perturbation 3δ/(16n^{3/2}L) < δ/(2L)). Improvement: failure whenever limsup(−log α_n)/n = ∞.

## Certified verdicts
### T2
- Naive extension of Thm 4.2: REFUTED (3.2, T2-A).
- PROVED (square): Lemma T2.1; Reduction Lemma T2.2 (all-degree (H-cont) rate ⇔ MomBddFast ⇔ ZdotSumMomFast); T2.3 with repaired (iv); program-level sufficient conditions with arbitrary interleaved transposes: T2.4 (locally jointly PL(p) φ, ψ, locally Lipschitz Φ; needs the G9-limit = θ* lemma), T2.5 (locally jointly Lipschitz φ, (H-cont) ψ any degree, Φ continuous at θ*), T2.6 (all-u exact identities at opposite-class zero pivots, under T2.3 admissibility). None bounds Ż^sum termwise. Weaker conditions fail: T2-G (θ-Lipschitz cannot be dropped), T2-H (all-u identity cannot be weakened to a full-space a.e. identity), 3.2 and T2-A (u-PL cannot be dropped).
- VarDim versions: sketch level.
- OPEN: a program-level iff; PL(p ≥ 1) φ with non-PL ψ or non-Lipschitz Φ (obstruction: moment tails uniform in ϑ for moment-free globally PL(p) families; the Lipschitz-in-W argument breaks once p ≥ 1); bounded-kink-density PExpr (ReLU backward); reduced-space (H2)(a′-red) version of T2.6.
### T3
- PROVED: T3.1, T3.2, Cor T3.1b; T3.3 under execution-level NCPI + DirFlatFast; Prop T3.3-exp; T3.4-exp (C3 family, σ(g¹)-measurable α_n with P(|α_n| < e^{−Cn}) = O(n^{−s}) for some C survives every continuous-at-θ* decoder for all (H1)+(H2)(b) tests); T3.4-gen (every OneOrientation multi-step program with floor P(L̂_kk < e^{−C_k n}) = O(n^{−s})); T3.4-tr with fixes (NCPI before K, terminal step K with floor ∀c, each opposite-class use after max X_K or a pre-leak parameter-free positive pivot preceded by no inexact pivot of opp(K)).
- REFUTED: C3 (zero innovation); T3.5 (L̂ > 0 a.s. not enough); T3.5-sharp with fixes (any deterministic super-exponential α_n fails).
- Exact boundary on the C3 family, deterministic α: rate survives iff limsup_n(−log α_n)/n < ∞; sharp for the OneOrientation class.
- OPEN: general multi-step Regime II with transposes (cascaded Regime II steps on the same matrix; obstruction: the e^{+Cn} smoothing Lipschitz constant amplifies the O(n^{−1/2}) gap ã − E and the leverage error); θ-dependent pre-leak opposite-class inputs or ones behind an earlier inexact pivot; ∀c vs ∃C floor for transposed terminal steps; program-level replacement for NCPI and DirFlatFast; the Regime II–III boundary outside the C3/OneOrientation classes.
