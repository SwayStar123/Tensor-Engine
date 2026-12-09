# P446 referee reports (two native Opus referees, 2026-12-09)

## Referee A: Target 2 (§3) and the §0/§1 pieces it uses

| Item | Verdict |
|---|---|
| §0.2 recursion, μ_P ~ Lebesgue, μ_k = (ι*)_* μ_P | ACCEPT |
| Lemma 1.1, Lemma 1.2 | ACCEPT |
| Thm 2.1 (1) uniform zero stability, (2) rank stability, (3) Gram kernel/rank | ACCEPT |
| Lemma 2.2 (VarDim null-set ratio invariance) | ACCEPT WITH FIXES (state for Lean's object: per-class scales σc, σc' ≠ 0 and any θ, θ': limLaw equivalent, same retained sets, zero/positive pattern, zero-step c*; class law = mask pushforward of the joint law) |
| Thm 2.3 (VarDim balanced box) | ACCEPT WITH FIXES (the local PrefixEvent extraction is a new one-line lemma: `(prefixInvariant_all (vardimDesign …) …).event` + `mem_comap`) |
| Thm 2.4 (⁺ rank stability) | ACCEPT WITH FIXES, conditional on Thm 1.1B: ι_K's argument is the prefix-projected θ; define v_a(θ) outside the ball or intersect the event; the "parameter-free y" remark needs y polynomially bounded or truncation; (2) only transfers an assumed relation |
| §3.3 "asRankStab implied: YES" | REJECT for TP3's literal any-collection form. Counterexample: h¹ = 1, g¹ = A1, θ_n = mean g¹, h² = θ_n 1, g² = A h²: (H2)(a'-red), (H1-comp) hold; ℋ = {h²} has rank 1 a.s., Z^{h²} = 0 has rank 0. Only prefix and terminal forms are implied. |
| §3.3 "prefix form EXACTLY sufficient" | Overclaim: sufficient (Thm 1.3), no necessity; "Place 1" omits TP3's problem (B) (σ̊ = 0 with σ > 0) and `lemma:zerofunStability`; TP3 proves rank stability inside its NETSOR⊤ induction, never assumes it. |

Lean facts checked: RestrictedAC per row on the full row; Ω independent of the test; `prefixInvariant_all` for every Design; `GenX.resampleGen_law` is a whole-array law equality; `continuousOn_realLimit`, `vardim_borel_balanced_rate` exist as cited.

Safe to formalise: square ZeroStab (C independent of f, f Borel, no growth), relation corollary, GramStab; VarDim NullInvariance, local PrefixEvent extraction, box ZeroStab / GramStab; Lemmas 1.1, 1.2.

## Referee B: Sections 0, 1, 2, 4, 5

Main question: feedback does not break Gaussian conditioning (θ_{n,k} is a Borel function of G_{<k}; no circularity). P76's induction extends when every zero-pivot step is exact.

- Lemma 1.1, 1.2, 1.4, 1.5: ACCEPT (1.5(3): use Lusin–Souslin; bin-count alternative is a sketch).
- Lemma 1.3: ACCEPT WITH FIXES (δ ≤ min(r₀², 1) in the statement; delete inline "Wait:"; norm constant).
- Thm 1.1B: ACCEPT WITH FIXES: (1) leverage display √(nΣ‖U_j‖⁴) → √(Σ‖U_j‖⁴); (2) G_r omits cross terms Ψ₀ D̄_r^p, Ψ₀^p D̄_r, D̄_r W Ψ₀: redefine G_r as a fixed polynomially bounded function times (D̄_r + D̄_r^{p+1}); (3) state the hypothesis recursion ((H1-comp) for φ_k at (μ_{P_{k−1}}, θ*_k) with ι_{k−1}; c_k(θ*) = c*_k derived); (4) "strictly containing (H2)(b)" is wrong (C3 satisfies (H2)(b) not (H2)(a'-red)); true: given (H2)(a'-red), every (H2)(b) observable is (H1-comp). G4 correctly covered (1{u₁ ≠ u₂} composes to 1{θu₁ ≠ 0}, fails (H1-comp)).
- Cor 1.1A: ACCEPT (add Φ_ℓ continuous at θ*).
- Thm 1.3: ACCEPT WITH MINOR FIXES (write the seed and (I5') rates on R_{k−1}; R_n often null, then vacuous; drop "sharpening P70 (18)" unless checked).
- **Thm 1.2: REJECT.** Counterexample (A, B independent, no transposes): g¹ = A1, m = mean g¹, h² = 1 + m g¹, g² = A h² (inexact zero pivot, A never reused: dead); g³ = B1; h⁴ = 1 + (g² − g¹), g⁴ = B h⁴ (zero pivot, c* = 1); test 1{u₄ ≠ u₃}. g⁴ − g³ = m B(A g¹) ≠ 0 in every coordinate a.s.: average 1, limit 0. Root cause: (I2) needs Z_ex inputs exact at finite width; fails when they read u_dead. Repair: Z_ex inputs must not depend on dead coordinates (else they are dead), hypothesis 3 as an envelope in (u_dead, θ), full positive-step proof with dead coordinates.
- §2.1 "(H2)(b) succeeds iff no inexact zero pivot's matrix is reused": REJECT (only "if", after the repair).
- Thm 1.4 (modes): ACCEPT WITH FIXES (1 + ‖u_i‖ ≤ 2S; drop the Thm 1.2 branch).
- C1, C1'', C2a, C2b, C3, C4, C5, C6, C7: ACCEPT (numbers checked). Missing: (H1) failing on a nonlinearity (e.g. h² = 1{m ≠ 0}1, g² = Bh²), a scalar map discontinuous at θ*, cite G2 for super-polynomial growth.
- Prop 1.5: ACCEPT (tautological).
- Thm 3.1: ACCEPT WITH FIXES (proof is a sketch: write the window-average Lemma 1.2 along ratioFilter and the cross-scale seeds).
- Thm 3.2: ACCEPT WITH FIX ((4) says "hypotheses only at ρ" but uses the box sup; use Thm 3.1 along the schedule; operator-norm tail P(‖A‖ > 1 + √R + t) ≤ e^{−n_d t²/2}).
- Thm 3.3: part 1 ACCEPT; part 2 depends on §3.
- Thm 4.1: ACCEPT WITH FIXES (sketch: controlled Lemma 1.2, smoothing bound, profile-uniform constants).
- Thm 4.2: square ACCEPT (frozen-program coupling, ‖A‖_op ≤ 3, degree ≤ 1 φ, ≤ 2 ψ; consistent with the open NoRS gap); VarDim sketch.
- Open list incomplete: necessity of (H2)(a'-red)+(H1-comp); repaired Thm 1.2; feedback with transposes on unbalanced widths; Thm 4.2 for p > 1.

Safe to formalise: Lemmas 1.1–1.5 (1.3 fixed), Thm 1.1B with fixes, Cor 1.1A, Thm 1.3 (restricted to R_n), Thm 1.4 (1.1B / 1.1A branches), Prop 1.5, C1–C7, Thm 3.3 part 1, Thm 4.2 square.
Not safe: Thm 1.2, the "iff", Thms 3.1/3.2/4.1 and 4.2 VarDim (sketches), Thm 3.3 part 2 until §3, Thm 2.4 and §3.3 wording.
