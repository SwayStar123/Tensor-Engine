# P449d referee (native Opus, 2026-12-09): T6, T7, T8, answer P449d-neon.md

Bottom line: T8 fully correct; T6 holds (varying zero-pivot partition compatible with C6/C7; CEs 6A, 6B valid; main local theorem proved only as a change-list against P446b); T7 plausible but overclaimed (sufficient conditions, not exact characterisation; main proof depends on an unwritten refactor). Cited Lean lemmas `ratioFilter`, `exists_profile_near`, `condMean_deviation_mul_le_tail`, `condMean_complete_of_tails`, `ae_tendsto_of_summable` exist.

## T6
- Lemma 6.0 (class factorisation): ACCEPT WITH FIX (null sets: N_F' = {u_o : ν(N_{F,u_o}) > 0}; for N_k use {u_o : ν(section) = 1} or Tonelli).
- Thm 6.1 (local VarDim repaired Thm 1.2): ACCEPT WITH FIXES. Case 2 (dead pivot) algebra correct (d̂_n CS bound; ξ = (UᵀU)^{−1/2}Uᵀz ~ N(0, I) independent of the past; (P_U z)_i = √(κ_opp/n_o) x̃_{U,i}ᵀD̂^{−1/2}ξ gives n_o^{−q/2}). Non-reuse keeps later Grams non-degenerate near ρ (what produces 6B's spike, excluded). Fixes: Case 3 "verbatim P446b" must be written on class windows; rename r_k ∈ (0, ρ_{k−1}] (ratio vs radius clash); ratioFilter is comap(r(·), 𝓝ρ̄) without m_n → ∞, so "eventually O(m^{−s})" steps in ∃K form.
- Thm 6.2 (box-uniform, partition varying with r): ACCEPT. X_n independent of partition; two-tail comparison along ⌈jr′⌉; finite cover of compact B_R. No uniformity of (H2)(a′-red) or radii needed. Against C6/C7: at ρ = 3/2 the C6 test 1{u₃ ≠ 0} fails DeadOsc, index 3 not in Z_ex (x₃ = (θ − 3/2)u₂ not a multiple of x₁ = 1 for θ ≠ 3/2); C7 test discontinuous at θ*. Witness C6 with f = 1_{B_null}(u₁) + u₃⁴ checks. 6B shows non-reuse needed.
- CE 6A: ACCEPT (q*₅(r) = (ρ − ½)²ρ; Z⁶ ~ N(0, ρ² + ρ); Φ continuous at every θ*; P(m < ½) → ½; R_{n_k}(r(n_k)) = Ω). Meets (†); correctly not Thm 6.2 (index 5 inexact at r*, B reused by g⁶). Relies on refereed C3 coding.
- CE 6B: ACCEPT, including vs Thm 4.2: q*₃ = p(ρ); d*₄ = ρE|N|^{5/4}p^{−3/8} = ρE[φ₄′(Z³)]; E[(Ż⁴)⁴] = ρ⁴c⁴p^{−1/2} → ∞ while E[(Z⁴)²] → 0. (H-cont)_r at every r incl. 3/2 with D_r = 1{u₂ > 1/r − 1}. Refutes the box/continuity conclusion of Thm 4.2 with a degree-4 test; not the local fixed-ratio statement (both sides 0 at 3/2). Fixes: "k ≥ 1000" should be k ≳ 5000; strengthening: φ₄ = |u|^α sign gives E[Ż^q] ~ p^{1 + q(α−1)/2}, blow-up iff q > 2/(1 − α), so every test degree > 2 fails (α = ¼: threshold 8/3).
- Thm 6.3 (local VarDim Thm 1.3): ACCEPT WITH FIX (port must be written out; consistent with 6A, 6B).
- Thm 6.4 (constant Z₀ + pointwise (H2)(b)): ACCEPT WITH FIXES. Density-continuity induction sound; constant Z₀ keeps S_U-Grams PD on compact B_R. Fixes: Transfer uses |F| ≤ C₀(1 + ‖u_P‖ + ‖u_Z‖)^{p₀} globally in u_Z near θ* — add as hypothesis; cite Lemma 1.3(1) cutoff exactly for perturbations δ_j‖u_P‖.
- Prop 6.5 (rigidity): ACCEPT (B_R path-connected, Z_k clopen).
- T6 verdict: PROVED (modulo writing out cited ports). Survives Thms 6.1/6.2 (box-uniform rate, partition may vary with r, hypotheses at every r ∈ B_R), 6.3, 6.4 (+ global polynomial bound in u_Z), Prop 6.5; naive (†) REFUTED by 6A, 6B.

## T7
- §7.1 formulas: ACCEPT (Convention II backward-after-forward √(n_c/n_d); Convention I n_c/n_d; Convention I forward-after-backward avg φ′(g′), blows up as n_c/n_d → 0 = CE 7.3; leverage bound correct).
- Lemma 7.0: ACCEPT.
- Thm 7.1 (Convention II): ACCEPT WITH FIXES; statement plausible, proof a sketch. "Exact characterisation" false: Stein-graph box only sufficient (g¹ = A^fwd 1, g² = A^bwd 1: edge c→d unnecessary). Refine edges to support-reachable opposite uses (as G9's S̃) with tightness "for every usage graph some φ fail", or drop "exact". Needs unwritten active-window refactor of M₄, D_n; check no union bound over N_n rows when N_n super-polynomial. Part (4) plausible, write out. Part (5) correct. L_D count and Borel–Cantelli correct: L_D needed only for uniform a.s. and moments, not rates.
- Cor 7.2: ACCEPT WITH FIX. First failing step: needs moment-free zero-pivot exactness / rank stability on unbalanced boxes (Thm 2.1 square, balanced analogue only); state and prove.
- Thm 7.3 (Convention I): ACCEPT WITH FIX: boundary hypothesis "(H2)(b) at u_k* = 0" informal; state as (H1-comp) of the companion program in σ at σ* = 0.
- CEs 7.1–7.5: ACCEPT (7.1 Ave = √(n_c/n_d)χ²_{n_c}/n_c, cos test oscillates; 7.4 trivial; 7.5 Mills, Chebyshev 648/n₁, second BC). Label stretched-exponential remark heuristic.
- T7 verdict: PROVED as sufficient conditions; "exact characterisation" REJECTED.

## T8
- Thm 8.1 ((1)⇔(2)⇔(3)⇔(4)): ACCEPT. (4)⇒(2): εP(D) ≤ ∫_D E[Y|B] = ∫_D Y, Y ≤ ε/2 + Y1{Y ≥ ε/2}, so P(|E[X|B] − ℓ| ≥ ε) ≤ (2/ε)∫_{|X−ℓ| ≥ ε/2}|X − ℓ|, any coupling, any version. Referee inequality follows with ‖X − ℓ‖_∞ ≤ 2‖ψ‖_∞. (2)⇒(1): first BC, any coupling. (3)⇒(4): fixed sign η; typewriter sets J_m with λ(J_m) = p_m covering every u infinitely often; P(F_m) ≤ 2I_m/ε, ∫_{F_m}Ỹ ≥ ¾I_m so E[Ỹ|σ(F_m)] ≥ 3ε/8 on F_m; a.s. contradiction.
- Cor 8.2 (bounded): ACCEPT (⇒ via product coupling, B_m = ℱ, second BC).
- Cor 8.3 (Hölder, ΣP^{1−1/r}, incl. ΣP^{1/2} with L² bound): ACCEPT.
- CEs 8.1 (E|X|^q = (log m)^{q−2}/m, Σ1/(m log m) = ∞), 8.2 (exponent 1 − 1/r sharp), 8.3: ACCEPT. 8.4: ACCEPT WITH FIX: "minimal B_m-set containing ω" need not exist; use D = {Z ≥ Z(ω)} ∈ B_m, Z(ω)P({ω}) ≤ ∫_D X ≤ E|X|; label atomless-marginals remark heuristic.
- Formalisation: statement (1) quantifies over all probability spaces — fix a universe in Lean; "zero black boxes" contradicts 6A's Lusin–Souslin coding.
- T8 verdict: PROVED. Thm 8.1: universal conditional a.s. ⇔ Σ_m ∫_{|X_m−ℓ_m| ≥ ε}|X_m − ℓ_m| < ∞ ∀ε (exact iff for unbounded L¹, moving centres); Cor 8.2; Cor 8.3.

## Must-fix
1. T7: drop "exact characterisation" or refine E_Stein with worst-case-over-φ necessity.
2. T7: write the active-window refactor; prove no union bound over N_n rows.
3. Cor 7.2: moment-free zero/relation stability on unbalanced boxes.
4. Thm 7.3(2): formal boundary hypothesis.
5. Thms 6.1, 6.3: write Case 3 and the Thm 1.3 port in full.
6. Thm 6.4: global polynomial bound in u_Z; exact cutoff lemma.
7. CE 6B: constant; scope; every degree > 2 strengthening.
8. CE 8.4: replace minimal-set argument; label heuristics.
9. Formalisation section: reconcile "zero black boxes"; universe for Thm 8.1(1).
