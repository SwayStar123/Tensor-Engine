# P449d2 referee (native Opus, 2026-12-09): T6, T7, T8 retry, answer P449d2-neon.md

Bottom line: T6 and T8 hold (cross-reference and wording fixes only). T7 sufficiency holds. T7 necessity is not a characterisation: moment-free programs only, and it rules out convergence to a finite limit, not moving-centre tracking. CE 7.7 correct only within the moment-free class; with moment feedback its edge is necessary (sketch). One false parenthetical in Thm 7.1-Nec(2).

## T7
- Lemma 1.1 (active-window leverage): ACCEPT. Convention II κ ≡ 1, θ_k = √(n_oin/n_oout); U_n is Ũ_n padded with zero rows; (P_U)_ii ≤ 2H‖Ũ_i‖²/n_o ≤ 2H√M̃₄/√n_o, no N_n.
- Prop 1.2 (no positive-probability union bound over N_n rows): ACCEPT as an audit. `projected_innovation_concentration` (RowConcentration.lean) takes a window r ≤ n with an n-independent constant, needs P_ii ≤ ½ on all rows (Lemma 1.1(3) deterministic). Null-set steps add zeros only.
- Thm 7.1 (sufficiency on B_R(E_Stein), reordering union U_R): ACCEPT WITH FIXES. Part (1): Stein coefficient γ_e(n)·[window averages] right (correction x_t√(n_oin/n_oout)avg(gᵗx_k)/avg(x_t²)); only edge ratios enter; γ_e = 0 handled. (3)–(5) fine. Fix (2b): "realLimit independent of π for every n ∈ ℕ^C" overclaimed; correct: for n ∈ B_R(E_π₁) ∩ B_R(E_π₂) the centres agree, so the centre is well defined on U_R; K = max_π K_π stands.
- CE 7.6 (G-var-only edge set insufficient with moment feedback): ACCEPT, recomputed (Ẽ^{G-only} = ∅; Ave_d(u₂) = d̂_n = √(n_c/n_d)avg_c(g¹h²); d̂_n ≳ √m/(2 log(m²+2))√(2/π) → ∞; R_N disjoint; Kronecker density; Φ continuous at (θ₁*, 0) via gate |θ₂| > 2^{−N}; φ₂ (H1) D_r ≡ r; Z₀ = ∅). Consistent with Thm 7.1 (n = (m², m) outside U_R).
- Lemma 1.3 (Dyck structure of refocusing trees): ACCEPT.
- Thm 7.1-Nec: ACCEPT WITH FIXES. (1) reduces to CE 7.1. (2) correct (Wick terms ≥ 0, Dyck-consistent tuples E[Π] ≥ 1, nested product of E[M_s M_r′] = √(n_oin(s)/n_oout(s))I; hypercontractivity E X⁴ ≤ 9^d(E X²)², d = 2ℓ; Paley–Zygmund ≥ 1/(16·9^{2ℓ−1})).
  - FALSE parenthetical (must fix): "α_T(a) > 0 whenever (b→a) not in Right(T)" fails for |C| ≥ 3: classes a, b, x; r (A^{−τ}: b→a), r′ (C: a→x reads gʳ), s (Cᵀ: x→a reads g^{r′}), k (A^τ: a→b reads gˢ); r ∈ S̃_k, (a→b) ∈ Ẽ, Right(T) = {k: a→b, s: x→a}; M_T = √(n_x/n_b), α_T(a) = 0; n_a = m², n_x = n_b = m gives M_T ≡ 1. Correct: #{w ∈ Right(T): o_in(w) = a} > #{w: o_out(w) = a}, or no w ≠ k with o_out(w) = a.
  - Scope: moment-free only; rules out tightness (finite limit), not moving-centre tracking (CE 7.1: Ave = γ_n χ²_{n_a}/n_a has sd √(2/n_b) → 0, tracks γ_n); needs Nelson hypercontractivity (not in Mathlib or the formal tree; formalisation note unfounded).
  - Characterises nothing exactly: for moment-free usage graphs, convergence for all admissible φ holds on schedules eventually in U_R and requires every M_T bounded; Example Y shows the first inclusion strict.
- CE 7.7 (Example Y): ACCEPT within the moment-free class (g³ = γ_n α̂₃ φ₂(g¹) + σ̂₃(I − vvᵀ)ζ; R_ij = −w_iw_j; Mehler variance algebra; γ_n^{−2} = n_c/n_d cancels to O(1/n_d); four Taylor pieces). With moment feedback (T7's class) the edge c→d is necessary — sketch: θ₁ = avg_c ψ_pair(g¹, g³), gate θ₂ = avg_c g¹, Φ₃ = H(N) on {|θ₂| > 2^{−N}}, H ↓ 0; φ₄(v; θ) = v + θ₃S(v, θ₁), S returning sign(u_j) of the decoded pair with second entry v (positive pivot, (H1) D_r = r); φ₁ = φ₂ ≡ 1, φ₃ = id; d̂_n = γ_n^{−1}[avg(g¹g³) + θ₃ avg|g¹|], second term ≳ √(n_c/n_d)H(n_c) → ∞ for slow H. Fix: executive table and §1.3 summary must say "moment-free" wherever REFUTED.
- Prop 7.1-MF (moment-free zero/relation/rank stability on unbalanced boxes): ACCEPT.
- Cor 7.2 (repaired): ACCEPT (rms→rms bound C_rms = 3 + √R; null-set avoidance via Prop 7.1-MF(2)).
- Lemma 7.3A: ACCEPT. Lemma 7.3B: ACCEPT.
- Thm 7.3(2) (repaired): ACCEPT (companion hypothesis formal; sufficient condition (i)–(iii) valid, Z̃₀ = ∅ excludes referee 2's counterexamples). Minor: spell "(H2)(b) at u_van = 0" as |F(u_pos, v_van; θ) − F(u_pos, 0; θ*)| ≤ ω_r(u_pos).

## T6
- Lemma 6.0: ACCEPT.
- Thm 6.1: ACCEPT WITH FIX (Case 3 on class windows checks: row variance s_n²(1 − P_ii) ∈ [q*/4, 2q*], τ ≤ C₃(δ′ + n_o^{−1/2})). Fix: "Lemma 1.1(1)" citations (Step 2, Thms 6.3, 6.4) point at the wrong lemma; intended is P446b's L¹ → L^m lemma under polynomial domination (true by Vitali).
- Thm 6.3: ACCEPT (same cross-reference fix).
- CE 6B strengthened: ACCEPT, recomputed (d*₄ = ρc_αp^{(α−1)/2}, E|Ż⁴|^q = (ρc_α)^q p^{1 − q(1−α)/2}, blow-up iff q > 2/(1−α); α = (q−2)/(2q) for every q > 2; 5000^{1/4}/8 = 1.0511 > 1.5001 ln 2 = 1.0398). Refutes only the box-uniform/continuity form.
- Thm 6.4: ACCEPT (same fix). Prop 6.5: ACCEPT (floor profiles in 𝓑_R; det G* = σ^{−2(|S|+1)} det C* q*; B_R star-shaped about 1).

## T8
- CE 8.4: ACCEPT (level set D_m(ω) = {Z_m = Z_m(ω)}: P₀({ω})|Z_m(ω)| ≤ E|X_m| = 1/(m log m)).
- §5.2 Lean statements vs formal/.../ConditionalTails.lean, differences: answer moving centres vs file constant c (reduction noted); answer ℝ with volume.restrict(Ico 0 1) lacks an IsProbabilityMeasure instance, the file's unitInterval avoids this; file states (3)⇒(4) for an arbitrary base coupling (stronger); file has two iffs with CvI SummableRate vs answer's TFAE; file's Cor 8.2 only tails ⇔ complete (answer adds product-coupling a.s.; correct, already as_coupling (2)); Cor 8.3 only in the file; both quantify couplings over Type u.

## Certified verdicts
- T6: PROVED (Lemma 6.0; Thms 6.1, 6.2, 6.3, 6.4 with the global polynomial bound in u_Z; Prop 6.5). REFUTED: naive box-uniform Thm 1.3 (CE 6A, 6B); box-uniform Thm 4.2 for every test degree q > 2 (CE 6B).
- T7: sufficiency PROVED (Thm 7.1 with (2b) restricted; Prop 7.1-MF; Cor 7.2; Thm 7.3(2); Lemmas 7.3A/B). REFUTED: G-var-only edge set with feedback (CE 7.6). Necessity: Thm 7.1-Nec(1), (2) for moment-free programs, as non-convergence to a finite limit, parenthetical corrected. OPEN: moment-free gap between U_R and polytope {M_T ≤ R}; the characterisation for the feedback class (which E_Stein edges decoders make necessary, incl. in(k) = ∅ steps where Zʳ has nonzero mean); necessity in the moving-centre sense.
- T8: PROVED (Thm 8.1, Cors 8.2, 8.3, CEs 8.1–8.4).
