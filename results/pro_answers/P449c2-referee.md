# P449c2 referee (native Opus, 2026-12-09): T4, T5 retry, answer P449c2-neon.md (final draft lines 558–1062; first draft lines 1–557 checked where they disagree)

Headline: T4 and T5 topology level certified. At map level the new Hermite-order theorem (Thm 5.4) is correct and a real refutation. The "checkable" fixed-map Thm 5.5 is REFUTED as stated by a moment-feedback (RMSNorm-type) program; cause: Lemma 5.3's definition lets path Nonlins read perturbed moments. With a one-line fix to Condition (1), Thm 5.5 and all its (moment-free) corollaries survive.

## T4
- Defs 4.1/4.2: ACCEPT (cost bound fixed; "β_aniso ≤ 1/d_g(s)" used silently in 3B).
- Lemma 4.1 (Cors 1a/1b in APL form, truncated rows): ACCEPT (e^{−cu²} ≤ e^c e^{−cu}; r = 1 C₀ ≥ 4/c; r ≥ 2 (YN)^{1/r} ≥ Y iff Y^{r−1} ≤ N; constants independent of M since ‖G̃‖ ≤ ‖G‖).
- Lemma 4.2 (Lemma 3 in APL form): ACCEPT (mollify in x only; (A1) via (1+|x+εW|) ≤ (1+|x|)(1+|W|); (A2) factor (1+2|W|); ∂U/∂u_r ≡ 0 off S̃; γ bound uniform in ε, Θ, κ).
- Lemma 4.3: ACCEPT WITH FIXES ((3)(i) Cholesky row exists for singular Grams since b ∈ range(L); (3)(ii) uniqueness via 6a(b); (3)(iii), (4) compactness gives continuity of ℓ_c and Lemma 6b). Fix: Part 2(a)(b)(c) still "verbatim to P445b" (L²-only, acceptable); "removing all CG dependencies" overstated — Lemmas 1, 2, 4.5, (4.7) of P449c-neon still cited.
- Thm 4.1 / Cor 4.2: ACCEPT. Step 1 radii in causal order; Step 2 truncated-row net (Lipschitz ν^{(D′+1)/2}, truncation bias ≤ e^{−cM₀²Y}√ν); 3B every case rechecked; 3A d_i + Σγ_j d_j ≤ d_h; 3C cross term √(RM₀)C√Y (A) and M₀C√Y(Y^{d_h}/ν)^{1/2} (B). Neither (MDT) nor (LND) used.
- Thm 4.4 (neighbourhood semantic active set): ACCEPT.
- Cor 4.6: ACCEPT WITH FIXES. (1) MLP 2p+1, b-degree p+1, gradient norm d_obs = 4p+2; fix "d_g(b^{ℓ−1}) = d_h(h^{ℓ−1})" (at ℓ = 1 it is 1); b⁰ not computed (D = 2L−1) makes L = 2 value 1/(p+1) consistent; "adding globally APL forward moments preserves the bounds" overclaim (moments add 2/d_obs(f_j) terms). (2) post-activation correct; pre-activation corrected d(b^L) = (p_loss+1)(p+1), d_h(u^ℓ) = p + (p_loss+1)(p+1). Worked example u¹ = 2ReLU(g¹)(1+ReLU(g¹)²)² degree 5, β = 1/5 exactly via Thm 5.5(B) (moment-free). (3) SwiGLU correct.
- Necessity list: ACCEPT (E e^{|Z|} ≈ 2.774; Pareto examples; E min(20|Z|,1) − E min(|Z|,1) ≈ 0.98 − 0.63).

## T5 topology level
- Remark 5.1 (g³ = Aᵀ1 under §1's S̃): ACCEPT.
- Thm 5.2: ACCEPT. Dyck lemma by strong induction on s − r (sub-calls (r, v), (v, u) shorter; blocks [r, v−1], [v, u−1], {s−1} disjoint; P = (Mᵥᵀ P_mid Mᵥ)P_low ∈ 𝒟); chain blocks disjoint (s_i ≤ r_{i+1} − 1); Step 2 Dini (g_{T,r} continuous, decreasing), capped κ finite → ∞; Step 5 constant fixes applied. Residual: Step 4 and 5b–5c still cite P449c-neon (verified by both earlier referees).
- Cor 5.3: ACCEPT WITH FIX (quantifier): "every PL realization satisfies [a.s. ⇔ Σ exp(−c w^β) < ∞]" false for a realization with exponent > β_graph. Restate: (∀Φ: dev → 0 a.s. under every coupling) ⇔ Σ_m exp(−c w_m^{β_graph}) < ∞ ∀c > 0.

## T5 map level
- Prop 5.1 (M3 both tails): ACCEPT (g³ = λ₃G₃ + (‖G₂‖²/n)h¹ − λ₃⟨û,G₃⟩û, σ*² = 3/2; exponent 1/2).
- Thm 5.4 (Hermite-order dichotomy): ACCEPT WITH MINOR FIXES. γ₃,₂(λ₂) = f(λ₂²), f(v) = E φ₂′(√v Z), f^{(ℓ)} = 2^{−ℓ}E φ₂^{(2ℓ+1)}; single-spike cost β_jet = (2mr+1)/((2m+1)r(p+1)); competing mixed strategy costs (mr+1)/(r(m+p+1)), strictly larger ((mr+1)(2m+1)(p+1) − (2mr+1)(m+p+1) = mr((2m−1)p − 1) + m(2p+1) > 0); upper bound needs (p+1)β_jet > 1/2 (4mr+2 > 2mr+r). p = 1, r = 2: (4m+1)/(8m+4) = 1/4, 5/12, 9/20, 13/28, … reduced, 2/d gives d = 4 + 4/(4m+1) non-integer for m ≥ 1. Vandermonde solution unique up to scaling only. Fixes: Part 3 "≈ 3λ₃^{2r}" → (2r−1)!!λ₃^{2r}; non-constancy on [σ*, ∞) automatic by real-analyticity of λ ↦ E φ₂(λZ)² — say so; c₀, c_m each used for two constants. Refutes only an INTEGER effective degree; a real-valued effective degree not excluded.
- Def 5.2 / Lemma 5.3 / Thm 5.5: REJECT as stated.
  - First failing step: Lemma 5.3(1) "no moment read by φ_{t−1} is downstream of s₀, so δμ^{(t−1)} = 0" — Def 5.2 marks a moment downstream only if it reads a perturbed moment; a moment with pdeg_obs > 0 is itself perturbed yet may be read by path Nonlins under Condition (1).
  - Counterexample (all Readout (B) hypotheses hold): one class, g¹ = A₀1 (s₀), μ₁ = Ave(ReLU(g¹)⁴), μ* = 3/2, h¹ = ReLU(g¹)²√(μ*/max(μ₁, μ*/2)), g² = Bh¹ with B fresh (t* = 2), ψ = min(|g²|, 1). pdeg_obs(μ₁) = 4, μ₁ not "downstream", D_h = 2 > 1, β_aniso = 1/2, Thm 5.5 claims β = 1/2. But on {μ₁ ≥ μ*/2}, ‖h¹‖²/n = μ* exactly, so g² | h¹ iid N(0, μ*); Hoeffding + Cramér lower tail of μ₁ give P(|dev| ≥ ε) ≤ Ce^{−cn}: β = 1.
  - Fix: Condition (1) forbids every φ_{t−1}, s₀ < t ≤ b*, from reading any moment with pdeg_obs > 0 (redefine "downstream" to include them). Then Lemma 5.3(1) correct.
  - After the fix verified: chain induction (ℓ∞ pull-out η_a = η₀/2^a, (Q(A) − Q(Ã))h bound needs D_a ≥ 2, η ≤ (1−β)/2); Readouts (A)(i), (A)(ii); Readout (B) with Â coupling (Â =d A, ṽ independent of Â incl. M_{t*} = M_{s₀} or M_{s₀}ᵀ; ‖g̃ − ĝ‖₂ polylog).
  - Further fixes: Readout (C) branch (i) (f ≥ 0, D_f ≤ 2 max pdeg) shift claim wrong: for f = (g³)² on g³ = AᵀA ReLU(g¹)² the bulk adds Σ_{j≥2}Q_{j1}² → 1, shift constant μ_{Q²} = 2 not μ_Q² = 1; require D_f > 2 max pdeg or prove the bulk shift. Condition 2's ‖δg^{low}‖ bound is a random-event condition — make syntactic (g^{low} a fixed linear combination of G-vars with pdeg < D_a). pdeg depends on declared APL exponent sets.
- Cor 5.6 (true-backprop MLP exactly 1/(2p+1)): ACCEPT (moment-free; D₁ = p+1, Q = W_LᵀW_L, D_h = 2p+1, κ^h = (p+1)τ^{2p+1}μ_Q).
- Cor 5.7: ACCEPT ((1) D_ψ = 4p+2; (2) affine-Dyck g^{low} = W_Lᵀ(x^{L−2} + g^{L−1}), ‖δ‖ = O(M) ≤ M^p).
- §5 OPEN list: ACCEPT with additions ("generic polynomial chains" overclaim; add moment-feedback renormalisation — spikes neutralised by RMSNorm-type normalisation of Nonlin inputs — as an obstruction; bears on the transformer/RMSNorm next result, where β can strictly exceed β_aniso).

## Draft disagreements
1. Draft 1 Thm 5.5 (necessary condition under (LND) + C² Nonlins): proof cut off mid-Step 3 at line 557; final draft drops it; UNPROVED.
2. Draft 1 Prop 5.4bis (two-step iff; M4b exact 2/(p₁+2)): Parts 2, 3 correct; Part 1(⇐) cites a nonexistent "Theorem 5.6", routable through final Thm 5.5(B).
3. Draft 1 summary's exact pre-activation and SwiGLU 1/3 exponents via nonexistent results: unsupported. Final draft claims SwiGLU only as a lower bound.
4. Draft 1 M5/M6 and Thm 5.4 k-family agree with the final draft.

## Certified verdicts
- T4: PROVED. Thm 4.1: every live VarDim NETSOR⊤⁺ APL program on 𝓑_R (any reuse, singular Grams, APL moment feedback): P(|dev| ≥ ε) ≤ C exp(−cν^{β_aniso}). Cor 4.2: β ≥ β_graph, no (MDT), no (LND). Cor 4.6, Thm 4.4 as fixed.
- T5 topology level: PROVED (every live 𝒯, R, c₀ > 0: a PL realization with P(|dev| ≥ ε₀) ≥ c₁ exp(−c₀ν^{β_graph}); inf_Φ β = β_graph; Cor 5.3 with corrected quantifier).
- T5 map level: OPEN. Proved: Prop 5.1; Thm 5.4 (exact exponent min(1/r, (2mr+1)/((2m+1)r(p+1))); integer-effective-degree conjecture REFUTED); Thm 5.5 with strengthened Condition (1) and the (C) fix; Cors 5.6, 5.7(1)(2); pre-activation L = 1 example (1/5); necessity item 2; draft-1 Prop 5.4bis. Thm 5.5 as written REFUTED. Open: a general iff; multivariate Taylor jets of γ(Θ) across nested reuses; multi-coordinate and bulk instantons when single-row rays cancel; non-homogeneous maps with no leading ray; moment-feedback renormalisation; the (LND) necessary-gap theorem.
