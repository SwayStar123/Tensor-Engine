# P449c referee (native Opus, 2026-12-09): T4, T5, answer P449c-neon.md

Short answer: both headline results certifiable. The T4 proof beats the Cauchy–Schwarz inflation step and uses neither (MDT) nor (LND). Thm 5.2 is correct once one non-essential step (Step 2) is replaced. Corollaries, Thm 5.4 and overclaims need fixes.

## T4
- Def 4.1/4.2 (APL maps, anisotropic degrees): ACCEPT. Special cases check (PL(p), φ′(x₁)x₂, φ′²x₂², SiLU′(x₁)x₂x₃ is PL(2) so isotropic 1/6 right). Isotropic case reduces to β_graph exactly (d_rem ≤ (p+1)max d, d_grow = (p+1)max d). β_aniso ≤ 1/d_g(s).
- Lemma 4.5: ACCEPT (v̂^r ≤ v̂, rγ_j ≥ θ_j, CS + weighted AM–GM).
- Thm 4.1 / Cor 4.2: ACCEPT WITH FIXES; no step fails.
  - Step 3: R = A + B, A in weighted ℓ2(w^{1−d}), B in ℓ1. Cross term (1/√n)⟨G_s, Δh^{t−1}⟩: A part Σ|G_s|A^h ≤ (ΣG_s² w^{2(d_h−1)})^{1/2}‖A^h‖_{ℓ2(w^{1−d_h})}, needs only avg w^{2d_h(t−1)} ≤ M₀ (exponent 1/d_h(t−1) ≥ β_graph), not max w; B part ≤ ‖G_s‖_∞‖B^h‖₁/√ν ≤ √Y(Y^{d_h}/ν)^{1/2}. Both O(√Y) whatever d_g(k), k ∈ in(t−1). The old proof lost exactly here (bounded ‖R^k‖₂ by max w^{d−1}√Y).
  - 3A weight bookkeeping d_i + Σγ_j d_j ≤ d_rem ≤ d_h; 3B Hölder exponents in all four cases; 3C (4.7) from Lemma 2's identity + (4.2), Σ_s(A_coeff)_{r,s}û_s = P_V h^{r−1}/√n; IH closure uses d_h(r−1) ≤ d_g(t) for r ∈ S̃_t^⊥.
  - No hidden (LND): A_coeff never inverted; γ from Stein (Lemma 3, no inverse); Gram estimates only upper bounds on α, λ; û by Gram–Schmidt with zero vectors allowed. No hidden (MDT).
  - Adversarial program (no β < β_graph found): g¹ = A₀1, h¹ = ReLU(g¹)^{p+1}, g² = Ah¹, g³ = Aᵀg² (d_g = p+1), g⁴ = g⁵ = B1 ((B,+) Gram singular, LND fails), h⁵ = g³ + g⁴, g⁶ = Bᵀh⁵ (d_g(6) = 1, MDT fails), PL(q) test on g⁶. Conditional on B1, g⁶ Gaussian with variance ‖h⁵‖²/n plus a common shift: β = min(1/(p+1), 2/(q+1)) = β_graph. β_uncond strictly smaller (p = 1, q = 2: 1/3 vs 1/2). The theorem is strictly stronger than the given.
  - Fixes: (i) Lemmas 3, 6a, 6b, Cors 1a/1b cited "verbatim" but applied to APL maps with (A3) μ-weights and heterogeneous degrees — write APL versions (mollification keeps (A1)/(A2) and the Stein bound on γ; limit continuous in Θ; truncated-row nets in Step 2(3)–(4)). (ii) State that inherited P445b lemmas are CG-refereed only.
- Cor 4.3: ACCEPT WITH FIXES. (1) MLP degrees right (u: 2p+1, b: p+1); "sharp 1/(2p+1)" needs Thm 5.4's witness. (2) Post-activation ResNet: lower bound only. Pre-activation ResNet WRONG for p, p_loss ≥ 1: x^L = x⁰ + Σφ_j(g^j) has degree p+1, so d(u^L) = (p_loss+1)(p+1) and d_h(u^ℓ) = max(p + (p_loss+1)(p+1), 2p+1). (3) SwiGLU correct.
- Remark 4.4: (1) correct if zero-γ solution required for every Θ ∈ B_K; (2) "sharp, attained by monomial witnesses" unproved.
- §4 necessity examples: correct (balanced box μ₁ ~ N(0,1); e^{|x|}; (A3) Bernoulli; Pareto; heavy-tailed initial vector). Item 2 "increasing any monomial exponent strictly reduces β" overclaimed.

## T5
- Lemma 5.1 (Dyck words): ACCEPT. (1) every Wick term ≥ 0 (entry covariances ≥ 0 under reuse), canonical pairing c_can δ_ij; (2) Poincaré O(1/ν); (3) row exchangeability + hypercontractivity E P₂₁⁴ ≤ 3^{4L}C₀²n⁻²; (4) WᵀW Dyck, limit via T2 + UI. "Elementary Wick-counting shortcut" heuristic.
- Thm 5.2: ACCEPT WITH FIXES (topology-level attainment holds).
  - Case 0 correct (g^{s*} = M1 exactly N(0, τ²I) marginally after reuse; tilt).
  - Step 1: projection trees give exact Dyck operators g^{s_i} = M_{r_i}ᵀP_iM_{r_i}h^{r_i−1}; index ranges disjoint (s_{i−1} ≤ r_i − 1). Write the induction out.
  - Step 2 UNPROVED ("∂U/∂u_j ≥ 0, γ* ≥ 0, ∂U ≥ c_can"): α coefficients can be negative; cross-stage Onsager terms have unknown sign. Only used to make κ(T) finite. Fix: κ(T) := min(T, (max_ρ E ReLU(Z̄ − T)^{p+1})^{−1}) (exponent −½ in 5c); κ → ∞ uniformly on K_R by continuity + Dini; delete Step 2.
  - Step 3 (rank-one decoupling) valid under reuse: only Z₀ = ⟨a₁, 1⟩/τ removed, Ã =d A, Ã ⊥ Z₀; every later use of M_{s′₀} covered by ‖Q(A) − Q(Ã)‖ ≤ C‖Δ‖ = O(M/√ν); stage correlations stay inside Ã, handled by union-bounded events on Ã.
  - Step 4: T1–T4 checked; η bookkeeping M^{D_{a−1}} ≤ M^{D_a}/M, M ≥ a₁ν^{β/2} ≫ ν^η polylog.
  - 5a correct (cost M² = (4/c_m²)(2R/κ)^β ν^β); 5b correct (E_seg on Ã's marginal law; H ≡ 0 kills hat and Onsager terms); 5c correct (Ż → 0 by CS given Lemma 6a(1); E_col uses only a column's marginal law, holds when M_{t*} reuses M_{s′₀} incl. transpose readout; q* = 1 analysis correct).
  - §3 counterexample g³ = Aᵀ1: not excluded by liveness but by the S̃ restriction in §1 (supp_h(2) = ∅ so S̃₃^⊥ = ∅, d_g(3) = 1, not p+1). The §3 prompt line is stale relative to §1. Principled (formal data dependence makes γ_{t,r} ≡ 0 for every map). Answer must add a remark.
- Cor 5.3 (per-topology a.s. schedule iff): ACCEPT (⇐ Cor 4.2 + BC; ⇒ witness with c₀ = c under product coupling, second BC).
- §3.1 mechanisms: M1 ACCEPT; M2 ACCEPT (E[G₂|λG₂|] = 0 ∀λ, β ≥ 1/2; upper 1/2 from fresh G₃ hat and d_h(1) = 2; instanton count n^{1/2}); M3 ACCEPT WITH FIXES (Bolthausen identity and sign correct; only upward deviations shown — add lower tail at rate n^{1/2}); M4 ACCEPT.
- Thm 5.4 (fixed-map instanton attainment): ACCEPT WITH FIXES (CG, sufficient only). Hypotheses not well posed ("non-chain inputs have δg^{s′} = O(M/√ν)", "no moment perturbed by more than o(1)", "sub-DAG whose intermediate Nonlins inside support trees are linear" are about random quantities or undefined) — restate as checkable conditions on (𝒯, Φ). MatMul-bottleneck case with M_{t*} reusing M_{s₀} (Cor 5.5): prove δh₁ approximately independent of ṽ = ã₁. Cor 5.5 (β = 1/(2p+1) exactly) CG. "Covers plain ResNets" not shown.

## Certified verdicts
- T4: PROVED. Thm 4.1 / Cor 4.2: β(𝒫, ψ) ≥ β_aniso (= β_graph isotropic) for live VarDim NETSOR⊤⁺ APL programs on 𝓑_R, no (MDT), no (LND). New part (Step 3) complete; inherits CG status of P445b Lemmas 1–3, 6a, 6b in APL versions.
- T5: PROVED at topology level: Thm 5.2 (with capped κ): every live topology, any matrix reuse, inf_Φ β(𝒯, Φ) = β_graph(𝒯), attained with any exponent constant c₀ > 0; Cor 5.3; no topology-forced cancellation.
- T5 at map level: OPEN. M1–M4 valid obstructions (M3 lower-tail fix); Thm 5.4 CG sufficient condition.

## Must-fix
1. APL versions of Lemma 3 (mollification, γ bound), Lemmas 6a/6b (continuity in Θ under (A3)), Cors 1a/1b with truncated-row nets.
2. Pre-activation ResNet degrees in Cor 4.3(2).
3. Prove or remove Remark 4.4(2) sharpness, §4 item 2, gradient-norm "sharp".
4. Thm 5.2: drop Step 2, capped κ(T); write Dyck-tree induction and index disjointness.
5. Remark on §3 g³ = Aᵀ1 under §1's S̃.
6. M3 two-sided deviation.
7. Thm 5.4 checkable hypotheses; Â-coupling when M_{t*} reuses M_{s₀}.
8. Remove overclaims ("complete, unconditional, sharp concentration theory", "T4 and T5 closed", ResNet in Thm 5.4, transformer clamping plan "immediate").
