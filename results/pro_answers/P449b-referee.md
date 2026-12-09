# P449b referee (native Opus, 2026-12-09): T2, T3, answer P449b-neon.md

Overall: T2 naive extension correctly refuted; T2.3 (square) holds after one hypothesis fix; T2.2 true but a uniform-integrability reformulation, not a characterisation. T3.1, T3.2, T3.4, CE T3.5 survive; T3.3 plausible but its hypotheses are execution-level. The "sharp four-regime dichotomy" is not proved; Regime II is proved for one 3-step program only.

## T2
- CE 3.2 vs Thm 4.2: ACCEPT, meets the hypotheses at uses 0–3. φ₂ = ρ(u₀ − t(m)), φ₂(·;0) := 0: for |m| ≤ r, t(m) ≥ t(r), so D_r(u) = 1{u > t(r) − r}, uniform on B̄(0,r), E D_r → 0; the blow-up t → ∞ makes the map continuous at θ* = 0. (H-cont) degree 0, no null set. φ₃ = sgn|u|^γ ≤ 1 + |u|, D_r = 2r^γ: (H-cont) degree 1. Scaling: g² ≈ n^{−1/4}, Ż coefficient ⟨g², x³⟩/‖x²‖² ≈ n^{(1−γ)/4} on ≈ √n spike entries, mom_p(g³) ≈ n^{−1/2 + p(1−γ)/4} → ∞ iff γ < (p−2)/p; bounded at p = 2 (consistent with Thm 4.2). Use 4: Var ≈ mom₄(g³) → ∞, avg e^{−g⁴²} → 0 vs 1. Naive statement REFUTED.
- Lemma T2.1 (unconditional FastRate answer moment bound): ACCEPT. Concerns fresh-part answer columns a_s = (I − Σq̃q̃ᵀ)E_s; spiky directions cost |⟨q̃,E⟩|^{2r}/n since |q̃_i|^{2r} ≤ q̃_i². 3.2's blow-up lives in the Ż coefficient times a spiky GS input direction, not in answers. Constants checked. Statement should say it uses the GenX resampling convention.
- Thm T2.2: ACCEPT WITH FIXES, downgrade to "reduction lemma": (1)⇒(2) special case (test |u_k|^{2r}); (2)⇒(1) UI transfer; (2)⇔(3) algebraic identity g^k = ΣL̂a + Ż^sum + Lemma T2.1. No program-level content. Step 1 cites "P76 Theorem A" (not a §2 given): cite Thm 2.1 / Thm 4.2 coupling. VarDim versions sketches.
- Thm T2.3 (square): ACCEPT WITH FIXES; VarDim (Step 3) sketch only. Hölder exponents and frozen-plus-deviation bounds check; with S = ∅ it is Thm 4.2's proof.
  - FIRST FAILING STEP (iv): independence of x̌_k from E_{:,t0}. A scalar θ_{n,j} reading g^{t0} used by φ_j, t0 < j < k, makes x̌_k depend on E_{:,t0}. Fix: no scalar read by any φ_j with t0 < j ≤ k depends transitively on u_{t0}.
  - "Checkable" overclaims: (i) syntactic; (ii) opposite-orientation rank stability at rate — execution property unless discharged by exact all-u identities ((H2)(a′)-type); (iii) DirFlatFast execution-level; (iv) syntactic, needs t0 ∈ S and others meeting (ii)/(iii). No (H2) beyond (ii).
  - Hierarchy (T2.4 item 6) false as stated: "RankStableOppFast ⊊ DirFlatFast" fails without pure-S input growth (answer's item 3: q₄ = (1 + g³)/‖·‖ not flat). Restate under T2.3 standing hypotheses; drop "four strictly ordered conditions".
  - Minor: Step 3 op-norm bound missing σ_m; "Theorem 2.3 (given in §2)" does not exist.
- CEs: T2-A ACCEPT (constants recomputed: E[w|a] ∈ [a²/3, a²/2], E[w²|a] ≈ 0.266a³, na → ∞, q₂ ≥ 3/(8√a) on S_a, |T_a|/n ≳ a^{3/14}, mom₄ ≳ a^{−1/7} ≈ n^{1/14}; φ₂ 2-Lipschitz, φ₃ no-atom indicator are (H-cont)). T2-B ACCEPT, relabel: shows conclusion rate cannot beat rank-stability rate, does not refute a rate-transfer theorem. Item 3 ACCEPT. T2-C (α = 2/q) ACCEPT (divergence ≈ log n/2^17). Item 5 ACCEPT (exponent (p(1−γ) − 2)/4). T2-F ACCEPT: refutes JointPL ⇒ ZdotMom even in probability, (M1) as in formalization.md (|⟨a₂, g³⟩| ≥ 1/50 vs π₂ + n^{−1/2} ≤ 2n^{−1/2}), (M2) at t = 3; wording "cancel up to O_P(1)". Item 7: C1b, C1c, C5, "Referee B" cited without statements.

## T3
- Thm T3.1 (local uniform GC iff): ACCEPT. ℚ-independence → T_k injective, ranges R_{n_k} disjoint; θ_code = θ*_code for at most one multiset (prob O(n^{−s−1})); Jankov–von Neumann selector; Φ continuous at θ*_code; failure lower bound (k + 1 − 3/4)n_k^{−s}. Nit: Φ branches firing at n ≠ n_k harmless.
- Cor T3.1b: ACCEPT WITH FIXES (spell out how Z_ex coordinates enter F via ι_ex; uniformity in θ of repaired Thm 1.2 Step 3 bounds, given all-θ oscillation hypothesis).
- Prop T3.2: ACCEPT.
- Thm T3.3 (Regime I, NCPI + DirFlatFast): ACCEPT WITH FIXES. Core works (compact family 𝒦_k with BBᵀ = C*; B̄ = L*(L̂^pop)^{−1}B̂ keeps causal pattern, B̄_jj ≤ √q*_j, ≥ c_j/2 under NCPI; Lipschitz-in-Γ net with measure fixed at Γ̄; regression of E_{U_all} on Ẑ = B̄E gives Ż*; decoders cannot see fresh column E_k, σ ≥ c/4). Fixes: NCPI, DirFlatFast are execution-level; example (c) L̂₃₃² = (8 − 2c²)/(17 + 6c − c²) ∈ [3/11, 3/5], not [15/16, 1] (NCPI still holds); "strictly generalises 1.1B" unverified (1.1B allows (H1-comp) tests with no u_Z envelope); cond_fluct_le with projected Gaussian, polynomial Lemma 1.4, (I4-Γ) for unbounded f not written.
- Thm T3.4 (Regime II): ACCEPT as a theorem about this one program. σ(g¹, g²) ⊂ σ(g¹, a₂), a₂ = Aq₂; no transposes, so a₃ = Aq₃ (q₃ adapted, ⊥ {1, q₂}) is independent of everything a decoder can read. Uniformity via a deterministic δ-net over (ζ₁, ζ₂, σ), σ ≥ e^{−cn}; union bound e^{3cn}e^{−nη²/2M²} with c = η²/(12M²). Fix: Pinsker TV ≤ C√r. Uses absence of Aᵀ. General Regime II NOT proved.
- CE T3.5: ACCEPT WITH presentation fix (U, ρ_n > 0 by Baire, Borel θ̂_n, ε_n, α(x_n) ≤ ε_n/(16n), α C^∞; on E_n dist((1+θ)a_i, Uᶜ) ≥ ε_n, perturbation ≤ (ε_n/8n)·6√n < ε_n; L̂₃₃ > 0 a.s.; meets every hypothesis incl. Φ Borel continuous at (0,0); also meets T3.3 hyps 1, 2, 4, so NCPI's floor cannot be weakened to L̂ > 0 a.s.). Fix: write Φ as a map of (m, y) decoding via T_n^{−1}, ψ_code^{−1}.
- Necessity examples: ACCEPT.
- "Sharp four-regime dichotomy" / "destruction only when…": REJECT as a general claim.
- Formalisability: overclaims for T2.2/T2.3 VarDim and T3.3.

## Certified verdicts
T2: REFUTED (naive), with a sufficient theorem; program-level characterisation OPEN. Survives: Lemma T2.1; T2.2 as reduction ((H-cont) all degrees + Φ continuous ⇒ [rate all degrees ⇔ MomBddFast ⇔ ZdotSumMomFast], square, plus in-prob version); T2.3 square with corrected (iv); CEs 3.2, T2-A, T2-B (rate sharpness), item 3, T2-C, item 5, T2-F.
T3: PROVED T3.1, T3.2, T3.4 (single program), T3.3 (under execution-level NCPI + DirFlatFast). REFUTED: a.s.-positive innovation insufficient (T3.5), zero innovation (C3). OPEN: general characterisation of which programs survive inexact-pivot matrix reuse.

## Must-fix
1. T2.3 (iv): forbid transitive dependence on u_{t0} of every scalar read by any φ_j, t0 < j ≤ k.
2. Fix hierarchy (pure-S growth inside (ii)); drop "four strictly ordered checkable conditions"; mark (iii), (ii)-at-rate execution-level.
3. Rename T2.2 a reduction lemma.
4. VarDim T2.2/T2.3: prove or mark sketch.
5. Replace citations outside §2 (P76 Thm A, "Thm 2.3", Lemmas 1.4/1.5, C1b/C1c/C5, Referee B) with exact statements.
6. T3.3: example (c) value; prove or drop "strictly generalises 1.1B"; write cond_fluct_le with projected Gaussian, (I4-Γ) for unbounded f.
7. Regime II as a theorem about the specific program (uses no transposes); withdraw the general dichotomy; pose general Regime II as open.
8. T3.5: Φ explicit Borel map of (m, y).
9. T2-B, T2-F wording.
10. T3.4: TV ≤ C√r.
11. Next target: ZdotSumMomFast (= MomBddFast) for locally JointPL / bounded-kink-density PExpr programs with interleaved transposes; T2-F shows a proof must control the basis-invariant sum.
