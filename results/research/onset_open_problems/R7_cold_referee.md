# R7 cold referee of RESULT.md (O1-O3, O8-O12)

Read order: RESULT.md, spec v2 §C, then W02/W08/W09 and R2/R4/R5 only for the claims below. Nothing was run; hand checks shown.

## Verdict: ACCEPT WITH CORRECTIONS

No sign that the engine concludes K_S = ∅ from a data event, or "k ∈ K_S" for O1/O8 without a per-pattern or stated premise
(§3 NZ, §5 Engine are sound as written). Defects: three labels stronger than their hypotheses, one engine sentence stronger
than its certificate, one false special case (O2 V = 2), two unlisted hypotheses (O12), one wrong iff (O12.4).

## Hand checks (all re-derived from scratch unless noted)

1. O12 deciding example: K = {0, 5}, k̄ = 6. Trace d′: 3 → (c₁, e = 1) 1 → x² pair gives 2·1 = 2 > 1, stays 1 through step 4 → at step 5
   (c₂, e = ½) ½. Then x′ = x² from n^{−½} takes n^{½}: exponent ½. "|K| = 2 steps" gives 1, no recompute gives 3. HOLDS.
2. m = −1 CE: y_k = (−1)^k x_k gives y_{k+1} = y_k + (−1)^{k+1}F_k, so S_k as stated. F_l = ls (ramp): x₂ = s, x₃ = s, x₄ = 2s, ... ≈ F/2;
   after saturation x_{k+1} − f/2 = −(x_k − f/2): 2-cycle at f/2 = 0.75ε₀ ± O(s). T_F finite, T_i = ∞. HOLDS only for s < ε₀/4 (|x| ≤ 0.75ε₀ + s < ε₀):
   that bound is missing (S-5).
3. CE-B: V = 2, gap g, label-1 step Δg = 2t·σ(−g), label-2 step Δg = −2t·σ(g): g₁ = t, g₂ = t − 2tσ(t) = −t·tanh(t/2). With z̄ = (g/2, −g/2)
   this is (−a, a), a = (t/2)tanh(t/2) = t²/4 − t⁴/48 + .... ⟨χ̊, z̄⟩ = a for label 1: c = 0, S = t²/4 + O(t⁴). HOLDS (the 2t normalisation
   is inferred, not stated in RESULT).
4. Ex 1.6: √(2/π) = 0.797885; 1 + 0.797885 + 4/π (1.273240) = 3.071125; product 2.45041. HOLDS. And 2Φ(x) − 1 ≤ √(2/π)x, so p₃ ≥ 1 − Ct for all t. HOLDS.
5. Two-point readout, V = 3, ℓ = 1, χ̊ = (−2/3, 1/3, 1/3), R ∈ {2 (⅓), −1 (⅔)}: 3dy = −2R₁ + R₂ + R₃. R₁ = 2: values {0 (1/9), −3 (4/9), −6 (4/9)},
   E sign = −8/9; R₁ = −1: {6, 3, 0} with masses {1/9, 4/9, 4/9}, E sign = +5/9. Total (1/3)(−8/9) + (2/3)(5/9) = 2/27. HOLDS.
6. Embedding row: row j has first-order update iff j occurs among N = (k−1)·B·P_in input slots: mass Σπ_j(1−π_j)^N. HOLDS.
7. C_m at β₁ = 0.9, β₂ = 0.95, p = p′ = 2 (a_l = (1−β₁)β₁^l, b_l = (1−β₂)β₂^l): C_m² = ((1−β₁)²/(1−β₂))/(1 − β₁²/β₂) = 0.2/0.147368 = 1.3571,
   C_m = 1.1650. HOLDS, but only as the k → ∞ supremum: with bias correction at finite k it is smaller (k = 2: 1.0004, k = 10: 1.012).
   Also Hölder proof of Thm O10.1(ii) and the maximiser w = ε/(−d), K(d,p) re-derived: HOLDS (K(−1, 2) = ½ matches `falling_step_cap`'s (1 + k)/(2√k) at small k).
8. O9 D(ρ): f(r) = (r + β₁)/√(r² + β₂), f′ = (β₂ − β₁r)/(r² + β₂)^{3/2}; bias corrections give √(1+β₂)/(1+β₁). D = ρf′ HOLDS; zero at ρ = β₂/β₁ as stated.
9. Sheppard: arccos(1/π)/π = 1.24685/π = 0.39689 vs quoted 0.39688. HOLDS. Sign scalar dead mass C(2,1)/4 = ½ at k = 3 = 1 − Φ(0): HOLDS.
10. O2 Thm O2.2, V = 2: χ̊ = (∓½, ±½), so c = ⟨χ̊, w⟩ = 0 iff w₁ = w₂ iff Pw = 0. The stated "(V = 2: iff w ≠ 0)" is FALSE as an iff (see M-5).
11. Not verifiable from RESULT alone: C3's ρ̄₂ = −λσ_h/√(π(‖x‖₁² + λ²σ_h²)), C2's −√(2/π)(1+a)/√(2(1+a²)), Λ-model masses. No model is stated.

## MUST-FIX

**M-1 (labels vs hypotheses, O1).** §0 row 2 and Thm O1.3 say PROVED "under (AN)", but §10 admits (AN) is proved only in T3's Lemma-G class.
Thm O1.1 is PROVED "decoupled decay allowed (§6)", yet §6's only support is Thm O3.1, COND and unrefereed.
- §0 row 2, verdict cell: replace "**PROVED** for continuous inputs (SGD ± mom; sign at B·T = 1) under (AN)" by
  "**COND on (AN)** for continuous inputs (SGD ± mom; sign at B·T = 1); (AN) proved only in T3's Lemma-G class".
- Thm O1.1 hypothesis list: replace "decoupled decay allowed (§6)" by "decoupled decay allowed only under Thm O3.1's COND (tangent continuity at the rescaled point)".
- §3 header of Thm O1.3 already says COND: keep; make §0 agree.

**M-2 (engine drops a premise that rests on a COND).** §9 changes 4 and 7 remove `DECAY_DESCENT` from the 5c head, but Thm O3.1 is COND/unrefereed (R2 M5).
Replace the last clause of change 7 by: "`DECAY_DESCENT` → renamed `DECAY_TANGENT_CONTINUITY` (Stated, 5c head, untied independent zero-mean heads with decoupled decay): 'the first-order limit
program is continuous in the base point a^{k−1}θ₀ (T1c Lemmas 1.2-1.4 at the rescaled point); assumed, not derived' ; it is dropped only when Thm O3.1 is refereed."
Change 4's "`DECAY_DESCENT` removed on untied, independent, zero-mean heads" gets the same rename.

**M-3 (§0 O9 row is wrong or ambiguous).** "new t² log(1/t) terms absent at a fixed batch" contradicts §8: Adam's L_A t² log(1/t) is present at a fixed batch too (W09 §5.5, R2-C Thm M2: L = 2dbcφ(0)Π);
only Lion's μ < 0 log term (and Lion b = 0 signed-column terms) is FB-only. Replacement cell text:
"Lion: nonzero for every Σ_X ≻ 0 (μ < 0 carries a t² log(1/t) term that exists only under FB); Adam: t² log(1/t) coefficient L_A (also at a fixed batch), nonzero off the null hypersurface Z_A".

**M-4 (§8 Engine, sign descent at every k ≥ 3).** The sentence "k = 3 (and every k ≥ 3 under sign descent) ∈ K_S certified by a sign-pattern certificate: every term of one sign" is a K_S claim
(a.e. δ) from a certificate that holds only on the event "all labels same sign" (W09 3a; mixed labels: quadratic form in (s_l)). Labels are discrete signs under FB, so the event has positive mass.
Replacement: "k = 3 (single term) ∈ K_S by the sign-pattern certificate; k ≥ 4 under sign descent only on the same-label-sign event (probability from the label law, stated `PATTERN_NONZERO` elsewhere)". Same edit in spec change 3.

**M-5 (O2 Thm O2.2, V = 2).** Replace "with c = 0, 2 ∈ K_{S_u} iff Pw ≠ 0 (V = 2: iff w ≠ 0)" by
"with c = 0, 2 ∈ K_{S_u} iff Pw ≠ 0; for V = 2, c = 0 forces w ∝ **1**, hence Pw = 0 and 2 ∉ K_{S_u} exactly (dead at every t)". (R2 O2-3 and W02 Thm 5 carry the same vacuous wording.)
Consequence for the engine: at k = 2, V = 2, class R / zero-init, c = 0 is decided dead, not "undetermined".

**M-6 (O12.3 hypotheses and symbols).** Thm O12.3 lists no (S) hypotheses, yet its proof is the staged argument of Thm O12.2 whose two halves are [N], and its (b) is unreadable (Ā, ē, P_k, Δ(P_k), ⁺ undefined).
Insert after "Pairs split into ...": "Hyp: (S) both halves [N], as in Thm O12.2; c₋ > 0." and after (b): "(Ā, ē: λ-weighted averages of A^{(p)}, e_p over p ∈ P_k; P_k the coherent pairs of row k; x⁺ = max(x, 0); Δ(P_k) the rational simplex on P_k)".

**M-7 (Engine report [n^{L_i^all}, ∞) for every quantity).** Thm O12.1 needs hyp (U) [N] (CX1); the Engine paragraph states both halves only for the positive-system window.
Replace "Report: [n^{L_i^all}, ∞) for every quantity (one row-masked primal)" by "Report: [n^{L_i^all}, ∞) for every quantity (one row-masked primal), under Stated `ONSET_SATURATION`'s upper-cap half (U) [N]".

**M-8 (Thm O12.4, "the pair matters iff d′(k̄) ≠ d").** False when other always-active or other gated pairs also lower d: e.g. add a coherent always-active pair with e = 1 to the deciding example; d′ = 1 ≠ 3 without any gated pair.
Replace by "the gated pair p matters iff d′(k̄) ≠ d′_{∖p}(k̄), d′_{∖p} the trace with p removed".

## SHOULD-FIX

S-1 §0 row O12 finite K says PROVED; make the cell "PROVED (Euler exact); ODE exponent-level lower side only (pre-fixed certificate; no upper certificate)". §2 Engine lists the ODE pre-fixed
vector as a core certificate but no upper (post-fixed) variant; Thm O12.4 itself says ODE gives "exponent level only".
S-2 §7 Engine / `FALLING_STEP`: add the ε rule explicitly: "an ε sized at an Thm O10.1(i) reading (every > 1) is an upper-bound sizing: state `EPS_DAMPED_ONSET`, never size ε there" (CLAUDE ε rule; spec §0).
S-3 §7 `IN_LAW_ALIGNMENT` (b)-under-FB sentence is proved only in Model F at k = 3 under (INN); the engine wording generalises to every in-law source. Append "(proved in Model F; assumed for other in-law sources)".
S-4 §5 Engine: "report p_k as [1 − ν(Z), 1 − ν(Z_ex)]" but spec §A says the engine takes no ν. State the input: either the token law π (finite support) or the report is symbolic with the zero events listed.
S-5 §2 Thm O12.6 CE: add "s < ε₀/4" (hand check 2).
S-6 §9 change 13 gives names for seven new Stated premises with no wording (`LOGIT_FIRST_ORDER`, `SECOND_ORDER_JET`, `PATTERN_NONZERO`, `UNIFORM_MARGIN`, `MEAN_K3_DATA`, `FROZEN_COLUMNS`, `DECAY_TANGENT` has
wording in §6 only). An implementer cannot act without the W-files; give one sentence each or point to the W-file section.
S-7 §7 "C = 1.165": write "C_m = 1.165 (k → ∞ supremum; bias-corrected finite k is smaller)"; also β₁ = 0 gives C_m = 1/√(1 − β₂) (4.47 at β₂ = 0.95), so "C_m ≥ 1 with momentum" should read "C_m ≥ 1, = 1 iff a = b".
S-8 §3 Thm O1.3's "[S] V ∤ (k−1)BT" only discharges a constant-kernel case; say so ("when the label-free kernel is constant over the training slots; otherwise (AN)").
S-9 §1 (iii)/(ii): no engine rule uses "a.e. η̂" as a certificate (checked Thm O1.3, O8.4, O9, O2). Add one sentence to §1: "no certificate in §§2-8 uses a.e. η̂; it appears only as a Stated premise" to make that auditable.

## Minor

- §11 ends "Cold referee: §12" but there is no §12.
- Undefined at first use: Tier 1, H_ε, H_unif, NA₀(i-iii), class R, class R vs Cert Z, (NS+), (INN), (J), (RS), Program G, Model F, MM, Λ model, Ψ/p(0)/P₁₂/e₁₂/e_b/κ/b/γ in §8, c₁, c₂, T_z in Thm O12.5.
- §5 Thm O8.3(e) "unseen token 5/8 so p₂ = 3/8; balanced histogram 3/8; V = 2 cancellation 1/4" mixes zero-masses and p; masses 5/8 + 3/8 + 1/4 cannot be disjoint events. Say which are ν(Z) contributions and for which model.
- Thm O12.6: "T_i ∈ [first F ≥ ε₀ − |x₀|, ...]": lower end is 1 + that index (|x_k| ≤ |x₀| + F_{k−1}).
- §3 Thm O1.1(b) "for every t_n ↓ 0" mixes n → ∞ and t → 0; state it is the joint limit supported by the C^{1,1} bound, while the engine's meaning is n → ∞ then t → 0.
- Check 3's 2t gap-step normalisation should be written once in CE-B.

## Engine soundness answers

- K_S = ∅ from a data event: none found (§3, §5, §8 all refuse or lower the p_k upper end).
- "k ∈ K_S" without certificate: M-4 (sign descent k ≥ 4, mixed labels) and M-2 (decay premise dropped); both fixed above.
- Upper onset bound with an unsigned coefficient off a certificate: not found; M-6 makes O12.3's hypotheses explicit.
- ε sized at an upper-bound reading: not done in the engine paragraph, but S-2 asks the refusal be stated.
- Certificate accept conditions: row-masked primal, bare dual (weak duality: min_p ≤ Σy_p(e_p + M_pδ) ≤ y·e + Σd_j w_j⁺), strict margins, trace equalities: all finite rational and sound as stated.
- Scope: DICH Thm T is cited within scope; the FB lift is stated; "a.e. η̂" is a stated premise (§1 (iii)).
