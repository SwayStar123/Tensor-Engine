# P443 referee report: G10 non-Gaussian vector rate (docs/research/g10_nongaussian_vector_rate.md)

Five independent adversarial referees (Claude Opus 5.5), one per section, each reading its section in full;
2026-12-09, on branch cl-g10-nonstaged (proof commit 6b6001af10).

## Combined verdict: FIXABLE GAPS, nothing fatal, no ERROR

| section | lines | verdict |
|---|---|---|
| Summary + Part I §0–5 (RED, LOC, NF, TC, PV, GF, PB, ℓ¹) | 1–975 | FIXABLE GAPS (no error affects a conclusion) |
| Part I §6–9 (pull-back, main terms, Theorem T, Corollary G10) | 976–1380 | PROVED with minor fixable gaps |
| Part II F1 (transport, Malliavin IBP, Theorem V′) | 1381–2153 | FIXABLE GAPS (main: n^{O(δ)} bookkeeping) |
| Appendix A (Lindeberg; Lemmas 1–4, 7–8) | 2154–2578 | PROVED, two statement-level gaps where Part I uses it |
| Appendices B, C | 2579–3444 | PROVED for what Part I uses; three minor gaps |

Cross-cutting answers:
- No hypothesis stronger than Setup 2.6.4; no step restricted to staged programs (NF exact for every program; A Lemma 4
  and B Lemma F orientation-free); RED's induction well-founded.
- G10's proof does not use Fang–Su–Wang–Wang (only the alternative [FSWW] routes of B/C and the rejected F1 §2 route).
- Givens used only in the prompt's L^p form. The Õ constant depends on the entry-law sequence, not only on (ν_k)
  (permitted by the target; stated in the text).
- Outside results not in the bundle: AGS Thm 8.3.1, Nualart (Meyer, hypercontractivity), Villani gluing/measurable
  selection, Latała, Talagrand; numbering partly unchecked against the books (G-5 below).

## Must-fix list (for the repair round)

Part I §0–5 (R1): N-2 line 638 false intermediate bound on ∇^b(NᵀN)^{-1/2} (conclusion holds); G-2 lines 826, 914–930
GF(d) omits OuterNonlin Jacobian generators; C-1 lines 965–969 Cor 5.3(iii) ignores Ĝ-derivatives of frame
directions; L-1 lines 444–449 c_op trace bounds; N-1 624–625; G-1 892–893; G-3 831 (σ_min, not λ_min); R-1 353–356;
ℓ-1 526–527 (B1′ unlisted); ℓ-2 550–551; S1 summary claims resting on files absent from the bundle.
Part I §6–9 (R2): g1 TRUNC(b) 1143–1146 drops T_e·1_{B_e} term; m1 988/1075 χ̃ reason; m2 PB(d) 1019–1039 scope and
higher order; m3 1111 c_* independent of k; m4 1235–1248 column count and quantifier order; m5 input list; m6 1095.
Part II (R3): G-1 n^{O(δ)} bookkeeping in 8.7c/8.8′/8.9/8.10 (two 8.9 statements false as written; norm forms true);
G-2 G2 uniform in s along Y_s not proved in Part II (diagonal argument in A Lemma 2 / Part I); G-3 D_dependent_both.md
absent, 8.2 Frobenius term; G-4 higher derivatives sketched; G-5 citation hygiene (8.7b deleted, Meyer numbering);
G-6 Corollary V′ scope; G-7 k₀.
Appendix A (R4): GAP-1 Lemma 7 stated for gradients but used for general families F_e; GAP-2 ξ_{e,p} is W-measurable,
not deterministic; N1 provenance of (A0) = TP4b Lemma 4.9.2 inconsistent (lines 2221 vs 106/111).
Appendices B, C (R5): Lemma P hypotheses unstated / unused input (1276); C Theorem B initial-scalar independence;
(H2) Σ⁰ rows.

---

# Referee R1: `docs/research/g10_nongaussian_vector_rate.md`, lines 1–975 (Summary; Part I = F4 §0–§5)

I read every line of 1–975. To check citations I also read A §0–§3 (2178–2361) and A Lemma 8 (2499–2504), B §1 (Lemma F, 2633–2687), F1 Lemma 8.2 (1705–1715) and F4 §8 (1105–1257), which is where RED and LOC are used. I did not edit or run anything.

## Verdict table

| item (lines) | verdict |
|---|---|
| Summary (18–165) | CORRECT as a description of Part I. Several of its claims rest on files that are not in the bundle (see S1). |
| §1.1 hypotheses (H1)–(H3), freezing (227–266) | CORRECT. (H3) is exactly the target's C^∞ with polynomially bounded partials. Random initial scalars go through A Lemma 8, which is included. |
| §1.2 choice (A) (268–283) | Argument only, nothing load-bearing. |
| §1.3 Prop 8.11, ‖𝓛^{±1}‖ ≤ CΛ^d, λ̄, Ω (285–303) | CORRECT |
| Def 2.1 / 2.2 (305–316) | CORRECT |
| Lemma RED (a) ket invariance (318–351) | CORRECT |
| Lemma RED (b) Õ(1) reduction (353–367) | CORRECT. One point is under-explained (R-1). |
| RED induction, well-foundedness (with §8 Cor G10, 1235–1248) | CORRECT. It covers OuterNonlin with r ≥ 1 and Avg feedback. |
| Example 2.3 (369–384) | CORRECT. It is illustrative; the P7 numerics are not included. |
| Lemma LOC (i) (408–414, 426–428) | CORRECT |
| Lemma LOC (ii) (416, 430–442) | CORRECT |
| Lemma LOC (iii) (418–422, 444–477) | GAP (minor, true): L-1 |
| Lemma DISP (479–488) | CORRECT |
| Bilinear identities Q^ℓ_ab, n_ab (492–498) | CORRECT |
| Lemma ℓ¹ (B∞), (B2), (B1), transpose (500–505, 521–534) | CORRECT. The ℓ¹ form used in compositions is under-explained (ℓ-1). |
| Lemma ℓ¹ (B-HS) (506–511, 535–552) | CORRECT. The flattened OuterNonlin norm is under-explained (ℓ-2). |
| Lemma ℓ¹ (B-HS′) (512–518, 553–581) | CORRECT |
| Lemma NF (a) gradient identity (585, 607–609) | CORRECT. It is exact for every program. |
| Lemma NF (b) kernel and λ⁺ (587, 611–616) | CORRECT |
| Lemma NF (c) frame Gram, sup bound (589–590, 618–622) | CORRECT |
| Lemma NF (d) Hessians (592–593, 624–625) | GAP (wording, true): N-1 |
| Lemma NF (e) normal components (595–599, 627–631) | CORRECT |
| Lemma NF (f) ν-derived vectors (601–603, 633–640) | One intermediate claim is false; the conclusion is CORRECT (N-2). |
| Frame-family definition, frame directions (655–679) | CORRECT. The closure argument (670–673) defers to §6 PB(c). |
| Lemma TC rules 1–8, 7ᵀ (681–725) | CORRECT |
| Lemma PV (i)–(iii) (727–744) | CORRECT |
| Ĝ-trick (751–757) | CORRECT |
| Lemma GF (a) (766, 850–885) | CORRECT |
| Lemma GF (b) (768–769, 887–895) | GAP (wording, true): G-1 |
| Lemma GF (c) (771–777, 897–912) | CORRECT |
| GF (c′), Lemma HS-cov, consequence for Ñ (779–823) | CORRECT |
| Lemma GF (d) tame operators, identity (∗) (825–930) | GAP (fixable): G-2. Plus a wording point, G-3. |
| Corollary 5.3 (i), (ii), (iv) (947–974) | CORRECT, given §6 PB(d), which is outside my range. |
| Corollary 5.3 (iii) (962–971) | GAP (fixable, true): C-1 |

No ERROR affects a conclusion. The only false statement (N-2) is an intermediate rate whose correct value still gives the stated bound.

## Detailed findings

### Specific questions asked

**Hypotheses stronger than the target's.** I found none in §0–§5.
- (H1) at 231–233 is Setup 2.6.4. Entries may have different laws, but every variance is exactly 1/n.
- (H2) at 234–235 allows Σ⁰ ⪰ 0, which is more general than the target. Deterministic initial scalars are not a restriction: random ones go through A Lemma 8 (2499–2504), which uses the target's L^p hypothesis.
- (H3) is the target's smoothness assumption. The order K₀ = 2P + 3 is only bookkeeping for constants. C^∞ is genuinely needed, because P → ∞ as δ → 0 and RED's induction hypothesis is G10 for every δ (241–242).
- There is no non-degeneracy hypothesis, no σ_ψ > 0, no (H_ψ′), no bounded entries and no extra moments; LOC(ii) truncates W to W̃ by F1 8.2. PL is never used. Every ν_k is finite under Setup 2.6.4.
- The givens are used in the form the prompt states them: G2 in every L^p, G1 as a W_q black box, and TP4b 4.9.2 as sup_α moment control. The summary (41–42, 102–104) says openly that TP4b's own text is almost-sure; the prompt's givens are L^p, so this is not a defect.

**Staged-only steps and reuse.** Nothing in §0–§5 needs staging, independence of a MatMul input from its matrix, a single orientation or untied weights.
- NF(a) (607–609) is a deterministic identity in S. Self-reuse (x_a a function of earlier y's), both orientations and backprop all enter only through the nilpotent 𝓑.
- NF(b) is per matrix. It needs only that X_ℓ and U_ℓ have full column rank, which holds on supp χ.
- PV and GF run a tangent recursion over instructions, and the MatMul step y^B = Yx^B + Σ_l F_l x^{B∖l} holds for every program.
- I checked the kernel computation (611–613) directly. If AXᵀ = −UBᵀ and X, U have full column rank, then A = UM and B = −XMᵀ, and M = e_b e_aᵀ gives exactly n_ab. The nonzero spectrum of C_ℓ is that of the Sylvester operator E ↦ (UUᵀ/n)E + E(XXᵀ/n), so it is ≥ min(λ_min K^U, λ_min K^X). Ostrowski (Horn–Johnson Thm 4.5.9) applies, since 𝓛 is invertible and the rank is preserved.
- **The normal frame is exact for every program**, in both orientations and with reuse on own outputs, on the full-rank set.

**FSWW.** Part I §0–§5 does not use it. The only mention near it is line 381 ("cf. C Lemma 3.1(d)'s example"), which is illustrative.

**Files not included.** See S1. None of them is load-bearing for G10 within §0–§5. The [num] tables (642–649, 746–747, 932–943) depend on f4/chk*.py, and Example 2.3's P6/P7 on REF_F4a; all of these are corroboration only.

**Hidden n-dependence in "C".** I found none.
- "Ω^c" (300) depends on (𝒫, profile order, derivative order).
- On supp χ, Ω ≤ CM^{c₁}. That C also depends on λ̊, δ′ (through k, θ_op, θ_∞, C₁) and ν₄ (through Latała). All of these are n-free.
- The counting constants in rules 2 and 8 are L = |𝒲| and Ln² entries, and every n is shown explicitly.
- LOC(iii) avoids the trap Λ^{2k−m} ≈ n² by using the Hölder weights at 466–471, which I checked.

**RED's induction.** It is well-founded.
- Freezing removes the Avg instructions, so |𝒫̊| ≤ |𝒫|.
- RED(b) calls G10 only on the frozen prefix 𝒫̊_{<a}, which has strictly fewer instructions, and only at M = W. For M = G it uses G1, and Cor G10 does not even need that case, because G1 is applied to 𝒫_red directly (1247).
- The base case is a program with no MatMul, which is G1.
- Prefix kets equal 𝒫̊'s kets, because ∂Z^x/∂Ẑ^{Wᵀy} = 0 for later uses.
- OuterNonlin with r ≥ 1 survives freezing and is exactly the degeneracy source that Example 2.3 exhibits. Avg feedback is removed by B Lemma F (2657–2667), using G2 with feedback and |c − c̊| = Õ(n^{-1/2}) times √n.

### RED

- **(a), 329–351: correct.** The Stein step (338–341) is valid for a degenerate Gaussian vector Ẑ^{Wᵀ·} that is independent of ξ.
  - That independence matches TP: forward and transposed Hats of one matrix are independent.
  - The resulting characterisation ⟨Ż^{Wx}, Z^w⟩ = E[Ẑ^{Wᵀw}Z^x] makes Ż linear and independent of the representation.
  - It does not matter that the sum runs over all of 𝒰 rather than over earlier uses, because ∂_u g = 0 for later u.
  - The self-correction at 344–345 is right.
- **R-1 (under-explained, true), 353–356.** G10 for the prefix gives one coupling per exponent q, not a single coupling with Õ(1) in every L^p. This is harmless:
  - |d_a| is a function of V_{<a} alone, since the combination of V′'s columns vanishes a.s.
  - So ‖ |d_a| ‖_{L^p} ≤ (1 + Σ|c_ab|)·W_p-cost, for each p separately, with the p-optimal coupling.
  - The later Hölder step needs only moments of |d_a| and Λ, never a joint coupling.
  - Add one sentence saying this.
- **(b), 360–367: checked.**
  - The redundant-MatMul identity y_a − ỹ_a = Md_a + Σ_b c_ab(y_b − ỹ_b) is correct.
  - The Nonlin/OuterNonlin step is the computation of A Lemma 3(a): along the segment the sup norm is at most Λ + ΣE, because ‖·‖_∞ ≤ ‖·‖₂.
  - A Lemma 2 gives Λ moments of order n^δ.

### LOC and DISP

- **(i), 426–428.** tr(YYᵀ)^k ≤ 2nθ_op gives ‖Y‖ ≤ CM because k ≥ 1/δ′. Weyl with ‖K − K̊‖_F ≤ √2λ̊/4 < λ̊/2 gives λ_min ≥ λ̊/2. Correct.
- **(ii), 430–442.**
  - 4^k > L gives c_op < θ_op on {‖Y_ℓ‖ ≤ C₁}.
  - Talagrand (Ledoux Cor 4.10: product measure on bounded intervals, convex 1-Lipschitz function, median form) applies to W̃, whose entries are bounded by n^{-1/2+δ₃}. The gap between median and mean is O(n^{-1/2+δ₃}).
  - Latała Thm 2 needs only independent, centred entries, and gives sup_n E‖W̃‖ < ∞ from ν₄.
  - G2 along Y_s: Y_s satisfies Setup 2.6.4 with ν′_k.
  - The diagonal argument is valid because G2 is a statement about every entry-law sequence. One should pick the n_k strictly increasing; that is trivial.
  - Correct.
- **L-1 (gap, minor, true), 444–449: the c_op derivative bound.**
  - The text bounds terms of the form "(A_0E_eA_1⋯)_{ii}" by operator norms. That works for j ≥ 1.
  - For j = 0 and the first D-derivative, the term is the trace n^{-1}tr(AE_fB), and Σ_f = n^{-2}‖BA‖_F². This needs tr(YYᵀ)^{2k−1} ≤ ‖Y‖^{2k−2}·2nθ_op. A crude bound of n‖Y‖^{4k−2} would give n^{≈4δ′k} ≈ n⁴, which is not ≤ M^c.
  - "Higher i are the same" (449) also needs the Frobenius bookkeeping. Each extra f-sum costs at most n through ‖·‖_F² ≤ tr bounds, and σ_s² = (1−s)/n compensates.
  - Fix: state the trace bound explicitly. The claim itself is true.
- **c_∞ and κ (451–475).** I checked the Faà di Bruno and independence structure, the identity E T² = n^{-2}wᵀ(⊙M_B)w, Schur's inequality and the Hölder weights. There is no circularity: GF is deterministic and does not use LOC, and LOC(i) supplies Ω ≤ CM^c. Correct.
- **DISP: correct.** It follows from A Lemma 3(a) and Lemma 4(i), both deterministic.

### Lemma ℓ¹

- **(B1), (B2), (B∞), transpose.** I re-derived every OuterNonlin placement (α/β, same or different slot) and the bounds are correct.
- **ℓ-1 (under-explained), 526–527.** The composition step uses an ℓ¹ form ‖∇^kG[g₁, g₂, …]‖₁ ≤ CΛ^d‖g₁‖₁Π_{l≥2}‖g_l‖_∞ for k ≥ 2 that is not among the listed bounds. It is true by the same case list. List it as (B1′).
- **ℓ-2 (under-explained), 550–551.** The flattened operator norm of an OuterNonlin factor ∇^{|B|}u is ≤ CΛ^d only after splitting patterns three ways:
  - patterns with only α used are a diagonal selection;
  - patterns with α unused have Frobenius² ≤ n^{1−d′};
  - mixed patterns are a selection in α times a Frobenius bound n^{-d′/2} in β.
  "Own-diagonal pattern treated as a selection" covers this only implicitly. It is true.
- **(B-HS′).** I re-derived all the counts (556–570) and the composition step (571–581), including T̂_out's operator norm. Correct.

### Lemma NF

- **(a): correct and exact.** It needs no rank assumption.
- **(c): correct.** NᵀN = N₀ᵀ𝓛^{-1}𝓛^{-T}N₀ ⪰ N₀ᵀN₀/‖𝓛‖², and N₀ᵀN₀ = n(K^U ⊕ K^X) as a Kronecker sum. The sup bound is computed in S-coordinates, which is right.
- **N-1 (wording, true), 624–625.** The bare terms ⟨∇^{j−1}u_b[h_{−l}], h_{l,y_a}⟩ need two different tools:
  - For l ∈ {1, 2}, Cauchy–Schwarz plus (B2) gives the stated bound.
  - For l ≥ 3 (so j ≥ 3), Cauchy–Schwarz gives |h_l||h₁|‖h₂‖_∞, which is not ≤ |h₁||h₂|‖h_l‖_∞. Use Hölder ℓ¹/ℓ^∞ with (B1) at order j − 1 ≥ 2 instead.
  - Fix: one line.
- **N-2 (false intermediate claim, conclusion correct), 638.** The text says "∇^b(NᵀN)^{-1/2} = O(n^{-1/2−b/2}Ω^c)". With the stated inputs ‖d^qg‖ ≤ g^{-1/2−q} and ‖∇^i(NᵀN)‖ ≤ C√nΩ^c, the q = 1 Faà di Bruno term is g^{-3/2}√n = n^{-1}. So the correct rate is O(n^{-1}Ω^c) for every b ≥ 1. The O(n^{-1/2−b/2}) rate is not shown for b ≥ 2, and it is not needed. Leibniz still gives ‖∇^bÑ‖ ≤ ‖N‖·n^{-1} + Ω^c·n^{-1/2} = O(n^{-1/2}Ω^c). Fix: replace the claim with O(n^{-1}Ω^c).
- **(e): correct.** It holds for arbitrary fixed directions, because Q∘S ≡ 0 for every Y.
- **(f), Malliavin part: correct.** L = ⟨∇Ñ[·], w⟩ has rank ≤ R, so ‖LJ‖_HS ≤ √R‖L‖_op‖J‖_op.

### TC, PV

- I checked each rule's (i)–(iii): rule 3's three sub-cases and the exclusion of two common factors, rule 7's bilinear ℓ¹ step (709–710), rule 7ᵀ's r = 1 formula (717) and rule 8. All are correct.
- PV's recursion uses rules 1, 2, 3 and 7 in the right order. (iii) follows from ‖M‖_HS ≤ √n_S‖M‖_op.
- The well-definedness of frame directions (their factors are 𝔉-families, 670–673) is argued by linearity in v_e and deferred to §6 PB(c), which is outside my range. That referee should confirm that the order of induction (pure families of lower order generate the frame directions used at higher order) is explicit there.

### GF

- **(a): correct.** I checked E[Ĝ A Ĝᵀ] = n^{-1}tr(A)·I, the Schur bound, and the OuterNonlin rewrite 863–885, including the n^{1−|L′|} count and the three cases.
- **G-1 (wording, true), 892–893.** "Hadamard products of two (E)-factors: use the deterministic sup bounds of the Ĝ-free one." Both (E)-factors may contain Ĝ's, e.g. ∇²x[E_e, Ĝ₁] ⊙ ∇²x[F, Ĝ₂], so neither need be Ĝ-free. Fix: the factors have disjoint Ĝ-sets, so they are independent, and E|v⊙w|² = Σ_α Ev_α² Ew_α² ≤ E|v|²·E|w|².
- **(c), (c′), HS-cov, consequence for Ñ: correct.** I re-checked the HS-cov iteration, the counterexample variance 4|x|⁴/n, and the L² bookkeeping √n·n^{-1/2−q}·n^q. Independence across disjoint Ĝ-sets justifies E‖XY‖² ≤ E‖X‖²E‖Y‖².
  - Under-explained: the claim that the scale is n^{-1/2} whenever one argument is deterministic or (E) (810). I verified it: if h₀ sits in an N-factor, GF(c) gives O(1) instead of √n; if it sits in a (NᵀN)-factor, that factor is O(√n) instead of O(n), and the total is n^{-1/2}.
- **G-2 (fixable gap), 914–930.** 𝔐's generators include OuterNonlin Jacobians and their transposes (826), but the proof of E|∇^cM[Ĝ..]v|² ≤ Ω^c|v|² treats only Y, diag, n^{-1}abᵀ, P_N, ∇J and inverses.
  - The missing cases are ∇(∇G)[Ĝ]v = ∇²G[u, v] and its transpose ∇²⟨v, G⟩[u, ·], where u = S^Ĝ is a (G)-tangent and v is deterministic.
  - Fix: HS-cov with (B-HS′). ‖∇²G[v, ·]‖_HS ≤ CΛ^d|v| and ‖∇²⟨v, G⟩‖_HS ≤ CΛ^d|v|, which gives E|·|² ≤ Ω^c|v|². Higher orders are the vector form of the same bound.
  - The same induction should also be stated for (G)-tangents of W-free functions such as ψ-partials, not only of program vectors; the diag bullet at 917 uses this. The proof is identical.
- **G-3 (wording), 831.** "Inverses of such expressions with λ_min ≥ Ω^{-c}: 𝓛" should read σ_min ≥ Ω^{-c}, i.e. ‖M^{-1}‖ ≤ Ω^c, because 𝓛^{-1} = I − 𝓑 is not symmetric. The bound ‖𝓛‖ ≤ CΛ^d holds.
- **(∗) and its bound (833–927): correct.** I re-derived the identity, the matrix form in the F-slot, and the n^{-1}Ω^c|v|²|w′|² bound, including the u′_b[S^Ĝ]q_bᵀ term, which is not written out but obeys the same bound.

### Corollary 5.3

- **C-1 (fixable gap, true), 965–968.** The Faà di Bruno argument on Q(S(Y)) ≡ 0 "with the extra direction Ĝ" treats ∇V_e[Ĝ] as ∇^{a+1}S[E_e, F₂, …, Ĝ]. But V_e also depends on Y through its frame directions F^{(e)}, so ∇V_e[Ĝ] contains terms ∇^aS[…, ∇F_l[Ĝ], …]. Fix:
  - The identity Q∘S ≡ 0 holds in any fixed direction, so these terms also give ⟨∇Q_r, ·⟩ = −Σ_{|π|≥2}(…).
  - The block containing ∇F_l[Ĝ] is an (E)-argument with L² size Ω^c (by 5.3(i)).
  - The block of index 1 is still deterministic or (E), so GF(c) applies.
  - For the same reason "Higher i are the same" holds. When V is contracted into Ñ's output side, it acts as a deterministic argument of ∇^{a+1}Q_r[…, V], so the n^{-1/2} scale persists. I checked this.

### Summary (S1)

- These claims are not supported anywhere in the bundle:
  - optimality and necessity, Theorems 5–7 (32–33, 69–71), which rest on O_obstructions.md;
  - EQ (65), which rests on F3_reduction.md;
  - Theorem 4 and the D-file items (68, 77–80), which rest on D_dependent_both.md;
  - the referee verdicts (36–38, 206–209), in REF_*.md;
  - the citation checks (44–50, 117–122), in CITATIONS.md and TP4B_CHECK.md.
- Line 4 says reports and numerics are excluded. None of these items is used by G10's proof in Part I §0–§5.
- Line 110, "O_obstructions Cor 3.3 is now unconditional", cannot be checked here.
- Lines 121–122 admit that Latała's theorem number and Ledoux's normalisation were confirmed only through citing papers. The results themselves are classical and are used here correctly (see LOC(ii)).

## Overall verdict for lines 1–975: FIXABLE GAPS (all minor; nothing fatal)

- RED, LOC, NF, TC, PV, GF and HS-cov are correct in substance, for every program: both orientations, reuse on own outputs, tied weights, backprop, OuterNonlin and Avg.
- RED's induction is well-founded.
- No hypothesis beyond Setup 2.6.4 is used, and neither FSWW nor any missing file is load-bearing.
- One intermediate rate is false and harmless (N-2).
- The remaining items are omitted cases or wording: G-2 and C-1 need a short added argument using the doc's own tools; L-1, N-1, G-1, G-3, R-1, ℓ-1 and ℓ-2 are one-line repairs.


---

# Referee R2: Part I §6–§9 of `docs/research/g10_nongaussian_vector_rate.md` (lines 976–1380)

Scope: Part I §6 (pull-back, Lemma PB), §7 (main terms with cutoff, remainders), §8 (constants, Lemma TRUNC,
Theorem T, Corollary G10, T1/T2 corollary), §9 (status, inputs, fix logs). Read for notation: lines 169–305 (§0–1),
plus §2 RED (320–389), §3 LOC/DISP (391–489), §5.2–5.3 GF/(∗)/Cor 5.3 (760–975), F1 8.2–8.8′ (1705–1994),
A Lemmas 8–9 (2497–2514), B Lemma F / OP / M (2652–2700). Cited lemmas outside 976–1380 were checked only for
being used within their hypotheses. Their own proofs belong to the other referees.

## Verdict table

| item (lines) | verdict |
|---|---|
| §6 χ̃ construction (978–989) | CORRECT. One under-explained step (m1) |
| PB(a) (993) | CORRECT, given NF(b) |
| PB(b) (995) | CORRECT (checked: σ_sJA u = Γ₀Γ̄^{-1}u = (I−P_N)u; ‖A‖² ≤ ‖Γ̄^{-1}Γ₀Γ̄^{-1}‖/(1−s) ≤ 1/((1−s)λ̄)) |
| PB(c) formula and closure (997–1017) | CORRECT. The matrix form J_dᵀ(p,q) = Σp_ax_aᵀ + Σu_bq_bᵀ checks. Closure rests on TC rules 1, 2, 3ᵀ, 7, 7ᵀ, 8 and PV(ii) (other referee) |
| PB(d) (1019–1039) | CORRECT on supp χ. Under-explained (m2) |
| §7.1 split and (1−χ) term (1045–1050) | CORRECT |
| §7.2 expansion (1052–1056) | CORRECT (the second-cumulant cancellation checks because Var W̃_e = 1/n exactly) |
| §7.3 main terms, a-C1, b-m2 (1058–1095) | CORRECT, given F1 8.7c, NF, PV, Cor 5.3 |
| §7.4 remainders (1097–1103) | CORRECT (exponent arithmetic checked) |
| §8 Constants, moment order (1107–1121) | CORRECT (arithmetic checked). Non-circularity unstated (m3) |
| TRUNC(a) (1125–1141) | CORRECT |
| TRUNC(b) (1129–1147) | GAP, minor (g1) |
| Theorem T statement and constant (1152–1169) | CORRECT |
| Coupling, measurable selection, gluing (1171–1190) | CORRECT |
| Proof steps 0–5 (1193–1224) | CORRECT (all exponents checked) |
| Corollary G10 (1226–1248) | CORRECT. Under-explained (m4) |
| Corollary T1/T2 without (H_ψ′) (1250–1256) | CORRECT (special case of G10) |
| §9 status and inputs (1258–1377) | Bookkeeping only. One inconsistency (m5) and one ambiguous citation (m6) |

**Overall verdict for lines 976–1380: PROVED, with minor fixable gaps** (in the requested scale this is "FIXABLE GAPS",
but none of them affects a statement or a rate). The verdict depends on the other referees' verdicts for NF, TC, PV,
GF, Cor 5.3, LOC, DISP and RED (Part I §2–5), F1 8.4a/b and 8.7c, and A Lemmas 2, 3, 7, 8.

## The five questions asked

**1. From conditional Euclidean transport to the normalised tensor distance (1159, 1241–1246).** Correct.
- Theorem T bounds the Euclidean distance |S − S′| on ℝ^{nN_S} by Cn^δ in L^q, conditionally on x⁰. The full
  dimension is already inside that Euclidean norm, so no extra factor of n or a appears.
- Every vector of 𝒫_red is Φ(x⁰, S) with Φ free of W. The Lipschitz bound |Φ(x⁰,S) − Φ(x⁰,S′)| ≤
  Q(Λ_vec(x⁰,S) + Λ_vec(x⁰,S′))|S − S′| holds:
  - the mean value theorem works coordinatewise, with both endpoints' sup norms entering;
  - OuterNonlin cross terms cost n^{-r}Σ_β|∂ψ||Δx_β| ≤ Λ^c n^{-1/2}|Δx| per coordinate, hence ≤ Λ^c|Δx| in ℓ².
- d = n^{-1/2}‖·‖_F. Hölder with T at exponent 2q (conditionally, and r = 2q over x⁰) and the Õ(1) moments of
  Λ_vec under each marginal then give ‖d‖_{L^q} ≤ C n^{-1/2+δ}.
- The rate is consistent with the O_obstructions lower bound: a Euclidean distance of order 1 is a d-distance of
  order n^{-1/2}.

**2. Scalars and Avg feedback (250–253, 1238).** Correct.
- B Lemma F (2657–2667) compares V(W) with the frozen run V̊(W) on the same W.
- It needs only three inputs:
  - |c − c̊| = Õ(n^{-1/2}) in L^p (G2, which allows scalars that depend on W and feed back through Avg);
  - ‖W‖_op = Õ(1) (Lemma OP, a moment method valid for any independent entries);
  - sup norms Õ(1) (Lemma 4.9.2 plus Lemma M).
- The perturbation bound is deterministic, so the dependence of c on W causes no difficulty. The proof is generic:
  nothing in it uses staging, although it sits in Appendix B.
- Everything after this works on the frozen program, which has no scalars. Theorem T, TRUNC and LOC therefore never
  meet a scalar that depends on Y. Random initial scalars, possibly dependent on (W, x⁰), are handled by A Lemma 8
  (2499) or by Lemma F itself.

**3. Gluing the Gaussian given.** Correct.
- The chain is
  W_q(V_𝒫(W), V′) ≤ ‖d(V,V̊)‖_q + ‖d(V̊,V_red)‖_q + ‖d(V_red(W), V_red(G))‖_q + W_q(V_red(G), V′).
- The first two terms use the identity coupling on the same W. The third uses the glued coupling of Theorem T, mapped
  by Φ. The fourth is G1 applied to 𝒫_red, which is a legitimate frozen program with deterministic scalars and
  linear Nonlins.
- All four laws live on ℝ^{n×a} with the same metric d, so the triangle inequality is legitimate. The one condition,
  that the column count a is preserved, is under-explained; see m4.
- The kets agree: RED(a) gives 𝒫_red's kets equal to 𝒫̊'s, and B R1 gives 𝒫̊'s kets at c̊ equal to 𝒫's at c₀.
- Inside Theorem T, gluing happens on X⁰ × ℝ^{n_S} with x⁰ as a common coordinate, followed by disintegration. That is
  the right construction. Villani 2003 Lemma 7.6 needs Polish spaces and consecutive couplings that share a marginal,
  and both hold. Villani 2009 Cor 5.22 needs a continuous cost bounded below, a measurable map x⁰ ↦ (μ, ν) and finite
  optimal cost. These hold at fixed n: the laws are push-forwards of product measures by maps that are measurable in
  x⁰, and they have finite q-moments.

**4. L^p form of the givens.** Correct use.
- G2 is used only as an L^p rate:
  - in Lemma F;
  - in LOC(ii), by Markov at large p;
  - along the hybrids Y_s = √sW̃ + √(1−s)G.
- The hybrids are legitimate Setup 2.6.4 sequences: independent entries, mean 0, variance exactly 1/n, and moments
  bounded by ν′_k uniformly in s and n. The diagonal argument is therefore valid: a sequence s_n that violates
  uniformity would be a Setup 2.6.4 sequence that violates G2.
- G1 is used only as a W_q rate.
- Lemma 4.9.2 is used only for the a priori moment bounds (Λ moments, via A Lemma 2), which the prompt lists among the
  givens.
- Nothing stronger is used, such as a.s. rates or uniformity over entry laws with equal ν_k. The authors say so at
  1162–1169 and 1333–1335, and the constant's dependence on the sequence (W_n) is stated.

**5. Hypotheses, reuse, preprints, hidden n-dependence.**
- **Hypotheses.** (H1)–(H3) are no stronger than the target, and in two places weaker:
  - entries need not be identically distributed;
  - initial vectors may have rows N(0, Σ⁰).
- **Reuse.** Nothing in §6–§9 is restricted to staged programs. S holds every MatMul output in both orientations
  (X_ℓ and U_ℓ). J = 𝓛J_d, with 𝓛 = (I − 𝓑)^{-1}, carries reuse on a matrix's own outputs, chains and backprop.
  All matrices are interpolated at once. TRUNC(a) is an induction over arbitrary instructions.
- **Preprints and outside files.**
  - FSWW is not used in §6–§9.
  - No load-bearing citation points to F3, D or O_obstructions. "(F3)" at 1095 means condition (F3) of F1
    Lemma 8.8, not the file F3; see m6. "F3 R1" at 250 is redundant with B Lemma F.
  - REF_* files and the [num] scripts are history only and carry no weight.
- **Hidden n-dependence.** None found:
  - θ_op, θ_∞ and η are independent of n, and C₁ = sup_n(E‖W̃‖ + E‖G‖) + 2 is finite by Latała;
  - M = n^{δ′} is explicit;
  - k, P, δ₂, δ₃ and δ′ depend only on δ, 𝒫 and q;
  - c_* does not depend on k (see m3).

## Cited results: hypotheses checked

- **AGS Thm 8.3.1 (converse).**
  - Hypotheses: a narrowly continuous curve in P_q(ℝ^d) with q > 1, a Borel field v_s, the continuity equation in
    𝒟′, and ∫‖v_s‖_{L^q(μ_s)}ds < ∞. Conclusion: |μ′|(s) ≤ ‖v_s‖_{L^q(μ_s)} a.e.
  - F1 8.4a(1)–(5) checks each hypothesis on (a, 1−τ) and then lets a ↓ 0. Conditioning on x⁰ changes nothing at
    fixed n: Y has all moments (W̃ is bounded and G Gaussian), and S grows polynomially.
  - The duality step (8.4a(6)) is correct: v_s(S_s+εZ) = E[Ṡ_s | S_s+εZ], and Z is independent.
- **Meyer (Nualart 2006, Prop 1.5.4: δ is continuous 𝔻^{1,p}(H) → L^p; Prop 1.5.7: 𝔻^{k,p}(H) → 𝔻^{k−1,p}; p > 1;
  dimension-free constants).**
  - It is applied to u = ζ_eAV_e. Here ζ_e is supported in supp χ, and the functionals are C^∞ with compact support in
    γ given W, because ‖Y‖ ≤ CM on supp χ. So u ∈ 𝔻^{k,p} for every k and p.
  - In finite dimensions δ(u) = Σ_f(u_fγ_f − D_fu_f) is local (F1 8.7e), so every iterated divergence stays
    supported in supp χ, where χ̃ ≡ 1. Hypotheses hold.
- **Cumulant expansion (A Lemma 7) and exact Stein.**
  - This needs W̃_e independent of the rest given x⁰ (true), bounded entries (truncation), and a C^{P+1}
    integrand (F_e, with χ smooth and φ_ε ∈ C_b^∞).
  - The cancellation of second cumulants is exact:
    κ₂(W̃_e)√s/(2√s) − (1/n)√(1−s)/(2√(1−s)) = 0, since Var W̃_e = 1/n by recentring and rescaling.
  - ξ_{e,p} = κ_p s^{(p−2)/2}/(2(p−1)!), so |ξ| ≤ Cn^{-p/2}. The n^{Pδ₃} slack is harmless.
- **F1 8.4b (Cameron–Martin in Z).** It needs (y, Δ, Ξ) measurable in (W, G, r′) with Z independent: true. On
  supp χ(Y′), DISP gives |Δ|/ε ≤ 1 deterministically, so the exponential factor is at most e^{(2q−1)/2}.
- **Villani gluing and measurable selection:** see question 3.
- **Latała 2005 Thm 2 and Talagrand (Ledoux Cor 4.10).** Latała needs only independent centred entries. Talagrand needs
  bounded independent coordinates and a convex 1-Lipschitz function: W̃ ↦ ‖W̃‖_op with |W̃_e| ≤ n^{-1/2+δ₃}.
  Hypotheses hold. They are used in LOC and enter §8 only through the constant.
- **TP4b Lemmas 4.9.2–3:** used only through A Lemma 2 and Lemma F as moment bounds; this is the givens' form.

## Arithmetic checked

- **PB(d), first part.** (n(1−s))^{-1/2}σ_s = n^{-1}, and (Σ_{e,f}⟨∂_f∂_eS, w⟩²)^{1/2} ≤ nΩ^c|w| (Cor 5.3(ii), which
  follows from GF(a) by the Ĝ-identity Σ_f|T[E_f]|² = nE|T[Ĝ]|²).
- **PB(d), second part.**
  - Σ_f|(∂_fJ)Jᵀv|² = n³E|∇²S[Ĝ, F_v]|²;
  - the factor σ_s²n^{-2} = (1−s)n^{-3};
  - σ_s‖J‖_op = √(1−s)‖Γ₀‖^{1/2}, which cancels the (1−s)^{-1/2} in A.
- **§7.3 main terms.** n² entries, |ζ| ~ n^{-p/2}, and the slot-0 frame bound √nΩ^c‖ζ‖₂ give n^{(3−p)/2}. Minkowski
  ‖(Σ_eζ_e²)^{1/2}‖_q ≤ (Σ_e‖ζ_e‖_q²)^{1/2} needs q ≥ 2, which holds.
- **§7.4 remainders.** n²·ε^{-P}·n^{-(P+1)/2+(P+1)δ₃} = n^{3/2−Pδ₂+(P+1)δ₃}. With P ≥ 12/δ and δ₂ = δ/2 this is
  ≤ n^{-4}.
- **§8 constants.**
  - P(δ₂−δ₃) − δ₃ − c_*δ′ ≥ 6 − δ/8 − δ/(4P) ≥ 5/2;
  - Pδ₃ + c_*δ′ ≤ δ/4;
  - n^{-δ₂}M^{c_*} = n^{-δ/2+δ/(8P)} ≤ 1.
- **Step 0.**
  - P(𝓑_Λ) ≤ Cn^{δ/2−δm} ≤ n^{-K} for m = ⌈2(K+1)/δ⌉;
  - P(𝓑_tr) ≤ Cn^{-2qK}/n^{-2qK+K};
  - P(𝓑_χ) ≤ n^{2qK′}sup_sP(χ(Y_s) < 1).
- **Step 2.** ‖W̃ − Y_{1−τ}‖ ≤ (1−√(1−τ))‖W̃‖ + √τ‖G‖ ≤ √τ(‖W̃‖+‖G‖), and √(nτ) = n^{δ/2}.
- **Step 4.**
  - ∫_0^{1−τ}(1−s)^{-k/2}ds is O(1) for k = 1, log(1/τ) for k = 2, and ≍ τ^{1−k/2} for k ≥ 3. With k ≤ p−1 this
    gives n^{(3−p)/2}τ^{(3−p)/2} = n^{δ(3−p)/2} ≤ 1 for p ≥ 4, and log n for p = 3.
  - Hölder exponents 1/r₁ + 1/(2q) + 1/(4q) = 1, with r₁ < 2 iff q > 3/2.
  - Result: √n·n^{δ/(2q)}·n^{-K′/2} ≤ 1 once K ≥ δ/q.
- **Step 5.** Cauchy–Schwarz over x⁰ gives P(𝓑)^{1/(2r)}·n^{1/2+δ}, which is O(1) for K ≥ r(1+2δ).
- **Total.** n^{-K} + n^{δ/2+δ/(2q)} + 2Cn^{δ₂} + Cn^{δ/2}log n + n^{-1} + 1 ≤ C n^δ.

## Gaps and under-explained steps (all fixable; none changes a statement)

**g1 (TRUNC(b), 1143–1146): a decomposition term is missing.**
- In F1 8.2, T_e is a fresh draw from L(W_e | B_e^c) on B_e, so on B_e we have W_e − T_e ≠ W_e. The correct bound is
  ‖W−W̃‖_F² ≤ Σ_e[4(|W_e|² + |T_e|²)1_{B_e} + 2|W̃_e − T_e|²].
- The extra term has |T_e| ≤ n^{-1/2+δ₃}, so E[(Σ_e|T_e|²1_{B_e})^p] ≤ n^{2p}n^{-p+2pδ₃}ν_kn^{-kδ₃}. That is the same
  order as the W_e term up to n^{2pδ₃}, which k ≥ 8q(K+2)/δ₃ absorbs.
- The display at 1145 also drops the factor L^p (number of matrices) and the max over e. These are cosmetic.

**m1 (§6 line 988 and §7.3 line 1075): "χ̃ never contributes derivative terms" is true, but the reason is not stated.**
- The reason is that the divergence is local in finite dimensions, δ(u) = Σ_f(u_fγ_f − D_fu_f) (F1 8.7e), and that
  Meyer is applied to u = ζ_eAV_e (ζ_e supported in supp χ ⊂ U₁, where χ̃ ≡ 1 in a neighbourhood), never to AV_e
  alone.
- The a-C1 bullet writes δ(ζ_eAV_e) = ζ_eδ(AV_e) − ⟨Dζ_e, AV_e⟩. If ζ_eδ(AV_e) were bounded by a global Meyer
  estimate on AV_e, Dχ̃-terms on supp χ̃ ∖ U₁ would appear. They are still bounded: on supp χ̃ the deterministic bounds
  hold with thresholds 6θ, and ‖Dχ̃‖·‖A‖ ≤ √(1−s)M^c·((1−s)λ̄)^{-1/2} = M^c. So nothing is lost.
- Fix: add one sentence giving the reason.

**m2 (PB(d), 1019–1039): three points are under-explained.**
- (i) The statement "‖D^iA‖_op ≤ Ω^c" is only proved where χ̃ ≡ 1, i.e. on U₁ ⊃ supp χ. It should say so, or include
  the Dχ̃ terms (bounded as in m1).
- (ii) In the D_fP_N bullet, only the Σ_r(∇²Q_rh)(…) part of ∇Ñ[h] is bounded explicitly. The N·∇(NᵀN)^{-1/2}[h]
  part also gives Ω^c|v|:
  - ‖∇(NᵀN)[·]‖_HS ≤ 2‖N‖Σ_r‖∇²Q_r‖_HS ≤ nΩ^c;
  - the derivative of G ↦ G^{-1/2} costs λ_min(NᵀN)^{-3/2} ≤ n^{-3/2}Ω^c;
  - ‖N‖ ≤ √nΩ^c.
  It should be written out.
- (iii) "Higher i: product rule, GF(d) and Cor 5.3(ii) at higher order" is a sketch. The ingredients it needs (the
  consequence for Ñ at the O(1) scale for i ≤ 2P+2, GF(d)) are stated in §5.2. Acceptable, but a formaliser will need
  the Faà di Bruno bookkeeping.

**m3 (§8 Constants, 1111): c_* must not depend on k.**
- δ′ is defined through c_*, and LOC's k = max(⌈1/δ′⌉, …) depends on δ′. For this to be non-circular, c_* must not
  depend on k.
- I checked that it does not: LOC(i) gives Λ ≤ CM with exponent 1, and LOC(iii) bounds c_op and c_∞ by powers of θ
  (constants only, not M-exponents) and κ by n^{-1}M^c with c from Ω. Only C depends on k.
- This should be said explicitly.

**m4 (Corollary G10, 1235–1248): two points to state.**
- The triangle inequality needs V_𝒫, V_𝒫̊ and V_𝒫red to be arrays with the same a columns. RED(a) says "at most as
  many instructions", which reads as if vectors could disappear. In fact:
  - freezing removes only Avg instructions, which produce scalars;
  - RED replaces each redundant MatMul by exactly one linear Nonlin.
  So the vector list is preserved one-to-one. State it.
- The Hölder step uses Theorem T at exponent 2q, with r = 2q over x⁰, and the coupling built for 2q. Correct as
  written ("in L^{2q}"), but the order of quantifiers (q → 2q → coupling) should be explicit.

**m5 (§9, 1361–1366): the external-input list is inconsistent.** The "Final status" list names only G1/G2, Meyer, AGS
and Villani. The "Inputs" list (1273–1280) also has Latała, Talagrand (Ledoux Cor 4.10), Horn–Johnson Thm 4.5.9,
Nualart Thm 1.4.1 and Props 1.3.2/1.3.3, and A/B/C/F1 lemmas. Align the two lists. The §9 sentences "both referees
find…" are history, not evidence; this report does not rely on them.

**m6 (1095): "(F3)" is ambiguous.** In "The k = 0 case uses only PV(i) (F3)", "(F3)" is condition (F3) of F1
Lemma 8.8 (sup_g Σ_e⟨g, X_e⟩² ≤ nΩ^c), not the file F3_reduction.md, which is not in the bundle. Write "F1 8.8,
condition (F3)".

## Things I specifically looked for and did not find

- **No ERROR.** No step in 976–1380 is false or fails to follow from its stated inputs.
- **No dependence on staging or row-locality.** F1 8.6(d)'s row-locality (1873) is replaced in PB(d) by Cor 5.3(ii)
  and GF(b), which hold without row-locality given GF(a).
- **No exponential moments.** §7.4 uses the cutoff at the displaced point. The (1−χ) term needs only polynomial
  moments, through 𝓜.
- **No negative moments.** λ̄ is bounded below deterministically on supp χ (and on supp χ̃).
- **No x⁰-conditional statement used outside its event.** Steps 1, 2 and 4 restrict to x⁰ ∉ 𝓑_tr, 𝓑_Λ and
  𝓑_Λ ∪ 𝓑_χ respectively. Step 5 pays for 𝓑.
- **The Õ constant does depend on the entry-law sequence (W_n), not only on (ν_k).** It enters through G2's and A
  Lemma 2's constants along the hybrids. The target, for a fixed Setup 2.6.4 sequence, permits this, and the text
  states it (1162–1169). Uniformity over all laws with equal ν_k is not proved and not claimed.

## Overall

**PROVED (lines 976–1380), with minor fixable gaps g1 and m1–m6.** None changes a statement, a hypothesis or the rate.
The section's conclusion, Theorem T ⇒ Corollary G10 at Õ(n^{-1/2}) for every finite q and every NE⊗OR⊤ program
under Setup 2.6.4, is valid provided the cited Part I §2–5 lemmas (RED, LOC, DISP, NF, TC, PV, GF, Cor 5.3), F1 8.4a/b
and 8.7c, and A Lemmas 2, 3, 7, 8 hold as stated.


---

# R3: referee report on Part II (F1), lines 1381-2153 of docs/research/g10_nongaussian_vector_rate.md

Scope: Theorem V′ (statement block 1394-1427), §§1-7 (1429-1653, mostly superseded), §8.0-8.12 (1657-2150).
Hand-off check: every F1 item cited by Part I (lines 169-1380).

**Overall verdict: FIXABLE GAPS.** Nothing fatal. The transport/IBP core (8.4a, 8.4b, 8.5′, 8.6, 8.7a, 8.7c, 8.7d,
8.7e, 8.9 small-ball, Prop 8.11) checks out step by step. The gaps are about bookkeeping: n^{O(δ)} exponents, two
moment statements that are false as literally written but true in the norm form actually used, an unwritten
uniformity-in-s argument, a file the document does not contain, and stale cross-references from Part I.

## Verdict table

| item (lines) | verdict |
|---|---|
| Statement block, Theorem V′ (1394-1417) | GAP: constants claim (G-1, G-2), k₀ understated (G-7) |
| Corollary V′ (1419-1427, 1615-1619) | GAP (scope of e and later instructions, G-6). Not load-bearing: Part I's Cor G10 supersedes it |
| Lemma 1.1, 1.2, 1.3, 2.0, 2.1, 2.2, Prop 2.3 (1464-1537) | not used by Theorem V′; 1.1(b)-(d) and 2.2 checked correct; 2.0/2.3 tagged calc/heur, correctly not relied on |
| 3.1 cut (1545-1547) | CORRECT; uses Π of the absent file D (G-3) |
| 3.2 (1549-1554) | superseded by 8.4a (fine) |
| Lemma 3.3 (1556-1565) | CORRECT (A Lemma 7 only uses that f_e is a smooth function independent of (W_e, G_e); checked against 2405-2430) |
| 3.4 Leibniz (1567-1571) | CORRECT |
| Lemma 4.1 (1575-1578) | CORRECT (given A Lemma 4(iii)) |
| Lemma 4.2 (1580-1587) | CORRECT (not used in the final proof) |
| Lemma 4.3 (1593-1603) | CORRECT (kernel (a,−x), spectrum and C_ψ recomputed) |
| 8.1 (1695-1703) | calc, a statement about a method; not used |
| Lemma 8.2 (1707-1715) | CORRECT up to a dropped term (G-3) |
| Lemma 8.3 (1719-1730) | CORRECT; (i)'s claim for q_0 is false but unused (a ≥ 1 everywhere) |
| Lemma 8.3′ (1732-1748) | CORRECT (density bound, Leb(Z_η) cover, 9λC_ψ ≤ 0.015 < 1/64 all recomputed) |
| Lemma 8.4a (1754-1774) | CORRECT (AGS 8.3.1 converse: narrow continuity, Borel velocity, continuity equation, a-priori L^1(L^q) integrability all checked; duality and tower step correct) |
| Lemma 8.4b (1776-1791) | CORRECT (Cameron-Martin density, (Eρ^{2q})^{1/2q} = exp((2q−1)|Δ|²/2ε²), Appell, chaos hypercontractivity, dimension-free) |
| Lemma 8.4c (1793-1813) | CORRECT given G-1 bookkeeping; δ in "δ₃ + δ < δ₂/4" is A Lemma 1's free exponent, not the theorem's δ (cosmetic) |
| 8.5, Lemma 8.5′ (1815-1856) | CORRECT ((i) Faà di Bruno argument verified; (iii), (iv) verified) |
| Lemma 8.6 (1858-1879) | CORRECT conclusion; one sub-claim misstated, and i ≥ 2 only sketched (G-4) |
| Lemma 8.7a (1889-1895) | CORRECT |
| Lemma 8.7c (1899-1939) | CORRECT; exponent bookkeeping G-1 |
| Lemma 8.7d (1941-1957) | CORRECT for c = 1; c ≥ 2 sketched (G-4), checked at c = 2 |
| 8.7e (1959-1975) | CORRECT (regularised inverse, closability, duality domain); citation numbering inconsistent (G-5) |
| Lemma 8.8, Prop 8.8′ (1979-1993) | CORRECT up to the omitted n^δ (G-1) |
| (H_ψ′), Lemma 8.9a + examples + backprop corollary (2001-2020) | CORRECT |
| Lemma 8.9 (2022-2063) | small-ball/Bernstein/grid argument CORRECT; conclusion overstated (G-1); G2 uniformity in s unwritten (G-2) |
| Theorem V′ proof 8.10 (2065-2086) | GAP: parameter choice (G-1); otherwise the chain of five couplings is correct |
| Prop 8.11 (2090-2104) | CORRECT (nonzero spectrum of E ↦ E·XXᵀ/n + UUᵀ/n·E is {α_i + β_j}, so ≥ min λ⁺; this checks the C Lemma 3.1(d) input too) |
| Cor 8.11′, (G-a)-(G-c) (2106-2133) | open by its own label; closed in Part I (not refereed here) |

## Detailed findings

### G-1 (GAP, fixable): the n^{O(δ)} bookkeeping in 8.7c, 8.8′, 8.9 and 8.10 does not close as written

- 8.10 (2075) fixes δ₃ = δ₄ = δ/(8P), with δ′ ≤ δ₃ (1805, 2027), and claims the main terms carry n^{δ/4} (2081).
- Three things are missing from that count.
  - The n^δ from "q₁ ≥ 2/δ" in the final pairing (1934-1936) is dropped in 8.8′ (1991) and in 8.10(4).
  - The "+δ" in Lemma 8.9's E[Ω^r | x, e] ≤ Cn^{cδ₄+δ} (2026) is dropped.
  - The Ω-exponent c of 8.7c's final bound is never tracked as a function of P. Each of the ≤ p−1 δ-steps
    multiplies by ‖D^bA‖_op ≤ Ω^{c_b} with b up to P−k, and c_b grows with b (each derivative of Γ̄^{-1} brings another
    λ̄^{-1}). So c(P) can be of order P². Given (x, e) the factors R^{c} = n^{cδ₄} and (max_j|x_j|, max_α|e_α|)^c ≤ n^{cδ′}
    are deterministic. They give n^{c(P)·δ/(8P)}, which is not O(n^{δ}) uniformly if c(P) grows faster than P.
- Two statements of Lemma 8.9 are false as literally written (2026).
  - E[λ_*^{-r} | x, e] ≤ C fails for T1 with unbounded ψ′. Take ψ(t) = t + t³: λ_*^{-1} ≥ ‖Ψ̃′‖_∞²·(…) and
    ‖Ψ̃′‖_∞ ≈ 3 max_α h_α² grows with n. Only Cn^{c r(δ₃+δ₄+δ′)} holds.
  - E[Ω^r | x, e] ≤ Cn^{cδ₄+δ} "for every r" fails for r > (cδ₄+δ)/δ′. Ω ≥ max_α|e_α| is deterministic given (x, e)
    and may equal n^{δ′} off 𝓑.
  - What the proof uses is the norm form ‖Ω^c‖_{L^r(·|x,e)} ≤ C_r n^{c(δ′ + c₀δ₄)}, and that form is true.
- **Fix** (Part I already does this, lines 1107-1113): pick P first, then δ₄, δ′ := δ/(8P·c_*(P)), with c_* the total
  Ω-exponent. Rename the final exponent (it is O(δ)).
  - Nothing else breaks. The ψ-truncation (8.3(ii)) and the x/e-events of 𝓑 cost n^{-K} for any positive δ₄, δ′, at
    the price of more entry moments and more e-moments, all finite under Setup 2.6.4 and hypothesis (b).
  - 8.4c's condition P(δ₂−δ₃) > 5/2 + (P+1)δ₃ + cδ₄ only gets easier.
  - State Lemma 8.9's conclusion as n^{O(δ₄+δ′)} norms.

### G-2 (GAP, fixable): G2 along Y_s uniformly in s, and the constants claim

- 8.9(1)(a) (2038-2041) applies G2 at the n^{cδ₄} grid points s_k with one constant C_K "uniform in s". The givens state
  G2 for one entry-law sequence.
- Uniformity does follow, by a worst-case diagonal argument. If sup_s P_s(bad) ≠ O(n^{-K}), pick s_n attaining it. The
  sequence (Y_{s_n})_n is itself a Setup 2.6.4 sequence (independent entries, mean 0, variance 1/n, moments ≤ max(ν_k,
  Gaussian)), and G2 for it is a contradiction. A Lemma 2 / Part I (1274) do this; Part II does not write it.
- Consequence: the statement block's "No other property of the entry laws is used" and C = C(…, (ν_k), …) (1413-1414,
  2073) are not justified for T1 with ψ ≠ id. The G2 constant is per sequence. Part I says so itself (1168-1169).
- Fix: add the diagonal argument and restate C as depending on the sequence through G2 (ψ = id needs no G2: μ = s_x²).

### G-3 (GAP, minor): a dependency the document does not contain, and a dropped term

- D_dependent_both.md is not in the document. It is cited for Π (D §1) in 3.1 (1546), 8.2 (1714) and Corollary V′ (1618),
  for the cut "O-d" (1545) and for "T2 is T1 for Wᵀ (D §0)" (1619).
  - Each use is elementary: a polynomial Lipschitz bound of S in Y, plus the transpose symmetry.
  - Part I's Lemma TRUNC(a) (1125-1141) proves the general deterministic bound. Cite it in place of D.
- 8.2 (1713) writes ‖W − W̃‖_F² ≤ Σ_e(2|W_e|²1_{B_e} + 2|W̃_e − T_e|²) and drops the |T_e|²1_{B_e} part of
  |W_e − T_e|². On B_e we have |T_e| < |W_e|, so the bound holds with constant 8 in place of 2. Harmless, but it is
  copied verbatim into Part I (1143). Also 8.2's Lipschitz bound omits the |x| ≍ √n factor (cf. TRUNC(a)'s √n); this
  is absorbed by n^{-K}.

### G-4 (under-explained but true): higher derivatives in 8.6(d), 8.7d, 8.5′(iv)

- 8.6(d) (1876-1878) says the D_f(ννᵀ) contribution is O(n^{-1/2}). The piece ∇ν[D_fS]⟨ν, w⟩, summed in HS over f,
  is instead Σ_f|∇ν[D_fS]|² ≈ σ_s²|x|²Σ_kq_2(h_k)²/|∇Q|² = O((1−s)Ω). So it is O(√(1−s)Ω), not O(n^{-1/2}).
  - Only the ⟨∇ν[D_fS], w⟩ piece goes through σ_s‖J‖.
  - The conclusion ‖DA‖_op ≤ Ω^c survives, because the √(1−s) cancels the (1−s)^{-1/2} of
    (n(1−s))^{-1/2}JᵀΓ̄^{-1}. Correct the sentence.
- "Higher i by the same product rule" (8.6(d)), "Higher c in the same way" (8.7d(5)) and "by induction" (8.5′(iv)) are
  sketches. I checked c = 2 for 8.7d and the ν-derived facts of 8.7c (1903-1904): every ∇ν-type factor carries one
  1/|∇Q| next to a factor of HS-size O(1). Row-locality of ∂_f∂_eS and ∂_g∂_f∂_eS for T1 makes every D^iΓ₀ term
  O(√(1−s)^i). The claims hold. For Lean, write the induction once with explicit exponents c_i; these exponents are
  what G-1 needs.

### G-5 (citation hygiene; must be fixed for formalisation)

- Part I cites "F1 3.3, 8.4a/b, 8.7a/b/c as stated in F1 (Phase-4 text)" (1269) and "8.7a–c" (1277). 8.7b is deleted
  (1897), and the Phase-4 text is not in the document.
- Part I also cites "the 'Conditioning' paragraph of 8.7c" (1086). No such paragraph exists; the content is 8.7e
  (1959-1975).
- Replace these with the items Part I actually uses, all present in final form: 3.3, 3.4, 8.2 (L^p construction),
  8.4a, 8.4b, 8.7a, 8.7c's procedure, 8.7e, Prop 8.11.
- The Meyer citation is inconsistent. 8.7 "Inputs" (1885) says "Prop. 1.5.8, equivalently Prop. 1.5.4". The statement
  block and 8.7e say Thm 1.5.1 with Props 1.5.4/1.5.7, and 8.7e admits "the book itself not seen". The mathematical
  content is right and dimension-free: δ: 𝔻^{1,p}(H) → L^p, and 𝔻^{k,p}(H) → 𝔻^{k−1,p} for p > 1. Pin one numbering
  against Nualart (2006) itself.

### G-6 (GAP, scope of Corollary V′; not load-bearing)

- Corollary V′ (1419-1427, 1615-1619) leaves e unspecified. It applies G1 to V(G) and C Lemma 5.4 to "any instructions
  that do not use W".
- G1 needs e, and the later instructions, to be Gaussian-only or initial. If e or later instructions involve other
  non-Gaussian matrices, a hybrid / induction step is needed (C §6, Part I's Cor G10).
- Fix: state Corollary V′ with e initial (or as a function of initial vectors), or defer to Part I.

### G-7 (minor): moment order k₀

The statement block's k₀ = max(2q(P+2), ⌈(K+2)/δ₃⌉) (1414) is below what the truncation needs. Part I's TRUNC uses
⌈8q(K+2)/δ₃⌉, and after G-1 the order ≈ K/δ₄ for 8.3(ii) is needed too. This is moot under Setup 2.6.4 (every ν_k is
finite), but the constants line should be corrected.

### Cosmetic

- 8.3(i): "|q_a| ≤ C_aR^c(…)" fails at a = 0 (q_0 = tψ̃ is unbounded). Only a ≥ 1 is used. Restrict to a ≥ 1.
- 8.4c (1810): the "E‖W̃‖_op ≤ Cn^δ" with "δ₃ + δ < δ₂/4" reuses the symbol δ. Latała gives E‖W̃‖_op ≤ C(ν₄), as used
  in 8.9(0).

## Specific checks requested

- **AGS Thm 8.3.1** (8.4a, 1757-1774). Checked:
  - Narrow (indeed W_q) continuity on [0, 1−τ].
  - The Borel, jointly continuous velocity v^ε_s, which is well-defined because the denominator E g_ε(y − S_s) > 0
    thanks to the smoothing.
  - The continuity equation in 𝒟′, through differentiation under E on compacts of (a, 1−τ) and the tower property.
  - ∫‖v^ε_s‖_{L^q(μ^ε_s)} ds < ∞, by Jensen with an n-dependent constant (legitimate: this is only the a-priori
    hypothesis).
  - p = q ≥ 2 > 1, and the endpoint a ↓ 0 by continuity.
  - The duality with C_c^∞, and E⟨v^ε_s(S_s+εZ), φ(S_s+εZ)⟩ = E⟨Ṡ_s, φ_ε(S_s)⟩.
  - Smoothing is what makes v_s well-defined; the unsmoothed §3.2 is correctly superseded.
- **Malliavin IBP on the Gaussian part only.** W, x, e are frozen and the calculus is in γ = √nG, which is independent
  of them; conditioning is legitimate.
  - ξ_{e,p} is W-measurable (A Lemma 7(b): polynomial in b_e = √sW_e), so it commutes with D.
  - The domain issue (negative moments of λ̄ given W) is handled by the regularised inverse, closability and dominated
    convergence (8.7e), using unconditional moments from 8.9 and Fubini for a.e. W.
  - Meyer's inequality is applied per e, conditionally on W, with dimension-free constants; E_W is taken last by
    Hölder.
  - Per-e IBP plus the single slot-0 sum through (F3) (8.5′(iii)) gives n^{(3−p)/2} without any cancellation across e.
    This is right.
- **Truncation and lattice entries.** 8.2 costs n^{-K} in L^p (not "equal off an event", correctly withdrawn).
  - Lattice/±1 entries enter only through moments, and the remainder bound uses Gaussian smoothing in the output
    (8.4b), not entry densities. 8.1 shows the per-entry route genuinely fails.
  - The conditional exponential moments in 8.4c hold: Hoeffding for h_{s,i} with proxy n^{2δ₃}, and Talagrand
    concentration for ‖W̃‖_op at scale n^{-1/2+δ₃}.
- **Hypotheses beyond Setup 2.6.4.** Theorem V′ for T1 needs σ_ψ > 0, (H_ψ′) and the moment hypothesis (b) on e; for
  ψ = id it needs nothing.
  - Hand-off: Part I does **not** cite 8.4c, 8.5′, 8.6, 8.7d, 8.8′ or 8.9. It replaces them with DISP, NF/PV/PB and LOC.
  - The F1 items it does cite (3.3, 3.4, 8.2, 8.4a, 8.4b, 8.7a, 8.7c's procedure, 8.7e, Prop 8.11) use neither
    (H_ψ′), nor σ_ψ > 0, nor T1's single constraint Q.
  - So the removal claimed in Part I (218-219, 1250-1256) does not leak a hypothesis back in. The only blemish is the
    stale citations of G-5.
- **FSWW.** It appears only in the rejected route of §2. Theorem V′ and every item Part I cites are independent of it.
- **Steps valid for one matrix / staged use only.** Theorem V′ is for one matrix used as W then Wᵀ on its own output.
  Nothing in §8 assumes staging: inputs x, e are independent of W, and a = ψ(Wx, e) depends on W, as intended.
  Prop 8.11 is the general-program hand-off and is correct.


---

# R4 — Referee report on Appendix A (Lindeberg route, frame lemmas)

File: `docs/research/g10_nongaussian_vector_rate.md`, lines 2154–2578 (Appendix A: §0 setting, Lemmas 1–9, Theorems A1, A, B,
§§9–10). Also checked: every Part I (lines 169–1380) citation of an A lemma, against that lemma's actual hypotheses.

Read-only review; no builds or tests run. Every algebraic identity below was re-derived by hand.

## Verdict table

| item (lines) | verdict | note |
|---|---|---|
| §0.1–0.2 setting, Λ (2178–2210) | CORRECT | ∂_e is the total derivative through Avg feedback; no input of the map depends on Y. |
| §0.3 input (A0) = TP4b L4.9.2, 𝒫 = ∅ (2215–2222) | GIVEN (provenance note N1) | Used only as sup_n sup_α E\|x_α\|^p < ∞, which is within the stated form. Lemma 4.9.3 is never used. |
| Lemma 1, trace moments (2235–2245) | CORRECT | |
| Lemma 2, moments of Λ (2247–2255) | CORRECT | The diagonal argument is valid. The continuity remark is superfluous. The constant depends on the law sequence (stated). |
| Lemma 3(a)(b), perturbation (2261–2281) | CORRECT | The √n counterexample in (b) checks. |
| Lemma 4, frame bounds (2292–2360) | CORRECT | The key lemma. Every case was re-derived; it is deterministic and covers reuse, both orientations, tied W, Avg feedback and OuterNonlin for every r. |
| Lemma 5, Gaussian smoothing (2370–2382) | CORRECT | |
| Lemma 6, summed bound (2384–2391) | CORRECT | |
| Lemma 7, interpolation identity (2405–2430) | CORRECT as stated. GAP-1 in how Part I uses it. | κ_k, the re-expansion and the moment orders re-derived. |
| Theorem A1(k*) (2440–2471) | CORRECT | Rate n^{-1/6} (n^{-1/4} if μ₃ ≡ 0). This is not G10's rate, and the doc says so. |
| Theorem B, class 𝓕(L) (2477–2493) | CORRECT | |
| Lemma 8, initial scalars (2499–2504) | CORRECT | |
| Lemma 9 and Theorem A (2506–2524) | CORRECT | The rate is n^{-θ/q}, weaker than G10, and labelled as such. |
| §9 obstructions (2528–2561), §10 (2565–2575) | CORRECT / labelled heuristic | The (O1) computation checks. |

No ERROR found. Two fixable gaps (GAP-1, GAP-2), both at the Part I interface and both true as used. Two provenance notes
(N1, N2).

## Detailed findings

### Lemma 1 (2235–2245): CORRECT
- Closed bipartite walks of length 2k: mean zero forces every distinct entry to appear with multiplicity ≥ 2. Then
  m ≤ k distinct edges, so the walk visits ≤ k+1 vertices.
- Value-partition classes merge a row index and a column index with equal values, so #classes ≤ #vertices ≤ k+1.
- Each contributing tuple has |EΠ| ≤ Πκ_{a_e} n^{-k} ≤ max(1,κ)^k n^{-k}.
- Hence E tr(XXᵀ)^k ≤ B_{2k} max(1,κ)^k n, and ‖X‖_op^p ≤ (tr)^{p/2k} gives n^δ for k ≥ p/(2δ).
- No Latała is needed here; the n^δ loss is consistent with Õ.

### Lemma 2 (2247–2255): CORRECT
- Y_t has independent entries with mean 0, variance exactly 1/n and moments ν'_k (Minkowski), so Lemma 1 applies
  uniformly in t.
- Sup-norm step: Jensen, then a union bound, gives E max|x_α|^p ≤ (nA)^{1/m}.
- Diagonal argument:
  - At fixed n, sup_{t,α} E|x_α(Y_t)|^{pm} < ∞, since x is polynomially bounded in (Y, x⁰) and every ν_k is finite.
  - So A = ∞ yields strictly increasing n_k with (n_k, t_k, α_k) blowing up. The sequence "Y_{t_k} at width n_k, W
    elsewhere" satisfies Setup 2.6.4 with ν', which contradicts (A0).
  - The continuity in t claimed at 2252 is not needed, but it is true.
- The constant depends on the law sequence. This is stated, and Part I (1162–1169) carries it correctly.

### Lemma 3 (2261–2281): CORRECT
- (a) MatMul: y′−y = Y_W(x′−x) + Δe_i x′_j, and the transpose is analogous. With ‖Y_W‖ ≤ λ and |x′_j| ≤ ‖x‖_∞ + D_x,
  this gives the stated bound.
- OuterNonlin, mean value theorem along the segment:
  - the n^{-r}Σ_β cross term is n^{-1}‖Δx‖₁ ≤ n^{-1/2}D_x, which is ≤ D_x in ℓ² over α;
  - the scalar slots cost √n D_c, with √n D_c ≤ D_x for Avg.
- The bootstrap is legitimate: D ≤ |Δ|Q(λ) ≤ λQ(λ), so the sup-norms along the segment are ≤ poly(λ).
- (b) is the same induction. Its example checks: z₁ = c√n, w₁ = c³n^{3/2}, so d ≥ n|Δc|³ while Λ = O(1).
- Every matrix use is handled at its own MatMul instruction. Reuse, tied weights and both orientations need no
  staging.

### Lemma 4 (2292–2360): CORRECT. This is the result Part I leans on most; every case was re-derived.
- **MatMul.**
  - Leibniz with ∂_e²Y_W = 0 gives ∂_e^b y = b e_i(∂_e^{b−1}x)_j + Y_W∂_e^b x. This is valid when x depends on W
    (reuse on its own outputs).
  - (i): direct.
  - (ii): row α picks only the entries e = (W,α,j), contributing ≤ n s²_{b−1}. The second part is
    Σ_e⟨w_α,∂_e^b x⟩² ≤ ‖w_α‖²B_b(x), with ‖w_α‖ ≤ ‖Y_W‖_op.
  - (iii): row i of the first vector is ≤ ‖ξ_{i·}‖√n s_{b−1}.
  - The transpose is the same.
- **Avg.** (i) n^{-1/2}; (ii) n^{-1}B_b(x); (iii) n^{-1/2}‖T^x‖. All correct.
- **OuterNonlin, one block.**
  - "Other" slot: g^α_γ = n^{-r}Σ_{β:β_l=γ}a sums n^{r−1} terms, so |g^α_γ| ≤ CΛ^d/n and ‖g^α‖ ≤ CΛ^d n^{-1/2}.
    The three bounds follow.
  - Scalar slot: correct.
- **OuterNonlin, several blocks.**
  - The coefficient a^π_{αβ} is a ψ-partial at the current configuration and does not depend on e. This is what lets
    the e-sum pass inside the β-sum.
  - (iii) uses Cauchy–Schwarz over e on two blocks: A_{γ₁} for block 1 times the column bound of block 2, uniform in
    γ₂. Then Σ_γA_γ² ≤ CΛ^d‖ξ‖² by (i).
  - If γ₁ is a β-slot, n^{-1}Σ_γA_γ ≤ n^{-1/2}‖A‖, and the ℓ² norm over α is √n CΛ^d‖ξ‖.
  - The all-scalar and scalar-B₁ cases are correct.
  - For r ≥ 2, B₂ in a different β-slot is fine because the column bound is uniform in the coordinate.
- **Induction order.** It is sound: outer induction on b, inner induction over instructions. At order b it uses only
  orders < b, plus order b for earlier objects.
- The constants depend only on (𝒫, b_max, profile). There is no hidden n or row index.
- Remark (2) is right. Only the deterministic |∂_e c| ≤ n^{-1/2}CΛ^d is used, never Lemma 4.9.3's L^p n^{-1}.

### Lemmas 5–6 (2370–2391): CORRECT
- (b): ∂_v of E g(x+σZ) gives σ^{-1}E[g⟨Z,v⟩], and iterating gives h_{k−1}.
- (c): IBP gives E[h_m f] = E[∂^m f]. Only the top part Π⟨z,w_l⟩ survives, giving Σ_{π∈S_m}Π⟨w_l,w_{π(l)}⟩ ≤ m!Π‖w‖².
- Lemma 6: Cauchy–Schwarz in e inside E, then Jensen. The constants do not depend on the dimension.

### Lemma 7 (2405–2430): CORRECT
- Time derivative: Σ_e E[∂_eH·(b_e/2t − a_e/2(1−t))].
- Stein with Var a = (1−t)/n gives (1/2n)E f′(a+b).
- Taylor expansion about the displaced point a, using E b^j = t^{j/2}μ_j.
- Coefficient matching gives κ_k = (t^{(k−1)/2}/2)[μ_{k+1}/k! − μ₂μ_{k−1}/(k−1)!]. Checked:
  - κ₁ = 0;
  - κ₂ = √tμ₃/4;
  - κ₃ = t(μ₄−3μ₂²)/12;
  - κ_k vanishes for Gaussian moments, since μ_{k+1} = kμ₂μ_{k−1}.
- b^{P+1}/t = t^{(P−1)/2}W^{P+1}, so the coefficients are bounded uniformly in t.
- (b) re-expansion: a + b − sb = a + (1−s)b. With p = k + l + 1, the moment orders are n^{-p/2} for the main terms and
  n^{-(P+1)/2} for the remainders.
- ξ_{e,p} ≡ 0 for p ≤ k*−1. Correct.
- The proof uses only that f_e is a C^P function of the single entry, independent of (W_e, G_e). The gradient
  structure f_e = ∂_eH is never used (relevant to GAP-1).
- The sympy check `chk/kappa.py` (2424) is not in the checkout, but the identity is re-derived above, so nothing rests
  on it.

### Theorem A1 (2440–2471): CORRECT
- Main terms:
  - Faà di Bruno, then Lemma 6 at the common point Y_t, with L·B^{1/2} ≤ n^{-1/2}(MnC²Λ^{2d})^{1/2} = CΛ^d.
  - ‖‖ξ_p‖₂‖_{L^r} ≤ (Σ_e‖ξ_e‖²_{L^r})^{1/2} ≤ Cn^{1−p/2} by Minkowski in L^{r/2}.
  - Hölder, then Lemma 2.
  - ξ depends on b_e, and b_e is part of Y_t. This is harmless because Lemma 6 is deterministic.
- Remainders:
  - per entry: σ^{-P}n^{-1/2}Λ(Y′)^d, with Λ(Y′) ≤ Q(Λ(Y_t)+|W_e|) by Lemma 3(a);
  - times n^{-(P+1)/2}, summed over |𝒲|n² entries: σ^{-P}n^{1−P/2}.
- Exponents at σ = n^{-θ}:
  - the order-p term is n^{1−θ−p/k*} ≤ n^{-θ} iff p ≥ k*;
  - the remainder is n^{1−P/k*} ≤ n^{-θ} iff P+1 ≥ 3k*/2.
  - Both are right. The k* = 3 and k* = 4 lists match.
- Kantorovich–Rubinstein and Lemma 5(a) contribute 2σ√M.

### Theorem B (2477–2493): CORRECT
- 𝓕(L) membership of row averages: by Hölder (ℓ^k ≤ ℓ²), n^{-1}Σ_αΠ_l‖v_{l,α}‖ ≤ n^{-1}Π‖v_l‖_F.
- p = 3:
  - k = 1 term: frame bound, n^{-1/2}B₃^{1/2}‖κ‖₂ = O(Λ^d n^{-1/2});
  - k ≥ 2 terms: the n^{-1} Hessian class bound, summed per entry over n² entries, gives n^{-1/2}.
- Remainders: n^{-1/2}.
- Step (1) is Lemma 8 in L¹. Step (3) is G1 with q = 1.

### Lemma 8 (2499–2504): CORRECT
- Lemma 3(b) is deterministic, so c⁰ may depend on (W, x⁰).
- ‖√n|Δc|‖_p ≤ K_p n^δ, and Lemma 2 at t = 1, give ‖Q(…)‖_{2q} = O(n^{δ′}).
- Hölder then gives Õ(n^{-1/2}) in L^q on one probability space.

### Lemma 9 and Theorem A (2506–2524): CORRECT
- Hölder exponents: a + b = q, a·p₁ = 1, b·p₂ = ρ, 1/p₁ + 1/p₂ = 1. Checked.
- E d^ρ ≤ 2^{ρ−1}(…), and A_ρ = O(1) from (A0) via Jensen for ρ ≥ 2.
- Theorem A gives only n^{-θ/q}, honestly labelled. Part I does not use Theorem A or A1.

### Stronger-than-Setup-2.6.4 hypotheses
- None for Lemmas 1–8. A1 needs profile order ⌈3k*/2⌉, and k* = 4 needs μ₃ ≡ 0, but only for the better rate.
- No staging assumption anywhere.
- Avg feedback is handled as a total derivative, deterministically. OuterNonlin is covered for every r ≥ 0.
- No reliance on FSWW and no Latała in Appendix A. Part I uses Latała separately, for O(1) operator norms in LOC.

## Part I's use of each A lemma

| Part I line | A lemma used | matches hypotheses? |
|---|---|---|
| 235, 1230 | Lemma 8 (random initial scalars) | yes |
| 244–248 | Λ of §0.2, without the c₀ term | yes: the program is frozen, and the c̊ are constants absorbed into the profile of ψ̊ |
| 363–366 (RED b) | "computation of Lemma 3(a)" between two different programs, perturbation Σ‖M‖\|d_a\|; Lemma 2 for moments | yes: the same per-instruction induction, with λ := Λ + Σ‖M‖\|d_a\| as base |
| 439, 1274 | "diagonal argument of Lemma 2" transferred to G2 along Y_s | yes, provided G2 is a statement about every Setup 2.6.4 sequence (finite at each fixed n). c̊ does not depend on s, since only the variance enters. |
| 485 (DISP) | Lemma 3(a) (roles of Y and Y′ swapped; \|Δ\| ≤ n^{-1/2+δ₃} ≤ 1); Lemma 4(i) at Y′ ∈ supp χ | yes: both deterministic, valid at any configuration, including truncated or displaced ones |
| 524, 703–720 (ℓ¹, TC rules 7, 7ᵀ) | Lemma 4's OuterNonlin case list and its (iii) ℓ¹/Cauchy–Schwarz step, with derivative blocks replaced by abstract 𝔉-families | yes: the step uses only (i), (ii) of the blocks and the e-independence of a. The r = 2 bilinear computation at 709–711 re-derived: n^{-2}·√n‖ξ‖Ω·n·(nΩ)^{1/2} = Ω‖ξ‖ per α. |
| 1053–1056 (§7.2) | Lemma 7 | GAP-1 and GAP-2 below |
| 1116–1119, 1147, 1164, 1200, 1224, 1245 | Lemma 2 for W̃, Y_s = √sW̃ + √(1−s)G, augmented programs, Λ_vec under each marginal, Ξ_s | yes: W̃ satisfies Setup 2.6.4 with 2ν_k (1129), so Lemma 2's sup_t covers Y_s. The augmented programs are programs. |
| 1243 | Lemma 3(a)-type mean value bound with both endpoints' sup-norms | yes |

### GAP-1: Lemma 7 is stated for f_e = ∂_eH but used for a non-gradient family (lines 1052–1056 vs 2405, 2402–2403)
- Part I applies Lemma 7 to Σ_e E[Ẏ_{s,e}F_e(Y_s)] with F_e = χ⟨∂_eS, φ_ε(S)⟩. φ_ε is a vector field, so
  F_e ≠ ∂_eH for any H.
- The proof (2417–2430) works entry by entry and uses only two facts: F_e(Ŷ^{(e)}(y)) is C^P in y with polynomially
  bounded derivatives, and it is independent of (W_e, G_e). So the conclusion holds.
- Fix: restate Lemma 7 for arbitrary families (F_e)_e of that type, with ∂_e^{p}H replaced by ∂_e^{p−1}F_e. This is
  under-explained, not wrong.
- Truncation: Lemma 7's moment-based constants become deterministic bounds through |√nW̃_e| ≤ n^{δ₃}. That is fine;
  W̃ has mean 0 and variance exactly 1/n, so κ is computed from W̃'s moments.

### GAP-2: "ξ_{e,p} deterministic" is false as written (line 1055 vs 2411–2412, 2428–2430)
- Lemma 7(b)'s ξ_{e,p} = Σ_k κ_k(−b_e)^{p−1−k}/(p−1−k)! depends on b_e = √sW̃_e for every p ≥ 4 (k* = 3). It is
  therefore random and correlated with Y_s, and belongs inside the expectation, not outside it as written at 1055.
- The argument survives:
  - |ξ_{e,p}| ≤ Cn^{-p/2+Pδ₃} holds deterministically by truncation.
  - The Malliavin calculus is in G conditionally on (x⁰, W) (line 265), so Dξ_{e,p} = 0 and ‖D^iζ_e‖ is governed by
    ∂^jχ alone (LOC(iii)), as 1060–1062 claim.
- Fix: write E[ξ_{e,p}∂_e^{p−1}F_e(Y_s)] and say "deterministic given W (W-measurable, bounded by truncation)".

### N1 (provenance, not a gap relative to the givens)
- Line 2221–2222 says (A0)'s exact TeX was not checked. The Summary (line 106) says it was checked (TP4B_CHECK.md, not
  in the bundle). One of the two is stale.
- Line 111 adds that TP4b's proof of Lemma 4.9.2 for OuterNonlin of order ≥ 2 rests on a three-line adaptation of
  TP3b.
- Every Λ-moment bound in Part I goes through Lemma 2 and hence (A0). So r ≥ 2 coverage of the whole proof inherits
  this caveat. PROMPT §3 lists 4.9.2 as a given, so the proof is complete relative to the givens; the caveat should be
  stated once in Part I §9's inputs.

### N2 (minor)
- Line 2252: the continuity in t is unnecessary; finiteness at fixed n suffices.
- Lemma 2's statement covers Y_t only. Part I's uses for W̃ rely on 1129, where W̃ is shown to satisfy Setup 2.6.4.
  A one-line note in Lemma 2 ("any sequence satisfying Setup 2.6.4, e.g. W̃") would close the loop.

## Overall verdict

**PROVED** for Appendix A (lines 2154–2578), with two fixable gaps at the Part I interface (GAP-1, GAP-2). Both are
statement-level and true as used, and need no new mathematics. No ERROR.

Lemma 4 (the deterministic frame bounds), Lemma 3 and Lemma 2 are correct for every program shape G10 requires:
- reuse on a matrix's own outputs;
- both orientations;
- tied weights and backprop;
- Avg feedback;
- OuterNonlin with r ≥ 1.

Appendix A by itself reaches n^{-1/6} in W₁ (n^{-1/(6q)} in W_q), plus n^{-1/2} for the smooth class 𝓕(L). It does not
prove G10, and it says so. Part I uses only Lemmas 2, 3, 4, 7 and 8, and each use matches the lemma's hypotheses except
for the two items above.


---

# R5 — Referee report: Appendices B and C (lines 2579–3444 of docs/research/g10_nongaussian_vector_rate.md)

Scope: Appendix B (single-orientation programs: Lemma F, Lemma P, KEY lemma, Theorems R/1/2/B, Prop 7.1) and
Appendix C (both orientations on independent inputs: Lemma 3.1, Theorem A, Cor 3.4, Lemmas 5.x, Theorem B).
Read-only; nothing was run.

## How Part I uses these appendices

Grep of Part I (lines 169–1380):
- **B Lemma F**: lines 190, 250–251 ("‖V − V̊‖_F = Õ(1) [B Lemma F; G2]"), 534 (Avg frozen, no derivative), 1238
  (Corollary G10: "d(V, V̊) = Õ(n^{-1/2})"). It is applied to the **general** program (both orientations, any reuse).
- **B Lemma P**: appears only in the input list, line 1276. Part I never calls it. Its propagation steps (RED(b)
  line 363, TRUNC(a) line 1138, Corollary G10 line 1243) cite **A Lemma 3(a)**.
- **C Lemma 3.1**: line 381 ("cf. C Lemma 3.1(d)'s example, max ℓ = 0.85", an illustration) and line 1276 (input
  list). The spectral fact Part I needs is proved again inside Part I, Lemma NF(b), lines 611–616. Lemma 3.1 is not
  load-bearing for Part I.

None of the three rests on FSWW (arXiv:2610.35354) or on Kallenberg. Lemma F and Lemma P rest on G2 and Lemma 4.9.2
(givens), plus B's own Lemmas OP, M, B and A, which are proved. Lemma 3.1 is elementary linear algebra.

## Verdict table

| Item | Lines | Verdict | Rests on |
|---|---|---|---|
| B Lemma F (freeze) | 2652–2672 | **CORRECT**, valid for general programs | G2, Lemma 4.9.2 (𝒫=∅), B Lemmas OP, M |
| B Lemma P (propagation) | 2864–2865 | **CORRECT, statement GAP (minor)**: standing hypotheses unstated; not actually used by Part I | Lemmas B, OP, A (→ Lemma 4.9.2) |
| C Lemma 3.1 (structure) | 3219–3230 | **CORRECT** | linear algebra only |
| B Lemma M | 2693–2695 | CORRECT | — |
| B Lemma OP | 2697–2707 | CORRECT | closed-walk count |
| B Lemma KP | 2709–2715 | CORRECT | dyadic decomposition |
| B Lemma LF | 2717–2728 | CORRECT | Rosenthal 1970 (classical) |
| B Lemma A | 2730–2740 | CORRECT | Lemma 4.9.2 (constant oblivious), Lemma Q |
| B Lemma C\* | 2742–2765 | CORRECT given FSWW | **FSWW Prop 3.1** |
| B Lemma C′ | 2767–2798 | CORRECT given cited results | Villani Cor 5.22, Kallenberg FMP Lemma 3.22 and Thm 6.4 (from memory) |
| B Lemma Q | 2815–2828 | CORRECT | Lemma C′ |
| B Lemma C″, difference calculus, Lemma B | 2830–2862 | CORRECT | — |
| B Theorem R, KEY lemma, Lemma T | 2867–2992 | CORRECT given C\* | FSWW via C″ |
| B Theorem 1 (Wφ(Wx)) | 2871–2910 | CORRECT given C\* | FSWW |
| B Theorems B, 2 | 2994–3014 | CORRECT given C\* | FSWW |
| B Prop 7.1 | 3034–3043 | CORRECT | — |
| C Thm 2.1 (FSWW, quoted) | 3158–3189 | unrefereed external; partly re-derived | FSWW |
| C Lemmas 2.2, 2.3 | 3191–3206 | CORRECT | Villani Thm 4.1 |
| C Lemma 3.2 (leverage) | 3232–3237 | CORRECT | — |
| C Lemma 3.3 / Theorem A | 3239–3255, 3121–3129 | CORRECT given FSWW | FSWW |
| C Cor 3.4 | 3256–3267 | CORRECT given FSWW; **GAP (minor)**: needs F ⊥ W, including initial scalars | Villani Cor 5.22 |
| C Lemmas 4.1, 4.2 | 3273–3289 | CORRECT (consistency checks, not used) | Powers–Størmer |
| C Lemmas 5.1–5.4, 6.1 | 3307–3358 | CORRECT for stage-wise programs; same independence caveat in 5.1 | — |
| C Theorem B (stage-wise) | 3360–3383 | CORRECT given FSWW; **GAP (minor)**: initial scalars ⊥ matrices assumed, not in Setup 2.6.4 as written | FSWW, G1 |
| C §7, §8 | 3385–3433 | labelled open or sketch; no false claim found | — |

## Detailed findings

### B Lemma F (2657–2667): CORRECT, and valid for general programs

The induction compares two runs that use **the same** matrices, the original program and the frozen program P̊.
- MatMul: Δ_out = MΔ_in, or MᵀΔ_in. The orientation is irrelevant, so nothing restricts the lemma to single-orientation
  or staged programs. The Appendix-B setting (W forward only) is introduced only at R2 and R3 (2674 ff.), after Lemma F.
  Part I's use on general programs (250, 1238) therefore matches the lemma's hypotheses.
- ‖M‖_op = Õ(1): Lemma OP (2697) needs only independent mean-zero entries with E|X_ij|^k ≤ ν_k n^{-k/2}. It covers
  non-identical and lattice laws, matching Part I's (H1).
- Nonlin and OuterNonlin: the coordinatewise mean-value theorem is applied on the segment between
  (u_β, u_{β⃗}, c) and (ů_β, ů_{β⃗}, c̊).
  - Every point of the segment has entries ≤ Π, so |∇ψ| ≤ C(1+Π)^m.
  - The OuterNonlin cross term n^{-r}Σ_{β⃗}Σ_i|Δ_{β_i}| = r n^{-1}Σ_γ|Δ_γ| ≤ r n^{-1/2}‖Δ‖, which gives ‖·‖ ≤ r‖Δ‖
    after summing over β.
  - The scalar term contributes √n|c−c̊| = Õ(1) by G2. The arithmetic is correct.
- Π = Õ(1): both runs are Setup 2.6.4 programs. P̊ uses ψ(·; c̊) with c̊ deterministic and independent of n. Lemma 4.9.2
  (𝒫=∅) gives sup_β E|u_β|^p = O(1), and Lemma M turns this into a max over nN coordinates at cost n^{δ}. |c| = Õ(1)
  by G2.
  - Lemma 4.9.2 controls MatMul-output coordinates as well, by composing with an identity Nonlin. This is
    under-explained but true.
- Constants: products of finitely many Π^m and ‖M‖_op factors, combined by Hölder. They depend on (program, profile up
  to order 1, ν_k, p, δ). Nothing secretly depends on n.
- Kets: P̊ has the same kets as P (Def 2.6.5 uses c̊ only). Correct.
- Minor: Part I's (H2) has initial rows N(0,Σ⁰) rather than iid N(0,1). Lemma 4.9.2 still applies after writing
  x⁰ = Σ⁰^{1/2}·(iid) as a linear Nonlin. This is under-explained, not wrong.
- No FSWW, no Kallenberg.

### B Lemma P (2864–2865): CORRECT; statement GAP (minor)

- **Statement gap.** The one-line proof ("path expansion and Lemma B: every operator has op norm Õ(1)") silently uses
  three standing hypotheses that the statement omits:
  - (i) Π(u(M)) + Π(u(M′)) = Õ(1), i.e. coordinate moments of both runs (Lemma A, hence Lemma 4.9.2);
  - (ii) ‖M′‖_op and the environment op norms are Õ(1) (Lemma OP);
  - (iii) the §3 setting: frozen program, W used forward only. The difference calculus (2833–2843) has no rule for a
    Wᵀ-MatMul.
  Under (i)–(ii) the proof is correct. The path expansion has c(program) terms, each a product of ≤ N operators with
  op norm ≤ CΠ^m, or Õ(1) by Lemma OP, applied to a source of norm Õ(1); Hölder closes it.
  - The extension to a Wᵀ-MatMul is the one-line rule Δ = (M−M′)ᵀz(M) + M′ᵀΔ^z, with the same bound.
  - **Fix:** state Lemma P with hypotheses (i) and (ii) and add the transposed rule.
- **Mismatch with Part I.** Part I lists "B Lemma P" as an input (1276) but never applies it. Its Π-Lipschitz
  post-processing and run comparisons (363, 1138–1141, 1242–1243) cite A Lemma 3(a), whose deterministic form uses
  both endpoints' sup norms. Either remove Lemma P from Part I's input list, or say which step uses it. Nothing in
  Part I depends on the missing hypotheses of Lemma P.

### C Lemma 3.1 (3219–3230): CORRECT

- (a) The identity S = Σ W_ij v_ij holds, and |v_ij|² = |X_{j·}|² + |Y_{i·}|² ≤ R² since (a+b)² ≥ a²+b².
- (b) Σ = L Cov(W) Lᵀ = n^{-1}LLᵀ = VVᵀ.
- (c) S lies in span{v_ij} = range Σ. The Gaussian linear image has the same covariance.
- (d) Checked:
  - ker L = {P_Y^⊥ M P_X^⊥}. On its complement, M = MP_X + P_Y M P_X^⊥ splits into Frobenius-orthogonal pieces.
  - ‖MX‖² ≥ σ⁺(X)²‖MP_X‖², and ‖YᵀM‖² ≥ σ⁺(Y)²‖P_YM‖² ≥ σ⁺(Y)²‖P_YMP_X^⊥‖².
  - So the nonzero spectrum of n^{-1}LLᵀ is ≥ min(λ⁺K_X, λ⁺K_Y).
  - Kernel vectors n_ab satisfy Lᵀn_ab = Y_bX_aᵀ − Y_bX_aᵀ = 0.
- The numerical remark (λ⁺(Σ) = λ⁺(K_X) exactly) agrees with the exact spectrum {μ_i + μ′_j} of E ↦ PE + EQ (zero
  eigenvalue of YYᵀ/n plus λ_min of XXᵀ/n).
- Part I's NF(b) (611–616) re-proves the full-rank case independently and correctly. No FSWW.

### Remainder of B (alternative route, [FSWW])

I checked every step of Lemmas M, OP, KP, LF, A, Q, C\*, C′, C″, B, T, the KEY lemma, Theorem 1 and Prop 7.1. I found
no false statement.
- **Lemma C\* arithmetic (2758–2764).**
  - X_β = √n w_βU_β gives Cov = A/n and Δᵀ(A/n)^†Δ = n²D²h_β.
  - The first term is ≤ 16ν₄k²M², using (a+b)⁴ ≤ 8(a⁴+b⁴). The second term is ≤ 2^{p+2}ν_{p+2}k^{1+p/2}M^p, and
    2^{(p+2)/p} ≤ 4 for p ≥ 2.
  - Σh_β = rank A ≤ k is what removes the √n. Correct given FSWW.
- **Lemma C′ (2767–2798).**
  - Gaussian completion: U_mᵀg = AA^†T = T, because T ∈ range A a.s. Cov(g|𝓕) = P/n + (I−P)/n = I/n, because T ⊥ ξ
    given 𝓕.
  - Disintegration uniqueness and the conditional law of (S_u, T) are correct.
  - It rests on Villani Cor 5.22 (measurable optimal plans), Kallenberg FMP Lemma 3.22 (randomisation) and Thm 6.4
    (disintegration with an independent component). All three are cited from memory, as the text admits (2779, 122).
    The statements given agree with my recollection of those results, but the numbering is unverified.
- **Lemma Q (2815–2828).** The induction is correct: (ii) follows from (i) at α−1 together with the original
  independence, (iii) from C′, and (i) at α from (iii) plus factorisation.
  - The hybrids H^α are therefore genuine Setup 2.6.4 matrices, independent of E, so Lemma A's diagonal argument
    applies. Lemma 4.9.2's constant is oblivious (summary line 109), so the argument is not even needed.
- **KEY lemma (2928–2992).**
  - Cavity split: G − H^α = e_α(G_α−Z_α) + Π_{>α}(G−W) is exact.
  - T1 uses W_α ⊥ 𝓕_α and G_α ⊥ 𝓕_α separately, with LF(a). The non-𝓕_α-measurable γ is split off by Hölder, and
    |γ| = Õ(1) because Z ⊥ (G, E) by Lemma Q(i) at α = n.
  - T2 uses LF(b) for ‖(Ô_{<k})ᵀρ_αᵀ‖_∞ and (5.2). The dense-type bound ‖K−K̂‖_F ≤ C Π^m n^{-1/2}‖Δ‖ is correct.
  - Masked words / Lemma T: (YΠ_{>α}(W−G)R′^α)_α = (T_>(Y)(W−G)R′^α)_α is exact. With KP this gives
    ⌈log₂n⌉^j losses, absorbed into n^δ. The recursion terminates.
- **Theorem 1.**
  - The cavity identity a(G) − a(H^α) = e_α(…) + Π_{>α}(a(G) − a(W)) is exact, because rows > α of H^α are W's.
  - The diagonal term ρ_{αα}(…) = Õ(n^{-1/2}) holds.
  - ‖T_>(W−G)D‖ = Õ(1) holds by OP applied to the masked matrices, or by KP.
- **Prop 7.1.**
  - The cross terms vanish because y ⊥ (x, W, G) and E y_αy_α′ = δ_αα′.
  - E‖ρ_α‖² ≥ Σ_β W₂²(marginals) = c_μ².
  - It needs identically distributed entries, which the proposition assumes explicitly. Correct.
- **Scope.** Single orientation is required only for the matrix being replaced. Theorem B's "more generally" clause is
  correctly justified.
- **Dependence.**
  - Theorems R, B, 1 and 2 rest on FSWW through Lemma C\*. Theorem 1 says so; the dependency table at 3074 says so.
  - The "p-range caveat" (2643–2645) is sound: one coupling per target q, with p₀ fixed by q, δ and the program.

### Remainder of C (alternative route, [FSWW])

- **Lemma 3.3 arithmetic (3242–3248).**
  - T₁ ≤ (2ν₄+6)(k+m)n²R², using ED⁴ = 2EW⁴ + 6(EW²)² and Σℓ = rank Σ ≤ n(k+m).
  - T₂ ≤ 2^{p+2}ν_{p+2}(k+m)n^{p/2+1}R^p.
  - Hence W_p ≤ K_pR. Correct given FSWW Thm 2.1.
  - Remark (iv) (x = e₁) shows the order is attained.
- **Lemma 2.2** is correct.
- **Lemma 2.3** is correct. Σ̄_η^{-1} ⪯ Σ̄^{-1} gives domination, and the LHS approximations each cost ≤ η c_p√r.
- **Lemma 4.2** (consistency only) is correct: C = Cov(WX, WᵀY) has entries X_{ja}Y_{ib}/n, rank ≤ km and
  ‖C‖_HS = ‖X‖‖Y‖/n. Powers–Størmer is stated correctly.
- **Lemmas 5.1–5.4** are correct for stage-wise programs.
  - In 5.1, the partition/Hölder/Jensen moment bound checks out.
  - In 5.4, Λ uses only marginal moments of each realisation, so Hölder under the coupling is legitimate.
- **§6.3 (rewrite ρ, deep linear backprop).** The ket identity Var(hat|Wy⟩ − Σc̊_s hat|Wz_s⟩) = 0 is correct. The
  stage-wise check for deep linear backprop is correct.
- **GAP (minor, C Theorem B, Cor 3.4, Lemma 5.1).**
  - These treat F_ℓ = (initial vectors, **initial scalars**, other matrices) as independent of W^ℓ (3258, 3310, 3355).
  - Setup 2.6.4 as stated in the prompt does not say that initial scalars are independent of the matrices. C does
    not freeze the scalars first, and claims not to use G2 (3444).
  - B avoids the issue explicitly by freezing first (2671–2672).
  - **Fix:** either add "initial scalars independent of 𝒲", which is the natural reading of TP4b, or freeze first via
    B Lemma F. The second option adds G2 to C's dependencies.
  - This does not affect Part I.
- **§7 and §8** are labelled [open] or [sketch]. Their displayed claims are either elementary (Ky Fan step, sufficiency
  identity) or explicitly heuristic. I found nothing asserted as proved that is false.
- **FSWW status.** C §2 honestly records what was re-derived (steps 1–5) and what was quoted (Lemma 3.1 chaos
  representation, Bonis Lemma 3). Theorems A and B and Cor 3.4 are therefore conditional on an unrefereed preprint, as
  their tags state.

## Overall verdict: PROVED (for what Part I uses), with minor fixable gaps

- The three items Part I cites are correct and use neither FSWW nor any Kallenberg lemma: B Lemma F, B Lemma P, and
  C Lemma 3.1.
  - Lemma F is valid for general programs, which is how Part I uses it.
  - Lemma P's statement should carry its standing hypotheses. Part I does not actually invoke it.
  - Part I's use of Lemma 3.1 is illustrative, and NF(b) re-proves the needed fact.
- The rest of B and C is correct conditionally on FSWW Prop 3.1 (unrefereed), Villani Cor 5.22 and Kallenberg FMP
  Lemma 3.22 / Thm 6.4 (cited from memory). Its only gap is the unstated independence of initial scalars from the
  matrices in C. No ERROR found.


---



# Re-referee of the [fix4] repairs (commit 486231dd03)

Part I: GAPS REMAIN (minor; no new error) -> residual items fixed by hand in [fix5]. Part II and Appendices: CLOSED (k0 cosmetic -> [fix5]).

---

# R6: referee check of the fix4 repairs to Part I (commit 486231dd03)

Scope: every Part I item tagged R1 (N-2, G-2, C-1, L-1, N-1, G-1, G-3, R-1, ℓ-1, ℓ-2, S1) and R2 (g1, m1–m6), plus every
other change the diff makes to lines 1–1552 (Part I and the Summary). Each item was read against the original report
(P443-referee.md), the diff and the repaired passage in context. Every new inequality and exponent was re-derived.
Line numbers refer to docs/research/g10_nongaussian_vector_rate.md at 486231dd03.

## Verdict table

| item | lines | verdict |
|---|---|---|
| R1 N-2 NF(f) Faà di Bruno rate | 650–662 | CLOSED |
| R1 G-2 GF(a)/(b) for W-free maps; GF(d) OuterNonlin Jacobians | 792–796, 918–932, 951–990 | CLOSED |
| R1 C-1 Cor 5.3(iii) (and 5.3(i) rewrite) | 1009–1051 | CLOSED |
| R1 L-1 LOC(iii) c_op | 430–449 | CLOSED |
| R1 N-1 NF(d) bare terms | 638–642 | CLOSED |
| R1 G-1 Hadamard of two (E)-factors | 928–930 | CLOSED |
| R1 G-3 σ_min wording | 862 | CLOSED |
| R1 R-1 RED(b) per-p coupling | 335–342 | CLOSED |
| R1 ℓ-1 (B1′) | 508, 528–534 | CLOSED |
| R1 ℓ-2 flattened OuterNonlin norm | 557–566 | CLOSED |
| R1 S1 absent-file claims | 33, 56–74, 100–147, 188 | NOT CLOSED (minor residue, non-load-bearing) |
| R2 g1 TRUNC(b) | 1257–1264 | CLOSED |
| R2 m1 χ̃ never contributes | 1070–1074, 1179–1186 | CLOSED |
| R2 m2 PB(d) scope, D_fP_N, all i | 1104–1142 | CLOSED |
| R2 m3 c_* independent of k | 1221–1225 | CLOSED |
| R2 m4 column count, quantifier order | 301–303, 1358–1369 | CLOSED |
| R2 m5 input lists | 1396–1415, 1536–1545 | NOT CLOSED (minor: F1 Lemma 8.8 missing from both lists) |
| R2 m6 "(F3)" | 1205 | CLOSED |
| untagged: frame-direction induction | 692–699 | GAP (minor, wording): the stated induction covers the wrong derivative order |
| other Part I changes: (H2) reduction, LOC (1−s)^{i/2} factors, §7.2/§7.3 ξ inside E and δ/4 removal, GF(c′) Ñ-consequence bullet | 213–216, 473–480, 837–841, 1155–1202 | CORRECT |

No NEW ERROR. No new hypothesis beyond Setup 2.6.4. No changed statement that the rest of the proof uses in a stronger
form: every edited statement is unchanged or strengthened, except PB(d), now stated on U_1 ⊃ supp χ, and every use of
PB(d) (§7.3, through F1 8.6) is on supp χ.

## Checks per item

**N-2.** ‖d^qg(G)‖ ≤ C_q g_0^{-1/2−q} follows from G^{-1/2} = π^{-1}∫t^{-1/2}(G+t)^{-1}dt, since
∫t^{-1/2}(g_0+t)^{-1-q}dt = B(½, q+½)g_0^{-1/2-q}. Each Leibniz term of ∇^i(NᵀN) has at least one differentiated N, so
the bound is ≤ √nΩ^c. The Faà di Bruno term is n^{-1/2−q}(√n)^q = n^{-1/2−q/2} ≤ n^{-1}, with the maximum at q = 1. The
Leibniz sum on N·g then gives √n·n^{-1} and Λ^d·n^{-1/2}, both ≤ n^{-1/2}Ω^c. Downstream uses (PB(d) i = 1, the
consequence for Ñ) use only q = 1 or the L² form, so they are consistent.

**G-2.** A W-free map is a Nonlin/OuterNonlin composition of (x⁰, S), so GF(a)/(b)'s steps apply verbatim. Its
intermediate sup norms are ≤ CΛ^d by polynomial growth.
- Jacobian bullet: ∇_Y^c(∇G(S)[v]) = Σ_π∇^{|π|+1}G[v, h_B] is exact Faà di Bruno with v fixed.
- HS-cov needs a Ĝ-free tensor and independent (G)-tangents of S. Both hold.
- (B-HS′) at order |π|+1 ≥ 2 gives ‖T_v‖_HS, ‖T′_v‖_HS ≤ CΛ^d|v|.
- Mixed case: contracting a non-(G) block costs |h_B| by Cauchy–Schwarz.
- Products/inverses: the right-to-left conditioning in the inverse chain is valid.
- n^{-1}abᵀ: the four Leibniz cases give ≤ Ω^c|v|², n^{-1}Ω^c|v|², n^{-1}Ω^c|v|², and the cross case.
- Gram block: tr(E[uuᵀ]E[u′u′ᵀ]) ≤ ‖·‖_op·tr ≤ nΩ^c. Checked.

**C-1.** The partition expansion of ∇^{|C|}V_e[Ĝ_C] over (I_0, I_2..I_a) is correct, with F_1 = E_e constant.
- The identity Q_r∘S ≡ 0 is applied with the matrix arguments held fixed. This is legitimate because it is a
  deterministic identity in Y for any fixed directions.
- Ĝ-sets are disjoint across blocks.
- The E_e block is deterministic or (E), so GF(c) applies with j = |π| ≥ 2.
- In step 3, W_{B,C}'s r-th coordinate is Σ_π∇^{|π|+1}Q_r[U, h_D] with |π|+1 ≥ 2. GF(c) holds with U as the
  deterministic argument, and E|U|² ≤ Ω^c by (i).
- Factor 1: E‖∇^{|A|}(NᵀN)^{-1/2}‖² ≤ n^{-1}Ω^c is the L² form at line 830.
- Independent factors multiply, giving n^{-1}Ω^c. Correct.
- 5.3(i) now cites GF(d) for ∇Γ̄^{-1}, which removes the PB(d)↔5.3(ii) circularity. n^{-1}|Jᵀu·w′| ≤
  n^{-1/2}‖Γ₀‖^{1/2}|u||w′| holds. E|w′|² ≤ nΩ^c then gives Ω^c.

**L-1.** The cyclic factorisation tr(B_1e_{a_1}e_{b_1}ᵀ⋯) = Π(B_r)_{b_{r−1},a_r} is correct, including Eᵀ letters
(a and b swap). Each free index lies in exactly one factor, so Σ_fT² factorises.
- s_2 ≤ i, since each both-free factor uses two of the 2i free indices.
- ‖B‖_F² ≤ n‖B‖², and a row/column norm or an entry is ≤ ‖B‖.
- ‖Y‖^{2(2k−m)} ≤ (2nθ)^{2−m/k}.
- σ_s^{2i}: n^{s_2−i−m/k}(2θ)^{2−m/k} ≤ (2θ)², using 2θ_op ≥ 1 (C₁ ≥ 2).
- i = 0: n^{-1}(2nθ)^{1−j/2k} ≤ 2θ.
- The trace-bound parenthetical, tr A^{2k−1} ≤ ‖A‖^{k−1}tr A^k, is correct.
- The new (1−s)^{i/2} factors on c_∞, κ and χ follow from the Ĝ-trick.
- κ: 2⟨K−K̊, ∂K⟩ + ∂K·∂K gives n^{-1/2}M^c. Checked.

**N-1.** For l ∈ {1,2}: CS + (B2) with the other h in the ℓ² slot. For l ≥ 3: ℓ¹/ℓ^∞ and (B1) at order j−1 ≥ 2. Correct.

**G-1.** E|v⊙w|² = Σ_αEv_α²Ew_α² ≤ E|v|²E|w|², with independence from disjoint Ĝ-sets. Correct.

**R-1.** |d_a| is a function of V_{<a}(M). The p-dependent coupling gives ‖|d_a|‖_{L^p}. The Hölder step uses marginal
moments only. Correct.

**ℓ-1.** (B1′) one instruction: Σ_{α,β}n^{-r}|h_{1,γ}| = ‖h_1‖_1 whether γ = α or γ = β_m. In compositions, (B1′)
handles the single-block (|π| = 1) case that (B1) could not. For two blocks: (B1) outer, (B2) inner. Correct.

**ℓ-2.** The own-only, β-only and mixed counts were re-derived: op ≤ CΛ^d, Frobenius² ≤ CΛ^dn^{1−d′}, and slice CS
n^{d′}·n^{-2d′}. The α-slices are disjoint. Correct.

**g1.** The decomposition (W−T)1_B + (T−W̃) is right, since T = W off B. |T| < |W| on B, so the ≤ 8|W|²1_B step holds.
- E(ΣX)^p ≤ |𝓔|^p max EX^p, and EX^p ≤ (E|W|^{4p})^{1/2}P(B)^{1/2} = ν_{4p}^{1/2}n^{-p}ν_k^{1/2}n^{-kδ₃/2}.
- The recentring error is n^{-1/2−(k−3)δ₃}. I re-derived it from |E W1_B| ≤ ν_kn^{-1/2−(k−1)δ₃} and the variance
  deficit ≤ ν_kn^{-1−(k−2)δ₃}. Its total is dominated once k(1−1/(8q)) ≥ 3.
- Final: n^{1+δ−kδ₃/(8q)} ≤ n^{-K} for k ≥ 8q(K+2)/δ₃. Correct.

**m1.** δ is local, and ζ_e ∝ ∂^jχ is supported in supp χ ⊂ U_1. Iterated δ's stay supported there. Correct.

**m2.**
- i = 1: HS ≤ ‖N‖‖dg‖‖h↦∇(NᵀN)[h]‖_HS|c| = √n·n^{-3/2}·n. The first term is √R√n·n^{-1/2}. The rank-R piece is
  √R n^{-1/2}. Checked.
- All i:
  - ‖v‖_H² = nE⟨v,Ĝ_0⟩².
  - ⟨Jᵀw, Ĝ_0⟩ = ⟨∇S[Ĝ_0], w⟩, differentiated with w and Ĝ_0 fixed.
  - Leibniz over A ⊂ [i].
  - GF(a) on the (G)-tangent ∇^{|A|+1}S[Ĝ_0, Ĝ_A].
  - GF(d) for Γ̄^{-1}, with Γ̄ ∈ 𝔐 and λ_min ≥ λ̄ by PB(a).
  - Prefactor (1−s)^{i−1}, with i ≥ 1. Correct.
- The supp χ̃ parenthetical is also correct: (1−s)^{j/2}·(1−s)^{-1/2} with j ≥ 1.

**m3.** LOC(i) has M-exponent ≤ 1 (θ_∞^{1/2k} is an n-free constant). The c_op M-exponent is 0. κ uses M² and Ω^c.
Order P → c_* → (δ₃, δ′) → k. Correct.

**m4.** Freezing removes scalars only, and RED is one-for-one, so the column count is preserved.
- Theorem T at (2q, r = 2q, δ/2) gives ‖S−S′‖_{L^{2q}} unconditionally.
- CS with ‖Q(Λ_vec)‖_{L^{2q}} ≤ n^{δ/2}, then n^{-1/2}, gives Cn^{-1/2+δ}.
- 2q ≥ 2 meets step 4's q ≥ 2. Correct.

**m6.** Closed.

## Findings (not closed or new)

1. **m5 residue (minor, bookkeeping).** Line 1205 now cites "F1 Lemma 8.8, condition (F3)", and PV(iii) (762) proves
   "F1 8.8's (F2)" for the 8.7c procedure. Yet neither the Inputs list (1401–1404) nor Final status (1538–1539) lists F1
   Lemma 8.8 (Part II line 2224). The fix-log claim "aligned completely" (1518) and "Every item closed" (1498) are
   therefore slightly overstated. Add F1 Lemma 8.8 to both lists.
2. **S1 residue (minor, non-load-bearing).** These still lean on files absent from the bundle:
   - line 158: "[proved]: proved from … the cited lemmas (A, B, C, **O**, F1)" (O_obstructions is absent and unused);
   - lines 1431–1432: §9 check item 6 says "REF_F1b checked 8.7c … REF_F4b checked §7.3", offered as evidence;
   - line 223: "(REF_F4a remark on (H3))".

   None is used by a proof step. Mark them historical or delete them, consistent with lines 188 and 1550.
3. **Untagged change, lines 692–699 (frame-direction induction): GAP (wording); the conclusion is true.**
   - The new paragraph proves only that derivatives of a depth-(d+1) direction along E_e or directions of depth ≤ d are
     frame directions.
   - The IBP step needs the reverse order. Pairing with the new direction σ_sAV_k differentiates the remaining slots
     V_l along it. This produces ∇F^{old}[F^{new}]: an older direction differentiated along a newer, deeper one.
     The stated induction does not cover this, so "the induction is well-founded … at every IBP step" (699) does not
     follow as written.
   - The gap is harmless. PB(c) (1087–1099) is stated and proved for derivatives along *any* frame direction E. Its
     ingredients (PV(ii) with direction E, rules 2/3ᵀ, 7ᵀ, 8) need only that E satisfies the frame-direction
     requirement, and a new direction does as soon as it is created, because v_e ∈ 𝔉.
   - Fix: induct on creation order. Each new direction is a frame direction once v_e ∈ 𝔉. Derivatives of any existing
     direction along any already-created frame direction or E_e are frame directions by PB(c).
4. **Scope wording (minor).** GF(c′)'s "consequence for Ñ" is stated "on supp χ" (820). PB(d)'s new all-i proof applies
   it, through GF(d)'s P_N generator, on U_1 ⊋ supp χ (1131). The consequence's proof uses only NF on the full-rank set
   (U_1 ⊂ {λ_min K ≥ 0.56λ̊}), so it holds there. State the consequence for every full-rank configuration.

## Overall: GAPS REMAIN (minor)

All eleven R1 repairs and all of R2's g1 and m1–m4, m6 are closed, with every new inequality and exponent checked. No repair
introduced a false statement or a hypothesis stronger than Setup 2.6.4. What remains is bookkeeping (m5: F1 Lemma 8.8
missing from the input lists; S1: three leftover references to absent files) and one untagged explanatory paragraph
(692–699) whose induction is stated in the wrong derivative order. PB(c)'s general statement already covers that order.
None affects a statement, a hypothesis or the rate.


---

# R7: referee report on the fix4 repairs in Part II (F1) and Appendices A–C

File: `docs/research/g10_nongaussian_vector_rate.md` at 486231dd03 (Part II = lines 1553–2433, App. A 2436–2874,
B 2875–3406, C 3407–3761). Read-only. Every new inequality and exponent below was re-derived by hand.

**Overall verdict: CLOSED** (no false statement introduced; every load-bearing item closes). One residual
constants-line defect (G-7, moot under Setup 2.6.4) and a few cosmetic points remain.

## Verdict table

| item | verdict | where |
|---|---|---|
| R3 G-1 exponent bookkeeping | CLOSED | 1586–1593, 1990–2014, 2160–2177, 2235–2244, 2273–2296, 2349–2363 |
| R3 G-1 norm forms of 8.9 | CLOSED (true, and sufficient) | 2278–2282, 2287–2296 |
| R3 G-2 G2 uniform in s (diagonal) | CLOSED | 2299–2311, 1586–1590 |
| R3 G-3 D-file citations, 8.2 term | CLOSED | 1562–1564, 1730–1733, 1900–1910, 1807 |
| R3 G-4 higher-order inductions | CLOSED | 2055–2064, 2082–2112, 2194, 2196–2203 |
| R3 G-5 citation hygiene | CLOSED (one cosmetic omission) | 1594–1598, 2116–2122, 2217–2220 |
| R3 G-6 Corollary V′ scope | CLOSED | 1600–1612, 1801–1809 |
| R3 G-7 moment order k₀ | NOT CLOSED (cosmetic; moot under Setup 2.6.4) | 1592, 2311, 1923–1926, 2358 |
| R3 cosmetic (8.3(i) a ≥ 1; 8.4c Latała) | CLOSED | 1920–1922, 2009 |
| R4 GAP-1 general-family Lemma 7 | CLOSED | 2689–2726 |
| R4 GAP-2 ξ_{e,p} inside E, W-measurable | CLOSED | 2705–2708, 2724–2726; Part I 1159–1162 |
| R4 N1 (A0) provenance | CLOSED | 100–102, 2497–2505, 1398–1401 |
| R4 N2 Lemma 2 scope, continuity | CLOSED | 2529–2541 |
| R5 Lemma P hypotheses, Wᵀ rule | CLOSED | 3136–3138, 3164–3170 |
| R5 C initial scalars; Thm B Step 0 | CLOSED | 3564, 3613, 3662, 3671–3677, 3760 |
| R5 (H2) Σ⁰ reduction | CLOSED | 214–216, 2962–2964 |

No NEW ERROR found.

## Findings

### G-1 (CLOSED)
Parameters (1591, 2350–2354): P = ⌈12/δ⌉, δ₂ = δ/2, δ₃ = δ/(8P), δ₄ = δ′ = δ/(16P·c_tot), c_tot ≥ c_IBP·c_Ω, c_rem, c_cut,
3κ+1. Checked:
- δ₄ = δ′ ≤ δ₃ (c_tot ≥ 1).
- 8.4c condition: δ₃ + (κ+1)(δ₄+δ′) ≤ δ/(8P) + δ/(8P) (c_tot ≥ κ+1) = δ/(4P) < δ/8 = δ₂/4 (P ≥ 12). This condition does
  make the exponential moment work: Θ_e² ≲ n^{2κδ₄+2(κ+1)δ′}(1+‖Y_s‖)² + h², h sub-Gaussian with proxy n^{2δ₃}, and
  2δ₃ + 2(κ+1)(δ₄+δ′) < δ₂/2 < 2(δ₂−δ₃).
- Main terms: Pδ₃ + c_IBP·c_Ω·(δ₄+δ′) ≤ δ/8 + δ/(8P) ≤ δ/4; integrated against (1+(1−s)^{-(p−1)/2}) with the cut
  τ = n^{-1+δ} gives n^{δ/4}(log n + (τn)^{(3−p)/2}) ≤ Cn^{δ/2}.
- Remainders: 3/2 − Pδ₂ + (2P+1)δ₃ + c_rem(δ₄+δ′) ≤ 3/2 − 6 + δ/4 + δ/(4P) < −4. The count n²·n^{-(P+1)/2}·ε^{-P} =
  n^{3/2−Pδ₂} re-derived.
- Cut: c_cut = κ+1 suffices (the Lipschitz constant of ψ̃ is ≤ CR^κ(1+max|e|)^κ). This gives n^{δ/2+δ/(8P)} ≤ n^{3δ/4}.
- Non-circularity holds: c_IBP, c_rem and c_Ω depend only on (P, κ), and Ω's exponents never involve δ's, q or k₀.
  The exponents are existential ("explicit" means a finite exponent produced by finitely many Hölder/Leibniz steps,
  and no number is written down). That is what G-1 needs.
- Dropped n^δ in the final pairing: replaced by Minkowski, ‖Σ_eζ_e²‖_{L^q} ≤ Σ_e‖ζ_e‖²_{L^{2q}} ≤ n² max_e‖ζ_e‖²_{L^{2q}}.
  This is correct and loses nothing. It is consistent with Part I §7.3 (1185, Minkowski in L^{q/2}).
- The "+δ" of old 8.9 is gone.

Norm forms (2278–2280), all true and all that 8.8′ and 8.4c use:
- λ_*^{-1} ≤ (1+‖Y‖‖Ψ̃′‖)²(s_x^{-2} + (|a|²/n)^{-1}), with ‖Ψ̃′‖_∞ ≤ CR^κ(1+max|e|)^κ ≤ Cn^{κ(δ₄+δ′)} off 𝓑. Cauchy–Schwarz
  gives n^{2κ(δ₄+δ′)}.
- λ̄^{-1} ≤ 1 + λ_*^{-1}.
- Ω: n^{2κ(δ₄+δ′)}·n^{δ′}·n^{(κ+1)δ₄} ≤ n^{(3κ+1)(δ₄+δ′)}, so c_Ω = 3κ+1 is correct.
- ‖Ω^c‖_{L^r} = ‖Ω‖^c_{L^{cr}}.
- Ω ≥ R^{κ+1}(1+max|e|) dominates ‖Ψ̃^{(k)}‖_∞ ≤ CΩ^κ and |q_a| ≤ CΩ^{κ+1} (a ≥ 1).
- The step-(0) requirement ‖(|a|²/n)^{-1}‖_{L^{2r}} ≤ C_r independent of R is proved by steps (1)–(4). Here v ≤ C_v uses
  |ψ̃| ≤ C(1+|t|+|e|)^κ, which does not depend on R, so c₂ is R-free.
- 8.7e only needs finiteness, so it is unaffected.

### G-2 (CLOSED)
At each fixed n, sup_s E|·|^p < ∞, so divergence of sup_n sup_s forces n_j → ∞. Then "Y_{s_j} at width n_j, G
otherwise" is a Setup 2.6.4 sequence with ν′_k, since W̃ and G are both Setup 2.6.4. The Avg limit σ_ψ² is law-free.
G2 contradicts the divergence.
- Markov at p = ⌈8K₁⌉ (ε = 1/4) gives n^{-2K₁}.
- Conditional-to-unconditional Markov gives the factor 2. There are Cn^{2κδ₄} grid points, and 2K₁ − 2κδ₄ ≥ 2K+2.
- The constant's dependence on (W_n)_n is stated (1586–1590, 2275–2276, 2347).
- Cosmetic: "uniformity ... holds **iff** G2's constant is uniform" (1589). Only "if" is shown.

### G-3 (CLOSED)
8.2 re-derived:
- |nv_e − 1| ≤ ν_k n^{-(k−2)δ₃};
- |W̃_e − T_e| ≤ Cn^{-1/2−(k−3)δ₃};
- the 8|W_e|²1_{B_e} bound (|T_e| < |W_e| on B_e);
- ‖‖W−W̃‖_F‖_{L^{2p}} ≤ Cn^{1/2−kδ₃/(4p)}, which matches TRUNC(b) at p = 2q;
- the √n-restored Lipschitz bound;
- k ≥ 4p(K+2)/δ₃.

Cosmetic: "which has L^{2p} norm" (1906) refers to ‖W−W̃‖_F, not to the displayed squared sum. The remaining D mentions
(1635, 1638, 1665, 1668, 1740, 1810) are in unused or historical text.

### G-4 (CLOSED)
- 8.5′(iv): the ordered-partition expansion is correct. Row-locality (ii) restricts I₀ to row i, giving (1−s)^{m/2}. Each
  block B_l contributes |x|·‖D^{|B_l|}F_l‖_{F⊗HS} ≤ s_xΩ^c. At most one factor is vector-valued.
- 8.6(d):
  - Step 1: the sum n^{r+1}, times (1−s)^{r−1}n^{-(r+1)}, gives (1−s)^{(r−1)/2}.
  - Step 2, a = 0: (1−s)^{b/2}.
  - Step 2, 1 ≤ a ≤ b−1: Cauchy–Schwarz over j gives n·n^a·n^{b−a+1} = n^{b+2}, which is cancelled exactly.
  - Step 3: ‖D^m∇Q‖² = σ_s^{2m}|x|^{2m}Σq_{m+1}(h_i)², with N_Q^{-1/2}√n ≤ s_x^{-1}. The corrected m = 1 split is
    right: the ν⟨∇ν[D_fS],u⟩ piece is σ_s‖J‖‖∇ν‖ = √(1−s)Ω^c/|x|.
  - Step 4: the r = 0 term is (1−s)^{(i−1)/2}.
  - The dependence 8.6(d) → 8.7d(2)–(3) is non-circular.
- 8.7d(5): ∇^b_Y(∇Q)[E] = (−q_{b+1}(h)⊙Π(E_lx), 0) and ∇^b_YN_Q[E] = Σ_α(q₁²)^{(b)}(h_α)Π(E_lx)_α (h is linear in Y).
  The bounds Ω^c and Ω^c/|x|, and the Leibniz step for ⟨ν, W⟩, check out.

### G-5 (CLOSED)
The stale 8.7b / Phase-4 / "Conditioning" citations are removed, and the Meyer numbering is unified. Cosmetic: Prop 1.3.2
(commutation, cited in 8.7 Inputs, 2118) is missing from the input lists of the statement block (1594–1598) and the 8.10
header (2339–2341). Part I §9 and the Final status list it.

### G-6 (CLOSED)
Corollary V′ is scoped correctly. A Gaussian matrix shared between e and later instructions is harmless, because the
S-coupling is conditional on (x, e) and S ⊥ M given (x, e).

### G-7 (NOT CLOSED; cosmetic, moot because Setup 2.6.4 makes every ν_k finite)
The new k₀ (1592) is still below what the proof uses.
- (a) 8.9(1)(a) needs entry moments up to ⌈(2K₁+1)/δ₄⌉ = ⌈(2K+2κ+3)/δ₄⌉ (2311). k₀ lists ⌈(2K+2κ+2)/δ₄⌉.
- (b) 8.3(ii) at L^q, as used in 8.10 step (1) (2358), needs P(max_α|h_α| > R) ≤ n^{-2q(K+1)}, i.e. k ≳ (2q(K+1)+1)/δ₄.
  The q-free term (2K+2κ+2)/δ₄ does not cover this, and neither does 8q(K+2)/δ₃ = 4q(K+2)/(c_tot·δ₄) once c_tot is
  large.
- (c) k_{G2} is undefined in Part II (1592). It is defined only in Part I (1230), for a different program.

Fix: k₀ ⊇ ⌈(2q(K+κ+2)+1)/δ₄⌉, and define k_{G2}.

### R4 GAP-1, GAP-2 (CLOSED)
The general-family Lemma 7 needs only f_e ∈ C^P, independent of (W_e, G_e).
- Stein uses f′.
- Both Taylor expansions and the (b) re-expansion stop at f^{(P)}, so the remainders are ∂_e^PF_e. This is consistent
  with F1 Lemma 3.3 and 8.4c.
- The gradient special case reproduces the old statement, and Theorem A1 is unaffected.
- κ₁ ≡ 0 needs only Var W̃_e = 1/n.
- Truncated bounds |ξ_{e,p}| ≤ Cn^{-p/2+Pδ₃} and |η| ≤ Cn^{-(P+1)/2+(P+1)δ₃}, re-derived. These include the μ₂b^{P−1}
  term, which gives n^{-(P+1)/2+(P−1)δ₃}.
- ξ_{e,p} is W_e-measurable, so Dξ = 0 in the G-calculus, and it now sits inside E.
- Stale but harmless: F1 Lemma 3.3's proof (1748–1750) still argues via "A Lemma 7 uses of H only …". It could now cite
  the general-family form directly.

### R4 N1, N2 (CLOSED)
- The three provenance statements agree.
- Lemma 2's fixed-n finiteness is correct (x_α is polynomial in (Y, x⁰), and all moments are finite).
- The extension to W̃ is the same argument.

### R5 Lemma P (CLOSED)
- The Wᵀ rule Δ = (M−M′)ᵀz(M) + M′ᵀΔ^z is correct.
- Hypotheses (ii) and (iii) are consequences of Setup 2.6.4, not new assumptions.
- Lemma P is removed from Part I's inputs.

### R5 C initial scalars / Thm B Step 0 (CLOSED)
A Lemma 3(b) is deterministic and applies to C's programs. Λ (A §0.2: op norms, sup norms, |c₀|) is Õ(1) from C Lemmas
5.1–5.3 at deterministic c₀, without G2. √n|c⁰ − c₀| = Õ(1) by hypothesis, so d = Õ(n^{-1/2}). The added independence
hypotheses in Cor 3.4, 5.1 and 6.1 are exactly what Lemma 5.1's proof ("x does not descend from U, hence independent")
uses. None of this affects Part I.

### R5 (H2) (CLOSED)
x⁰ = x̃⁰(Σ⁰)^{1/2} is a row-wise linear Nonlin on iid N(0,1) initial vectors. It is valid also for singular Σ⁰, and the
projection to the original array is 1-Lipschitz in d.

## Other observations (cosmetic, no verdict change)
- 8.10 step (1) (2358) now says that 8.2 and 8.3 cost n^{-K} "in L^q(·|x, e) off 𝓑", but 8.2 is proved unconditionally.
  The claim is true: W ⊥ (x, e), and off 𝓑 the polynomial x- and e-dependence costs n^{O(δ′)}, which n^{-K} absorbs.
  The text does not say this.
- 8.9's constant list (2275) names only ν₄. The proof also uses the truncation moments of G-7(a) and Rosenthal moments.
- Interface: none of the statements Part I cites (F1 3.3, 3.4, 8.2, 8.4a, 8.4b, 8.7a, 8.7c procedure, 8.7e, Prop 8.11;
  A Lemmas 1–4, 7–8; B Lemma F; C Lemma 3.1) was changed in a way Part I does not track. 8.7c's final pairing and
  Part I §7.3 now use the same Minkowski step. A Lemma 7's general form is what Part I §7.2 invokes.
- No new hypothesis stronger than Setup 2.6.4 enters Theorem V′, Part I, or the A/B items Part I uses.
