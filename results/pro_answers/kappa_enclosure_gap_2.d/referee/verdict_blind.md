# Referee, phase 1 (blind): kappa enclosure gap 2

Written before reading any proof section, `analysis/analysis.md`, `literal/literal.md` or any prover's check script or
log. Read: the problem, gap 1, the brief, `check_price.py`, the statement sections of `kcalc.md` (§0–1) and `qcalc.md`
(§0–1), the modules `kcalc.py`, `qcalc.py`, `literal/zlit.py` (as definitions), `lean/*.lean`, and the claims the
orchestrator listed. Tags: [P] proved by me (argument given below), [N] numerical (script → log in this directory).
All scripts run from the repo root, fixed seeds, one thread.

The referee's oracle (`ref_common.py`) is independent of the provers' code: own RoPE matrices (equal to the engine's,
difference 0.0), forward map in elementary operations, and L_δ applied exactly by nested forward-mode jets along the
eigen-directions of δ, all roles at once. It is validated against a reverse-mode Hessian plus central differences
(3e-10) and a closed form (`t1_split.log`).

## Verdict table

| # | claim | verdict | evidence |
|---|---|---|---|
| 1 | split h = (1/H) Σ_h (h^K_h + h^Q_h); exact formulas `h_K`, `h_Q` (kcalc Thm 4, qcalc Q3/Q4, Q0) | SURVIVES | [N] `t1_split`: 11 cases (r = 2, 3, 4; D = 4, 6, 8; H = 1, 2, 3; PD and rank-2 C; \|x\| scales 0.3–3): max-norm error 3.8e-14 of max\|h\|, entrywise 2.8e-9 (floor 1e-6 of scale); diagonal and cross-row parts ≤ 3.8e-14. Role-split oracles: h_K 3.6e-14, h_Q 9e-14; oracle K + Q vs full 5e-15 (no cross-head term); diag h^Q = 0 to 1.6e-14 |
| 2 | j = L_δ F(C) + F(δ) equals the problem's Price form | SURVIVES, with a reading | [N] `t1_split`: 8e-15 when only the k-same term carries its u↔v copy (explicit, q and k-cross terms once). The problem's "+ the same with u and v exchanged" read as applying to all four terms is wrong by a relative 1.0 (≈ factor 2). `kcalc.LkF` = k-cross + k-same + k-sameᵀ to 1.5e-15 |
| A | Lemma P / Cor. P2: Φ ∈ C², Φ' = E j, Φ'' = E h for every segment of correlation matrices, singular allowed (2 < d, 4 < d) | SURVIVES | [N] `t2_price2_*` (T = 4, D = 12, H = 2). PD, pointwise at s = ½: exact pathwise d²/ds² (1e6 samples) vs E h (2e4): rms z 0.76, max 1.15 over 7 entries; wrong alternatives rejected (h_K only: rms 5.5; 2L^kF(δ) counted once: 24; 0.9·E h: 4.5). Theorem T integrated, PD: rms z 1.04. **Singular C₀** (C₀₁ = 1 in-row; C₁₃ = 1 cross-row; C₂₃ = −1): rms z 1.51, 0.97, 0.69 (max 2.65; pooled 21 entries rms 1.11), with "2×" rejected at rms 96, 70, 21 and "0.9×" at 9.2, 7.1, 2.4. [P] sketch below. Not tested: the thresholds d ≤ 4 themselves |
| M0 | E_C Π \|x_b\|^{−p m_b} ≤ Π_roles E\|ξ\|^{−p\|m\|_role}, any correlation matrix | SURVIVES | [P] generalised Hölder with exponents M/m_b per role (each x_b ~ N(0, I_d)), independence across roles; equality at x_b all equal. [N] `t5_moments`: d = 6, c = 0 … 1: 0.221 → 0.250 = bound |
| T | Theorem T (Taylor with integral remainder; ½ sup E Z2; sup_s\|J(C_s)[Δ]\|; λ_min(C_s) ≥ λ̂(1 − sα)) | SURVIVES | [P] given (A): ∫₀¹(1−s) = ½; Φ'(s) − Φ'(0) = ∫₀ˢ Φ''; Weyl with ‖sΔ‖_op ≤ s\|e\|_F. [N] the identity itself: row A. C_s is a correlation matrix on [0,1] by convexity, so (h1) + (h3) deliver the hypothesis of (A) |
| C1 | χ² formula, finiteness iff max μ < 1, transfer, θ on the segment | SURVIVES | [P] 1-d: ∫q²/p = (1−μ²)^{−1/2}; diagonalise; 320 copies. Σμ² = ‖Ĉ^{−½}EĈ^{−½}‖_F² ≤ α². [N] `t5_moments`: quadrature d = 1, 2 (12 digits; divergent at μ ≥ 1), MC with R = 12 copies 1.06131 ± 0.00018 vs 1.06133. Lean L1, L1m, L2 compile |
| C2 | α'² = min(α², tr(\|Ĉ⁻¹\|e\|Ĉ⁻¹\|e)), β = min(α', \|e\|_op/λ̂) | SURVIVES | [P] Σμ² = tr(Ĉ⁻¹EĈ⁻¹E) ≤ entrywise bound; max\|μ\| ≤ ‖E‖_op/λ̂ ≤ ‖e‖_op/λ̂ (\|E\| ≤ e entrywise, e ≥ 0); Π(1−μ²)^{−160} ≤ exp(160 Σμ²/(1 − max μ²)). Needs β < 1 (not stated in the summary given to me) |
| C5 | E_Q W ≤ E_P W + ‖W − c‖_p (2TV)^{1−2/p} χ^{2/p}, p ≥ 2 | SURVIVES | [P] Hölder with p' = p/(p−1) ∈ [1, 2] and log-convexity of L^r norms of dQ/dP − 1 between r = 1 (2TV) and r = 2 (χ) |
| D | moment table m(n,d), r(k, 64), r(k, 32); sup over correlation matrices = E y^M; finiteness | SURVIVES | [N] `t5_moments` (mpmath, 50 digits): all 16 entries equal the claimed values rounded up; r(k, N) is the minimum over REAL p (p* = 13.54 at N = 64, 12.56 at N = 32; admissible: p ≥ nk/2 for n ≤ 2, k ≤ 4 … 6); with integer p = 14 one gets 1.335094 (gap 1's 1.7824745 = its square). [P] Hölder/Lyapunov/max ≤ sum |
| D4 | majorant moments finite uniformly iff order < 16; fixed PD C iff order < 32 | SURVIVES | [P] "if": M0. "only if" for the majorants: at C = 11ᵀ all keys coincide, Z2^K ≥ \|k\|⁻⁴ a(directions), a > 0 on positive measure (sum of nonnegative terms, no cancellation), E\|k\|^{−4m} = ∞ for m ≥ 16; same for Z2^Q with \|q\|. PD: density ≤ c × product Gaussian. For h itself (not the majorant) nothing is claimed |
| K5 | kcalc Thm 5: Z2^K ≥ \|h^K(X; C, Δ)\| on the Δ-box and the (symmetric) C-box, both widenings; entry ≤ rho | SURVIVES | [N] `t3_majorant_s1`, `_s2` (r = 3; D = 4, 6; H = 2; 197 adversarial ascents over X, Δ, E, with sign corners and the exact sup over E): max ratio 0.980 (entry widening), no ratio > 1. Diagnostics: degree-2 part alone 0.957, degree-3 part alone 0.971. C^ modes: PD, rank 2, all-ones, symmetric non-PSD. Further runs: addendum |
| Q5 | qcalc Q5: Z2^Q ≥ \|h^Q\|, family by family and per head, on the two boxes | SURVIVES | [N] same runs: per head and family max ratios QQ 0.99992, QK 0.895, Qδ 1.0000000000 (never above 1 + 1e-9; that family is its exact supremum), total Q 0.994. One early candidate (seed 1, run 94, entry (3, 2)) is a rounding artefact: `t3_artifact_check.log` |
| K5+Q5 | Z2 := Z2^K + Z2^Q ≥ \|h(X; C, Δ)\| (head-mean conventions) | SURVIVES | [N] `t3`: total 0.789 (rho/fast), 0.984 (entry/tight); `t6_assembled_far`: max(\|h\| − Z2[entry, tight]) = 6.6e-16 over 12000 samples on the segment |
| K6 | kcalc Thm 6 (★K): Z2^K ≤ ρ²R₂⁴(a₀ + a₁ρ) + 16ρ²R₂², a₀ = 4317/64, a₁ = 205.875; on G 1143.25ρ² + 3294ρ³; holds on all of Ω | SURVIVES | [P] arithmetic re-derived from the statement (below): c₄ = 13 + 8k₃ + t₄, b₄ = 31 + 14k₃ + t₄, with k₃ = 2/√D and t₄ = (D−1)/D proved by me (both sharp, [N] ratio 1.0000000000 at D = 4, 6, 64). [N] `t4_normonly_s1, _s2`: ascent over X (norms free, no event G) and over PSD C^ of any rank: max Z2^K/bound 0.585 |
| Q6 | qcalc Q6 (★★): c_QQ = (2 + c_f)², a₂ = 20 + 16c_β + 2c_f², a₃ = 38 + 40c_β + 8c_f²; on G ρ²(534.75 + 957.25ρ) | SURVIVES | [P] arithmetic re-derived from F4–F8 (below), F4–F8 themselves proved by me. [N] max Z2^Q/bound 0.634; F-facts by own autograd ≤ 1 (‖B‖_op exactly 1.0000000000) |
| K7, Q7 | moments: ‖Z2^K‖₂ ≤ 242.84ρ² + 654.11ρ³; √E(Z2^Q)² ≤ ρ²(57.48 + 105.71ρ) | SURVIVES | [N] `t5_moments`: 242.8327 / 654.1092; 57.4794 / 105.7059. [P] Lyapunov + max ≤ sum over ≤ 64 positions (N = 64 matches R* over row(u) ∪ row(v)); for Q7 the product R*²·p_u p_v factorises because keys and queries are independent roles (true for every C); Cauchy–Schwarz for p_u p_v |
| E1 | \|Att(C') − Att(Ĉ)\|_uv ≤ E_Ĉ Z1 + S/2 | SURVIVES | [P] T + (h4) + (h5). [N] `t6_assembled_far`: all entries hold; max(\|j\| − Z1) = 0 over 2e5 samples |
| E2 | S ≤ E_Ĉ Z2 + θ √(E_Ĉ Z2²) for λ̂ > 0, α < 1 | SURVIVES | [P] C1 with W = Z2(e; ·, Ĉ) ≥ 0, P = N(0, Ĉ), Q = N(0, C_s), both PD by T; E_Ĉ Z2² < ∞ (order 2 < 16) |
| E3 | S ≤ V1* for every correlation matrix, no θ, no λ_min, no α | SURVIVES, hypothesis to state | [P] the norm-only bounds hold for every X, and each \|x_t\|² ~ χ²_64 under every correlation matrix, so the moment bound does not depend on the law. Positive definiteness is not needed, but **Ĉ PSD with unit diagonal is** (K6, Q6 use the PSD lemma at the centre; the sampler needs it too): for a computed Ĉ this is a hypothesis to certify, not a free fact. With the claimed constants: S ≤ 300.32ρ² + 759.82ρ³ |
| G2 | "Lemma G2 settled" | NARROWED | G2-B bounds \|Att(C') − Att(Ĉ)\| (E1) and sup_s\|J(C_s)[Δ]\|; it does NOT prove the displayed inequality of Lemma G2, whose left side is E_{C_s} Z(e; X, Ĉ) with the absolute values inside. As a replacement of Lemma A3's z in Theorem 1 it is sufficient (Theorem 1 only needs a bound of \|Att(C') − Att(Ĉ)\| over the box); the literal G2 stays open (rows L-*) |
| Lean | L1–L5, L1m | SURVIVE as stated; two do not match the use | [N] all six recompiled, axioms propext / Classical.choice / Quot.sound, no sorry (`t8_lean_recompile.log`). L3 assumes `ContDiff ℝ 2 phi` on all of ℝ and uses `deriv phi 0`; Φ(s) = Att(C_s) exists only where C_s is PSD (in general only on [0, 1], e.g. C' singular), so L3 does not apply as stated: needs `ContDiffOn … (Icc 0 1)` / `derivWithin`, or an extension lemma. L5's variance lemma is scalar-valued; F2/F4 use it for vectors in R^D. Nothing in Lean covers Price, the majorants, the norm-only bounds, the moments or the Gaussian χ² formula |

### Literal-G2 worker's claims (blind; object definitions from `literal/zlit.py`)

| # | claim | verdict | evidence |
|---|---|---|---|
| L-g | ‖d(P_k y/\|k\|)[δ]‖ ≤ (2/√3)\|y\|\|δ\|/\|k\|², sharp | SURVIVES | [P] with y = a k̂ + y⊥, δ = t k̂ + δ⊥: \|k\|²·d = −(δ⊥·y⊥)k̂ − a δ⊥ − t y⊥; the squared norm is a quadratic form with top eigenvalue (1 + x + √((1−x)(1+3x)))/2, x = \|y⊥\|²/\|y\|², maximal 4/3 at x = 2/3 (dimension ≥ 2). [N] `t9_literal` (addendum) |
| L-U2 | W = ρ\|x₀ − x₁\|: change ≥ π^{−½}(1 + α/√2)^{−½}λ^{−½}ρ² | SURVIVES | [P] x₀ − x₁ ~ N(0, 2(λ + sρ)) per channel with Δ₀₁ = −ρ, λ = 1 − Ĉ₀₁, α = √2ρ/λ; change = ρ E\|ξ_d\| √2 (√(λ+ρ) − √λ) = E\|ξ_d\|√2 ρ²λ^{−½}/(1 + √(1 + α/√2)) ≥ claim, since E\|ξ_d\| ≥ √(2/π) and 2/(1+√(1+a)) ≥ (1+a)^{−½}. It shows that transport-type bounds of Lipschitz functionals cannot have a Ĉ-independent ρ² constant; it says nothing about Z itself |
| L-T | transport identity; \|E_{C_s}Z − E_Ĉ Z\| ≤ s sup_t E Z2^T ≤ s(E_Ĉ Z2^T + θ√E(Z2^T)²); moments < 64/3; pathwise constants on G | SURVIVES in structure; constants [N] pending | [P] v_t(x) = ½ΔC_t⁻¹x transports N(0, C_t) (d/dt C = vC + Cvᵀ = Δ); C_t⁻¹X = w − C_t⁻¹ tΔ w with w = Ĉ⁻¹X gives \|(ΔC_t⁻¹X)_a\| ≤ Σ_b e_ab\|w_b\| + \|e_a·\|₂ (tα/(1−tα))‖w‖_F ≤ ω_a; C1 for the transfer. Not proved by me: the a.e.-gradient form of the identity for the non-smooth Z (integrability near the zero sets and at \|x\| → 0). The constants 107/144 and 13.3/17.8 follow arithmetically from `zlit.lemma_d_bounds` on G (106.62 + 143.86ρ, 13.29 + 17.79ρ: recomputed by hand); Lemma D itself: [N] in the addendum |
| L-P | smoothing bound with Z^τ, order ρ^{3/2} | UNVERIFIED (logic only) | The chain E_{C_s}Z ≤ E_{C_s}Z^τ ≤ E_Ĉ Z^τ + sup E Z2^τ and the transfer are sound given Price for Z^τ; the bounds 0 ≤ Z^τ − Z ≤ ρτξ_τ and Z2^τ ≤ ρ²(1+ρ)(c₁ + c₂/τ)Π are existence statements with objects I was not given; not checked |
| L-open | literal G2 OPEN | AGREE it is not decided (by them or by me) | A Ĉ-independent c₂ exists iff sup over Ĉ, boxes of (E_{C_s}Z − E_Ĉ Z)/ρ² is finite, which is governed by the local-time terms E[δ(f) Γ_Δ(f)] of the brackets f of Z; U2's mechanism needs a bracket that vanishes to first order on a set the degenerating law concentrates on, and I found none in T2–T4 (queries and keys are independent roles; RoPE rotations differ by position), but have no proof. Their numerical evidence was not reproduced |

## Arguments behind the [P] tags

**(A), sketch.** For f smooth with bounded derivatives Price holds on any PSD path (characteristic functions; no density
needed). Apply it to F·χ_ε, χ_ε = Π_vectors η(|x|/ε): F is degree-0 homogeneous in every vector, so derivatives of order
k are O(Π|x|^{−k_a}) with Σk_a = k and, because δ has zero diagonal, k_a ≤ 1 per vector per application of L. Cut-off
terms: derivatives of χ_ε are O(ε^{−k}) on a set of probability O(ε^d) under every correlation matrix (marginals are
N(0, I_d)); after Hölder with M0 they are O(ε^{d−2−}) (first order), O(ε^{d−4−}) (second order). Dominated convergence
in the integrated identity, then continuity of t ↦ E_{C_t} j, E_{C_t} h (X_t = C_t^{½}ξ is continuous, uniform
integrability from M0 with a margin: needs d > 2, d > 4). Nothing uses a density of the joint law, so singular C is
covered; the Monte Carlo test at three singular C₀ agrees.

**K6.** Barred quantities: θ̄_a ≤ ρR₂², ω̄_a ≤ p_aρR₂², Ω̄ ≤ ρR₂², κ̄_a ≤ ρ²R₂⁴, Ū_ab ≤ ρR₂² (always a ≠ b, δ has zero
diagonal, so only products r_x r_y with x ≠ y occur: R₂ suffices), |⟨·|a|·⟩|_bar ≤ k₃ r_a² r r, |tr| ≤ t₄ r_a² r_b².
- c̄_a ≤ p_a ρ²R₂⁴ [6 + 2 + 4 + 1 + (2 + 4 + 1 + 1)k₃ + t₄] = c₄ p_aρ²R₂⁴.
- S: (B) 2; (D1) 1 + 2 + 2 + 2 + 2 = 9; (D4) t₄. D without (A): (C1) 4 + 4 + 2 = 10; (C2) 4k₃; (D3) 3k₃. D' the same.
  Total 11 + t₄ + 2(10 + 7k₃) = 31 + 14k₃ + t₄ = b₄, each times Σ p_a p'_b m̄_ab ≤ 1 + 4ρ (F3a at the PSD centre).
- (A) twice: c₄ Σ_a p_a n̄_a ≤ c₄(1 + 2ρ) (F3b-type bound at the PSD centre). 2L̄¹(w) ≤ 2(4 + 2 + 2)ρ²R₂² = 16ρ²R₂².
- k₃: |α|(|G_bc| + |N_ab||N_ac|) + β(|G_ba||N_ac| + |N_ab||G_ac|) ≤ (r_a²/√D) r_b r_c sup_θ ‖cosθ·diag(2,1,1) + sinθ·σ‖_op
  with σ the swap of the first two coordinates; the top eigenvalue (3c + √(4 − 3c²))/2 is increasing in c = cos θ, = 2
  at c = 1. So k₃ = 2/√D. t₄: ‖Hess‖_F² = (2D + (D − 3)s²)/|k|⁴ ≤ D(D − 1)/|k|⁴ for D ≥ 3, then Cauchy–Schwarz.

**Q6.** From F4–F8: Ŝ_uv ≤ ρR*²p_up_v[6 + 4c_β + (10 + 8c_β)ρ]; X̂_uv ≤ ρR*²p_up_v[4 + 4c_β + c_f² + (9 + 12c_β + 4c_f²)ρ];
Ŝ_uv + Ŝ_vu + 2X̂_uv gives exactly a₂ + a₃ρ; QQ: η_uη_v ≤ (2 + c_f)²p_u²p_v²; Qδ ≤ 2ρ²α_uα_v ≤ 2ρ²p_up_v. F4 (τ_u|q|² =
D − |κ̄|² − Var s), F5 (‖Hc‖_F² = (2|P(κ − κ̄)|² + (D−1)sc²)/|q|⁴ ≤ (D−1)|κ − κ̄|²/|q|⁴, D ≥ 3), F6 (‖P_uOP_a‖_F² =
D − 2 + s²/D), F7 (Cauchy–Schwarz of the PSD form, Σ_e A_ve dc_ve = 0), F8 (‖e_a − A_u‖₁ = 2(1 − A_ua)) checked by hand.

## Logic audit of the chain (task 7)

1. (h5) is delivered: C_s − Ĉ = sΔ lies in the C-box, Δ in the Δ-box, C_s is a correlation matrix; K5 and Q5 are stated
   for all symmetric C in the box, more than needed. The difference "symmetric" vs "correlation" does not matter for G2-B.
2. (h4): Z1 (gap 1's Z, widenings removed, both u↔v copies of all four terms) ≥ |j|: yes, and it over-counts: j contains
   T1, T2, T3 once and T4 for (u, v) and (v, u). A valid, smaller Z1' is T1 + T2 + T3 + T4(u,v) + T4(v,u), about half
   of Z1 where T1–T3 dominate.
3. u = v: h^Q_uu = 0 and Z2^Q_uu = 0 (Q0), h^K_uu and Z2^K_uu covered by the same formulas; tested.
4. Head averaging: F = (1/H)Σ_h F^h; L²F^h = (L^k + L^{q_h})²F^h; both modules return head means; verified by row 1.
5. F is evaluated at M = C_s in h(X; C_s, Δ): yes, Φ'' = E[L²F(C_s) + 2LF(Δ)] because F is linear in M.
6. PSD: the norm-only bounds need the CENTRE Ĉ PSD with unit diagonal, not the box points; (h1) delivers it. E3 needs
   no positive definiteness. E2 needs λ̂ > 0, α < 1.
7. Perfect correlation: per role the worst product in h is |x|⁻⁴ (two positions, each twice), integrable iff d > 4; 64
   is far inside. For a finite VARIANCE of a Monte Carlo estimate of E h one needs d > 8 (not an issue at 64).
8. The claim "moments of order below 16" is uniform in C; for a fixed PD C the order is 32 (D).
9. Not delivered by anyone: the literal Lemma G2 (row G2).

## How loose (task 6, `t6_assembled_far.log`: T = 4, D = 12, H = 2, ρ = 0.66, e = |Δ|)

|R| = |Att(C') − Att(Ĉ) − J(Ĉ)[Δ]| ≤ S/2 holds in every entry, with S/2 between 257 and 1e5 times |R| (Z2[rho, fast]),
35–700 times for Z2[entry, tight]; ½ sup_s E|h| (the best any pointwise majorant can do) is 1.2–8 times |R|. E Z2 is
essentially all Z2^K (share 1.000 in the worst entry). The norm-only V1* at this D is 715 against S = 5.8. At this ρ the
second-order term S/2 (0.5–2.9) exceeds the first-order E Z1 (0.25–1.1) and |Att(C') − Att(Ĉ)| itself (0.06–0.19): the
bound only pays for small ρ. At D = 64 with the claimed constants, S/2 ≤ 150.2ρ² + 379.9ρ³ is below gap 1's 26ρ only
for ρ < 0.14.

## Not verified in phase 1

- (A): no test at D ≤ 8 or at the thresholds; the cut-off argument is my sketch, not a line-by-line proof.
- Majorants: numerical only (no proof read); sizes r ≤ 3 so far (r = 4, D = 16 in the addendum), never T = 64, D = 64.
- K4/Q3/Q4 formulas as printed in the .md: only the code was tested against the oracle.
- kcalc Cor. 7(b) (Anderson) constant: argument checked by hand, not numerically.
- qcalc "without widening" bound and the sharpness statement of Q7: not tested.
- L-P constants, L-T's regularity of the transport identity, L-open's numerical evidence.
- C2, C5: proved by hand, no numerics.
- Pending at the time of writing (scripts frozen before phase 2; results in the addendum): `t3_majorant_s3`, `_s5`,
  `t4_normonly_s3`, `t6_assembled_near`, `_sing`, `_const`, `t9_literal`.

## Addendum 1 (blind numerics that finished after the table was written; scripts unchanged; still before `literal.md` was read)

- `t4_normonly_s1`, `_s2` are the runs quoted in rows K6, Q6.
- `t6_assembled_near.log` (ρ = 0.038): all entries satisfy |R| ≤ S/2 and |I| ≤ E Z1 + S/2; |R| itself is below its Monte
  Carlo error there (≤ 2.4e-4 ± 3e-4), ½ sup_s E|h| = 1e-5 … 1.1e-4, S/2 = 1.8e-3 … 7.6e-3 (Z2[rho, fast]) and
  4.5e-4 … 3.9e-3 (entry, tight): the majorant is 35–100 times ½ sup E|h|, and S/2 is 7–18 % of E Z1.
- `t9_literal.log`. L-g: maximum 1.154700538379 = 2/√3 in dimension 2, 3, 8 (sharp). L-U2: exact change / claimed lower
  bound = 1.009 … 1.12 (one channel), 10.1 … 11.2 (64 channels); change/ρ² = 1647 at λ = 1e-5, α = ½ (64 channels).
  L-T: (i) max |⟨∇Z, ½ΔC_t⁻¹X⟩| / Z2^T = 0.370 over 12 boxes (α up to 0.99) × 3 t × 4 entries × 400 samples; (ii) transport
  identity at T = 4, D = 10, α = 0.6: 0.004145 ± 0.000026 vs 0.004215 ± 0.000031 (1.7σ), 0.005126 ± 0.000022 vs
  0.005125 ± 0.000019, −0.000807 ± 0.000034 vs −0.000820 ± 0.000020; (iii) `zlit.lemma_d_bounds`: max ratio 0.121
  (keys), 0.145 (queries) over 60 configurations × 64 draws × 4 entries, RANDOM draws only (no ascent: weak); (iv) on
  G at D = 64, H = 4, r = 4: max Z2^T / claimed bound = 0.017. Verdict L-T: SURVIVES [P structure, N constants by
  random search only].

## Addendum 2 (runs of the frozen phase-1 scripts that finished after phase 2 had started; no script was changed)

- `t3_majorant_s3` (r = 4, D = 4, H = 1; 155 ascents), `t3_majorant_s5` (r = 3, D = 16, H = 1; 198 ascents): no ratio above
  1. Over all four runs (550 ascents): total 0.941 (rho/fast), 0.996 (entry/tight); K 0.9957; Q 0.9943; per head and
  family QQ 0.99992, QK 0.908, Qδ 1.0000000000; diagnostics K degree-2 part 0.994, degree-3 part 0.997.
- `t4_normonly_s3` (r = 4, D = 4, H = 2): max Z2^K/(★K) 0.458, Z2^Q/(★★) 0.538. Over the three runs: 0.585 and 0.634.
- `t6_assembled_sing.log` (C' singular, C'₀₁ = 1, ρ = 1.02): all entries hold; E_{C_s} Z2 = 44.6, 52.6, 83.3 at
  s = 0, ½, 1 (finite at the singular end); max(|h| − Z2) = 3e-17.
- `t6_assembled_const` (ρ = 0.081, constant radii): first run printed "all entries: False" (`_const_run1.log`); the only
  failing entry is (2,2), where F_uu = 1 identically, the bound is exactly 0 and the computed increment is 1.1e-16.
  Rerun with a 1e-12 rounding floor (the only change to the script): all entries hold; S/2 is 18–44 % of E Z1.
- Correction to row C2: β ≤ α' ≤ α < 1 holds automatically; no extra hypothesis is needed.
