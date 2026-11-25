# κ enclosure gap 2: second-order tube coverage of the attention increment (swarm answer)

Problem: `results/pro_prompts/kappa_enclosure_gap_2.md`. Work and checks: `kappa_enclosure_gap_2.d/` (`kcalc/`, `qcalc/`,
`analysis/`, `literal/`, `refnum/`, `lean/`, `scout_hybrid/`, `scout_structure/`, `referee/`). Labels: **PROVED** = proof
written out and passed the independent referee (`referee/verdict.md`; blind phase first, `verdict_blind.md`, then a
line-by-line proof audit); **NUMERICAL** = executed, log kept; **UNREFEREED** = a worker's proof the referee did not
see; **OPEN**.

## 0. Verdict

| part | status |
|---|---|
| Lemma G2 as displayed (left side E_{C_s} Z(e; X, C^), Z2 of degree 2 with a second moment and a pathwise bound c2 ρ²(1+ρ) on G, c2 independent of C^) | **OPEN**. No counterexample: numerically (change)/ρ² ≤ 0.24 at generic C^ and ≤ 2.3 as λ_min → 1e-5 at α = ½ (`literal/`, NUMERICAL, not refereed at that size) |
| **Theorem G2-B** (Taylor form): the tube increment \|Att(C') − Att(C^)\| and sup_s \|J(C_s)[Δ]\| with θ multiplying a second-order functional only; explicit Z2; c2 = 4252 on G; moments below order 16 | **PROVED** (§2). This is what Theorem 1's step 3 uses |
| θ-free variant: z = U1 + ½ V1*, V1* = 300.32 ρ² + 759.82 ρ³ in closed form, for every PSD unit-diagonal C^ (no λ_min, no α) | **PROVED** (§2, E3) |
| The literal display with Z2 = Z2^T (transport form; contains C^^{-1}X; constants grow at least like λ_min^{-1/2}) | **PROVED** under α < 1 (§3) |
| The literal display with Z2 = (Z^τ − Z) + Z2^τ (Price on the smoothed Z): C^-independent pathwise bound of order ρ^{3/2}, not ρ² | **PROVED** (§3; the first version's moment order was wrong and is corrected); "not ρ²" given a regular zero of a bracket in G (NUMERICAL, rows of 2, D = 16) |
| Price applied to Z itself yields a pointwise Z2 | **REFUTED as a route** (surface term on the bracket zero sets); exact surface formula under H2, L^p blow-up given a regular zero in G (NUMERICAL at reduced size) |
| "No such Z2 exists because of a singularity at \|k_a\| → 0" | **REFUTED as a mechanism** (§4): every majorant of §2 has finite moments below order 16 uniformly in C (Z2^T below 64/3, the smoothed Z2^τ below 64/6) |
| Smallest moment order that fails | **PROVED for the majorants**: 16 uniformly over correlation matrices (attained at perfect correlation), 32 for a fixed nonsingular C. Whether \|h\| itself loses its 16th moment: OPEN (not needed) |
| Cost at the reference setting (§5) | **NUMERICAL** (point estimates, not certified) |
| Lean 4 / Mathlib (§6) | finite inequalities PROVED in Lean; Price, the majorants and the moments are not formalised |

## 1. Objects

Notation of the problem and of gap 1 (r_a = 8/|k_a|, p_{h,u} = 8/|q_{h,u}|, G = {all norms² ≥ 16}, ρ = max e).
Roles {q_1..q_4, k}; for symmetric zero-diagonal δ

    L_δ := ½ Σ_roles Σ_{a≠b} δ_ab ⟨∇_{x_a}, ∇_{x_b}⟩,     j(X; C, δ) := L_δ F(X; C) + F(X; δ),
    h(X; C, δ) := L_δ² F(X; C) + 2 L_δ F(X; δ) = (1/4) Σ_h (h^K_h + h^Q_h),
    h^K = (L^k)² F^h(C) + 2 L^k F^h(δ),     h^Q = (L^q)² F^h(C) + 2 L^q L^k F^h(C) + 2 L^q F^h(δ).

J(C)[δ] = E_C j (Lemma A1). In the problem's display of J "the same with u and v exchanged" applies to the k-same term
only (referee, to 8e-15; exchanging all four terms is off by a relative 1.0).
- **Exact h^K, h^Q**: `kcalc/kcalc.md` Theorem 4 (three families: fourth score-derivatives × ⟨g,g⟩⟨g,g⟩, third ×
  gᵀ Hess g, second × tr(Hess Hess); Hess_wa = −α_wa P_a − β_a (g_wa k̂_aᵀ + k̂_a g_waᵀ)) and `qcalc/qcalc.md` Q3/Q4
  (h^Q_uu = 0; QQ = δ_uv² Σ A_uc A_ve C_ce ⟨Γ_uc, Γ_ve⟩_F, QK, Qδ). Code `kcalc.h_K`, `qcalc.h_Q`.
- **Z1_uv(e; X, C^)** := Z without the three ρ-widenings (gap 1's T1..T4 at δ = e; the smaller
  T1 + T2 + T3 + T4(u,v) + T4(v,u) is also valid). Z1 ≥ |j(X; C^, Δ)|_uv for |Δ| ≤ e.
- **Z2 := Z2^K + Z2^Q** (`kcalc.md` Definition before Theorem 5, `qcalc.md` "Majorant"): the exact formulas with δ → e,
  every factor and coefficient by its absolute value, and the C-linear factors widened (|m^| + 4ρ, |n^| + 2ρ, …, or
  entrywise |x|ᵀ e |y|). A finite sum over heads and positions of products of A, g, D-type factors, the Hessians and
  entries of e and C^; every summed position carries a softmax weight. Z2 = (degree 2 in e) + (degree 3, the
  widening). Code `kcalc.Z2_K`, `qcalc.Z2_Q`.

## 2. Theorem G2-B (PROVED)

**Hypotheses.** (h1) C^ symmetric PSD with unit diagonal (in the recursion: check the computed centre). (h2) e ≥ 0
symmetric, zero diagonal. (h3) C' a correlation matrix, |C' − C^| ≤ e; Δ = C' − C^, C_s = C^ + sΔ.

**Statement.** For every entry (u, v):

    (E1)  |Att(C') − Att(C^)|_uv ≤ |J(C^)[Δ]|_uv + ½ S ≤ E_{C^} Z1_uv + ½ S,       S := sup_s E_{C_s} Z2_uv,
          sup_s |J(C_s)[Δ]|_uv ≤ E_{C^} Z1_uv + S;
    (E2)  if λ_min(C^) > 0 and α = |e|_F/λ_min(C^) < 1:   S ≤ E_{C^} Z2_uv + θ(α) (Var_{C^} Z2_uv)^{1/2}
                                                             ≤ E_{C^} Z2_uv + θ(α) (E_{C^} Z2_uv²)^{1/2};
    (E3)  with no further hypothesis:   S ≤ V1* := 300.32 ρ² + 759.82 ρ³.

So z_uv = U1 + ½ (V1 + θ √V2) and z_uv = U1 + ½ V1* are valid tube increments whenever U1 ≥ E_{C^} Z1_uv,
V1 ≥ E_{C^} Z2_uv, V2 ≥ E_{C^} Z2_uv² (each on its confidence event). θ multiplies a second-order term only; in (E3)
it is absent. The second line of (E1) with (E2) is G2's display with |J(C_s)[Δ]| = |E_{C_s} j| in place of E_{C_s} Z.

**Pathwise bound.** For every X (no event), with R*² = max r_a² over row(u) ∪ row(v):

    Z2^K_uv ≤ ρ² R*⁴ (a₀ + a₁ρ) + 16 ρ² R*²,          a₀ = 4317/64, a₁ = 205.875,
    Z2^Q_uv ≤ ρ² ¼ Σ_h [ c_QQ (1+ρ) p_{h,u}² p_{h,v}² + (a₂ + a₃ρ) R*² p_{h,u} p_{h,v} + 2 p_{h,u} p_{h,v} ],
              c_QQ = (2 + √(63/64))² ≤ 8.953003, a₂ = 23.96875, a₃ = 50.875;
    on G:  Z2_uv ≤ 1678 ρ² + 4251.25 ρ³ ≤ c2 ρ² (1 + ρ),   **c2 = 4252**.

**Moments.** ‖Z2^K_uv‖_2 ≤ 242.84 ρ² + 654.11 ρ³ and ‖Z2^Q_uv‖_2 ≤ 57.48 ρ² + 105.71 ρ³ for every correlation matrix
(singular allowed); all moments of order < 16 are finite uniformly, of order < 32 for a fixed nonsingular C.

**Proof chain** (each link refereed).
1. *Price to second order across the singular set* (`analysis.md` Lemmas M0, R, P, Cor. P2): Φ(s) = E_{C_s} F(X; C_s) is
   C² on [0, 1] with Φ' = E_{C_s} j, Φ'' = E_{C_s} h, for any segment of PSD unit-diagonal matrices (positive definiteness
   not needed; cutoff near {x_b = 0}, dominated by Σ w_{m+1_b+1_{b'}}, integrable because L_δ² differentiates each
   vector at most twice: 4 < 64). Referee (T = 4, D = 12, H = 2): pathwise d²/ds² against E h on a PD segment, rms z 0.76; the
   integrated identity of step 2 on a PD segment, rms z 1.04, and on three segments with a singular endpoint, rms z
   1.51, 0.97, 0.69; wrong alternatives rejected at rms 2.4–96.
2. *Taylor* (Theorem T): Att(C') − Att(C^) = J(C^)[Δ] + ∫_0^1 (1 − s) E_{C_s} h ds.
3. *Exact formulas*: h = head-mean(h^K + h^Q). Provers: nested autograd, 1e-15 / 5e-14. Referee's own oracle (all
   roles at once), 11 cases incl. rank-2 C, diagonal and cross-row entries: 3.8e-14.
4. *Majorants* (`kcalc` Theorem 5, `qcalc` Q5): Z2 ≥ |h(X; C, Δ)| for |Δ| ≤ e and every symmetric C in the e-box (no
   positivity used). Referee: 550 adversarial ascents over X, Δ, C − C^ (PD, rank-2, all-ones, non-PSD centres; ρ from
   1e-3 to 30), no ratio above 1 (largest 1.0000000000, a sharp term).
5. *Norm-only bounds* (`kcalc` Theorem 6, `qcalc` Q6; C^ PSD unit-diagonal used through gap 1's F3): constants re-derived
   blind by the referee; max ratio 0.585 / 0.634 on all of Ω.
6. *Chi-square transfer* (Theorem C1): 1 + χ² = Π_i (1 − μ_i²)^{-160}, μ the eigenvalues of C^^{-1/2}(C − C^)C^^{-1/2};
   E_Q W ≤ E_P W + χ √Var_P W; χ² ≤ exp(160α²/(1 − α²)) − 1 on the segment. R = 4·64 + 64 = 320.
7. *Uniform moments* (M0, D1–D4, Cor. 7, Q7): E_C Π|x_b|^{-p m_b} ≤ Π_roles E|ξ|^{-p|m|_role} for every correlation
   matrix (generalised Hölder on the marginals), so a norm-only majorant has the same moment bound at every C_s: (E3).

**Sharpenings of θ (PROVED, small):** α'² = min(α², tr(|C^^{-1}| e |C^^{-1}| e)), β = min(α', |e|_op/λ_min):
θ² → exp(160 α'²/(1 − β²)) − 1; a Hölder form E_Q W ≤ E_P W + ‖W − c‖_p (2TV)^{1−2/p} χ^{2/p}. Gain ≤ ~13% on θ on synthetic C^ (NUMERICAL, not refereed).

**How loose it is (NUMERICAL).** At the reference states the true remainder is ≤ 0.28 ρ² within rows and ≤ 0.007 ρ² in
the cross block (20000 groups, six Δ), E Z2 (entry widening) is 1.0–4.2 ρ² and 0.07–0.12 ρ², and V1* is 301 ρ².
`kcalc/slack.log`: 76–86% of Z2^K's degree-2 part is the termwise bound of 2 L_Δ F(Δ), whose coefficients cancel
(1 − 2 − 2 + 3) for Δ ∝ 1 − I. The widening treats C − C^ and Δ as independent box points; on the path they are tied.

## 3. The literal statement (absolute values inside the expectation)

- **Why Price on Z does not give it (PROVED).** Z is Lipschitz, not twice weakly differentiable:
  d/ds E_{C_s}[ψ|φ|] = E[regular part] + ∫_{φ=0} ψ Q_Δ(∇φ)/|∇φ| p_{C_s} dH, a surface term of either sign and size O(ρ²)
  that is not the expectation of a pointwise functional (`literal.md` Lemmas R, S; the exact surface formula under
  its hypothesis H2). With |x| → √(x² + τ²): E_{C_s} Z ≤ E_{C^} Z + E_{C^}(Z^τ − Z) + E_{C^} Z2^τ + θ √(E_{C^}(Z2^τ)²)
  for every τ ∈ (0, 1] (Prop. P(ii)), 0 ≤ Z^τ − Z ≤ ρτξ_τ, and Z2^τ ≤ ρ²(1+ρ)(c₁ + c₂/τ)Π with Π of degree ≤ 6 (cubes in
  the 1/τ part; moments uniform for p < 64/6): a C^-independent pathwise bound of order ρ^{3/2} at τ = √ρ, and at a
  regular zero of a bracket Z2^τ ≥ c/τ, so not ρ². (The exponent statements rest on a regular zero in G certified in
  floating point at rows of 2, D = 16 only.)
- **Transport form (PROVED, α < 1).** With w = C^^{-1}X per role, ω_a = Σ_b e_ab |w_b| + (α/(1−α)) |e_a·|_2 ‖w‖_F and
  Z2^T_uv := ½ Σ_roles Σ_a ω_a |∇_{x_a} Z_uv|:
  |E_{C_s} Z − E_{C^} Z| ≤ s (E_{C^} Z2^T + θ √(E_{C^}(Z2^T)²)) (`literal.md` Theorem T). Leading degree 2 in e; moments
  below 64/3; on G: Z2^T ≤ ρ[(107 + 144ρ) max_a ω^k_a + (13.3 + 17.8ρ) Σ_h (ω^{q_h}_u + ω^{q_h}_v)], not bounded by a
  constant on G.
- **No C^-independent constant for transport-type bounds (PROVED).** W = ρ|x_0 − x_1| changes by at least
  π^{-1/2}(1 + α/√2)^{-1/2} λ_min^{-1/2} ρ² (Prop. U2).
- **OPEN.** The lemma as posed. Reductions (UNREFEREED): equivalent to K := sup (true change)/(ρ²(1+ρ)(1+θ)) < ∞ within
  C^-independently bounded functionals (Prop. U1); it would follow from a small-ball bound (SB) for the channel-rotation
  average of Z (Prop. U3).

## 4. "What would also settle it"

No Z2 fails for lack of moments. The second-order integrand has inverse norms of total degree 4, at most the square
of each vector, so every majorant in §2 is in L^p for p < 16 at every correlation matrix and for p < 32 at a fixed
nonsingular one; order 16 fails exactly at perfect correlation of two positions (|k_a|⁻²|k_b|⁻² → |k|⁻⁴,
E|k|^{-64} = ∞; for a norm-only majorant with R*⁴ it fails for every C). The obstruction to the literal form is the
codimension-1 zero sets of the brackets, not |k_a| → 0.

## 5. Reference setting and cost (NUMERICAL; `refnum/refnum.md`)

Pattern (15, 0), N = 4e5 kernel groups per layer, rerun with position RoPE (below); λ_min = 0.279, 0.356, 0.382;
ρ = 7.34e-4, 1.10e-3, 1.70e-3; α = 0.031, 0.063, 0.125; θ = 0.411, 0.938, 3.43 at layers 1–3. Excess of each rule over
the first-order term E Z1 (block means; Z2 from 50 samples per layer, point estimates):

| layer | block | old: θ√(E Z²) | sampled Z2, ρ-widening | sampled Z2, entry widening | closed form ½V1* |
|---|---|---|---|---|---|
| 1 | within | 0.415 | 0.004 | 0.001 | 0.294 |
| 1 | cross | 0.450 | 0.031 | 0.001 | 3.32 |
| 2 | within | 0.946 | 0.008 | 0.005 | 0.277 |
| 2 | cross | 1.05 | 0.099 | 0.003 | 4.91 |
| 3 | within | 3.46 | 0.031 | 0.021 | 0.345 |
| 3 | cross | 3.99 | 0.51 | 0.016 | 8.90 |

Smallest N with excess ≤ 10% at every layer (`costmodel_phase2.log`): old rule 2.0e7 (within) / 2.4e7 (cross); sampled
entry-widened 1.5e5 / 1.4e5; closed form 5.8e6 / 5.8e9. (The "4e7" of the problem is 4.6e7 by N^-1/2 scaling of α_3;
the 1/N range term is 41% of the within-row radius, so the model gives 2.0e7.) With the sampled rule θ stops
mattering about 100× earlier and the first order alone sets the cost.

**What is not affordable yet.** (i) The closed-form rule is uniform in ρ² = (max e)² while E Z1 in the cross block is
≈ 0.03 ρ: it is worse than the old rule there. (ii) A certified upper bound for E Z2 and E Z2²: Z2 costs 8–12 s per
sample at T = 64 and its range on G is 1678 ρ² + 4251 ρ³, so a Maurer–Pontil range term ½·7BL/(3(N−1)) below 10% of the
first order needs N ≥ 7.6e3, 1.1e4, 2.0e4 samples in the cross block at layers 1–3 (45–68 h at layer 3) and 630–790
within rows (refnum's 3600 and 140 assumed a range of 300 ρ²); without the ½, twice as many
(`referee/r2_cost_check.log`). (iii) Independently of θ: gap 1(e)'s N_J ≥ 21240 groups for U1 at 0.74 s per group (4.4 h per layer),
whose range term 0.05 ρ is 150% of E Z1 in the cross block.

**Three remarks on the reference run.**
- `ld.py` (HARD_kappa_certificate) applied `rotary` to a (group, row, position, head, channel) tensor; `torch_ops.rope`
  rotates along dim 1, i.e. by row index, which cancels in the scores: the reference attention had no RoPE
  (`referee/r1_rope_check.log`: its A equals the no-RoPE weights to 5.0e-16 and differs from position-RoPE weights by
  0.46; `refnum/validate_zsampler.log`: 0.52 against the position-RoPE sampler). `refnum/ld_rope.py` fixes it; within-row
  kernel means move by up to 1.5e-3–2.8e-3 (21–68 standard errors), λ_min, ρ, θ barely. The limit-direct referee's
  `common.py` rotates by position.
- The quoted θ = 0.41, 0.94, 3.43 is the coverage run `p15q0c`; the quoted |e| values are the run without coverage.
- Gap 1's reading of Z counts the three u↔v-symmetric terms twice (E Z_gap1 ≈ 1.95 E Z): valid, loose.

## 6. Lean 4 / Mathlib (`lean/`, no `sorry`, axioms propext, Classical.choice, Quot.sound)

| file | theorem | content |
|---|---|---|
| `L4.lean` | `tube_increment` | \|a' − a − j\| ≤ S/2, \|j\| ≤ u1, S ≤ v1 + θ√v2 ⟹ \|a' − a\| ≤ u1 + (v1 + θ√v2)/2 |
| `L1.lean`, `L1m.lean` | `chisq_transfer_finite`, `chisq_transfer_measure` | Σ q z ≤ Σ p z + √(Σ(q−p)²/p) √(Σ p z²); ∫Z dQ ≤ ∫Z dP + ‖f − 1‖₂ ‖Z‖₂ for Q = f·P |
| `L2.lean` | `theta_prod_bound`, `theta_prod_bound_320` | Π(1 − μ_i²)^{-R/2} ≤ exp((R/2) α²/(1 − α²)) |
| `L3.lean`, `L3on.lean` | `taylor_second_order`, `taylor_second_order_on` | \|φ(1) − φ(0) − φ'(0)\| ≤ M/2 (on ℝ; on [0, 1] only) |
| `L5.lean`, `L5vec.lean` | `softmax_centered_l1_index`, `softmax_centered_l1_variance`, `…_vec` | Σ_j \|[j=a] − A_j\| = 2(1 − A_a); Σ A_j \|t_j − m\| ≤ √(Σ A_j \|t_j\|² − \|m\|²) ≤ c |
| `L6.lean` | `k_consts`, `q_consts`, `cQQ_le`, `k_pathwise_on_G`, `q_pathwise_on_G`, `total_on_G` | a₀, a₁, a₂, a₃, c_QQ ≤ 8.953003; the on-G bounds; 1678 ρ² + 4251.25 ρ³ ≤ 4252 ρ²(1+ρ) |

Not formalised: Price across the singular set, the exact h and its majorants, the norm-only bounds as statements
about the softmax map, the moment bounds, the Gaussian chi-square identity.

## 7. What the referee could not verify

- Anything at the reference size (T = 64, D = 64, H = 4): its tests stop at r ≤ 4, D ≤ 16, H ≤ 3 (the formulas are
  pointwise identities in T and D; the provers checked `h_K` pieces at D = 64, r = 3–8).
- The workers' numerical tables: all of §5, `kcalc` sizes/slack, `qcalc` typical/cost, `literal` §4.2–4.4.
- Price (step 1) numerically at d ≤ 8: the thresholds 2 < d, 4 < d rest on the proof; the referee's Monte Carlo for
  step 1 is at T = 4, D = 12, H = 2. `analysis`' `toy_price` and its χ² size study.
- A regular zero of a bracket in G at D = 64 (the ρ^{3/2} and L^p statements of §3 rest on rows of 2, D = 16).
- `literal.md`: Lemma D under adversarial ascent (random draws only), the constants c₁, c₂ of Prop. P(iii) (existence),
  Lemma S(d) and H2, Prop. U3's hypothesis. `analysis.md` C3 and `kcalc` Cor. 7(b): proofs read, no numerics.
- §8 below was not refereed.

## 8. Next step toward a certified, affordable κ (ranked; scouts' results UNREFEREED)

1. **Mean-value form with one scalar interval per layer** (`scout_structure.md`). Exact identity
   â − a* = Σ_l [T_l(x_l + ξ_l) − T_l(x_l)], T_l the continuation from attention output l, ξ_l the sampling error; first
   order = mean of ĝ_l·Y_i − its expectation (bounded summands; pooled across a stratum's patterns by Maurer–Pontil
   Thm 11), remainder = second order in ξ_l. It removes the 2080 entrywise boxes, the range terms (62% of the radius,
   58% from the cross block) and the Z concentration (13 h per pattern) from the first order; what remains is a crude enclosure of
   D²Att over a tube, for which §2's Z2 with V1* is the ingredient (two directions by polarisation, chain rule through N;
   not written out; crude is enough there: it multiplies two small quantities). Measured on one pattern: radius 2.15e-5 against 5.7e-5 (1.08e-4 with θ) at N = 4e5; pooled
   estimate 4.7e-7 at N = 4e4 (assumes every pattern has (15, 0)'s variance). To prove: enclosures of R_l and of the
   gradient-error term.
2. **GDN/KDA mixers, after 1** (`scout_hybrid.md`). The delta-rule summands are bounded (every transition a
   contraction; |Y| ≤ 0.2934), so the sampled mean carries over at ~15× a dense layer; hybrid layer 0 (exact input
   Gram, e = 0) can be certified now. The tube bound breaks at first order: the output RMSNorm (eps 1e-6) inflates a
   first-order bound's second moment by up to 9e3 and a second-order one by 1e8–5e9 at the first positions of a row.
   Needed: a small-ball law for the head output statistic (D8) and integration along its singular direction uniformly
   in eps (D10); and a code check that KDA's `f_down` output vanishes in the limit (H0), otherwise the limit is not a
   function of the Gram alone.
3. **Cheaper certified second order inside the box method** (only if 1 is not taken): a majorant of 2 L_Δ F(Δ) as a
   quadratic form (removes ~80% of Z2^K), the path constraint C_s − C^ = sΔ in the widening, a factorised O(T³)
   evaluation, and a block-resolved closed form; or a ratio estimator for E Z2 against the norm-only majorant.
4. **Finite-width remainder.** Not blocking (κ is defined in the limit). Scout: at init, E[K_{l+1} | F_l] = K_l +
   Att(N(K_l)) exactly (Lemma W1), so K^n → K^∞ in probability; a 1/n rate needs global D²Att constants and tail
   control, high risk. Fresh seeds do not resolve the bias at any n ≤ 2048 (the earlier 9.6e-4 → 1.2e-4 is noise).

## 9. Re-running

From the repo root, e.g. `python3 results/pro_answers/kappa_enclosure_gap_2.d/kcalc/verify_exact.py` (each `.py` has its
`.log`; fixed seeds; single thread; `refnum/` and `literal/refpoint.py` read `refnum/state_rope_l{1,2,3}.pt`). Referee:
`referee/t1_split.py` (split and exact formulas), `t2_price2.py` (second-order Price), `t3_majorant.py`,
`t4_normonly.py`, `t5_moments.py`, `t6_assembled.py`, `t9_literal.py`, `t10_literal_p3.py` (counterexample to the
first Prop. P(iii)). Lean: `lean/README.md`.
