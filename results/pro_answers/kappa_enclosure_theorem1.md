# κ limit-direct enclosure: Theorem 1 restated, Prop F corrected, Adam's ε, the referee's ten gaps

Restates the swarm's Theorem 1 (`HARD_kappa_certificate.d/reports/limit_direct.md` §1) with the five fixes of the
limit-direct referee (`kappa_limit_direct_referee.d/limit_direct/verdict.md`), corrects Prop F, bounds Adam's ε and
sorts the referee's ten extra gaps. Checks: `kappa_enclosure_theorem1.d/checks.py` → `checks.log` (mpmath/numpy, 7 s;
`Kt_p15q0.pt` is one limit recursion of pattern (15, 0) from `limit_k.py`, two independent recursions of 10^4 groups,
the referee's `common.py`). Labels: **P** proved, **N** numerical, **H** heuristic, **C** code reading.
Setting, maps N, Att, G, Lemmas A0–A3 and the notation: `results/pro_prompts/kappa_enclosure_gap_1.md` and
limit_direct.md §0–2. B = 1, P = 32 positions per row, K = 50304, Zipf targets, master's init law (gap 4).

## 1. The computed recursion (fixes marked)

K^_0 = K_0, E_0 = 0. Each sublayer uses fresh samples, independent of everything before given K^.

1. **Normaliser box (fix ii).** Lower/upper ends Kl = max(K^ − E, 0) off the diagonal, Kl_aa = max(K^_aa − E_aa,
   1 + m·E silu²) (m = MLP sublayers done), Ku = K^ + E. Then C^ = N(K^) and the box
   [N_ab] = [Kl_ab / √(Ku_aa Ku_bb), min(1, Ku_ab / √(Kl_aa Kl_bb))], e_ab = max distance of its ends from C^_ab.
2. **Attention mean, two-sided (fix i).** Y_1..Y_N i.i.d. summands at C^, Y ∈ [0, W(C^)] entrywise (A0(d)).
   r_uv = √(2 V_N ln(2/δ′)/N) + 7 W_uv ln(2/δ′)/(3(N − 1)) (Maurer–Pontil Thm 4, V_N the unbiased sample variance),
   applied to Y and to W − Y, so |Att^ − Att(C^)|_uv ≤ r_uv fails with probability ≤ 2δ′ per entry.
3. **Tube increment (fix iv).** For layers l ≥ 1 (layer 0 has e = 0): with ρ = max e,
   z_uv = U1_uv + θ √U2_uv, θ² = exp(160α²/(1 − α²)) − 1, α = |e|_F / λ_lo, λ_lo a verified lower bound of
   λ_min(C^) (requires α < 1). U1 is gap 1's (d) bound at δ_Z; U2 the same for Z² (§3(iv)).
4. K^ ← K^ + Att^; E ← E + z + r + w_att, w_att = 2.7157e-6 (both norm eps, G3b) [+ ω_G3c under its H1–H5].
5. **SwiGLU (fix iii).** Redo step 1 (box e around C^). K^ ← K^ + Ĝ(C^),
   Ĝ(c) = Σ_{k<M} [l_k, u_k] c^(k+1) with the tail interval [−1, 1] t̄_M |c|^(M+1) (diagonal: [E silu²]);
   E ← E + rad Ĝ(C^) + γ̄(min(1, |C^| + e)) ∘ e + 0.73526 ε_norm, γ̄(x) = Σ_{k<M}(k+1) u_k x^k + T̄′_M x^M.
   [l_k, u_k], t̄_M, T̄′_M from G3a (M = 24: t̄ ≤ 3.459e-11, T̄′ ≤ 8.937e-10).
6. Final: K~ box = [N](K^_8, E_8) by step 1, widened by ε_norm; the functional by §2.

## 2. Final functionals

**Prop F (corrected; P, C).** Let I_c be the step positions with target c, 1_I its indicator, l_c = 1_S/K − 1_{I_c},
ρ_a(l) = (K~_HS l)_a / √(lᵀK~_SS l). Under Adam's sign step (ε = 0, §4 for ε > 0)

    X_ac = √(2/π) (ρ_a(1_S) − ρ_a(l_c)),     a_out = mean_{a∈H} Σ_{c∈C} (π_c − 1/K) X_ac,
    K b_out = mean_a [Σ_c X_ac² − (Σ_c X_ac)²/K]   (product form, the n → ∞ limit of Prop O).

The written form ρ_a(s_c) had the sign of the class term flipped and dropped 1/K.
*Proof.* Prop E1/O of forward_dense: class row c has gradient G_c = (l_c · z_S)/N, the rest classes (1_S · z_S)/(KN);
E sign(u·ζ)(v·ζ) = √(2/π) vᵀK~u/|u|_K~, and ρ is invariant under positive scaling of l. ∎
*Check (N).* Pattern (15, 0): **2.2483e-3 ± 4e-7** (exact Prop T to m ≤ 3, three recursions; theorem-1 referee).
The target-sampled 2.2532e-3 ± 1.3e-5 (`Kt_p15q0.pt`) and the first referee's 2.2433e-3 ± 9e-6 are noise around it.
Written form 6.32e-4. The corrected value is the one the swarm's code computed.
**Interval form (P).** On the K~ box: numerator box Σ_b l_b [K~_ab] and quadratic-form box lᵀ[K~_SS]l (its lower end
must be > 0, (H3)); ρ's box is their quotient. Uniform bounds: |ρ_a(l)| ≤ κ_a := (K~_aS K~_SS⁺ K~_Sa)^(1/2) ≤ 1
(Cauchy–Schwarz in K~_SS), so |X_ac| ≤ 2√(2/π) κ_a.

**a_norm**: not enclosed here (gap 5). **norm.weight's b**: no recursion needed (§5, F3).

## 3. Theorem 1 (restated)

**Theorem 1 (P, given Theorem L (H) and gaps 1, 3).** Fix ι. Let F_ι be the union of: the 2·4·2080 one-sided
Maurer–Pontil events of step 2; for l = 1..3 and each of the 2080 entries, the failures of U1 and U2 (2·3·2080
events at δ_Z each); the target-integration failure of ι (§3(iv), δ_{T,ι}); P(F_ι) ≤ 2·4·2080 δ′ + 2·3·2080 δ_Z +
δ_{T,ι}. If λ_lo > 0, α < 1 and the step-6 variance lower ends
are > 0, then off F_ι every K_k^∞ lies in [K^_k − E_k, K^_k + E_k], and X_∞(ι) (targets fixed) lies in the step-6 interval.

Over patterns and targets, with 𝒫 the evaluated patterns, J_s the sampled strata (n_j patterns each),
J* = the largest excess evaluated or sampled, B_X the a-priori bound (§3(v)):

    | E[X]_∞ − Σ_{ι∈𝒫} P(ι) X^(ι) − Σ_{j∈J_s} P(j, c) X̄_j |
        ≤ Σ_{ι∈𝒫} P(ι) rad(ι) + Σ_{j∈J_s} P(j, c) (r̄_j + ε_j) + P(c, j > J*) B_X + P(𝒰) B_X,

𝒰 the unevaluated patterns of the evaluated strata, X^(ι), rad(ι) already target-integrated (§3(iv)) and
Adam-widened (§4). It holds with probability ≥ 1 − Σ_{ι∈𝒫} P(F_ι) − Σ_{j∈J_s} (Σ_{i≤n_j} P(F_{ι_i}) + δ_{s,j}) (target sampling is per pattern, inside each F_ι).
(c = a cross-row coincidence; off it X_∞ = 0 for a_out, b_out, a_norm by Theorem Z.)

### Proofs of the fixes

**(i) two-sided Bernstein (P).** MP Thm 4 is one-sided at ln(2/δ) (gap-1 referee). Apply it to Y/W ∈ [0, 1] and to
(W − Y)/W ∈ [0, 1]; V_N is the same for both. Union bound: 2 events per entry, 2080 = 64·65/2 entries, 4 layers. Y ∈ [0, W]
needs C^ ≥ 0 (A0(d)), which holds in exact arithmetic (K^ is a sum of nonnegative means and Ĝ of a nonnegative C^). ∎

**(ii) normaliser box (P).** The true K is ≥ 0 entrywise (A0(a)) with K_aa ≥ 1 + m E silu² (Att(C)_aa ≥ 0,
G(C)_aa = g(1) = E silu²; G3b(i)), so it lies in [Kl, Ku]. On {K_ab ≥ 0, K_aa > 0}, N_ab is increasing in K_ab and
nonincreasing in K_aa, K_bb, so its range over the box is attained at the stated corners; |N_ab| ≤ 1 gives the min.
This also makes (H1) automatic. ∎

**(iii) γ with its tail (P).** For c, c′ ∈ [−1, 1], |g(c) − g(c′)| ≤ sup_{segment} |g′| |c − c′| and
|g′(x)| ≤ Σ_k (k+1) a_k² |x|^k = γ(|x|), increasing on [0, 1]; γ(x) ≤ γ̄(x) because Σ_{k≥M}(k+1)a_k² x^k ≤ T′_M x^M
for x ≤ 1, and T′_M = E silu² + E silu′² − Σ_{k<M}(k+1)a_k² (Gaussian integration by parts, G3a). A truncated γ
is a lower bound and is not valid. Evaluation error of Ĝ: |Σ_{k≥M} a_k² c^(k+1)| ≤ t_M |c|^(M+1). ∎

**(iv) every sampled quantity (P).**
- *z.* Gap 1(d) gives U1 ≥ E_{C^} Z_uv except on an event of probability δ_Z. For U2 apply MP to Z² 1_G ∈ [0, B(ρ)²]
  and add E[Z² 1_{Gᶜ}] ≤ ‖Z‖_14² P(Gᶜ)^(6/7) (Hölder with p = 7), ‖Z‖_14 ≤ 11.779ρ + 24.039ρ² (gap 1's (★) with
  ‖p_u p_v‖_14 ≤ (E y^14)^(1/14) by Cauchy–Schwarz and ‖max y‖_14 ≤ (64 E y^14)^(1/14), y = 64/χ²_64; checks.log),
  P(Gᶜ)^(6/7) ≤ 4.81e-7. A3(a, b) then give z (A3(b) needs only the upper bounds U1, U2, since θ ≥ 0).
- *Targets (δ_{T,ι}, per pattern, on that pattern's K~ box).* a_out: Prop T, E_targets a = Σ_m ω_m Σ_{|I|=m} f(I); m ≤ m0 enumerated exactly; for m > m0 sample
  I uniformly among the |I| = m subsets; the summands f(I) are interval-valued, so apply MP two-sided with range 2 f̄
  and the strata's widening below (√V_n of centres + √(n/(n−1)) max radius, plus the mean radius), f̄ = 2√(2/π) mean_a κ̄_a (κ̄ the
  box's upper end). The cheap bound |f| ≤ 2√(2/π) on the m > m0 mass is vacuous (m0 = 4 leaves Σ_{m≥5} ω_m C(32,m)
  ≈ 0.013, 27% of the (15, 0) centre even with κ̄), so the sampled part is needed. b_out and a_norm: sample the
  target draw (the class partition), MP two-sided with the same widening; for b_out the summand lies in
  [0, (8/π) D mean_a κ̄_a²]. κ̄_a over the box needs a verified λ_lo(K~_SS) > 0; if the step row repeats an id
  (K~_SS singular) use κ̄_a = 1.
- *Strata (δ_{s,j}).* Patterns ι_1..ι_n from the exact conditional law of stratum j, each enclosed in [c_i ± rad_i]
  off F_{ι_i}. Apply MP two-sided (each side δ_{s,j}/2) to the true values X_i ∈ [−B_X, B_X]:
  |X̄_true − μ_j| ≤ √(2 V̄ ln(4/δ)/n) + 14 B_X ln(4/δ)/(3(n − 1)), with √V̄ = √V_n(c) + √(n/(n−1)) max rad_i ≥
  √V_n(X) (√V_n is a seminorm, V_n(Y) ≤ Σ Y_i²/(n − 1)), and |X̄_true − c̄| ≤ mean rad_i. ε_j is the first radius,
  r̄_j = mean rad_i.
- Not sampled: λ_lo (verified Cholesky of C^ − λ_lo I in interval arithmetic), the a_k² (G3a), P(ι) (Prop S, exact).

**(v) truncated-pattern remainder (P).** E[X]_∞ = Σ_ι P(ι) X_∞(ι) (total expectation; targets independent of ids)
and X_∞(ι) = 0 off c (Theorem Z). Split the coincidence patterns into 𝒫, the sampled strata, 𝒰 and j > J*; on the
last two |X_∞(ι)| ≤ B_X. A-priori bounds, valid for every ι after target integration (checks.log):
- a_out: |X_ac| ≤ 2√(2/π) ⇒ B = 2√(2/π) E Σ_C |π_c − 1/K| = 2√(2/π)·0.19237 = **0.30697** (not 0.3085);
- b_out: 0 ≤ K b ≤ (1/K)·K·Σ_c X_ac² (Cauchy–Schwarz gives the lower 0) ⇒ K B = (8/π) E D = **71.846**;
- a_norm: |E[x_ac | particle]| ≤ 16η√(2/π)|ζ_a| (1 − D/K)^(-1/2) (den² ≥ (1 − D/K) Σ_c m_c²) ⇒
  B = 16η (2/π) (1 − 32/K)^(-1/2)·0.19237 = **1.9601 η**.
Tails P(c, j > J*)/P_c = 2.828e-2, 4.016e-4, 3.772e-6, 2.618e-8 for J* = 1..4 (Prop S, refereed). Relative to the
conditional centres 9.8e-4 (a_out), K b = 8.85e-3 (b_out), 1.36e-3 η (a_norm) (forward_dense, N, uncertified):
a_out J* = 2: 12.6%, J* = 3: 0.12%; b_out J* = 3: 3.1%, J* = 4: 2.1e-4; a_norm J* = 3: 0.54%, J* = 4: 3.8e-5. ∎

## 4. Adam's ε ≠ 0 (closes referee gap 8; P)

First step: bias-corrected m̂/(√v̂ + ε) = g/(|g| + ε) =: ψ_ε(g). ε_c = base ε × the rule's ε factor at the
gradient's width order: out.weight ε ∝ n⁰ (ε_c = ε_base), norm.weight ε ∝ n⁻¹ with σ = 16/n (ε_c/σ = 16 ε_base at
base width 256; another base width scales u, u′ below by n_0/256). **Assumption (C, code reading, not verified
by execution):** at base width out.weight's per-entry gradient is exactly (l_c · z_S)/32 (no readout multiplier, loss
averaged over the 32 positions, ε factor n⁰), and norm.weight's readout has σ = 16/n at base width 256. A readout
multiplier m at base rescales every r by 1/m. The proxy runs base ε = 1e-8 (commit 3f12b2d makes κ's limit use it;
it was `DEFAULT_EPS` = 1e-12); numbers are given at both.

**Lemma E (exact factor).** If (g, z) is jointly Gaussian, mean 0, Var g = s², then
E[ψ_ε(g) z] = (1 − r(ε/s)) E[sign(g) z], r(t) = E[t|G|/(|G| + t)]/E|G| ∈ [0, min(1, t√(π/2))], G ~ N(0, 1).
*Proof.* z = βg + z⊥, z⊥ independent of g, mean 0; ψ_ε − sign = −sign(g) ε/(|g| + ε), so the z⊥ part vanishes and
E[(ψ_ε − sign)(g) βg] = −β E[ε|g|/(|g| + ε)]; E[sign(g) z] = β E|g|; E[ε|g|/(|g|+ε)] ≤ min(ε, E|g|). ∎
(checks.log: r(1e-3) = 1.2463e-3 ≤ 1.2533e-3; Monte Carlo identity 0.40566 vs 0.40572, se 5e-4.)
In the limit ζ ~ N(0, K~) exactly (Prop O, N), so no density bound is needed. F7's bound
E[ε|z_a|/(|g| + ε)] keeps a z⊥ term that is exactly zero; it is valid but loose.

**out.weight (P).** Class row c and the rest rows each carry their own g, so
X^ε_ac = √(2/π)((1 − r_R) ρ_a(1_S) − (1 − r_c) ρ_a(l_c)), s_c = |l_c|_K~/32, s_R = |1_S|_K~/(32K). Since K~ ≥ 0 with
unit diagonal, l_cᵀK~l_c ≥ |I_c|(1 − 64/K) and 1ᵀK~_SS 1 ≥ 32, so for every pattern
r_c ≤ √(π/2) 32 ε/√(1 − 64/K) = 40.13 ε and r_R ≤ √(π/2) ε 32K/√32 = 3.566e5 ε.
Widen each X_ac interval by √(2/π)(r̄_R ρ̄_a(1_S) + r̄_c max_box |ρ_a(l_c)|) (bars: upper ends over the K~ box);
b_out uses the widened X. At ε = 1e-8:
r_R ≤ 3.6e-3 (any pattern), 1.40e-3 on (15, 0) (1ᵀK~1 = 207.97), and |Δa_out(15, 0)| ≤ 2.08e-6 = 0.09% of the
centre; at 1e-12: 2.1e-10.

**norm.weight a (P).** Given the particle, ω_c and g = Σ ω t are jointly Gaussian with one g for all classes, so by
Lemma E E[x^ε_ac | ζ] = (1 − r(εN/(σ den))) E[x_ac | ζ]. The held coordinate enters through Y_a = β_aᵀζ_S
(Var Y_a = κ_a²; the rest of ζ_a is independent of ζ_S). With den ≥ √(1 − D/K)|m_c|, m_c ~ N(0, v), v ≥ |I_c| ≥ 1,
E[|m| min(1, u/|m|)] ≤ u and E min(1, u/|m|) ≤ √(2/π) u (1 + E1(½)/2 + ln(1/u)) for u ≤ 1, v ≥ 1 (split the
integral at √v; the bound decreases in v; checks.log: max ratio 0.990 over a grid),

    |Δa_norm(ι)| ≤ 16η √(2/π) (1 − 32/K)^(-1/2) u [1 + (2/π)(1.27989 + ln(1/u))] · mean_a κ_a · E Σ_C|π_c − 1/K|,
    u = √(π/2) · 32 · 16 ε_base / √(1 − 32/K).

ε = 1e-8: u = 6.42e-6, bound 1.49e-4 η · mean κ_a (mean κ_a = 0.0292 on (15, 0): 4.3e-6 η, 0.3% of the conditional
centre); 1e-12: 2.4e-8 η · mean κ_a.

**norm.weight b (P).** b = b0 + ((K − 1 − D)/K) mean_a mean_j ψ_ε(g_j)² z_aj² (Prop E2). b0's bound only uses
|ψ_ε| ≤ 1 (unchanged). The main term drops: 1 − ψ_ε² ≤ 2 min(1, ε/|g|), ε/|g| ≤ u′/(|m_c||G|),
u′ = 512 ε_base/√(1 − 32/K), G ~ N(0, 1) independent of ζ; ζ_a² ≤ 2γ²m² + 2ζ⊥² with γ²v ≤ 1, and min(...) decreasing
in |m|, so the relative drop is ≤ 4 E[(1 + M²) min(1, u′/|MG|)] (M, G i.i.d. N(0, 1)): **1.34e-3 at ε = 1e-8,
3.6e-7 at 1e-12** (inner expectation closed form, outer 1-D quadrature: N for the last digits). F3's "order 1e-9"
(F7) is a size estimate at a typical den, not this worst-case bound.

## 5. F3 in the limit (closes the strata referee's n/K concern for X_∞; P given E2 and Theorem L)

In the limit x^h_ac → X_ac := E[x_ac] (the half-sums are particle averages of terms with bounded second moments) and
b0 → (1/K) mean_a [Σ_c X_ac² − (Σ_c X_ac)²/K]. With X_ac = −16η√(2/π) E[ζ_a m_c/den] (class minus rest per class),
Jensen gives Σ_c X_ac² ≤ 256η²(2/π) E[ζ_a² Σ_c m_c²/den²] ≤ (512/π) η² K~_aa/(1 − D/K); replacing ζ_a by its
projection Y_a on ζ_S (same expectation) gives the tighter (512/π) η² κ_a²/(1 − D/K). Cauchy–Schwarz
(Σ_c X)² ≤ D Σ_c X² gives b0 ≥ 0. So 0 ≤ b0_∞ ≤ (512/π)η² mean_a κ_a²/((1 − D/K)K) ≤ (512/π)η²/((1 − D/K)K), with ε
as well (Lemma E's factor is in [0, 1]). The κ-free bound is about 6000× loose (referee MC: max_a Σ_c X² ≈ 0.60
against 163 on (15, 0)), but it suffices for F3. Hence E[b]_∞ ∈ η² [E(K − 1 − D)/K (1 − 1.34e-3 − 1.2e-7), E(K − 1 − D)/K + 3.25e-3] at ε = 1e-8
(1.2e-7: the stream norm's ε on K~_aa). No growth like n/K can survive the limit: b0 is a bounded product of two
O(1) coherent means. At finite width the bound is still unproved (not needed for X_∞).

## 6. The limit-direct referee's ten gaps

| # | gap | status |
|---|---|---|
| 1 | Prop F sign / 1/K | **closed** §2 (P; N check) |
| 2 | two-sided Bernstein | **closed** §3(i) |
| 3 | normaliser box when K^ − E < 0 | **closed** §1 step 1, §3(ii) (also makes H1 automatic) |
| 4 | γ tail | **closed** §3(iii) with G3a |
| 5 | probability budget (z, E Z², targets, strata) | **closed** §3(iv); the truncated-pattern remainder §3(v) |
| 6 | A3(c) complement and the "about 37" | **closed** by gap 1 (B = 26ρ + 56ρ², refereed) |
| 7 | c_32 | **closed**: c_32 = min_p (32 E y^p)^(1/p) = 1.68961 at p = 12.56 ≥ E max_{32} y, by E max ≤ (Σ_a E y_a^p)^(1/p); needs only the marginals (each \|k_a\|² is χ²_64 for any correlation C, unit diagonal); no independence |
| 8 | Adam's ε | **closed** §4 (P; no density bound needed in the limit) |
| 9 | base init constants | `results/pro_prompts/kappa_enclosure_gap_4.md`, **blocks release** |
| 10 | non-monotonicity omits C | **closed by restatement** (N; not used by Theorem 1): d Att_(2,30)/d C_(3,7) takes both signs, −2.72e-5 ± 0.41e-5 at the referee's N(K_2) of pattern (15, 0), +4.45e-5 ± 0.43e-5 at C = I (`nonmono.log`) |
| + | a_norm's final functional | `results/pro_prompts/kappa_enclosure_gap_5.md`, **blocks release** |
| + | b_out | theory closed (§2, §3(iv, v)); not run |
| + | F3 in the limit | closed for X_∞ (§5); finite width open, not needed |

Not verified here: Theorem L (H, unchanged); the a_norm conditional centre 1.36e-3 η used for the ratios in §3(v)
and §4 (forward_dense F10, uncertified); E2's decomposition (C, referee: consistent with execution).
