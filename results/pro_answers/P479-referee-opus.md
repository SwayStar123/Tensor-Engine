# P479 referee (native Opus, 2026-12-13): answer P479-opus.md

Givens read: P479 prompt; P449 §1; P449d2-neon §§1.1–1.4 (Lemma 1.1, Thm 7.1, CE 7.6, trees, Lemma 1.3, 7.1-Nec, CE 7.7)
with both P449d2 referees; P449b2-neon Lemmas II.1–II.3 with its referee; P454-sol S14 and P454-referee-opus. Lean names
grepped in `formal/TensorEngine` (results under "Lean"). Numerics in scratch only (widths ≤ 10⁴).

## Bottom line

Theorem 1 holds. I checked it line by line and found no gap that changes the statement, only quantifier and constant
fixes. The idea is sound and new. Population: oscillation weights of backward Gaussian kernels give
|E[Zᵗ G]| ≤ C·S_t(w); their path sums are refocusing monomials by an exact tree bijection (Lemma 1, which I re-derived
from the P449d2 branch rule). Empirical side: relative accuracy ε(M̄_k + ρ_{o_k}) for every Stein coefficient. Fluctuations
are controlled at the averaging class's CLT scale, with floor ρ_o = √(ν/n_o), and γ_k ρ_{i_k} = ρ_{o_k} absorbs the
unbounded ratio. Conjecture 2.3, which the answer leaves OPEN, is **false** (counterexample below). The Lean plans
misstate what the repo has: the 4–2 Gaussian bound exists, and the exponential form of Lemma II.2 does not.

## Verdict table

| # | Answer's claim | Verdict | Reason / fix |
|---|---|---|---|
| T1 | Theorem 1: Borel moment-free every-order tracking on D_R, uniform, simple graphs | **ACCEPT WITH FIXES** | Checked below (§1). Fixes: (a) constants also depend on the gates themselves: q_min comes from a non-constructive compactness over (d,q), not only from polynomial bounds; (b) families may depend on n and on ε (r₀ = ε(M̄_k+ρ_o) enters ∂_aH): state the order "∀ε, ∀ family, ∀s, ∃K"; (c) Lemma 3(i) needs the mixed λ-partials absolutely continuous (say C^{p₀}); (d) Remark 1.6's "exact uniform tracking region among regions on which all M_T stay bounded" is a tautology. Correct form: ∪_R D_R is exactly the region of uniform tracking with tight centres (Thm 1 + 7.1-Nec(2)). |
| T1 | Arbitrary reuse OPEN, missing dual-hat lemma | ACCEPT (label) | Plausible; see §4. |
| T2 | Prompt conjecture REFUTED (both parts) | ACCEPT | (a) is valid but uses the literal global-ν reading (an unrelated small class e); S14's ν = min(n_a,n_b) gives every-order tracking. (b) S14 is every-order ("fast rate") with no margin. |
| T2 | Theorem 2 (moving-centre converse, inner subtrees bounded, M_T ≥ n_o^δ) | **ACCEPT WITH FIXES** | Recomputed: d*_k = M_T (Dyck blocks), Var(d̂_k) ≥ 1/n_o (quadratic form, Wick ≥ 0, ladder = 1), Paley–Zygmund, elimination determinant p(p+1)/2 ≠ 0, p−1 ≥ 1/(2δ)+1. Fixes: assume ν → ∞ (Thm 1 gives Δ → 0 only at rate ν^{-s}). Prove that after deleting zero-gate steps the truncated program's trees are exactly T's proper subtrees (linear chain, unique Dyck matching). The Δ → 0 step can rest on refereed **A15** (affine chain, polynomial readout q̂_k) instead of Theorem 1. Lean plan wrong: no Nelson needed (see Lean). |
| T2 | Conjecture 2.3: class tracks at every order iff log(1+M_T) = o(log n_{o_k}) for every tree | **REJECT** (refuted, sufficiency direction) | §2: the variance of a subpower tree flows into a much narrower downstream class. n_{o_k} is the wrong normaliser. Reachable classes matter, and so do classes the tree passes through. |
| T3 | D_R not sufficient for the Borel feedback class (CE 7.6, A20/S18) | ACCEPT | CE 7.6 has no tree (1 ∉ supp_h(2)), so (m², m) ∈ D_R. In A20, M_T ≡ 1. "Regular scalars" in formalization.md means continuity at the population inputs, and CE 7.6 satisfies that. |
| T3 | Theorem 3 (θ-smooth feedback, F1–F3) tracks on D_R | ACCEPT WITH FIXES (sketch) | The route is right: the relative error from θ̂−θ* is γ_k(θ̂−θ*)E[Zᵗ∂_θX_k] ≤ εC M̄_k. Fixes: write out (T_k) and the three terms; w_v(∂_θH) misses an \|a\|w_v term (harmless). (F2) is stated on U, but Φ lives on moment space. Continuity on a neighbourhood of the compact centre set suffices. Zero pivots are excluded outright, so this replaces the requested theorem rather than proving it. (F3) is assumed, not derived. Rests on Theorem 1. |
| T3 | A17 OPEN; not needed on simple graphs | ACCEPT | Caveat: "Theorem 3 ⇒ A17's tightness" needs (F3) and a simple graph. A17's branching scope stays unproved. |
| T4 | Proposition 4 (row channel ⇒ necessary edge) | ACCEPT WITH FIXES | Recomputed: Ave_{o_k}u_k = d̂_k = γ_k[Ave(gʳv) + θ_k Ave\|gʳ\|]; first term N(0,1/n_{o_k}); second ≍ γ_k^{1/2}; centre 0 since V ⊥ Zʳ; (H1) with D_r = r; decoder continuous at the centre. Fixes: (i) if ℓ₁ and ℓ₂ reach sc(k) only through a shared scalar node, "pass-through" needs an encoding of (code, θ_k) into one scalar, continuous at the centre. It exists because H(N) is discrete and N is decodable from the code, but it must be written, or disjoint paths assumed. (ii) H depends on the schedule: pass to a subsequence with strictly increasing n_{i_k}. |
| T4 | Corollary 4.2 (necessity inside D_R only via θ-non-smoothness) | ACCEPT WITH FIXES | The contrapositive of Theorem 3 gives a violation of (F1)∨(F2)∨(F3), not of (F1) alone. Rests on the unrefereed sketch Theorem 3. |
| T4 | Conjecture 4.3 OPEN | ACCEPT (label) | — |

## 1. Theorem 1, line-by-line notes

- **Lemma 0.** V = x_t(√n_o gᵗ)ᵀ/‖x_t‖² + (I−P)V′. The coefficient γ_k b̂_k/D̂_k matches the P449d2 referee's recomputation.
- **Lemma 1.** The unfolding is a bijection: a derivation for t ∈ supp_h(k) corresponds to a chain s_L ∈ in(k),
  s_{l−1} ∈ in(t(s_l)), t ∈ in(t(s_1)), with a tree T_l ∈ 𝒯(s_l) at each step. The weight is γ_k·Π M_{T_l}, because
  Nodes(node(s,r′,T₁,T₂)) = {s}⊔Nodes(T₁)⊔Nodes(T₂) and γ_s·Π_{T₁}γ = M_{(s,T₁)}.
- **Lemma 2.**
  - The step estimate is correct. The second term uses only the u-oscillation of H, through
    d/dτ E h(m_τ+σN) = ((m−m′)/σ)E[(h(m_τ+σN)−h(m_τ))N]. A Borel gate jump enters only as |m−m′| ≤ |d_u|·poly.
  - The propagation gives exactly the S_t chains.
  - (1) follows by induction.
  - (2): the compactness argument is valid because the (d,q) are bounded on D_R even when γ is unbounded. p_j → p^∞ > 0
    pointwise, Scheffé plus uniform integrability give the limit, and zero-pivot status does not depend on n.
- **Lemma 3.** Truncation at L = ν^{1/4} uses an indicator independent of λ. II.2(2) gives
  (L²/(nη²))^r = (4ν^{-1/2}ε^{-2})^r. CE 7.7 Step 1 (Mehler) gives the tail term ν^{-1-s-1/2}. Every order holds for
  any n_o.
- **Induction.**
  - Step 1: |b̂_k−b_k| ≤ ε(2M̄_k/γ_k + ρ_{i_k}). Multiplying by γ_k gives ε(2M̄_k + ρ_{o_k}).
  - Step 2: the Coef bookkeeping closes by (1.1). Spelled out: M̄_k w_kΣ_{in(t′)}S_t = w_k S_t(k), and ρ_o·S_t ≤ Cρ_o.
  - The P_ii part is O(1/n_o) ≤ ερ_o. The t = k case uses centring.
  - Uniformity: every constant depends on R, the program and q_min. Lemma 3's constants are universal.
- **Numerics.** Deeper chain A^bwd B^fwd C^fwd C^bwd B^bwd A^fwd with n_w = n_y = ν and n_x = n_z = N (M₆ ≡ 1,
  γ₆ = √(N/ν)). Gates are sign/indicators, with φ₆ discontinuous at 0 (the moving centre of Z⁵). The centre was computed
  by quadrature, 60 seeds per setting.
  - At ν = 20, sd(Ave u₆) = 0.166, 0.139, 0.154 for N = 500, 3000, 6000 (γ₆ = 5, 12, 17). At ν = 80 (N = 3000), sd = 0.050.
  - Means are within one standard error. The test 1{u₆ > d₆} tracks 1/2 within one standard error.
  - So the spread scales like ν^{-1/2} and does not depend on γ₆, as Theorem 1 predicts.

## 2. Counterexample to Conjecture 2.3

Classes α, δ, ε. Profiles: n_ε = m, n_α = e^m, n_δ = m·e^m (ν = m). The program has three steps:
- r″: g¹ = B^bwd 1_α ∈ class δ;
- s″: g² = B^fwd g¹ ∈ class α, a direct return with γ = √(n_δ/n_α) = √m;
- g³ = C^bwd g² ∈ class ε, a first use.

The only tree is (s″, r″), with M = √m, rooted at o = α. Since log(1+√m) = o(log n_α) = o(m), Conjecture 2.3 predicts
every-order tracking. But g² = d̂·1 + noise with d̂ ≈ √m, so Ave_α(g²)² = m+1 up to a relative error of n_δ^{-1/2}.
Given that, g³ ~ N(0, (m+1)I_m). Hence Ave_ε((g³)²) − (m+1) ≈ (m+1)√(2/m)·N(0,1) → ∞, so the polynomial test u² fails in
probability. Scratch check with L = n_ε: sd = 5.9, 9.9, 14.9 against the predicted 6.0, 11.5, 14.4 for
n_ε = 16, 64, 256.

A second, d*-amplified version uses a nested unbounded subtree. Take M_T = n_ε^{1/3} and n_{o_k} = N ≫ n_ε: the relative
fluctuation n_ε^{-1/2} of an inner d̂ is multiplied by M_T, so u_k² fails.

Any corrected conjecture must use the minimum width over the tree's classes and the classes downstream of its output. It
cannot use n_{o_k}, which is too large, nor the global ν, which (a) already refutes.

## 3. What the sharp-width question is settled as (if the answer stands)

1. **Moment-free, simple usage graphs, Borel gates.** ∪_R D_R is exactly the region of uniform every-order tracking with
   tight centres (Theorem 1; 7.1-Nec(2) for the converse).
   - Tracking without tightness extends beyond it (S14, A18, Theorem 2's boundary on the inner-bounded slice).
   - The exact tracking region is open, and the n_{o_k} conjecture is false.
2. **Reuse.** Open, modulo the dual-hat lemma.
3. **Feedback.** D_R is necessary (A19) but not sufficient (CE 7.6, A20). It is sufficient for θ-smooth, uniformly
   nondegenerate feedback on simple graphs (Theorem 3, sketch).

## 4. The dual-hat lemma

It is plausible. The hats of one matrix form a centred Gaussian vector independent of every other matrix, so the dual
coordinate N° is a fresh standard Gaussian. Gaussian integration by parts then reduces E[N°R] to the direct influence,
which is the natural analogue of Lemma 2(3). The risk is not a counterexample to the oscillation bound. It is conditioning:
the constant must depend on λ_min(D_B) uniformly over D_R. Reuse creates exact linear relations among a block's inputs
(zero pivots, the ĉ part), so a compactness argument like Lemma 2(2) and the exact-reconstruction machinery are needed.
The rank-K Gebelein extension of Lemma 3 checks: ‖|P|‖_op ≤ K for P = UUᵀ.

## 5. Lean

- **Cited names that exist:**
  - `GenX.resampleGen_law` (Programs/General/X/LawG.lean:266, RowWise.lean:50);
  - `gaussian_product_ineq_R_le_2I` (ProductIneq.lean:151);
  - `stdPi_projected_le` (CondFluct.lean:23) and `projected_innovation_concentration`;
  - `leverage_le` and `leverage_le_half` (Leverage.lean);
  - `Proofs/BorelFeedback/VarDim/{ActiveWindow,Necessity,Refocusing,WickWalk,DecoderCounterexample}.lean`;
  - `vardim_stein_monomial_necessity` (Necessity.lean:167, via `Refocusing U k r`, `Refocusing.monomial`, `chainMean`);
  - `vardim_stein_direct_necessity`, `vardim_counterexample_76`, `VardimReal.Spec`, `FeedbackPLProgram`.
- **Corrections:**
  - **Nelson is not missing.** `PosPoly.fourth` (GaussianFourth.lean:78) proves E f⁴ ≤ 9^d (E f²)², dimension-free, by
    sign-cube transfer. `Degree.fourth` (SignCube.lean:193) handles arbitrary real constants on the cube. Theorem 2 needs
    only a signed-polynomial Gaussian transfer, because D = d̂ − d* has a negative constant. That is about 100–200 lines,
    not 2–3k.
  - **Lemma II.2(2), the exponential form, is not in Lean.** The polynomial form's constant `concG s M η` contains
    (32s/η²)^{2s}. At η = ερ_o its bound concG/n_oˢ grows like n_oˢ/ν^{2s}, so it cannot give the CLT-scale floor.
    Add II.2(2) from `ProdIneq` plus Hoeffding (~100 lines), and the rank-1 Mehler bound or Gebelein (no Hermite
    machinery in the tree).
  - **The existing route does not carry over.** `vardim_borel_balanced_rate` (BorelBox.lean:148) is a compact cover over
    ratio boxes, and D_R has unbounded γ. Theorem 1 needs the direct induction.
  - M̄_k needs `Fintype (Refocusing U k r)`.

## 6. Safe to formalise now (priority order)

1. **Lemma 1 (tree identity).** It is pure combinatorics.
   `theorem refocusing_path_sum (hU : U.Simple) (h : U.Opp t k) (n : PosProfile C) : edgeRatio U k n * ∑ v ∈ U.reads k,
   pathWeight U n t v = ∑ T : Refocusing U k t, Refocusing.monomial U T n`. First add `Usage.Simple` (at most one use per
   orientation per matrix) and a `Fintype` instance on `Derivation`.
2. **Theorem 2's fluctuation floor and elimination** (`vardim_stein_moving_centre_converse`, next to Necessity.lean).
   Statement: under `U.Simple`, inner subtree monomials ≤ R, monomial ≥ n_o^δ and minDim → ∞, ¬ tracking of some
   u_kʲ, j ≤ p+1, for the chain program of `vardim_stein_monomial_necessity`. First do the Lean fix (signed `PosPoly.fourth`)
   and take Δ → 0 from A15 or from item 4.
3. **Lemma 3 at the CLT scale.** Statement: rank-1 P, P_ii ≤ ½, a parameter cube [0,1]^{p₀}, failure
   ≤ C(L²/(nη²))^r + CM/(nη²L^{q−2}), in `stdPi` form. First prove II.2(2) and the Mehler bound.
4. **Lemma 2, then Theorem 1** (`vardim_dyck_moment_free_rate`). Shape: ∀ε>0 s, ∃K, ∀ n ∈ DyckRegion U R,
   `law S n {W | ε ≤ |executedAverage S n c ψ W − S.realLimit (ratios n) c ψ|} ≤ ofReal (K·minDim n^{-s})`. First apply
   fixes (a)–(c).
5. **Proposition 4**, generalising `vardim_counterexample_76`. First fix the scalar-path merging.
6. **Not yet:**
   - Theorem 3 and Corollary 4.2: sketch, write out (T_k) first.
   - Conjecture 2.3: false.
   - The reuse extension: needs the dual-hat lemma.

---

## Round 2 (2026-12-13): the revised P479-opus.md (round-2 changelog)

### Round-1 fixes

| Round-1 item | Status |
|---|---|
| Thm 1 (a) constants depend on gates via q_min | applied |
| Thm 1 (b) quantifier order; families depend on n and ε; weights for λ-derivatives | applied |
| Thm 1 (c) C^{p₀} in λ | applied |
| Thm 1 (d) tautology → Cor 1.1 | applied (checked below) |
| Thm 2: ν → ∞; reduced chain graph; Δ → 0 from A15 | applied. Note: A15 itself is ACCEPT WITH FIXES (block ⇒ tree map), so Thm 2 inherits that one fix. |
| Conjecture 2.3 refuted | accepted by the author |
| Thm 3 written out | done (checked below) |
| Prop 4: shared-node encoding; subsequence | done (checked below; two small new fixes) |
| Cor 4.2 scope | applied |
| Lean facts (4–2 bound exists; II.2(2) missing; no compact cover; Fintype) | applied |

### New claims, line by line

- **Cor 1.1: ACCEPT.**
  - If some M_T is unbounded on 𝒩, the chain program has centre d*_k = M_T (Thm 2(1)). So either centres are unbounded
    or u_k fails to track.
  - On D_R, Thm 1 gives tracking, and Lemma 2 gives bounded (d,q), hence bounded polynomial centres.
  - Correct as stated: 𝒩 has the property iff 𝒩 ⊂ D_R for some R.
- **Lemma 2*: ACCEPT WITH FIXES.** The Yang form is correct.
  - Y_t is uncorrelated with every other hat of its block (Cov(Y, Ẑ) = I), hence independent of them, so
    E[Y_t X_a] = 0 for a < t. That is why κ(X_a) is supported on O(a).
  - (A) is correct: the Cameron–Martin factor is exp(hY_t − h²(Σ⁻¹)_tt/2).
  - (B) is correct, and it is the key point: later hats are the same realisations. The hat argument of G_t stays
    unshifted while the row argument is shifted, so hat correlations never enter the derivative.
  - (C) checks. The shift lemma's two pieces are right: a ∂_y-difference of a row difference, and |ψ(·−Δ) − ψ| ≤ |Δ|.
    Every step consumes one hat order, and all orders persist.
  - Fixes:
    1. State zero-pivot substitution in **row** form, z_u = Σ c_{u,a} z_a (true since g^u = Σ c g^a exactly). The text's
       "linear in earlier hats and rows" would make G Borel in hats through z_u and break the all-order hat-derivative
       invariant. In row form the c_{u,t}h shifts are automatic.
    2. State the lemma for any **prefix** of a block. Cor 2* applies it to B′_{<s}; later hats do not affect X_s.
- **Cor 2*(1),(2): ACCEPT.**
  - (1): κ_{s,t′} ≠ 0 ⇒ t′ ∈ S̃_s^⊥ by induction. Then W°-chains are exactly G9 derivations with r′ = t′ at each node.
    The Lemma 1 bijection gives |γ_sκ_{s,t}| ≤ C Σ_T M_T, and c and d′ are bounded once λ_min is.
  - (2): the triangular density φ_Σ(z − Ż(z)) is positive (conditional translations, no Jacobian). Compactness by
    induction in time gives λ_min(Σ_B) and q_min uniformly.
  - (3) OPEN, as labelled.
- **Thm 2b: ACCEPT.**
  - Clean path steps are effective first uses: an off-path first use has gate 0, so it reveals nothing.
  - q̂_{w₁} ≥ d̂_k² (Jensen), with χ² factors ≥ ½.
  - X = q̂^p·Ave(ξ^{2p}) with a deterministic centre. Berry–Esseen gives P(|X−L| < 1) ≤ C√n_c M_T^{-2p} + Cn_c^{-1/2}
    → 0 for p > 1/(4δ).
  - Lean: the symmetrisation/Paley–Zygmund substitute gives failure with probability bounded below, not → 1. That is
    enough for non-tracking.
- **Thm 3: ACCEPT WITH FIXES (now a proof, not a sketch).**
  - (T_k) is correct (family λ ↦ ψ(·; θ* + ε′λ), with a population Lipschitz step).
  - The three extra terms are correct. In particular, term 1 is relative because ∂_θX_k reads in(k).
  - Lemma 3.1 holds in both directions (Scheffé along n_j with θ*(n_j) → θ^∞ ∈ Θ̄).
  - (Z) matches the Lean hypothesis "exact relations at zero pivots near the limit".
  - Fixes:
    1. (F0) bounds Θ*_R using Lemma 2, which needs polynomial gate bounds at θ*(n). But (F1) gives them only on U, and U is
       defined from Θ̄. Require the polynomial bounds locally uniformly in θ and run (F0) jointly with the induction
       over steps.
    2. In (T_k) choose ε′ ≤ min(ε/(2C), ω_ℓ⁻¹(ε)). With ε′ = ε/(2C) alone, ω_ℓ(ε′) ≤ ε is not implied.
- **Prop 4 encoding: ACCEPT WITH FIXES.**
  - τ = β(2+c₁) checks: [2H_j, 3H_j] are disjoint when H_{j+1} ≤ ½H_j; β and c₁ are recovered exactly; |τ| ≤ 3β, so it
    is continuous at 0; φ_k satisfies (H1) with D_r ≤ |τ|.
  - Fixes:
    1. Choose the subsequence with γ_{N_{j+1}} ≥ 4γ_{N_j}. The stated "γ_N ≥ 4^j" does not imply halving.
    2. 𝒦_Borel says "no zero pivots", yet the witness zeroes every other gate (zero pivots, exactly reconstructed). Change
       the class to "exact reconstruction at zero pivots" (as in CE 7.6/A20). This was already present in round 1, and
       I missed it then.

### Conjecture 2.3′: refuted on the sufficiency side

**Counterexample (degenerating positive pivot, every gate natural).**
- Two-use slice: g = A1 (class a), y = Aᵀg (class b), with γ = √(n_a/n_b) = c√(log n_b), c > √2 (or γ = log n_b).
- Then a fresh layer g′ = C·1{|y| ≤ 1} into class e, and a fresh layer g″ = D·sign(g′) into class f. Take
  n_b = n_e = n_f = ν.
- The only tree is (y, g), with M_T = γ, C(T) ∪ Down = {a, b, e, f}, and ν_T = ν. Since log(1+γ) = O(log log ν) =
  o(log ν), Conjecture 2.3′ predicts tracking.
- Population: d* = γ, so q*_{g′} = P(|γ+N| ≤ 1) > 0 (a positive pivot), sign(Z′) = ±1, and E(u″)² = 1.
- Finite width: y_i = d̂ + √q̂ T_i, so P(∃ i: |y_i| ≤ 1) ≲ ν·e^{-(γ−1)²/2} = ν^{1−c²/2+o(1)} → 0. Hence 1{|y| ≤ 1} ≡ 0,
  g′ ≡ 0, sign(g′) ≡ 0, and g″ ≡ 0.
- Ave_f(u″²) = 0 against centre 1: a polynomial test fails in probability.
- Scratch check (200 seeds): the fraction of runs with Ave u″² = 0 was 0.89, 0.995, 1.000 at
  (n_b, γ) = (100, 4), (200, 5), (400, 5.5), against centre 1.

**Scale.**
- This mechanism fails exactly when n_{o_k}·q* → 0.
- For gates with a positive-measure set inside a bounded region, Gaussian noise gives q* ≳ e^{-C M²}. So it needs
  M ≳ √(log ν); the author's flat-φ example (q ≈ e^{-cd}) is weaker.
- The Borel class boundary therefore sits on the √log scale, far below ν^{o(1)}.
- Heuristic replacement for the Borel class: M_T² = o(log ν_T), with failure at M_T ≥ c√(log n_{o_k}), c > √2.
  Conjecture 2.3′ may survive for polynomial gates (A18).

**Necessity side.** Proved at the closing class (Thm 2) and on clean downstream paths (Thm 2b). At inner classes, all
Wick terms are ≥ 0 and the inner χ² factor fluctuates by n_c^{-1/2}, which makes the missing floor
Var(d̂_k) ≳ M_T²/n_c plausible. I found no counterexample.

### Round-2 verdict table

| Claim | Verdict |
|---|---|
| Thm 1 (fixes applied) | ACCEPT |
| Cor 1.1 | ACCEPT |
| Lemma 2* (dual-hat, any reuse) | ACCEPT WITH FIXES (row-form zero-pivot substitution; block prefixes) |
| Cor 2*(1),(2) (population half, reuse, no zero pivots) | ACCEPT |
| Cor 2*(3), reuse empirical half | OPEN (labels correct) |
| Thm 2 (on A15) | ACCEPT (inherits A15's block ⇒ tree fix) |
| Thm 2b (downstream converse) | ACCEPT |
| Conjecture 2.3′ | **REJECT**: sufficiency refuted (degenerating positive pivot); necessity at inner classes open but plausible |
| Thm 3 (full proof, Lemma 3.1, (Z)) | ACCEPT WITH FIXES ((F0)/(F1) ordering; choice of ε′ via ω_ℓ) |
| Prop 4 (encoding) | ACCEPT WITH FIXES (subsequence ratio ≥ 4; 𝒦_Borel must allow exact zero pivots) |
| Cor 4.2 (scope corrected) | ACCEPT |

### Updated safe to formalise (priority order)

1. **Lemma 1:** `refocusing_path_sum`, plus `Usage.Simple` and `Fintype (Derivation …)`.
2. **Theorem 2b**, then **Theorem 2** (Necessity.lean neighbours).
   - 2b is elementary: a chain mean with fresh layers, plus a symmetrisation anti-concentration lemma.
   - Thm 2 needs the signed `PosPoly.fourth` and takes Δ → 0 from A15 (fix A15's block ⇒ tree map first).
3. **Lemma 3** (CLT-scale floor), after Lemma II.2(2) and the Mehler bound.
4. **Lemma 2, then Theorem 1** (`vardim_dyck_moment_free_rate`), in the shape given in §6.
5. **Proposition 4**, generalising `vardim_counterexample_76`, after the two fixes.
6. **Theorem 3** (`vardim_dyck_smooth_feedback_rate`), after Theorem 1 and the two fixes.
7. **Lemma 2* and Cor 2*(1),(2)**: sound, but lower priority, since reuse sufficiency also needs the open empirical half.
   Use the row-form substitution.
- **Not:** Conjecture 2.3′ (false for Borel gates), Cor 2*(3), Theorem 1 with reuse.

---

## Round 3 (2026-12-13): the revised P479-opus.md (round-3 changelog)

### Round-2 fixes

- **Lemma 2*.** Row-form substitution z_u = Σc z_a and block prefixes: applied. One slip remains. The changelog says
  "w_a += |c| w_u", but oscillation weights are sup-type (an arbitrary change of z_a), so the right update is
  w_a += w_u·1{c_{u,a} ≠ 0]. The factor |c| belongs only to the source shift. Harmless: it changes C by 1/min|c ≠ 0|.
- **Thm 3.** Gate bounds are now locally uniform in θ, with a joint induction over positions against K_{<s}. This removes
  the (F0)/(F1) circularity. ε′ = min(ε/2C, ω_ℓ⁻¹(ε)). Both applied correctly.
- **Prop 4.** Subsequence with γ_{N_{j+1}} ≥ 4γ_{N_j}; 𝒦_Borel allows exactly reconstructed zero pivots. Applied.

### New claims

- **Lemma 2c: ACCEPT.** Recomputed. Condition on everything except the pair's matrix W. Then d̂_k = c₀ℓᵀWᵀBWv with
  v, B, ℓ independent of W (simple graph). Put y = Wv and y′ = Wℓ, so Cov(y′_i, y_j) = δ_ij⟨ℓ,v⟩. The ζ-part is
  uncorrelated with yᵀBy. Var(yᵀBy) = 2|v|⁴‖B_sym‖_F² ≥ 2|v|⁴(tr B)²/n_c and E[Q|rest] = ⟨ℓ,v⟩tr B, which give
  Var(d̂|rest) ≥ 2E[d̂|rest]²/n_c. Then Jensen, and E d̂_k ≥ M_T (Wick, finite n). At the root pair this reproduces
  Theorem 2's 2/n_o. The class-covering remark (C(T)∖{o_k} = outputs of left elements, through o_out(s_i) = o_in(r_i))
  checks.
- **Theorem 2c: ACCEPT** (inner subtrees bounded, from Theorem 2's hypotheses). Paley–Zygmund gives
  P(|D| ≥ ½M_T n_c^{-1/2}) ≥ c. The elimination bound o_P(M_T^{-(p−1)}) + O_P(n_c^{-1/2}/M_T²) is o(M_T n_c^{-1/2}),
  since M_T^p ≥ n_c^{pδ} ≫ n_c^{1/2}. The case n_c > n_{o_k} reduces to Theorem 2.
- **Theorem 4: ACCEPT WITH FIXES (margin version only).** The construction is correct: window, then tail gates, then
  1{u ≠ 0}, with q_1 ≤ e^{-(M−1)²/2q*} and q_{j+1} ≤ e^{-1/(2q_j)}.
  - Gap: the first statement ("if N_{j−1}q_j → 0 for some j, the test fails") is not proved. The proof's
    "q̂_i/q_i → 1" needs the absolute exponent error M²Δ + M|D| → 0, i.e. Δ = o(1/M²), which A15 does not give when
    widths are super-polynomial in ν.
  - Beyond layer 1, a relative exponent error of o(1) turns into a factor q^{-o(1)} on q̂, not 1 + o(1).
  - The margin version (M² ≥ 2q*(1+δ)λ_L(N)) does hold. Run it with **one-sided** bounds:
    1. the empirical window probability is ≤ exp(−(d̂−1)²/2q̂) ≤ N^{-(1+δ)(1−o(1))};
    2. Binomial upper tails give q̂_i ≤ max(2p̂_i, K log N/N_{i−1});
    3. a zero count at an earlier layer already fails there.
  - State only that version.
- **Conjecture 2.3″: REJECT the Borel part; the polynomial/PL part stays OPEN, with a corrected status.**
  - *Status overclaim (all classes).* "Necessity proved for all three gate classes" holds only for trees whose inner
    subtrees are bounded (Thms 2, 2c), or on clean downstream paths (Thm 2b). Trees with unbounded but subpower inner
    subtrees are open.
  - *Polynomial / PL (try to break).*
    - With PL (Lipschitz) tests I could not break it. |f(√qN) − f(0)| ≤ L√q|N|.
    - Stein normalisation d = γb/D is scale-invariant but multiplies X_t ~ √q*. Amplification would need a later
      monomial ≥ e^{M²/4} ≥ N^{(1+δ)/2}, which is not subpower.
    - **With Borel tests the PL claim fails.** The PL bump (1−|z|)₊ produces exact zeros, so 1{u ≠ 0} fails at the
      Borel threshold. The PL class must be stated with PL tests.
    - Polynomial: "E φ(M+N)² ≥ Var φ(N)" is not right as written. The intended bound holds as
      Var φ(M+N) ≥ a_d² d!, since the top Hermite coefficient is shift-invariant.
  - *Borel (counterexample to necessity).*
    - Program: the two-use slice g = A1, y = Aᵀh(g) with n_b = e^ν, n_a = n_b M², M² = (log ν)², plus one fresh layer
      w₁ into a class e of width ν. Then L_T = 1 and ν_T = ν. Since M² ≠ o(log ν_T), the conjecture predicts a failing
      program.
    - Yet every program on this usage graph tracks. Classes a and b are covered by S14 (log γ = o(log e^ν)).
    - Window counts at b are N₀q₁ ≥ e^{ν − C M²} → ∞. A shifted Gaussian gives q₁ ≥ e^{-CM²}, and |∂_d log q| = poly(M).
      So q̂/q* → 1.
    - Class-e rows are exactly N(0, q̂), so their bounded and polynomial tests track: total variation plus ν^{-1/2}.
    - The window mechanism is governed by the widths of the classes where windows are **evaluated** (o_k and the
      intermediate path classes), not by ν_T, whose minimum may sit at the final class.
    - This also shows that "up to the constant 2q*(1+δ)" is wrong in general: Thm 4 uses λ_L(max path width), which can
      be ≫ λ_L(ν_T).
    - A corrected Borel statement would combine the polynomial condition (with ν_T) and window thresholds built from
      iterated logs of the evaluation-class widths.
- **Reuse analysis: ACCEPT as a diagnosis, with one wording fix.**
  - "Provably does not extend" overclaims. What is shown is that the term-by-term bound fails, and the answer's own
    finding 2 says the offending terms cancel.
  - The D̂ ⊗ I claim is correct when the block inputs are all available: (I − P_Y)W′X/√n has column covariance D̂ and row
    covariance I − P_Y. The interleaved case is honestly left open.
  - The zero-pivot reduction is plausible: in Yang form, κ_{u,r} ≠ 0 forces syntactic support by induction on W°-chains.

### Round-3 verdict table

| Claim | Verdict |
|---|---|
| Round-2 fixes (Lemma 2*, Thm 3, Prop 4) | applied (one harmless weight slip) |
| Lemma 2c | ACCEPT |
| Theorem 2c | ACCEPT (inner subtrees bounded) |
| Theorem 4 | ACCEPT WITH FIXES (margin version only; one-sided window bounds) |
| Conj. 2.3″, polynomial/PL | OPEN. Necessity proved only with inner subtrees bounded or on clean downstream paths; PL requires PL tests |
| Conj. 2.3″, Borel | REJECT (necessity fails: normaliser must be the window-evaluation widths, not ν_T) |
| Reuse empirical half / zero pivots | OPEN (diagnosis accepted; drop "provably") |

### Final safe to formalise (priority order)

1. **Lemma 1:** `refocusing_path_sum`, `Usage.Simple`, `Fintype (Derivation …)`.
2. **Chain-program converses**, next to Necessity.lean, using `chainMean`, `refocusing_wick` and a signed
   `PosPoly.fourth`:
   - Lemma 2c (quadratic form in one matrix, conditional on the rest);
   - Theorem 2b;
   - Theorems 2 and 2c, with Δ → 0 from A15 after A15's block ⇒ tree fix.
3. **Theorem 4**, margin version: window/tail gates on fresh layers, with Binomial and Gaussian-tail bounds only.
4. **Lemma 3**, after Lemma II.2(2) and the rank-1 Mehler bound.
5. **Lemma 2, then Theorem 1** (`vardim_dyck_moment_free_rate`).
6. **Proposition 4**, generalising `vardim_counterexample_76`.
7. **Theorem 3** (`vardim_dyck_smooth_feedback_rate`).
8. **Lemma 2* and Cor 2*(1),(2)** (row form).
- **Not:** Conjecture 2.3″ (Borel part false; polynomial part open), Theorem 1 with reuse, Cor 2*(3).

---

## Round 4 (2026-12-13): the revised P479-opus.md (round-4 changelog)

### Round-3 fixes: all applied correctly

- **Weight update** w_a += w_u·1{c ≠ 0}: applied.
- **Theorem 4, margin form:** recomputed.
  - *Layer 1.* On {|D| ≤ 1, q̂_k ≤ q*(1+δ)} each row has P(|g_i| ≤ 1 | F) ≤ e^{-(d̂−1)²/2q̂} ≤ p_1. The factor
    √(1−P_ii) ≤ 1 only shrinks the tail.
  - *Chernoff cap.* The product inequality with h_i = e^{λ1{·}} ∈ [1, e^λ] (P_ii ≤ ½ on the good event) gives
    E e^{C₁} ≤ exp(3.2E₁p₁). Then P(C₁ ≥ t) ≤ e^{-0.56t} for t ≥ e²E₁p₁.
  - *Later layers.* The path is clean, so the rows are iid N(0, C/E), and P(|N| ≥ x) ≤ e^{-x²/2} holds for all x ≥ 0.
    The Binomial Chernoff bound applies. The floors K log E/E are handled correctly.
  - *Failure.* Under (W_j), E[C_j] ≤ E_j p_j → 0. On {C_j = 0}, 1{u ≠ 0} averages to 0 against a centre of 1.
  - *Explicit forms (W₁), (W₂).* Checked.
  - The dropped general claim is gone.
- **Status lines and "term-by-term":** applied.
- **Var φ(M+N) ≥ a_m² m! q^m:** correct. The top Hermite coefficient a_m q^{m/2} is shift-invariant.

### New claims

- **Theorem 1′: ACCEPT WITH FIXES (constant-tracking sketch).** I re-traced every place where Theorem 1 used a constant:
  - q_min and D_min, through 1/σ in the step estimate and σ^{-r} in the K_G derivatives;
  - q_max and the row moments, both poly(Λ);
  - |d_u| ≤ C(π)M̄_u, by induction;
  - the leverage threshold J₀ = poly(Λ, 1/π) ≪ √ν.

  All of these are poly(Λ, 1/π) with program-dependent exponents. Lemma 3 at η = ν^{-κ}ρ_o and L = ν^{1/8} gives
  (ν^{1/4+2κ−1})^r + ν^{2κ−1−(q−2)/8}·poly = O(ν^{-s}) for κ < 1/8. The good event needs ε_n ≪ π_n, which holds since
  π_n = ν^{-o(1)}. Finitely many steps give a final error of ν^{-κ}·poly(Λ, 1/π) → 0.

  Fix: state the explicit bound (error ≤ ν^{-κ} (Λ/π)^{c(program)} off probability Kν^{-s}) and the order "fixed
  exponent c, then ν^{o(1)} absorbs it". A Lean statement needs that form.
- **Lemma 2(2′)(a): ACCEPT.**
  - Take the last positive-pivot coordinate v read by the gate. Conditionally on the past, Z^v is Gaussian, so
    Var(φ_s | past) ≥ m! a_m² q_v^m whatever the shift.
  - E a_m² is bounded below by induction on the variables, and zero-pivot coordinates are substituted as 0.
  - So π ≥ c > 0 uniformly, and polynomial gates never create rare pivots.
- **Lemma 2(2′)(b): ACCEPT.**
  - Take a positive-measure set where |φ_s| ≥ η, inside a ball. On the ball the density is
    ≥ Π(2πq_max)^{-1/2} exp(−C(1+|d_u|)²/q_u), because x_{t(u)} is polynomially bounded there.
  - This gives log(1/q*_s) ≤ C(Λ/π_{<s})^a, and iterating gives a tower of height K.
- **Corollary (i), the polynomial-gate iff: ACCEPT, scope as stated.**
  - Sufficiency: max M_T = ν^{o(1)} ⇒ tracking, for every Borel test (Thm 1′ + (2′)(a)).
  - Necessity: Thms 2, 2b, 2c at ν_T ≥ ν, under their hypotheses.
  - So it is an iff exactly where ν_T = ν^{Θ(1)} for every tree, with normalisers fixed powers of ν.
  - I could not break it. Polynomial gates have π ≥ c, so the rare-pivot mechanism is absent, and Borel tests see
    non-degenerate Gaussian rows.
- **Corollary (ii), the Borel bounds: ACCEPT.**
  - *Necessity:* M_T² ≳ 2q*·log^{(j)} E_j (Thm 4, inner subtrees bounded, clean path, evaluation widths).
  - *Sufficiency:* Λ ≤ (log^{(K)} ν)^b ⇒ 1/π ≤ T_K(Λ) = ν^{o(1)}. This needs ab < 1 at each level, which holds for
    b = b(program) small: exp(C x^{ab}) with x = log^{(K)}ν is (log^{(K−1)}ν)^{o(1)}. Then Thm 1′ applies.
  - The gap is stated honestly (depth K vs path depth j, global ν vs E_j, power b vs constant 2q*).
- **Corollary (iii), PL with PL tests: OPEN, correctly labelled.** The obstruction is plausible: a Gram supported on O(1)
  rows breaks P_ii ≤ ½ and the accuracy of d̂.

### Round-4 verdict table

| Claim | Verdict |
|---|---|
| Round-3 fixes (weights, Thm 4 margin, status, Var bound) | applied correctly |
| Theorem 4 (margin, evaluation widths) | ACCEPT |
| Theorem 1′ | ACCEPT WITH FIXES (state the explicit poly(Λ/π) error bound) |
| Lemma 2(2′)(a) polynomial floor | ACCEPT |
| Lemma 2(2′)(b) Borel tower floor | ACCEPT |
| Polynomial-gate iff (ν_T = ν^{Θ(1)}, Thms 2/2b/2c hypotheses) | ACCEPT |
| Borel necessity / sufficiency bounds | ACCEPT (both); matching OPEN |
| PL with PL tests | OPEN |

## Final consolidated status of P479

**What the sharp width question is settled as (simple usage graphs, moment-free).**
1. **Uniform region with tight centres.** For Borel gates and tests, ∪_R D_R is exactly the region of uniform
   every-order tracking with tight centres: Thm 1 for sufficiency, Cor 1.1 and 7.1-Nec(2) for necessity.
2. **Tracking beyond D_R.**
   - *Polynomial gates:* every program tracks iff every tree has log(1+M_T) = o(log ν), wherever each tree's ν_T is a
     fixed power of ν (Thm 1′, (2′)(a), Thms 2/2b/2c).
   - *Borel gates:* the boundary is set by rare positive pivots made visible by scale-invariant gates and tests. It lies
     between M_T² ≳ 2q*·log^{(j)}E_j (failure, Thm 4) and Λ ≤ (log^{(K)}ν)^b (tracking, Cor (ii)). It sits on
     iterated-log scales, not on ν^{o(1)}.
   - *Refuted:* the prompt's conjecture, Conjecture 2.3 (n_{o_k}), 2.3′ (Borel, ν_T), and the Borel part of 2.3″.
3. **Feedback.**
   - D_R is necessary (A19) but not sufficient for the Borel feedback class (CE 7.6, A20).
   - D_R is sufficient for θ-smooth feedback with exact zero-pivot reconstruction (Thm 3).
   - A necessary edge inside D_R needs (F0), (F1), (F2) or (Z)/(F3′) to fail (Cor 4.2).
   - A row channel makes an edge necessary (Prop 4).
4. **Reuse.** The population half holds (Lemma 2*, Cor 2*(1),(2)).

**What remains open.**
- The reuse empirical half (block-joint hat kernels with empirical Grams), and the zero-pivot re-rooting question
  (Cor 2*(3)).
- Polynomial gates: sufficiency with the local normaliser ν_T (class-local floors), and necessity for trees with
  unbounded inner subtrees.
- Borel: matching the iterated-log bounds (Conjecture 2.3‴).
- PL gates with PL tests: rare PL pivots break leverage.
- Information patterns: the iff of Conjecture 4.3.
- A17's invariant for general reuse.
- Unchanged givens caveat: Theorem 2's Δ → 0 uses A15, which still needs its block ⇒ tree fix.

### Final safe to formalise (priority order)

1. **Lemma 1:** `refocusing_path_sum`, `Usage.Simple`, `Fintype (Derivation …)`.
2. **Chain-program converses**, next to Necessity.lean (`chainMean`, `refocusing_wick`, a signed `PosPoly.fourth`):
   Lemma 2c, Thm 2b, then Thms 2 and 2c (with A15's fix).
3. **Theorem 4**, margin form. It uses only Gaussian row tails, the existing product inequality
   (`gaussian_product_ineq_R_le_2I`) and Binomial Chernoff.
4. **Lemma 2(2′)(a),(b)**: population pivot floors. These are pure Gaussian integration.
5. **Lemma 3**, after Lemma II.2(2) and the rank-1 Mehler bound.
6. **Lemma 2, then Theorem 1** (`vardim_dyck_moment_free_rate`). Then **Theorem 1′**, stated with the explicit
   ν^{-κ}(Λ/π)^c error.
7. **Proposition 4**, then **Theorem 3**.
8. **Lemma 2* and Cor 2*(1),(2)** (row form).
- **Not:** Conjectures 2.3″ and 2.3‴, Theorem 1 with reuse, Cor 2*(3), the PL iff.

---

## Round 5 (2026-12-13): the revised P479-opus.md (round-5 changelog)

1. **Theorem 1′, explicit bound: ACCEPT WITH ONE FIX.** The order "c fixed by the program, then (Λ/π)^c = ν^{o(1)}
   absorbed" is right. But the sentence "when J₀ > √ν/2 the statement is vacuous" is unjustified. The probability bound
   K ν^{-s} must still hold at a large threshold, and that needs moments of Ave f polynomial in ν. With transposes the
   row moments grow like N^{b₀} (Thm 7.1(3)), and N is unbounded relative to ν. Fix: state the explicit bound on profiles
   with J₀ ≤ √ν/2, i.e. (Λ/π)^{c₀} ≤ ν^{1/2}/C. That suffices for the ν^{o(1)} corollary.
2. **Lemma A15-fix: ACCEPT.** I checked (★):
   - empty concatenation: a leaf, v_a ∈ in(v_{a+1});
   - last block [α, c]: (★) on [α+1, c−1] followed by c gives T₁ for v_α ∈ supp_h(v_c), with v_α ∈ O(v_c), hence
     v_α ∈ S̃^⊥_{v_c};
   - (★) on [a+1, α−1] followed by α gives T₂;
   - the branch rule node(v_c, v_α, T₁, T₂) holds, with Nodes = the right elements;
   - the root pair closes the tree.

   No step uses simplicity: S̃^⊥ = O ∩ supp_h and the Lean `Derivation.node` (requiring `U.Opp t s`) are reuse-general.
   Theorem 2's Δ → 0 now rests on a complete refereed chain.
3. **Lemma 0*: ACCEPT.** I re-derived Lemma 0 with reuse from the two-sided conditioning V X_F = A, UᵀV = B:
   - The conditional mean of V x_s^⊥ is U(UᵀU)^{-1}B x_s^⊥ (because X_Fᵀx_s^⊥ = 0).
   - The noise is (I−P_U)V′x_s^⊥.
   - The middle term equals γ_s Σ (D̂^{-1}b̂)_r x_r with b̂_r = Ave(g^r x_s^⊥).

   Then the three parts:
   - **(c)** Ż_n^r involves only inputs of same-orientation uses before r < s, which are empirically orthogonal to x_s^⊥.
     So b̂_r = Ave(ĥ^r x_s^⊥) exactly.
   - **(b)** For a < r < s, r's fresh part is projected off span{x_{a′} : a′ < r} ∋ x_a. So
     v_r = Σ_{r″<r} ĉ_{r,r″} v_{r″}. The padded solution w satisfies the same recursion, because
     ⟨u_r, y⟩ = ⟨Π_{<r}u_r, y⟩ for y ∈ span{u_{<r}}. So D̂w = v. This is exact, and interleaving is included.
   - **(a)** Follows from (c) with γ_a = γ_s.

   This removes the round-1 mixing at finite width.
4. **Zero-pivot semantic claim: ACCEPT (qualitative).**
   - κ_u = Σc_a κ_a follows from linearity plus the population causality E[Y_r X_a] = 0 for a < r. So Ż^u = Σc Ż^a
     pointwise, and Z^u = Σc Z^a.
   - Induction in time gives three facts:
     - a Cameron–Martin shift of Ẑ^r moves only z_r;
     - it moves zero-pivot rows only through the hat channel (re-rooting, a G9 tree (k, u) with u ∈ O(k));
     - it moves other rows only through Stein links with κ ≠ 0, which are syntactic by induction.
   - So E[Y_r X_u] = 0 when no G9 path exists. True influence follows G9 supports. The quantitative bound is the open part.

**The two missing estimates.**
- **(i) Finite-width Cameron–Martin coupling** of the source block's projected fresh parts to N(0, D̂ ⊗ I). Correctly
  identified, and plausible: the projections have rank ≤ K, with leverage O(1/n_o) per row, so the effect on averages is
  O(n_o^{-1/2}) ≤ ερ_o. The real difficulty, which should be stated, is **adaptivity**: the projections P_{U<s} depend on
  opposite inputs computed from earlier block hats. So the joint law is only sequentially Gaussian, and the coupling must
  be built step by step.
- **(ii) Two-channel shift lemma: correctly identified, but false as stated.**
  - Counterexample: G(y, ζ₁, ζ₂) = 1{ζ₁ − ζ₂/c ≥ θ}. It satisfies the invariant: oscillation ≤ 1 in each channel, and
    zero hat-derivative of row differences. But ζ₁ − ζ₂/c = α − β/c + Δ₁ − Δ₂/c is y-free.
  - Choosing α − β/c = θ − Δ₁/2 makes the integrated difference 1 for every Δ₁ > 0, against a claimed bound C|Δ₁|.
  - The needed version must use the structure: in the program, z_u − c z_a is a combination of the other block-mates'
    rows, whose unshifted hats supply the smoothing. This is the author's own "holds when smoothed by an unshifted hat"
    case. State that restricted lemma as the target.

### Round-5 verdict table

| Claim | Verdict |
|---|---|
| Thm 1′ explicit bound | ACCEPT WITH FIX (restrict to J₀ ≤ √ν/2; drop "vacuous") |
| Lemma A15-fix (any reuse) | ACCEPT |
| Lemma 0* (a)–(c) | ACCEPT |
| Zero-pivot semantic claim | ACCEPT (qualitative; the quantitative bound is open) |
| Missing estimate (i), CM coupling | correctly identified, plausible; adaptivity is the crux |
| Missing estimate (ii), two-channel shift | correctly identified as the gap; the general statement is false (explicit G). The target must be the structured version |
| Reuse empirical half; Cor 2*(3) | OPEN |

### Changes to the safe-to-formalise list

- **Add, next to Lemma 1 (priority 1):** Lemma A15-fix on `Derivation`/`Refocusing`. It is pure combinatorics and
  reuse-general.
- **Add (after Lemma 0, before Lemma 3):** Lemma 0*. It is an exact finite-width linear-algebra identity, extending
  `resampleGen_law` and the Gram/projection lemmas.
- **Theorem 1′:** state the explicit bound only on {J₀ ≤ √ν/2}.
- Everything else is unchanged. Still not to formalise: the reuse empirical half, Cor 2*(3), the two-channel lemma (until
  restated), Conjectures 2.3″ and 2.3‴, the PL iff.

---

## Round 6 (2026-12-13): Theorem 1R (arbitrary reuse) and supporting lemmas

**Round-5 fix.** Theorem 1′ is now restricted to J₀ ≤ √ν/2: applied.

**Lemma 0\*\*: ACCEPT WITH ONE CORRECTION.**
- ĥ = L̂ε̂, by iterating Lemma 0*(a).
- Ŷ = D̂⁻¹L̂ε̂ = L̂^{-T}ε̂.
- The Stein term is γ_k Σ_s Ave(ε̂_s x_k)(L̂⁻¹x)_s.
- The leading block of a lower-triangular inverse is the inverse of the leading block. So
  Ŷ_t = Ŷ_t^{<k} + (L̂⁻¹)_{kt} ε̂_k, which is useful.
- Correction: (L̂⁻¹)_{st} depends on the Gram of all members **≤ s** (Cholesky entries use earlier indices too), not
  only members t..s. It is still F_{s−1}-measurable, which is all that is used.

**Hybrid law: ACCEPT WITH FIXES.**
- At a B° step s, Cholesky prefixes give the hybrid (c, q) equal to the empirical (ĉ, q̂). This holds exactly, despite
  adaptivity.
- The future-dependent parameters (the later D̂ entries and the (L̂⁻¹)_{st} for s > current step) are handled by families
  uniform over a ball. Lemma 3 gives sup over parameters, so this is legitimate.
- Rank-≤K projections cost O(n_o^{-1}), and λ_min(D̂) ≥ λ₀/2 holds w.h.p. by Cor 2*(2) and (A).
- Fix: μ^{(D̂)} freezes only the hat covariance. **The B° members' own Yang terms κ̂_s are not frozen.** In interleaved
  programs (A fwd, A bwd, A fwd) a B° member has earlier opposite uses, so "no Coef term at B° steps" is false. The
  κ̂_s − κ_s error must enter the recombined Coef terms. It can, since that parameter error is common to all source
  terms, but the text must say so.

**Lemma 2\*Σ: ACCEPT.**
- ∂_Σ E_Σ[F] = ½E[(Σ⁻¹ẐẐᵀΣ⁻¹ − Σ⁻¹)F] is correct, and Ψ does not depend on Σ (κ is frozen at the population).
- The H₂ weight acts on unshifted hats, which the invariant 𝒢 allows.
- κ-derivatives are row shifts that the shift lemma smooths.

**Rerun induction: PROOF INCOMPLETE as written (plausible).**
- The one-pass telescoping "as one sum" is the right architecture. But at each B° step k the reduced object is mixed:
  Ave(Ŷ^{<k}_t K_G) + (L̂⁻¹)_{kt} Ave(K′_G).
- K′_G (the Stein derivative in ε̂_k) contains the **hat** channel, which is O(B), not weighted. Also (L̂⁻¹)_{kt} = O(ĉ),
  a c-link.
- Splitting this object with (R^R) for the first term and (A) for the second gives an **absolute** error ε|λ|B, so
  relativity is lost exactly at the c-links.
- Relativity survives only if the combined object is kept throughout. That needs two things:
  1. a generalized claim (R^R) for families Σ_s λ_s y_s F_s + F₀ (partially integrated dual brackets), with scale given
     by the combination's dual oscillation;
  2. a finite-width pointwise version of Lemma 2*'s invariant showing that the combination is pointwise O(S°).
- The text states (R^R) only for complete brackets. Until both pieces are written, Theorem 1R is a credible sketch, not a
  proof.

**Lemma S (pivot version): ACCEPT.**
- Subtracting the reference with the moved channels frozen makes the hat-Lipschitz term a hat-derivative of a row
  difference in the moved channels. So it is weighted.
- Directions with Σc·d = 0 leave ζ_u fixed.
- Consequence (j* unread ⇒ sharp, zero pivots covered): plausible but unwritten. The needed argument: z_{j*} enters no gate
  and no Stein term, so integration of y_{j*} can be postponed and done jointly with the latest relation member. Write it.

**Breaking attempts.**
1. *Interleaved reuse inside D_R with unbounded γ.* I ran Example Y with A reused forward: A fwd, B bwd, B fwd, A bwd,
   A fwd. Its trees are M_{(4,1)} ≡ 1 and γ₅, γ₃ → 0, with a c-link ĉ_{5,1} = Ave φ₅(g⁴). Gates are sign/indicators. The
   tests include g¹·g⁵ and g¹·sign(g⁵), which see the c-link. With 100 seeds:
   - at ν = 20, sd(Ave g¹g⁵) = 0.23, 0.20, 0.22 for N = 1000, 4000, 8000 (γ₄ = 7…20);
   - at ν = 80, sd ≈ 0.10;
   - means are stable.

   This is ν^{-1/2}-scaling with no γ-dependence, consistent with Theorem 1R. I found no failure.
2. *Nearly degenerate Grams.* These are covered asymptotically: population λ_min ≥ λ₀ by compactness, so the empirical
   Gram concentrates. At finite ν a rare-relation event (e.g. x₅ ≡ −x₁ on all rows) has probability (1−p)^ν, which is
   negligible only for fixed p. Under Theorem 1′'s quantitative form, π must include λ_min(Σ_B), and the rare-pivot
   mechanism of round 2 applies to near-relations exactly as to near-zero pivots.
3. *Scope warning.* "No non-trivial zero pivots" excludes the standard two-step SGD program. Reusing the same input x in
   both forward passes gives the exact relation X₅ = X₁, and the first forward output is read by gates, so Lemma S's
   escape does not apply. Theorem 1R therefore does not yet cover realistic multi-step training with a fixed input.

### Round-6 verdict table

| Claim | Verdict |
|---|---|
| Lemma 0** | ACCEPT (measurability description corrected) |
| Hybrid-law comparison | ACCEPT WITH FIX (the B° members' κ̂_s errors must be recombined) |
| Lemma 2*Σ | ACCEPT |
| Rerun §1.5 induction | INCOMPLETE: needs (R^R) for combined/partially integrated dual families plus a pointwise finite-width dual invariant |
| Lemma S (pivot version) | ACCEPT; the unread-j* consequence is plausible but unwritten |
| **Theorem 1R** | **NOT YET PROVED** (credible sketch; numerics consistent). Scope excludes exact input relations, hence standard multi-step SGD |
| Estimate (i) "resolved" | Replaced by exact kernel matching: correct idea, rests on the incomplete induction |

### Updated safe to formalise

- **Add:**
  - Lemma 0**, with Lemma 0* (exact finite-width linear algebra);
  - Lemma 2*Σ, with Lemma 2* (priority 8);
  - Lemma S, the shift lemma (with Lemma 2*).
- **Not yet:** Theorem 1R (write the generalized induction claim first), Cor 2*(3), the unread-j* extension.
- **Rest unchanged:**
  1. Lemma 1 and the A15 fix;
  2. the chain converses (Lemma 2c, Theorems 2b, 2, 2c);
  3. Theorem 4;
  4. Lemma 2(2′);
  5. Lemma 3 (after II.2(2) and Mehler);
  6. Lemma 2, then Theorem 1, then Theorem 1′ (on J₀ ≤ √ν/2);
  7. Proposition 4, then Theorem 3;
  8. Lemma 2*, Cor 2*(1),(2), Lemma 0*, Lemma 0**.

---

## Round 7 (2026-12-13): the closed induction for Theorem 1R, Corollary S, Lemma Z

1. **Hybrid-law fix and Lemma 0\*\* correction: applied.** The B° members' own κ̂_j errors now enter Coef_j as a
   parameter error common to every source term. (L̂⁻¹)_{st} depends on the Gram of members ≤ s, and is
   F_{s−1}-measurable.

2. **Closed induction: ACCEPT WITH FIXES. It does replace the pointwise invariant.**
   - *Construction.* The combined objects are Φ_j = Ave(Ŷ^{≤j}_t F_j + F⁰_j), with F⁰ accumulating λ_j𝒦_jF_j at B° steps.
     They are exactly the partially integrated brackets, because Ŷ_t = Ŷ^{≤j}_t + Σ_{s>j} λ_s ε̂_s.
   - *Population constancy.* In the hybrid law, λ_s depends only on the frozen D̂ (a constant), and ε_s is a fresh
     standard innovation. The tower property gives E[ε_s G | ≤ j] = 𝒦_s(…) for s > j. Correct.
   - *One step.* Φ_j − Φ_{j−1} = Fluct_j + Coef_j, where Fluct is centred at the **empirical** kernel and Coef is the
     empirical-minus-hybrid kernel applied to the whole combined integrand.
     - Fluct_j: conditionally on F_{j−1}, a function of one projected Gaussian row. Lemma 3 at η = ½ερ_o gives the
       absolute floor at the averaging class's CLT scale. The O(B) hat channel and λ_j = O(ĉ) enter only Lemma 3's
       constants (envelope moments), never the floor. Checked.
     - Coef_j: (parameter error) × Ave(∂_λ of the whole stage-(j−1) object). By constancy at the perturbed hybrid law, its
       population value is ∂_λE^{(λ)}[Y_tG]. Lemma 2*Σ makes that relatively small, ≤ C·S°_t(w). Products with
       ε-errors, or with ε(M̄ + ρ)-errors for κ̂, are relative. The empirical accuracy of the derived object comes from
       the claim at stage j−1.

     This is the mechanism I asked for. No piece is ever split, so the c-link's O(1) parts appear only inside objects
     whose population values are complete dual influences.
   - *Fixes (statement-level, not gaps):*
     (a) State (R^R_gen) for the exact class of objects that arise: pairs (F, F⁰) at stage j obtained from G by hybrid
         reductions and **finitely many** kernel-parameter derivatives. The scale must be S°_t(w) of the generating G.
         "Every family, every stage" is underspecified, because derived objects are not reductions of some G′.
     (b) Lemma 2*Σ is proved for first parameter derivatives. The recursion needs derivatives of order up to the stage
         depth. Add one line: the same Cameron–Martin argument with products of Hermite-2 (and Stein-shift) weights on
         unshifted hats works, since 𝒢(w) allows polynomial hat weights.
   - *Hybrid-to-population:* C|D̂ − Σ_{B°}|S° ≤ CεS°. Correct.

3. **Corollary S (condition (U)): ACCEPT.**
   - Unread members (no gate, Stein or test reads) enter rows only through zero-pivot rows, and later kernel means only
     smoothly.
   - So they can be marginalised jointly at the stage of the relation. The other hats' causal kernels are recomputed
     from the marginal, which is still Gaussian.
   - Full row rank plus λ_min > 0 give a nondegenerate p-dim Gaussian. That smooths the Borel dependence on (z_{u_i}),
     with derivatives ≤ C w_u/√λ_min.
   - Remaining perturbations travel only along the syntactic Yang links κ_{u,r} (round 5). Correct.
   - Scope note: (U) needs unread retained members, which are rare in practice.

4. **Lemma Z: ACCEPT.**
   - A structural pivot (φ_u = Σcφ_a syntactically, same reads) gives g^u = Σc g^a exactly at every width.
   - Deleting u and substituting gives an identical execution.
   - Every 𝒫′-tree maps to a 𝒫-tree with the same monomial: replace each replaced read of a, as a leaf, branch node or
     root, by u. This is valid because supp_h(a) = supp_h(u) (same reads) and S̃^⊥_a ⊂ S̃^⊥_u (O(a) ⊂ O(u)); T₁ stays the
     same derivation; a and u carry the same edge. So D_R(𝒫) ⊂ D_R(𝒫′).
   - Two-step SGD with a fixed input is structural, so it is covered.

5. **Quantitative π** = min(q_min, D_min, min_B λ_min(Σ_B)): correct and needed.

**Numerics.** I re-ran the five-step reuse program with an SGD-like reuse: A fwd on the fixed input, B bwd, B fwd, A bwd,
then A fwd on the input 1 + 0.3·φ₅(g⁴). This has a strong c-link, ĉ_{5,1} ≈ 1. With 100 seeds:
- at ν = 20 and N = 1000, 4000, 8000 (γ₄ = 7–20), sd(Ave g¹g⁵) = 0.071, 0.062, 0.064, with means 1.06, 1.03, 1.04;
- at ν = 80, sd = 0.057, 0.042, 0.038 for N = 1000, 4000, 8000 (γ₄ = 3.5–10);
- sd(Ave g¹·sign g⁵) = 0.02, 0.01, 0.008 at ν = 20, so it shrinks as N grows, with no γ-growth.

This is consistent with Theorem 1R, and I found no failure.

### Round-7 verdict table

| Claim | Verdict |
|---|---|
| Hybrid fix; Lemma 0** correction | applied |
| Closed induction (R^R_gen), population constancy | ACCEPT WITH FIXES (state the object class; higher-order Lemma 2*Σ) |
| **Theorem 1R** (reuse; structural and (U) zero pivots) | **ACCEPT WITH FIXES** (the two statement-level fixes above) |
| Corollary S | ACCEPT |
| Lemma Z | ACCEPT |
| Quantitative π with λ_min(Σ_B) | ACCEPT |

## Final consolidated status of P479 (after round 7)

**Settled (moment-free, Borel gates and tests).**
- **Uniform region with tight centres.** ∪_R D_R is exactly this region:
  - for simple graphs (Theorem 1, Cor 1.1);
  - for **arbitrary reuse** (Theorem 1R), including two-step SGD with a fixed input (Lemma Z) and condition-(U) zero
    pivots.
  - Quantitatively, tracking holds whenever Λ, 1/π = ν^{o(1)} (Theorem 1′).
- **Beyond D_R.**
  - Polynomial gates: iff log(1+M_T) = o(log ν), where ν_T = ν^{Θ(1)}.
  - Borel gates: the boundary is bracketed by iterated logarithms (Theorem 4 against Cor (ii)).
  - All proposed normalisers (ν, n_{o_k}, ν_T for Borel gates) are refuted.
- **Feedback.** D_R is necessary but not sufficient for the Borel feedback class. It is sufficient for θ-smooth feedback
  (Theorem 3). Row channels make edges necessary (Prop 4), and Cor 4.2 gives the dichotomy.

**Open.**
- Non-structural zero pivots failing (U).
- Polynomial gates: sufficiency with the local ν_T, and necessity with unbounded inner subtrees.
- Borel: matching the iterated-log bounds.
- PL gates with PL tests.
- Conjecture 4.3; A17 in general.

### Final safe to formalise (priority order)

1. **Lemma 1, the A15 fix, Lemma Z.** These are combinatorics on `Derivation`/`Refocusing`.
2. **Chain converses:** Lemma 2c, Theorems 2b, 2, 2c (signed `PosPoly.fourth`).
3. **Theorem 4**, margin form.
4. **Lemma 2(2′).**
5. **Lemma 3** (after II.2(2) and Mehler/Gebelein).
6. **Lemma 2, then Theorem 1, then Theorem 1′** (on J₀ ≤ √ν/2).
7. **Lemma 0*, Lemma 0**, Lemma 2*, Lemma 2*Σ** (with higher derivatives), **Lemma S, Corollary S, Cor 2*(1),(2).**
8. **Theorem 1R**, after fixes (a) and (b).
9. **Proposition 4, then Theorem 3.**
- **Not:** Conjectures 2.3″ and 2.3‴, the PL iff, zero pivots failing (U).

---

## Round 8 (2026-12-13): the two round-7 fixes

- **(a) Class 𝒪(G): applied correctly.**
  - It is the smallest class containing (J; G, 0) and closed under hybrid reduction and kernel-parameter derivatives.
  - Each pair's population value is ∂^αE^{(λ′)}_hyb[Y_tG], by constancy.
  - Accuracy is measured at the generating scale S°_t(w).
  - Termination: each Coef step takes one derivative and lowers the stage, so there are at most K derivatives and the
    recursion is finite.
  - Lemma 3 is uniform over λ′ in a compact ball, and the kernels are Gaussian-smooth.
- **(b) Higher-order Lemma 2*Σ: applied correctly.**
  - Σ-derivatives insert products of H₂ weights on unshifted hats.
  - (c, q)-derivatives insert Hermite weights in the unshifted standardized innovation.
  - Each κ_{u,r}-derivative is a row shift in the u-channel, made smooth by u's kernel (a Hermite-1 weight; repeated
    shifts give higher Hermite weights). The factor X_r adds only syntactic links.
  - All of these stay in 𝒢(w), so the bound C_α B Σ w_v W° follows. C_α depends on α, which is harmless since α is
    bounded by K.

**Verdict: Theorem 1R is ACCEPTED** (arbitrary reuse, structural and condition-(U) zero pivots, quantitative form with π
including λ_min(Σ_B)). What remains open is unchanged: non-structural zero pivots failing (U). Theorem 1R moves into the
"safe to formalise" list at priority 8 without conditions.
