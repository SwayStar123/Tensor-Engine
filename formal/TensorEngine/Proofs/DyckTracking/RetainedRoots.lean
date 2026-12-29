/- Recover the unique retained Yang coefficients from a solution on all opposite uses.
   The change of coordinates only involves exact input relations, fixed across profiles. -/
import TensorEngine.Proofs.DyckTracking.RootBounds
import TensorEngine.Proofs.DyckTracking.Uniform

open MeasureTheory ProbabilityTheory Finset Real
open scoped Matrix

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} (U : Usage C M 0) (n : PosProfile C)

local notation "op" => oppClass U.skeleton.mat U.skeleton.tr
local notation "cl" => cls U.skeleton.mat U.skeleton.tr

abbrev basisAt (k : ℕ) := U.skeleton.keep (moving U n) k (op k)
abbrev gramAt (k : ℕ) := popGram (moving U n).σ (frz U n) (lawAt U n k)

/-- The coefficient γκ in the retained basis. The right-hand side is evaluated on the
horizon-K population row; no inverse on the full hat space occurs. -/
def retainedLink (K k : ℕ) : ℕ → ℝ :=
  solveMat (gramAt U n k) (basisAt U n k)
    (fun t => U.edgeRatio k n * ∫ ξ, hatAt U n K t ξ * xAt U n K k ξ ∂stdPi K)

variable {U n}

omit [Fintype C] [Nonempty C] in
lemma basis_subset : basisAt U n k ⊆ U.partners k := fun _ ht =>
  U.mem_partners.mpr ⟨(mem_retained_iff.mp ht).1, (mem_retained_iff.mp ht).2.1⟩

section Rigidity

variable (h : FreeReusable U K)
include h

lemma gramAt_eq (hk : k < K) {t r : ℕ} (ht : t < k) (hr : r < k) :
    gramAt U n k t r = ∫ ξ, xAt U n K t ξ * xAt U n K r ξ ∂stdPi K := by
  have he := popGram_eq_integral (mat := U.skeleton.mat) (tr := U.skeleton.tr) (σ := (moving U n).σ)
    (θ := (moving U n).γ) (measurable_clippedFrozen (p := moving U n) h.borel) hk.le ht.le hr.le
  rw [xRow_clip le_rfl (ht.trans hk), xRow_clip le_rfl (hr.trans hk)] at he
  rw [← he, ← pop_law_of_frozen U.skeleton (moving U n) _ (fun j hj => clippedFrozen_before (hj.trans hk))]
  simp only [gramAt, popGram, inp_clippedFrozen_eq (ht.trans hk), inp_clippedFrozen_eq (hr.trans hk)]

/-- The retained indices and exact regressions are invariant across profiles, even
with arbitrary earlier zero pivots. -/
lemma rigid_step (hk : k < K) (m n : PosProfile C) :
    lawAt U n k ≪ lawAt U m k ∧
    (∀ w, U.skeleton.keep (moving U m) k w = U.skeleton.keep (moving U n) k w) ∧
    (pivot U m k = 0 ↔ pivot U n k = 0) ∧
    (pivot U m k = 0 → U.skeleton.coef (moving U m) k = U.skeleton.coef (moving U n) k) := by
  let f := clippedFrozen U.skeleton (moving U m) K
  have hf (p : PosProfile C) (a : ℕ) (ha : a < K) : f a = frz U p a := by
    rw [show f a = frz U m a from clippedFrozen_before ha]
    funext u
    exact congrArg (gate U a u) (Subsingleton.elim _ _)
  have he (p : PosProfile C) : lawAt U p k =
      limLaw U.skeleton.mat U.skeleton.tr (moving U p).σ f (moving U p).γ k :=
    pop_law_of_frozen U.skeleton _ _ fun a ha => hf p a (ha.trans hk)
  have hi (p : PosProfile C) : inp (moving U p).σ f k = inpAt U p k := by
    funext a u
    by_cases ha : a ≤ k
    · simp [inpAt, inp, ha, hf p a (ha.trans_lt hk)]
    · simp [inpAt, inp, ha]
  obtain ⟨hl, hr, hq, hc, -⟩ := vardim_null_ratio_invariance (mat := U.skeleton.mat) (tr := U.skeleton.tr)
    (σ := fun _ => 1) (τ := fun _ => 1) (γ := (moving U m).γ) (δ := (moving U n).γ)
    (measurable_clippedFrozen h.borel) (polynomial_clippedFrozen (h.growth m))
    (fun _ => one_ne_zero) (fun _ => one_ne_zero) k
  let ν p := limLaw U.skeleton.mat U.skeleton.tr (moving U p).σ f (moving U p).γ k
  have hg (p) : popGram (moving U p).σ f (ν p) = gramAt U p k := by
    funext a b
    unfold ν
    rw [← he p]
    simp only [popGram, hi p]
  have hh (p) (w) : retained U.skeleton.mat U.skeleton.tr (moving U p).σ f (ν p) w =
      U.skeleton.keep (moving U p) k w := by
    simp only [retained, hg]
    rfl
  have hb (p) : cStar U.skeleton.mat U.skeleton.tr (moving U p).σ f (ν p) = U.skeleton.coef (moving U p) k := by
    rw [cStar, hh]
    rw [hg]
    rfl
  have hv (p) : qStar U.skeleton.mat U.skeleton.tr (moving U p).σ f (ν p) = pivot U p k := by
    unfold qStar
    simp only [resStar, hi p, hh p, hb p]
    unfold ν
    rw [← he]
    rfl
  refine ⟨?_,fun w => (hh m w).symm.trans ((hr w).trans (hh n w)),?_,fun h0 => ?_⟩
  · rw [he n,he m]
    exact hl.2
  · rw [← hv m, ← hv n]
    exact hq
  · exact (hb m).symm.trans ((hc ((hv m).trans h0)).trans (hb n))

/-- Fixed coordinates of a possibly discarded input on an opposite basis. -/
private lemma reconstruction (hk : k < K) {r : ℕ} (hr : r ∈ U.partners k) :
    ∃ c : ℕ → ℝ, ∀ n : PosProfile C, ∀ i, gramAt U n k i r =
      ∑ j ∈ basisAt U n k, gramAt U n k i j * c j := by
  let m : PosProfile C := ⟨fun _ => 1, fun _ => Nat.one_pos⟩
  let S := basisAt U m k
  obtain ⟨hrk, hro⟩ := U.mem_partners.mp hr
  have hL := population_inp_memLp h.borel (h.growth m) hk
  by_cases hrS : r ∈ S
  · refine ⟨fun j => if j = r then 1 else 0, fun n i => ?_⟩
    have hrn : r ∈ basisAt U n k := by
      rw [basisAt, ← (rigid_step h hk m n).2.1 (op k)]
      exact hrS
    simp [mul_ite, hrn]
  have hz : cholRec cl (gramAt U m k) r r = 0 := by
    by_contra hn
    exact hrS (mem_retained_iff.mpr ⟨hrk, hro, hn⟩)
  let J := S.filter (· < r)
  let c := solveMat (gramAt U m k) J (fun i => gramAt U m k i r)
  have he : ∀ᵐ u ∂lawAt U m k, inpAt U m k r u = ∑ j ∈ J, c j * inpAt U m k j u := by
    have := inp_ae_eq_of_pivot_zero hL hrk hz
    rw [hro] at this
    exact this
  refine ⟨c, fun n i => ?_⟩
  obtain ⟨hac, hs, -⟩ := rigid_step h hk m n
  have hS : basisAt U m k = basisAt U n k := hs _
  have hf : frz U m = frz U n := funext fun a => funext fun u =>
    congrArg (gate U a u) (Subsingleton.elim _ _)
  have hn : ∀ᵐ u ∂lawAt U n k, inpAt U n k r u = ∑ j ∈ J, c j * inpAt U n k j u := by
    have := hac.ae_le he
    unfold inpAt at *
    rw [hf] at this
    exact this
  rw [← hS, ← sum_subset (show J ⊆ S from filter_subset _ _)
    (f := fun j => gramAt U n k i j * c j) (fun j _ hj => by rw [show c j = 0 from solveMat_of_not_mem hj, mul_zero])]
  have hX := population_inp_memLp h.borel (h.growth n) hk
  simp only [gramAt, popGram, ← integral_mul_const]
  rw [← integral_finsetSum (f := fun j u => inpAt U n k i u * inpAt U n k j u * c j) J
    (μ := lawAt U n k) (fun j _ => ((hX i).integrable_mul (hX j)).mul_const _)]
  refine integral_congr_ae ?_
  filter_upwards [hn] with u hu
  unfold inpAt at *
  rw [hu, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/-- Identification of the retained coefficients by any solution of the full equations. -/
lemma Normal.reduce (hk : k < K) {b c : ℕ → ℝ} (hb : Normal U n K k b)
    (hc : ∀ i ∈ basisAt U n k, ∑ j ∈ basisAt U n k, gramAt U n k i j * c j =
      ∑ r ∈ U.partners k, b r * gramAt U n k i r) {t : ℕ} (ht : t ∈ basisAt U n k) :
    retainedLink U n K k t = c t := by
  let S := basisAt U n k
  let G := gramMat (gramAt U n k) S
  have hd : IsUnit G.det := isUnit_det_gramMat_retained (population_inp_memLp h.borel (h.growth n) hk) subset_rfl
  have he : G *ᵥ (fun j : S => c j) =
      fun i : S => U.edgeRatio k n * ∫ ξ, hatAt U n K i ξ * xAt U n K k ξ ∂stdPi K := by
    funext i
    change (∑ j : S, gramAt U n k i j * c j) = _
    have hi := basis_subset i.property
    rw [sum_coe_sort S (fun j => gramAt U n k i j * c j), hc _ i.property, ← hb _ hi]
    exact sum_congr rfl fun r hr => by rw [gramAt_eq h hk (U.mem_partners.mp hi).1 (U.mem_partners.mp hr).1]
  have hh := congrArg (G⁻¹ *ᵥ ·) he
  rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hd, Matrix.one_mulVec] at hh
  rw [retainedLink, solveMat, dite_eq_left ht]
  exact (congrFun hh ⟨t,ht⟩).symm

/-- The retained solution agrees with the dual-hat link whenever the earlier pivots are positive.
The step being fitted may itself have zero pivot. -/
theorem retainedLink_eq_yangLink (hk : k < K) (hp : ∀ j < k, 0 < pivot U n j) (t : Fin k) :
    retainedLink U n K k t = yangLink U n k t := by
  have hs : basisAt U n k = U.partners k := by
    ext j
    rw [basisAt, mem_keep_iff_positive h.borel (h.growth n) hk, U.mem_partners]
    exact ⟨fun hj => ⟨hj.1, hj.2.1⟩, fun hj => ⟨hj.1, hj.2, hp j hj.1⟩⟩
  let b := eg (yangLink U n k)
  have hb : Normal U n K k b := by
    intro i hi
    have ho := U.mem_partners.mp hi
    rw [← sum_partners]
    refine Eq.trans ?_ ((yangLink_step h le_rfl hk hp).2 ⟨⟨i,ho.1⟩,ho.2⟩)
    exact sum_congr rfl fun r _ => by rw [show b r.1 = yangLink U n k r.1 from GenX.eg_fin _ r.1.isLt]
  by_cases ht : t.val ∈ basisAt U n k
  · refine (hb.reduce h hk (c := b) ?_ ht).trans (GenX.eg_fin _ t.isLt)
    intro i _
    rw [hs]
    exact sum_congr rfl fun _ _ => mul_comm _ _
  · rw [retainedLink, solveMat_of_not_mem ht, yangLink, ite_eq_right]
    exact fun he => ht (hs.symm ▸ U.mem_partners.mpr ⟨t.isLt, he⟩)

/-- Re-rooting costs only a fixed change of basis, not a change of the tree system. -/
lemma reduce_bound (hk : k < K) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (n : PosProfile C) (b : ℕ → ℝ), Normal U n K k b →
      Normal U n K k (retainedLink U n K k) ∧ ∀ t, |retainedLink U n K k t| ≤ D * ∑ r ∈ U.partners k, |b r| := by
  choose! c hc using fun r hr => reconstruction h hk (r := r) hr
  let D := ∑ r ∈ U.partners k, ∑ j ∈ range k, |c r j|
  have hD : 0 ≤ D := sum_nonneg fun _ _ => sum_nonneg fun _ _ => abs_nonneg _
  refine ⟨D, hD, fun n b hb => ?_⟩
  let a := fun j => ∑ r ∈ U.partners k, b r * c r j
  have he (i) : ∑ j ∈ basisAt U n k, gramAt U n k i j * a j =
      ∑ r ∈ U.partners k, b r * gramAt U n k i r := by
    simp only [a, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun r hr => by
      rw [hc r hr n i, mul_sum]
      exact sum_congr rfl fun _ _ => by ring
  have he' := fun t ht => hb.reduce h hk (c := a) (fun i _ => he i) (t := t) ht
  constructor
  · intro i hi
    have hg (j) (hj : j ∈ U.partners k) := gramAt_eq (n := n) h hk (U.mem_partners.mp hi).1
      (U.mem_partners.mp hj).1
    rw [← hb i hi, ← sum_subset (basis_subset (U := U) (k := k) (n := n))
      (f := fun j => retainedLink U n K k j * ∫ ξ, xAt U n K i ξ * xAt U n K j ξ ∂stdPi K)
      (fun j _ hj => by rw [retainedLink, solveMat_of_not_mem hj, zero_mul])]
    refine Eq.trans ?_ ((he i).trans (sum_congr rfl fun j hj => by rw [hg j hj]))
    exact sum_congr rfl fun j hj => by rw [he' j hj, hg j (basis_subset hj), mul_comm]
  intro t
  by_cases ht : t ∈ basisAt U n k
  swap
  · rw [retainedLink, solveMat_of_not_mem ht, abs_zero]
    exact mul_nonneg hD (sum_nonneg fun _ _ => abs_nonneg _)
  rw [he' t ht, mul_sum]
  · refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun r hr => ?_)
    have ht' := (mem_retained_iff.mp ht).1
    have hle : |c r t| ≤ D := (single_le_sum (f := fun j => |c r j|) (fun _ _ => abs_nonneg _)
      (mem_range.mpr ht')).trans (single_le_sum (f := fun i => ∑ j ∈ range k, |c i j|)
      (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _) hr)
    rw [abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_right hle (abs_nonneg _)

end Rigidity

/-- Reduce a region-wide family of pairwise solutions to the retained basis. -/
lemma retained_region (h : FreeReusable U K) (R : ℝ)
    (solutions : ∀ k < K, ∃ A : ℝ, 0 ≤ A ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ),
      ∃ b, Normal U n K k b ∧ ∀ r ∈ U.partners k, |b r| ≤ A * U.refocusSum n k r) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ), ∀ k < K,
      Normal U n K k (retainedLink U n K k) ∧
        ∀ t, |retainedLink U n K k t| ≤ B * ∑ r ∈ U.partners k, U.refocusSum n k r := by
  have hp (k) (hk : k < K) : ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ),
      Normal U n K k (retainedLink U n K k) ∧
        ∀ t, |retainedLink U n K k t| ≤ B * ∑ r ∈ U.partners k, U.refocusSum n k r := by
    obtain ⟨A,hA,ha⟩ := solutions k hk
    obtain ⟨D,hd,he⟩ := reduce_bound h hk
    refine ⟨D * A, mul_nonneg hd hA, fun n hn => ?_⟩
    obtain ⟨b,hb,hbo⟩ := ha n hn
    obtain ⟨heq,hle⟩ := he n b hb
    refine ⟨heq,fun t => (hle t).trans ?_⟩
    rw [mul_assoc,mul_sum (U.partners k) _ A]
    exact mul_le_mul_of_nonneg_left (sum_le_sum hbo) hd
  choose! B hb hB using hp
  refine ⟨∑ k ∈ range K, B k, sum_nonneg fun k hk => hb k (mem_range.mp hk), fun n hn k hk =>
    ⟨(hB k hk n hn).1, fun t => ?_⟩⟩
  exact ((hB k hk n hn).2 t).trans (mul_le_mul_of_nonneg_right
    (single_le_sum (f := B) (fun j hj => hb j (mem_range.mp hj)) (mem_range.mpr hk))
    (sum_nonneg fun _ _ => refocus_nonneg U _ _ _))

/-- Arbitrary zero pivots under reuse. Every retained Yang coefficient is controlled by the
sum over all original roots, uniformly on the region. -/
theorem reuse_zero_region (h : FreeReusable U K) (hl : ∀ j < K, PolyLip (gate₀ U j)) (R : ℝ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ), ∀ k < K,
      Normal U n K k (retainedLink U n K k) ∧
        ∀ t, |retainedLink U n K k t| ≤ B * ∑ r ∈ U.partners k, U.refocusSum n k r := by
  let Λ := 1 + ∑ j ∈ range K, ∑ t ∈ range j, Fintype.card (Refocusing U j t) * max R 0
  refine retained_region h R fun k hk => ?_
  obtain ⟨A, p, hA, ha⟩ := tree_bounds h hl k hk
  have hΛ : 0 ≤ Λ := by
    unfold Λ
    positivity
  refine ⟨A * Λ ^ p, by positivity, fun n hn => ?_⟩
  obtain ⟨b, hb, hbo⟩ := ha n
  refine ⟨b, hb, fun r hr => (hbo r hr).trans ?_⟩
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (zero_le_one.trans one_le_refocusMass)
      (refocusMass_region (U := U) (K := K) (R := R) ⟨n,hn⟩ le_rfl) p) hA) (refocus_nonneg U n k r)

end TensorEngine.DyckTracking.AllRoots
