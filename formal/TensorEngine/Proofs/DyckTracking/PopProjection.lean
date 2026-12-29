/- A common triangular reconstruction for the actual population rows and their hats.
   Complete the singular hat matrix by injecting unused noise into discarded slots. -/
import TensorEngine.Proofs.DyckTracking.RetainedRoots
import TensorEngine.Proofs.DyckTracking.ReuseLeast

open MeasureTheory Finset
open scoped Matrix Classical

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k j : ℕ}
  {U : Usage C M 0} {n m : PosProfile C}

local notation "cl" => cls U.skeleton.mat U.skeleton.tr
local notation "clip" => clippedFrozen U.skeleton (moving U n) K

omit [Fintype C] [Nonempty C] in
lemma pivot_nn (U : Usage C M 0) (n : PosProfile C) (k : ℕ) : 0 ≤ pivot U n k :=
  integral_nonneg fun _ => sq_nonneg _

abbrev prev (U : Usage C M 0) (n : PosProfile C) (j : ℕ) :=
  U.skeleton.keep (moving U n) j (cls U.skeleton.mat U.skeleton.tr j)

/-- Reconstruct each zero slot only from earlier retained slots. -/
def project (U : Usage C M 0) (n : PosProfile C) (k : ℕ) : Row k →L[ℝ] Row k :=
  ContinuousLinearMap.pi fun j =>
    if pivot U n j = 0 then ∑ a ∈ prev U n j,
      if ha : a < k then U.skeleton.coef (moving U n) j a •
        (ContinuousLinearMap.proj (⟨a, ha⟩ : Fin k) : Row k →L[ℝ] ℝ) else 0
    else ContinuousLinearMap.proj j

omit [Fintype C] [Nonempty C] in
lemma project_apply (z : Row k) (j : Fin k) :
    project U n k z j = if pivot U n j = 0 then
      ∑ a ∈ prev U n j, U.skeleton.coef (moving U n) j a * eg z a else z j := by
  simp only [project, ContinuousLinearMap.pi_apply]
  split
  · rw [_root_.sum_apply]
    exact sum_congr rfl fun a ha => by
      have h := (mem_keep_lt ha).1.trans j.isLt
      rw [dite_eq_left h, GenX.eg_fin _ h]
      rfl
  · rfl

omit [Fintype C] [Nonempty C] in
lemma project_past (i : Fin k) (z z' : Row k) (he : ∀ j ≤ i, z j = z' j) :
    project U n k z i = project U n k z' i := by
  rw [project_apply, project_apply]
  split
  · refine sum_congr rfl fun a ha => congrArg _ ?_
    have ht := (mem_keep_lt ha).1
    rw [GenX.eg_fin _ (ht.trans i.isLt), GenX.eg_fin _ (ht.trans i.isLt)]
    exact he _ ht.le
  · exact he _ le_rfl

def dummy (U : Usage C M 0) (n : PosProfile C) (k : ℕ) (v : Row k) : Row k :=
  fun i => if pivot U n i = 0 then v i else 0

def complete (U : Usage C M 0) (n : PosProfile C) (k : ℕ) : Matrix (Fin k) (Fin k) ℝ :=
  hatMat U n k + Matrix.diagonal fun i : Fin k => if pivot U n i = 0 then (1:ℝ) else 0

omit [Fintype C] [Nonempty C] in
lemma complete_mul (v : Row k) :
    complete U n k *ᵥ v = hatMat U n k *ᵥ v + dummy U n k v := by
  rw [complete, Matrix.add_mulVec]
  congr 1
  funext i
  simp [Matrix.mulVec_diagonal, dummy]

omit [Fintype C] [Nonempty C] in
lemma complete_lower (U : Usage C M 0) (n : PosProfile C) (k : ℕ) :
    (complete U n k).IsLowerTriangular := by
  intro i j hij
  have he : i < j := OrderDual.toDual_lt_toDual.mp hij
  change hatMat U n k i j + Matrix.diagonal _ i j = 0
  rw [Matrix.diagonal_apply_ne _ he.ne, add_zero]
  exact cholStar_gt he

variable (h : FreeReusable U K)
include h

lemma prefix_free (hk : k ≤ K) : FreeReusable U k :=
  FreeReusable.of_moment_free ⟨fun _ hj => h.gate_meas (hj.trans_le hk) 0,
    fun j hj => h.poly j (hj.trans_le hk)⟩ (fun j hj => h.reads j (hj.trans_le hk) 0)

lemma project_fixed (hk : k ≤ K) (m n : PosProfile C) : project U m k = project U n k := by
  ext z i
  obtain ⟨_, hs, hp, hc⟩ := rigid_step h (i.isLt.trans_le hk) m n
  rw [project_apply, project_apply]
  by_cases hz : pivot U m i = 0
  · simp only [hz, hp.mp hz, ite_true, prev, hs, hc hz]
  · rw [ite_eq_right hz, ite_eq_right (mt hp.mpr hz)]

lemma project_of_live (hk : k ≤ K) (z z' : Row k)
    (he : ∀ i : Fin k, 0 < pivot U n i → z i = z' i) : project U n k z = project U n k z' := by
  funext j
  rw [project_apply, project_apply]
  split
  · refine sum_congr rfl fun a ha => congrArg _ ?_
    have ht := (mem_keep_lt ha).1.trans j.isLt
    rw [GenX.eg_fin _ ht, GenX.eg_fin _ ht]
    exact he _ ((mem_keep_iff_positive h.borel (h.growth n) (j.isLt.trans_le hk)).mp ha).2.2
  · rename_i hn
    exact he _ ((pivot_nn U _ _).lt_of_ne (Ne.symm hn))

lemma project_proj (hk : k ≤ K) (z : Row k) : project U n k (project U n k z) = project U n k z :=
  project_of_live h hk _ _ fun i hi => by rw [project_apply, ite_eq_right hi.ne']

lemma project_dummy (hk : k ≤ K) (z : Row k) : project U n k (dummy U n k z) = 0 := by
  rw [project_of_live h hk (dummy U n k z) 0 (fun i hi => by simp [dummy, hi.ne']), map_zero]

lemma project_hat (hk : k ≤ K) (ξ : Row k) :
    project U n k (hatMat U n k *ᵥ ξ) = hatMat U n k *ᵥ ξ := by
  funext j
  rw [project_apply]
  split
  · rename_i hz
    have hj := j.isLt.trans_le hk
    have h0 : cholAt U n k j j = 0 := sq_eq_zero_iff.mp ((cholAt_diag_sq h hk j.isLt).trans hz)
    have he := zHat_rec (measurable_clippedFrozen h.borel) (hatTestClass (n := n) h) j.isLt ξ
    rw [zHat_clip hk j.isLt, retained_clip hj, cStar_clip hj, cholStar_clip hk j.isLt, h0, zero_mul, add_zero] at he
    refine Eq.trans ?_ he.symm
    refine sum_congr rfl fun a ha => congrArg _ ?_
    have hlt := (mem_keep_lt ha).1.trans j.isLt
    rw [GenX.eg_fin _ hlt, zHat_clip hk hlt]
    rfl
  · rfl

lemma project_row (hk : k ≤ K) (ξ : Row k) :
    project U n k (rowAt U n k ξ) = rowAt U n k ξ := by
  funext j
  rw [project_apply]
  split
  · rename_i hz
    have hj := j.isLt.trans_le hk
    have he := zRow_apply (mat := U.skeleton.mat) (tr := U.skeleton.tr) (σ := (moving U n).σ)
      (φ := frz U n) (θ := (moving U n).γ) ξ j
    rw [← lawAt_eq_limLaw, meanStar_of_qStar_eq_zero (population_resStar_integrable h.borel
      (h.growth n) hj) hz, show qStar _ _ _ _ _ = 0 from hz, Real.sqrt_zero, zero_mul, add_zero] at he
    refine Eq.trans ?_ he.symm
    exact sum_congr rfl fun a ha => congrArg _ (Programs.Measurable.eg_restrRow j.isLt.le (mem_keep_lt ha).1 _).symm
  · rfl

lemma complete_det (hk : k ≤ K) (n : PosProfile C) : IsUnit (complete U n k).det := by
  rw [Matrix.det_of_isLowerTriangular _ (complete_lower U n k)]
  refine IsUnit.mk0 _ (prod_ne_zero_iff.mpr fun i _ => ?_)
  rw [complete, Matrix.add_apply, Matrix.diagonal_apply_eq]
  have hs : hatMat U n k i i ^ 2 = pivot U n i := cholAt_diag_sq h hk i.isLt
  split
  · rename_i he
    rw [sq_eq_zero_iff.mp (hs.trans he)]
    simp
  · rename_i ne
    rw [add_zero]
    exact fun h0 => ne (hs.symm.trans (by simp [h0]))

/-- The completed Cholesky factor is an isomorphism of the full row space. -/
def liftEquiv (hk : k ≤ K) (n : PosProfile C) : Row k ≃L[ℝ] Row k :=
  ((complete U n k).toLinearEquiv'
    ((complete U n k).invertibleOfIsUnitDet (complete_det h hk n))).toContinuousLinearEquiv

lemma lift_apply (hk : k ≤ K) (n : PosProfile C) (ξ : Row k) :
    liftEquiv h hk n ξ = hatMat U n k *ᵥ ξ + dummy U n k ξ := complete_mul _

lemma project_lift (hk : k ≤ K) (n : PosProfile C) (ξ : Row k) :
    project U n k (liftEquiv h hk n ξ) = hatMat U n k *ᵥ ξ := by
  rw [lift_apply, map_add, project_hat h hk, project_dummy h hk, add_zero]

lemma lawAt_map (hk : k ≤ K) (n : PosProfile C) :
    lawAt U n k = (stdPi k).map (rowAt U n k) := by
  rw [← limLaw_clip hk, limLaw_eq_map_zRow (measurable_clippedFrozen h.borel), zRow_clip hk]

lemma measurable_rowAt (hk : k ≤ K) (n : PosProfile C) : Measurable (rowAt U n k) := by
  rw [← zRow_clip hk]
  exact measurable_zRow (measurable_clippedFrozen h.borel) _

/-- The normal equations can be evaluated at the step or at any later horizon. -/
lemma normal_stage (hk : k ≤ K) (hj : j ≤ k) (hjK : j < K) (b : ℕ → ℝ) :
    Normal U n k j b ↔ Normal U n j j b := by
  have e (i r) (hi : i ∈ U.partners j) (hr : r ∈ U.partners j) :=
    integral_xAt_mul (n := n) h hj hjK (U.mem_partners.mp hi).1.le (U.mem_partners.mp hr).1.le
  have hs (i) (hi : i ∈ U.partners j) :
      ∑ r ∈ U.partners j, b r * ∫ ξ, xAt U n k i ξ * xAt U n k r ξ ∂stdPi k =
      ∑ r ∈ U.partners j, b r * ∫ ξ, xAt U n j i ξ * xAt U n j r ξ ∂stdPi j :=
    sum_congr rfl fun r hr => by rw [e i r hi hr]
  unfold Normal
  exact forall_congr' fun i => forall_congr' fun hi => by
    rw [hs i hi, integral_hat_xAt h hj hk hjK (U.mem_partners.mp hi).1 le_rfl]

end TensorEngine.DyckTracking.AllRoots
