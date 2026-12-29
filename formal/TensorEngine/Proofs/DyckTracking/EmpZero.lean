/- A discarded input satisfies the exact finite-width relation on the sampled
   support. The same coefficients then reconstruct its output, with zero noise. -/
import TensorEngine.Proofs.DyckTracking.EmpBox
import TensorEngine.Proofs.Programs.Measurable.SeedGood

open MeasureTheory Finset Real Matrix
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {R : WithTop ℝ} {x : Sample U K R k}

def DependentInput (x : Sample U K R k) : Prop :=
  inputCols x k = ∑ j ∈ prev U x.i.val k, U.skeleton.coef (moving U x.i.val) k j • inputCols x j

lemma Basis.reg_relation (hb : Basis x) (hx : DependentInput x)
    (j : ℕ) (hj : j ∈ prev U x.i.val k) :
    sameCoeff x j = U.skeleton.coef (moving U x.i.val) k j := by
  let S := prev U x.i.val k
  let v (i : S) := U.skeleton.coef (moving U x.i.val) k i.val
  let G := gramOn (inputCols x) S
  have he : G *ᵥ v = fun i : S => ip (inputCols x i.val) (inputCols x k) := by
    funext i
    change (∑ t : S, ip (inputCols x i.val) (inputCols x t.val) * v t) = _
    rw [show inputCols x k = _ from hx, ip_sum_right]
    rw [← sum_coe_sort S]
    exact sum_congr rfl fun t _ => by rw [ip_smul_right, mul_comm]
  have hh := congrArg (G⁻¹ *ᵥ ·) he
  rw [mulVec_mulVec, nonsing_inv_mul _ hb.same_det, one_mulVec] at hh
  rw [sameCoeff, cReg, solveOn, solveMat, dite_eq_left hj]
  exact (congrFun hh ⟨j,hj⟩).symm

theorem Basis.discard (hb : Basis x) (hx : DependentInput x) :
    sigma x = 0 ∧ center x = relation U x.i.val k := by
  have hs : prev U x.i.val k ⊆ range k := fun j hj => mem_range.mpr (mem_keep_lt hj).1
  have he : ∑ j ∈ range k, sameCoeff x j • inputCols x j = inputCols x k := by
    unfold sameCoeff cReg solveOn
    rw [sum_range_solveMat hs]
    exact (sum_congr rfl fun j hj => congrArg (· • inputCols x j) (hb.reg_relation hx j hj)).trans hx.symm
  have hz : inputCols x k - ∑ j ∈ range k, sameCoeff x j • inputCols x j = 0 := sub_eq_zero.mpr he.symm
  constructor
  · apply sq_eq_zero_iff.mp
    rw [sigma, gsNrm_sq_eq_qF _ _ (fun j hj => mem_keep_lt hj) hb.same hb.same_det, qF]
    have h := congrArg (fun v => ip v (inputCols x k)) he
    beta_reduce at h
    rw [ip_sum_left] at h
    simp only [ip_smul_left] at h
    exact sub_eq_zero.mpr h.symm
  · have hd (t) :
        dReg (inputCols x) (colOf (rows x)) (prev U x.i.val k) (basisAt U x.i.val k) k t = 0 := by
      unfold dReg
      unfold sameCoeff at hz
      rw [hz]
      simp only [ip_zero_right, solveOn, solveMat]
      split
      · exact congrFun (mulVec_zero _) _
      · rfl
    ext u
    simp only [center, hd, zero_mul, sum_const_zero, add_zero, relation]
    exact sum_congr rfl fun j hj => congrArg (· * _) (hb.reg_relation hx j hj)

end TensorEngine.DyckTracking.Empirical
