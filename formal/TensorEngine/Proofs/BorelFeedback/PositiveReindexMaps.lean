import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry

open Finset MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L k : ℕ} {P : Program M L}

/-- A finite selected-coordinate read is a contraction, allowing zero for a missing source. -/
def selectedCoordinateCLM {d e : ℕ} (S : Finset (Fin d)) (f : Fin e → ℕ) :
    Row (Fintype.card ↑S) →L[ℝ] Row e :=
  LinearMap.toContinuousLinearMap {
    toFun := fun u i => picked S u (f i)
    map_add' := fun u v => by
      funext i
      simp only [Pi.add_apply]
      unfold picked
      split_ifs <;> simp
    map_smul' := fun r u => by
      funext i
      simp only [Pi.smul_apply,smul_eq_mul,RingHom.id_apply]
      unfold picked
      split_ifs <;> simp [Pi.smul_apply,smul_eq_mul] }

lemma selectedCoordinateCLM_norm {d e : ℕ} (S : Finset (Fin d)) (f : Fin e → ℕ) :
    ‖selectedCoordinateCLM S f‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro u
  rw [one_mul]
  exact (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_picked_le_reduced _ _ _

/-- One coordinate of the frozen surrogate is the retained regression sum. -/
lemma surrogate_picked_eq_sum (P : Program M L) (dead : Set ℕ) (k : ℕ)
    (u : Row (Fintype.card ↑(P.pos k))) (i : Fin k) (hi : i ∈ P.deadAt dead k) :
    picked (P.deadAt dead k) (P.surrogate dead k u) i.val =
      ∑ a ∈ P.same i.val, P.coef i.val a * picked (P.pos k) u a := by
  classical
  simp only [picked, i.isLt, hi, dite_eq_left, Program.surrogate, regressionMap,
    LinearMap.coe_toContinuousLinearMap', Matrix.toLin'_apply, Matrix.mulVec, dotProduct,
    Matrix.of_apply, Equiv.symm_apply_apply]
  change (∑ j, (if ((Fintype.equivFin ↑(P.pos k)).symm j).val.val ∈ P.same i.val
      then P.coef i.val (((Fintype.equivFin ↑(P.pos k)).symm j).val.val) else 0) * u j) =
    ∑ a ∈ P.same i.val, P.coef i.val a * picked (P.pos k) u a
  rw [← sum_picked_coords (P.pos k) u (fun a => if a.val ∈ P.same i.val then P.coef i.val a.val else 0)]
  rw [Fin.sum_univ_eq_sum_range (fun a =>
    (if a ∈ P.same i.val then P.coef i.val a else 0) * picked (P.pos k) u a)]
  simp only [ite_mul,zero_mul]
  rw [← Finset.sum_filter]
  have he : (Finset.range k).filter (fun j => j ∈ P.same i.val) = P.same i.val := by
    ext a
    simp only [Finset.mem_filter,Finset.mem_range]
    exact ⟨And.right,fun h => ⟨(TensorEngine.Programs.Measurable.mem_retained_iff.1 h).1.trans i.isLt,h⟩⟩
  rw [he]

end TensorEngine.BorelFeedback
