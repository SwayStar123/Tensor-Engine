/- Proof of `gaussian_contrast_null_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom

open MeasureTheory ProbabilityTheory
open TensorEngine.TopKLimit TensorEngine.Programs TensorEngine.Programs.GenX

namespace TensorEngine

theorem gaussian_contrast_null_identity_holds : gaussian_contrast_null_identity := by
  classical
  intro I _ R w c h
  let v (j : I) := ∑ i, w i * R i j
  obtain ⟨j, hj⟩ := h
  let L (ξ : I → ℝ) (i : I) := ∑ l, R i l * ξ l
  let S : Set (I → ℝ) := {ξ | ∑ l, v l * ξ l = c}
  have hm (a : I → ℝ) : Measurable (fun ξ : I → ℝ => ∑ l, a l * ξ l) :=
    Finset.measurable_sum _ fun l _ => measurable_const.mul (measurable_pi_apply l)
  have hL : Measurable L := measurable_pi_iff.mpr fun i => hm (R i)
  have hS : MeasurableSet S := hm v (measurableSet_singleton c)
  have hw : MeasurableSet {x : I → ℝ | ∑ i, w i * x i = c} :=
    hm w (measurableSet_singleton c)
  change ((stdG I).map L) _ = 0
  rw [Measure.map_apply hL hw]
  have hp : L ⁻¹' {x | ∑ i, w i * x i = c} = S := by
    ext ξ
    simp only [Set.mem_preimage, Set.mem_setOf_eq, L, S, v]
    simp_rw [Finset.mul_sum, ← mul_assoc, Finset.sum_mul]
    rw [Finset.sum_comm]
  rw [hp]
  -- Reindex the product Gaussian by Fin so that the coordinate-section lemma applies.
  let e : Fin (Fintype.card I) ≃ I := (Fintype.equivFin I).symm
  let E := MeasurableEquiv.piCongrLeft (fun _ : I => ℝ) e
  have he : MeasurePreserving E (stdPi (Fintype.card I)) (stdG I) :=
    measurePreserving_piCongrLeft (fun _ : I => gaussianReal 0 1) e
  rw [← he.map_eq, Measure.map_apply he.measurable hS]
  let k := e.symm j
  have hk : v (e k) ≠ 0 := by simpa [k] using hj
  refine NonSmooth.stdPi_null_of_affine k (he.measurable hS) fun ξ => ?_
  refine ⟨v (e k), (∑ l ∈ Finset.univ.erase k, v (e l) * ξ l) - c, hk, fun x hx => ?_⟩
  change (∑ l, v l * E (Function.update ξ k x) l) = c at hx
  rw [← e.sum_comp (fun l => v l * E (Function.update ξ k x) l)] at hx
  simp only [E, MeasurableEquiv.piCongrLeft_apply_apply] at hx
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), Function.update_self] at hx
  have hrest :
      (∑ l ∈ Finset.univ.erase k, v (e l) * Function.update ξ k x l) =
        ∑ l ∈ Finset.univ.erase k, v (e l) * ξ l :=
    Finset.sum_congr rfl fun l hl => by
      rw [Function.update_of_ne (Finset.ne_of_mem_erase hl)]
  rw [hrest] at hx
  linarith

end TensorEngine
