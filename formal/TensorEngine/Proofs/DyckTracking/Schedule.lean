/- P479 Theorem 1 along schedules: almost sure tracking of the moving centre under every coupling. -/
import TensorEngine.Proofs.DyckTracking.Theorem
import TensorEngine.Proofs.BorelFeedback.VarDim.Schedules

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ} {U : Usage C M}

/-- A summable order of the inverse minimum width gives almost sure tracking of the moving centre. -/
theorem dyck_schedule_as (h : Admissible U K) (c : C) (f : Observable K)
    (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0))
    {n : ℕ → PosProfile C} (hn : ∀ j, n j ∈ DyckRegion U K R)
    (hs : ∃ s : ℕ, Summable fun j => ((minDim (n j).val : ℝ)⁻¹) ^ s) :
    ASOn U.skeleton .input c f n (fun j => moving U (n j)) (fun _ => Set.univ) := by
  obtain ⟨s,hs⟩ := hs
  refine as_on_of_summable _ _ c f n _ _ fun ε hε => ?_
  obtain ⟨B,hB,hbd⟩ := vardim_dyck_moment_free_rate h c f hm hg hε s
  refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum (fun j => ?_ :
    ∀ j, _ ≤ ENNReal.ofReal B * ENNReal.ofReal (((minDim (n j).val : ℝ)⁻¹) ^ s)))
  · rw [ENNReal.tsum_mul_left]
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top hs.tsum_ofReal_ne_top
  · refine (measure_mono ?_).trans ((hbd (n j) (hn j)).trans_eq ?_)
    · rintro W ⟨-,hW | hW⟩
      · exact hW
      · have h0 : ∀ x : Fin 0 → ℝ, ‖x‖ = 0 := fun x => by rw [Subsingleton.elim x 0, norm_zero]
        exact absurd hW (not_le.2 (by rw [h0]; exact hε))
    · rw [← ENNReal.ofReal_mul hB, inv_pow, div_eq_mul_inv]

end TensorEngine.DyckTracking
