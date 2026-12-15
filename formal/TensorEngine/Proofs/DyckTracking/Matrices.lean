/- Matrix draws of an observable through the Dyck stage seed. -/
import TensorEngine.Proofs.DyckTracking.Tracking

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M 0} {rd : PosProfile C → ℝ}

abbrev Observable (K : ℕ) := Row K × Row 0 → ℝ

def observe (U : Usage C M 0) (c : C) (f : Observable K) (u : Row K) := f (U.skeleton.mask c u,0)

variable (h : Admissible U K rd) (c : C)

lemma observe_test {A : ℝ} {p : ℕ} {f : Observable K} (hA : 0 ≤ A)
    (hm : Measurable fun u => f (u,0)) (hg : ∀ u, |f (u,0)| ≤ A * (1 + ‖u‖)^p) :
    Test U c A p (observe U c f) := by
  refine ⟨?_, hm.comp (measurable_mask c),fun u => ?_⟩
  · intro u v h
    have he : U.skeleton.mask c u = U.skeleton.mask c v := by
      funext i
      unfold VarDim.Program.mask
      split_ifs with hi
      exacts [h i hi, rfl]
    rw [observe,observe,he]
  · exact (hg _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (norm_window_mask_le _ _)) _) hA)

include h

/-- The matrix draw of an observable has the law of its Dyck stage seed. -/
lemma on_matrices (i : Region U K R) (f : Observable K) (hm : Measurable fun u => f (u,0)) (ε : ℝ) :
    matsLaw M (Width i.val) {W | ε ≤ |U.skeleton.average .input i.val c f W -
      U.skeleton.realLimit (moving U i.val) c f|} =
      seedLaw i K {e | ε ≤ |follows ⟨i,e⟩ c (observe U c f)|} := by
  let P := U.skeleton
  let test := observe U c f
  let event := {G : Fin (Width i.val) → Row K |
    ε ≤ |winAvg (width i c) (fun j => test (G j)) - pop i test|}
  have ht : Measurable test := hm.comp (measurable_mask c)
  have he : MeasurableSet event := measurableSet_le measurable_const
    ((measurable_winAvg _ (fun j => ht.comp (measurable_pi_apply j))).sub_const _).abs
  have heq : P.realLimit (moving U i.val) c f = pop i test := by
    unfold VarDim.Program.realLimit
    rw [Subsingleton.elim (P.pop (moving U i.val) K).θ 0]
    rfl
  have hθ (G : Fin (Width i.val) → Row K) : P.scalars i.val G = 0 := Subsingleton.elim _ _
  have hlaw : (matsLaw M (Width i.val)).map (P.run .input i.val K) =
      (seedLaw i K).map (P.resampled .input i.val) :=
    family_resampled_law (v := .input) (WindowFamily.fixed (L := 0) ⊤) h.borel le_rfl i.val
  have H := congrArg (fun μ : Measure (Fin (Width i.val) → Row K) => μ event) hlaw
  dsimp only at H
  rw [Measure.map_apply (measurable_window_run h.borel le_rfl _) he,
    Measure.map_apply (rows_meas h le_rfl i) he] at H
  change matsLaw M (Width i.val) {W | ε ≤ |P.average .input i.val c f W - P.realLimit (moving U i.val) c f|} = _
  simp only [heq,VarDim.Program.average,hθ]
  exact H

end TensorEngine.DyckTracking
