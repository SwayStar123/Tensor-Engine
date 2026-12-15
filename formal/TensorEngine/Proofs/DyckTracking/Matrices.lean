/- Matrix draws of an observable through the Dyck stage seed. -/
import TensorEngine.Proofs.DyckTracking.Scalars
import TensorEngine.Proofs.DyckTracking.Tracking

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}

abbrev Observable (K : ℕ) (L : ℕ := 0) := Row K × Row L → ℝ

def observe (U : Usage C M L) (c : C) (f : Observable K L) (θ : Row L) (u : Row K) := f (U.skeleton.mask c u,θ)

variable (h : Admissible U K) (c : C)

omit h in
lemma observe_test {U : Usage C M 0} {A : ℝ} {p : ℕ} {f : Observable K} (hA : 0 ≤ A)
    (hm : Measurable fun u => f (u,0)) (hg : ∀ u, |f (u,0)| ≤ A * (1 + ‖u‖)^p) :
    Test U c A p (observe U c f 0) := by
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

/-- The matrix run has the law of the resampled rows of its Dyck stage seed. -/
lemma matsLaw_run (i : Region U K R) {A : Set (Fin (Width i.val) → Row K)} (hA : MeasurableSet A) :
    matsLaw M (Width i.val) {W | U.skeleton.run .input i.val K W ∈ A} = seedLaw i K {e | rows ⟨i,e⟩ ∈ A} := by
  have hlaw : (matsLaw M (Width i.val)).map (U.skeleton.run .input i.val K) =
      (seedLaw i K).map (U.skeleton.resampled .input i.val) :=
    family_resampled_law (v := .input) (WindowFamily.fixed (L := L) ⊤) h.borel le_rfl i.val
  have H := congrArg (fun μ : Measure (Fin (Width i.val) → Row K) => μ A) hlaw
  dsimp only at H
  rwa [Measure.map_apply (measurable_window_run h.borel le_rfl _) hA,
    Measure.map_apply (rows_meas h le_rfl i) hA] at H

/-- The terminal scalars of the matrix run have the law of the empirical scalars of the seed. -/
lemma parameters_eq_thetaHat (i : Region U K R) :
    (matsLaw M (Width i.val)).map (U.skeleton.parameters .input i.val K) =
      (seedLaw i K).map fun e => thetaHat ⟨i,e⟩ := by
  have hs := measurable_window_scalars h.borel i.val (Width i.val) K
  ext S hS
  rw [Measure.map_apply (f := U.skeleton.parameters .input i.val K)
      (hs.comp (measurable_window_run h.borel le_rfl _)) hS,
    Measure.map_apply (f := fun e => thetaHat ⟨i,e⟩) (hs.comp (rows_meas h le_rfl i)) hS]
  exact matsLaw_run h i (hs hS)

/-- The matrix draw of an observable has the law of its Dyck stage seed, scalars included. -/
lemma on_matrices (i : Region U K R) (f : Observable K L) (hm : Measurable f) (ε : ℝ) :
    matsLaw M (Width i.val) {W | ε ≤ |U.skeleton.average .input i.val c f W -
      U.skeleton.realLimit (moving U i.val) c f|} =
      seedLaw i K {e | ε ≤ |emp ⟨i,e⟩ c (observe U c f (thetaHat ⟨i,e⟩)) -
        pop i (observe U c f (thetaStar U i.val K))|} := by
  have hs := measurable_window_scalars h.borel i.val (Width i.val) K
  have hobs : Measurable fun p : Row K × Row L => f (U.skeleton.mask c p.1, p.2) :=
    hm.comp ((measurable_mask c).comp measurable_fst |>.prodMk measurable_snd)
  have he : MeasurableSet {G : Fin (Width i.val) → Row K |
      ε ≤ |winAvg (width i c) (fun j => observe U c f (U.skeleton.scalars i.val G) (G j)) -
        pop i (observe U c f (thetaStar U i.val K))|} :=
    measurableSet_le measurable_const ((measurable_winAvg _ fun j =>
      hobs.comp ((measurable_pi_apply j).prodMk hs)).sub_const _).abs
  exact matsLaw_run h i he

omit h in
/-- Without scalars the observable is tested at the origin. -/
lemma on_matrices₀ {U : Usage C M 0} (h : Admissible U K) (c : C) (i : Region U K R) (f : Observable K)
    (hm : Measurable fun u => f (u,0)) (ε : ℝ) :
    matsLaw M (Width i.val) {W | ε ≤ |U.skeleton.average .input i.val c f W -
      U.skeleton.realLimit (moving U i.val) c f|} =
      seedLaw i K {e | ε ≤ |follows ⟨i,e⟩ c (observe U c f 0)|} := by
  have hf : Measurable f := by
    have e : f = fun p : Row K × Row 0 => f (p.1, 0) :=
      funext fun p => congrArg f (Prod.ext rfl (Subsingleton.elim _ _))
    rw [e]
    exact hm.comp measurable_fst
  rw [on_matrices h c i f hf]
  simp only [follows, Subsingleton.elim (thetaHat _) 0, Subsingleton.elim (thetaStar U i.val K) 0]

end TensorEngine.DyckTracking
