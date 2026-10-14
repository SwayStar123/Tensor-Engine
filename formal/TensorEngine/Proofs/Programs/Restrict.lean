/- Restricting the family of Gaussian matrices of a program to a prefix: the smaller family is a marginal of the larger
   one, so an event of the smaller family has at least the probability of its preimage. Used by the deduplication of a
   batch (`AdamBatch.Dedup`, `MuonBatch.Dedup`), whose program has fewer instructions than the repeated batch's. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Defs
import TensorEngine.Proofs.Programs.Gauss

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs

/-- Restricting the family of M independent matrices to the first M' ≤ M of them: the event of the smaller family has at
    least the probability of its preimage. -/
lemma matsLaw_restrict_le {M M' n : ℕ} (hM : M' ≤ M) (S : Set (Idx M' n → ℝ)) :
    matsLaw M n ((fun (Ws : Idx M n → ℝ) (x : Idx M' n) => Ws (Fin.castLE hM x.1, x.2.1, x.2.2)) ⁻¹' S)
      ≤ matsLaw M' n S := by
  classical
  set ι : Idx M' n → Idx M n := fun x => (Fin.castLE hM x.1, x.2.1, x.2.2) with hιdef
  have hι : Function.Injective ι := by
    intro x y h
    simp only [hιdef, Prod.mk.injEq] at h
    exact Prod.ext (Fin.ext (by simpa using congrArg Fin.val h.1)) (Prod.ext h.2.1 h.2.2)
  have hind : iIndepFun (fun (k : Idx M n) (Ws : Idx M n → ℝ) => Ws k) (matsLaw M n) :=
    iIndepFun_pi (X := fun _ => id) (fun _ => aemeasurable_id)
  have hind' := hind.precomp hι
  have hmeas : ∀ i : Idx M' n, Measurable fun Ws : Idx M n → ℝ => Ws (ι i) := fun i => measurable_pi_apply _
  have hmap : (matsLaw M n).map (fun (Ws : Idx M n → ℝ) (x : Idx M' n) => Ws (ι x)) = matsLaw M' n := by
    rw [(iIndepFun_iff_map_fun_eq_pi_map (fun i => (hmeas i).aemeasurable)).1 hind']
    unfold matsLaw
    congr 1
    funext i
    exact (measurePreserving_eval (fun _ : Idx M n => gaussianReal 0 1) (ι i)).map_eq
  calc matsLaw M n ((fun (Ws : Idx M n → ℝ) (x : Idx M' n) => Ws (ι x)) ⁻¹' S)
      ≤ ((matsLaw M n).map (fun (Ws : Idx M n → ℝ) (x : Idx M' n) => Ws (ι x))) S :=
        Measure.le_map_apply (Measurable.of_eval hmeas).aemeasurable S
    _ = matsLaw M' n S := by rw [hmap]

/-- The first M' matrices of the program of the full batch. -/
def resWs {M M' n : ℕ} (hM : M' ≤ M) (Ws : Idx M n → ℝ) : Idx M' n → ℝ :=
  fun x => Ws (Fin.castLE hM x.1, x.2.1, x.2.2)


end TensorEngine.Programs
