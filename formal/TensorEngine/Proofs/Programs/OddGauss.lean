/- Odd functions of a standard Gaussian vector integrate to 0: negating a set of coordinates (`flipA`) preserves
   `stdPi`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs

/-- Negate the coordinates in A. -/
def flipA {N : ℕ} (A : Finset (Fin N)) (v : Fin N → ℝ) : Fin N → ℝ := fun i => if i ∈ A then -v i else v i

lemma flipA_measurePreserving {N : ℕ} (A : Finset (Fin N)) :
    MeasurePreserving (flipA A) (stdPi N) (stdPi N) := by
  let g : Fin N → ℝ → ℝ := fun i => if i ∈ A then (fun x => -x) else id
  have hg : ∀ i, MeasurePreserving (g i) (gaussianReal 0 1) (gaussianReal 0 1) := by
    intro i
    by_cases hi : i ∈ A
    · simp only [g, if_pos hi]
      refine ⟨measurable_neg, ?_⟩
      rw [gaussianReal_map_neg, neg_zero]
    · simp only [g, if_neg hi]
      exact MeasurePreserving.id _
  have h := measurePreserving_pi (fun _ : Fin N => gaussianReal 0 1) (fun _ : Fin N => gaussianReal 0 1) hg
  have e : (fun (a : Fin N → ℝ) (i : Fin N) => g i (a i)) = flipA A := by
    funext a i
    by_cases hi : i ∈ A <;> simp [g, flipA, hi]
  rw [e] at h
  exact h

theorem integral_odd_zero {N : ℕ} (A : Finset (Fin N)) {G : (Fin N → ℝ) → ℝ} (hG : Continuous G)
    (hodd : ∀ v, G (flipA A v) = -G v) : ∫ v, G v ∂(stdPi N) = 0 := by
  have hmp := flipA_measurePreserving A
  have h1 : ∫ v, G v ∂(stdPi N) = ∫ v, G (flipA A v) ∂(stdPi N) := by
    conv_lhs => rw [← hmp.map_eq]
    exact integral_map hmp.measurable.aemeasurable hG.aestronglyMeasurable
  simp_rw [hodd, integral_neg] at h1
  linarith

end TensorEngine.Programs
