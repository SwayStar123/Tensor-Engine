import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.MeasurableSpace.Defs

/-! Polynomial majorants for frame coefficients under shifts and extensions. -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {k : ℕ} {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- Extend a coefficient vector by one zero coefficient. -/
def prolongCoeffs (A : Fin (k+1) → H) : Fin (k+2) → H := Fin.snoc A 0

/-- Multiplication by the fibre parameter raises the degree by one. -/
def shiftCoeffs (A : Fin (k+1) → H) : Fin (k+2) → H := Fin.cons 0 A

def constantCoeffs (v : H) : Fin (k+2) → H := Fin.cons v 0

lemma eval_prolong (A : Fin (k+1) → H) (r : ℝ) :
    (∑ h : Fin (k+2), r^h.val • prolongCoeffs A h) = ∑ h : Fin (k+1), r^h.val • A h := by
  rw [Fin.sum_univ_castSucc]
  simp [prolongCoeffs,Fin.snoc_castSucc,Fin.snoc_last]

lemma eval_shift (A : Fin (k+1) → H) (r : ℝ) :
    (∑ h : Fin (k+2), r^h.val • shiftCoeffs A h) = r • ∑ h : Fin (k+1), r^h.val • A h := by
  rw [Fin.sum_univ_succ,Finset.smul_sum]
  simp only [shiftCoeffs,Fin.cons_zero,Fin.cons_succ,smul_zero,zero_add,Fin.val_succ,pow_succ,smul_smul]
  simp only [mul_comm r]

lemma eval_constant (v : H) (r : ℝ) :
    (∑ h : Fin (k+2), r^h.val • constantCoeffs v h) = v := by
  rw [Fin.sum_univ_succ]
  simp [constantCoeffs]

lemma measurable_prolongCoeffs {U : Type*} [MeasurableSpace U] [MeasurableSpace H]
    {A : U → Fin (k+1) → H} (h : ∀ j, Measurable fun x => A x j) (i : Fin (k+2)) :
    Measurable fun x => prolongCoeffs (A x) i := by
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simpa only [prolongCoeffs,Fin.snoc_last] using measurable_const
  · simpa only [prolongCoeffs,Fin.snoc_castSucc] using h j

lemma measurable_shiftCoeffs {U : Type*} [MeasurableSpace U] [MeasurableSpace H]
    {A : U → Fin (k+1) → H} (h : ∀ j, Measurable fun x => A x j) (i : Fin (k+2)) :
    Measurable fun x => shiftCoeffs (A x) i := by
  refine Fin.cases ?_ (fun j => ?_) i
  · simpa only [shiftCoeffs,Fin.cons_zero] using measurable_const
  · simpa only [shiftCoeffs,Fin.cons_succ] using h j

lemma measurable_constantCoeffs {U : Type*} [MeasurableSpace U] [MeasurableSpace H]
    {v : U → H} (h : Measurable v) (i : Fin (k+2)) :
    Measurable fun x => constantCoeffs (v x) i := by
  refine Fin.cases ?_ (fun j => ?_) i
  · simpa only [constantCoeffs,Fin.cons_zero] using h
  · simpa only [constantCoeffs,Fin.cons_succ,Pi.zero_apply] using measurable_const

lemma width_shift_power {n h : ℕ} (hn : 0 < n) :
    (n : ℝ)^(-(h:ℝ)/2) / Real.sqrt n = (n : ℝ)^(-((h:ℝ)+1)/2) := by
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  rw [Real.sqrt_eq_rpow,← Real.rpow_sub hn']
  congr 1
  ring

end TensorEngine.Programs.OuterNG.Transcript
