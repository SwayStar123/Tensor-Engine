import Mathlib.Algebra.Order.Star.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.VardimRate.BetaStar.Reflection

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Scaling a raw Gaussian square block uses the fan-in in both orientations. -/
theorem gaussian_scale_block (N : ℕ) (hN : 0 < N) :
    MeasurePreserving (fun A : Matrix (Fin N) (Fin N) ℝ => (1/Real.sqrt N) • A)
      (Programs.Univ.blockLaw (gaussianReal 0 1) N)
      (Programs.Univ.blockLaw (gaussianReal 0 (1/N : ℝ≥0)) N) := by
  let s := 1/Real.sqrt (N:ℝ)
  have hs : Measurable fun x : ℝ => s*x := measurable_const.mul measurable_id
  have hcast : (⟨s^2,sq_nonneg _⟩ : ℝ≥0) = 1/N := by
    apply NNReal.eq
    change s^2 = (1:ℝ) / (N:ℝ)
    unfold s
    rw [div_pow,one_pow,Real.sq_sqrt (Nat.cast_nonneg _)]
  have he : (gaussianReal 0 1).map (fun x : ℝ => s*x) = gaussianReal 0 (1/N : ℝ≥0) := by
    rw [gaussianReal_map_const_mul,mul_zero,mul_one]
    exact congrArg (gaussianReal 0) hcast
  have hrow : (Measure.pi fun _ : Fin N => gaussianReal 0 1).map
      (fun a : Fin N → ℝ => fun j => s*a j) =
      Measure.pi (fun _ : Fin N => gaussianReal 0 (1/N : ℝ≥0)) := by
    rw [Measure.pi_map_pi (f := fun _ x => s*x) (fun _ => hs.aemeasurable)]
    simp only [he]
  refine ⟨by fun_prop,?_⟩
  unfold Programs.Univ.blockLaw Programs.Univ.rowLaw
  change (Measure.pi fun _ : Fin N => Measure.pi fun _ : Fin N => gaussianReal 0 1).map
    (fun A : Fin N → Fin N → ℝ => fun i j => s*A i j) = _
  have hm : Measurable (fun a : Fin N → ℝ => fun j : Fin N => s*a j) :=
    Measurable.of_eval fun j => hs.comp (measurable_pi_apply j)
  have he' := Measure.pi_map_pi
    (μ := fun _ : Fin N => Measure.pi fun _ : Fin N => gaussianReal 0 1)
    (f := fun _ : Fin N => fun a : Fin N → ℝ => fun j : Fin N => s*a j)
    (fun _ => hm.aemeasurable)
  simpa only [hrow] using he'

/-- First-coordinate reflection for the raw matrix law, after fan-in scaling. -/
theorem square_reflection_raw {N : ℕ} (hN : 16 ≤ N) (h : Fin N → ℝ)
    (hh : 0 ≤ h ⟨0,by omega⟩) :
    (1/4 : ℝ≥0∞) ≤ (Programs.Univ.blockLaw (gaussianReal 0 1) N)
      {A | let W : Matrix (Fin N) (Fin N) ℝ := (1/Real.sqrt N) • A
           (1/2 : ℝ)*h ⟨0,by omega⟩ ≤ (W*W.transpose).mulVec h ⟨0,by omega⟩} := by
  cases N with
  | zero => omega
  | succ n =>
    let row := Programs.Univ.rowLaw (gaussianReal 0 (1/(n+1):ℝ≥0)) (n+1)
    let ν := Programs.Univ.blockLaw (gaussianReal 0 (1/(n+1):ℝ≥0)) (n+1)
    let E : Set (Matrix (Fin (n+1)) (Fin (n+1)) ℝ) :=
      {W | (1/2:ℝ)*h 0 ≤ (W*W.transpose).mulVec h 0}
    have hE : MeasurableSet E := by
      apply measurableSet_le measurable_const
      unfold Matrix.mulVec
      simp only [dotProduct,Matrix.mul_apply,Matrix.transpose_apply]
      fun_prop
    have hscale : MeasurePreserving (fun A : Matrix (Fin (n+1)) (Fin (n+1)) ℝ =>
        (1/Real.sqrt (n+1:ℕ)) • A) (Programs.Univ.blockLaw (gaussianReal 0 1) (n+1)) ν := by
      simpa only [ν,Nat.cast_succ] using gaussian_scale_block (n+1) (Nat.succ_pos _)
    have hc : MeasurePreserving
        (fun x : (Fin (n+1) → ℝ) × (Fin n → Fin (n+1) → ℝ) => Fin.cons x.1 x.2)
        (row.prod (Measure.pi fun _ : Fin n => row)) ν := by
      convert (measurePreserving_piFinSuccAbove (fun _ : Fin (n+1) => row) 0).symm using 1
      · funext z
        exact (Fin.insertNth_zero' z.1 z.2).symm
      · rfl
    have hr : (1/4 : ℝ≥0∞) ≤
        (row.prod (Measure.pi fun _ : Fin n => row)) ((fun x => Fin.cons x.1 x.2) ⁻¹' E) :=
      square_reflection hN h hh
    exact hr.trans ((hc.measure_preimage hE.nullMeasurableSet).trans
      (hscale.measure_preimage hE.nullMeasurableSet).symm).le

end TensorEngine.VardimReal.BetaStar
