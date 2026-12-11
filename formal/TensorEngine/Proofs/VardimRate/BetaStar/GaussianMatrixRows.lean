-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.MatrixMeasurable
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Programs.Univ.Layered.Split

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- A matrix with standard Gaussian entries applied to a fixed vector has independent Gaussian rows. -/
theorem gaussian_matrix_vector_law (m n : ℕ) (σ : ℝ) (h : Fin n → ℝ) :
    MeasurePreserving
      (fun W : Matrix (Fin m) (Fin n) ℝ => (σ • W).mulVec h)
      (Measure.pi fun _ : Fin m => Programs.stdPi n)
      (Measure.pi fun _ : Fin m => gaussianReal 0 ((∑ j, (σ*h j)^2):ℝ).toNNReal) := by
  let f (v : Fin n → ℝ) := ∑ j, v j*(σ*h j)
  have hf : Measurable f := by unfold f; fun_prop
  have he : (fun W : Matrix (Fin m) (Fin n) ℝ => (σ • W).mulVec h) =
      fun W i => f (W i) := by
    funext W i
    rw [Matrix.mulVec_apply_eq_sum]
    exact sum_congr rfl fun j _ => by simp only [Matrix.smul_apply,smul_eq_mul]; ring
  rw [he]
  refine ⟨Measurable.of_eval fun i => hf.comp (measurable_pi_apply i),?_⟩
  change (Measure.pi (fun _ : Fin m => Programs.stdPi n)).map
    (fun W : Fin m → Fin n → ℝ => fun i => f (W i)) = _
  rw [Measure.pi_map_pi (f := fun _ => f) (fun _ => hf.aemeasurable)]
  simp only [f,Programs.stdPi,Programs.Stab.map_sum_gaussian]

/-- Moving the width normalization into the variance does not change the fixed-vector row law. -/
theorem gaussian_square_gain_law (n : ℕ) (hn : 0 < n) (h : Fin n → ℝ) :
    MeasurePreserving
      (fun W : Matrix (Fin n) (Fin n) ℝ => ((1/Real.sqrt (n:ℝ)) • W).mulVec h)
      (Programs.Univ.blockLaw (gaussianReal 0 1) n)
      (Measure.pi fun _ : Fin n => gaussianReal 0 (((∑ j, h j^2)/n):ℝ).toNNReal) := by
  have hv : (∑ j, ((1/Real.sqrt (n:ℝ))*h j)^2) = (∑ j, h j^2)/n := by
    simp_rw [mul_pow,← mul_sum]
    rw [div_pow,one_pow,Real.sq_sqrt (Nat.cast_nonneg _),one_div, mul_comm, div_eq_mul_inv]
  simpa only [hv,Programs.Univ.blockLaw,Programs.Univ.rowLaw,Programs.stdPi] using
    gaussian_matrix_vector_law n n (1/Real.sqrt (n:ℝ)) h

/-- The expectation of a class average of iid row readouts is the one-row expectation. -/
theorem integral_iid_average {n : ℕ} (hn : 0 < n) (μ : Measure ℝ) [IsProbabilityMeasure μ]
    (f : ℝ → ℝ) (hf : Integrable f μ) :
    (∫ z : Fin n → ℝ, (∑ i, f (z i))/n ∂Measure.pi fun _ => μ) = ∫ x, f x ∂μ := by
  have hi (i : Fin n) : Integrable (fun z : Fin n → ℝ => f (z i)) (Measure.pi fun _ : Fin n => μ) :=
    (measurePreserving_eval (fun _ : Fin n => μ) i).integrable_comp_of_integrable hf
  have he :
      (∫ z : Fin n → ℝ, ∑ i : Fin n, f (z i) ∂(Measure.pi fun _ : Fin n => μ)) =
        ∑ i : Fin n, ∫ z : Fin n → ℝ, f (z i) ∂(Measure.pi fun _ : Fin n => μ) :=
    integral_finsetSum (μ := Measure.pi fun _ : Fin n => μ)
      (f := fun (i : Fin n) (z : Fin n → ℝ) => f (z i)) univ (fun i _ => hi i)
  rw [integral_div,he]
  simp_rw [integral_comp_eval (μ := fun _ : Fin n => μ) (i := _) hf.aestronglyMeasurable]
  rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mul_div_cancel_left₀ _
    (Nat.cast_ne_zero.mpr hn.ne')]

/-- Bounded readouts need only a mean gap for a fixed positive lower bound on their upper event. -/
theorem bounded_observable_lower {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (X : Ω → ℝ) (hX : Measurable X)
    (hx : ∀ ω, 0 ≤ X ω ∧ X ω ≤ 1) (t : ℝ) (ht : 0 ≤ t) :
    ENNReal.ofReal ((∫ ω, X ω ∂μ)-t) ≤ μ {ω | t ≤ X ω} := by
  let E : Set Ω := {ω | t ≤ X ω}
  have hE : MeasurableSet E := measurableSet_le measurable_const hX
  have hI : Integrable X μ := (integrable_const (1:ℝ)).mono' hX.aestronglyMeasurable
    (ae_of_all _ fun ω => by rw [Real.norm_eq_abs,abs_of_nonneg (hx ω).1]; exact (hx ω).2)
  have hInd : Integrable (E.indicator fun _ => (1:ℝ)) μ := (integrable_const 1).indicator hE
  have hpoint (ω : Ω) : X ω ≤ t+E.indicator (fun _ => (1:ℝ)) ω := by
    by_cases h : ω ∈ E
    · simp only [Set.indicator_of_mem h]
      exact (hx ω).2.trans (le_add_of_nonneg_left ht)
    · rw [Set.indicator_of_notMem h,add_zero]
      exact le_of_not_ge h
  have h := integral_mono hI ((integrable_const t).add hInd) hpoint
  change (∫ x, X x ∂μ) ≤ ∫ x, t+E.indicator (fun _ => (1:ℝ)) x ∂μ at h
  rw [integral_add (integrable_const t) hInd,integral_const,probReal_univ,one_smul,
    integral_indicator hE,setIntegral_const,smul_eq_mul,mul_one] at h
  have he : (∫ ω, X ω ∂μ)-t ≤ (μ E).toReal := by
    change (∫ ω, X ω ∂μ) ≤ t+(μ E).toReal at h
    linarith only [h]
  exact (ENNReal.ofReal_le_ofReal he).trans_eq (ENNReal.ofReal_toReal (measure_ne_top _ _))

end TensorEngine.VardimReal.BetaStar
