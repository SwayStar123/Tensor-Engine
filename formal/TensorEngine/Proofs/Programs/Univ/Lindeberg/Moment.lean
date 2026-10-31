/- Lindeberg replacement (task 41), step 3: polynomial moments of a weighted sum of independent sub-Gaussian
   entries. `moment_wsum`: for independent entries w_j ~ ν j, each sub-Gaussian with proxy c, and X : Fin n → ℝ^B,
   E (1 + ‖Σ_j w_j X_j‖)^q ≤ K (1 + Σ_j ‖X_j‖²)^q with K = `momentConst B q c` (sup norm on ℝ^B). -/
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.Probability.Independence.Basic
import Mathlib.Analysis.Complex.Exponential

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

/-- The ℝ^B-valued weighted sum Σ_j w_j X_j. -/
def wsum {n B : ℕ} (X : Fin n → Fin B → ℝ) (w : Fin n → ℝ) : Fin B → ℝ := fun b => ∑ j, w j * X j b

/-- The constant of `moment_wsum`. -/
def momentConst (B q : ℕ) (c : NNReal) : ℝ := q.factorial * Real.exp 1 * (1 + 2 * B * Real.exp (c / 2))

lemma hasSubgaussianMGF_mono {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Z : Ω → ℝ} {c c' : NNReal}
    (h : c ≤ c') (hZ : HasSubgaussianMGF Z c P) : HasSubgaussianMGF Z c' P := by
  refine ⟨hZ.integrable_exp_mul, fun t => (hZ.mgf_le t).trans (Real.exp_le_exp.2 ?_)⟩
  have := NNReal.coe_le_coe.2 h
  gcongr

section Sum

variable {n : ℕ} {ν : Fin n → Measure ℝ} [∀ i, IsProbabilityMeasure (ν i)] {c : NNReal}

/-- A linear form Σ a_j w_j of independent sub-Gaussian(c) entries is sub-Gaussian(s c) when Σ a_j² ≤ s. -/
lemma hasSubgaussianMGF_linear (hν : ∀ i, HasSubgaussianMGF id c (ν i)) (a : Fin n → ℝ) {s : NNReal}
    (hs : ∑ j, a j ^ 2 ≤ s) : HasSubgaussianMGF (fun w : Fin n → ℝ => ∑ j, a j * w j) (s * c) (Measure.pi ν) := by
  have hcoord : ∀ k, HasSubgaussianMGF (fun w : Fin n → ℝ => w k) c (Measure.pi ν) := fun k => by
    refine (HasSubgaussianMGF.of_map (Y := fun w : Fin n → ℝ => w k) (X := id)
      (measurable_pi_apply k).aemeasurable ?_ :
        HasSubgaussianMGF (id ∘ fun w : Fin n → ℝ => w k) c (Measure.pi ν))
    rw [(measurePreserving_eval ν k).map_eq]
    exact hν k
  have hsum := HasSubgaussianMGF.sum_of_iIndepFun
    (iIndepFun_pi (μ := ν) (X := fun k (x : ℝ) => a k * x) fun k => by fun_prop)
    (s := Finset.univ) fun k _ => (hcoord k).const_mul (a k)
  refine hasSubgaussianMGF_mono ?_ hsum
  rw [← NNReal.coe_le_coe, NNReal.coe_sum, NNReal.coe_mul]
  calc ∑ j, (((⟨a j ^ 2, sq_nonneg _⟩ : NNReal) * c : NNReal) : ℝ) = (∑ j, a j ^ 2) * c := by
        rw [Finset.sum_mul]
        simp only [NNReal.coe_mul, NNReal.coe_mk]
    _ ≤ s * c := by gcongr

end Sum

section Exp

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Z : Ω → ℝ} {c : NNReal}

lemma exp_abs_le (z : ℝ) : Real.exp |z| ≤ Real.exp z + Real.exp (-z) := by
  rcases abs_cases z with ⟨h, _⟩ | ⟨h, _⟩
  · rw [h]
    linarith [Real.exp_pos (-z)]
  · rw [h]
    linarith [Real.exp_pos z]

lemma integrable_exp_abs_mul (hZ : HasSubgaussianMGF Z c P) (t : ℝ) :
    Integrable (fun ω => Real.exp |t * Z ω|) P := by
  have h1 := hZ.integrable_exp_mul t
  have h2 := hZ.integrable_exp_mul (-t)
  refine (h1.add h2).mono' ?_ (ae_of_all _ fun ω => ?_)
  · exact (Real.continuous_exp.measurable.comp_aemeasurable
      (continuous_abs.measurable.comp_aemeasurable (hZ.aemeasurable.const_mul t))).aestronglyMeasurable
  · rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    simpa [neg_mul] using exp_abs_le (t * Z ω)

lemma integral_exp_abs_mul_le (hZ : HasSubgaussianMGF Z c P) (t : ℝ) :
    ∫ ω, Real.exp |t * Z ω| ∂P ≤ 2 * Real.exp (c * t ^ 2 / 2) := by
  have h1 := hZ.integrable_exp_mul t
  have h2 := hZ.integrable_exp_mul (-t)
  have hle := integral_mono (integrable_exp_abs_mul hZ t) (h1.add h2) fun ω => by
    simpa [neg_mul] using exp_abs_le (t * Z ω)
  simp only [Pi.add_apply] at hle
  rw [integral_add h1 h2] at hle
  have a1 := hZ.mgf_le t
  have a2 := hZ.mgf_le (-t)
  simp only [mgf, neg_sq, neg_mul] at a1 a2 hle
  linarith

end Exp

end TensorEngine.Programs.Univ
