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

lemma momentConst_nonneg (B q : ℕ) (c : NNReal) : 0 ≤ momentConst B q c := by
  unfold momentConst
  positivity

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
    (c := fun k => (a k ^ 2).toNNReal * c) (s := Finset.univ) fun k _ =>
      hasSubgaussianMGF_mono (le_of_eq (NNReal.eq (by
        simp only [NNReal.coe_mul, Real.coe_toNNReal _ (sq_nonneg _)]
        rfl))) ((hcoord k).const_mul (a k))
  refine hasSubgaussianMGF_mono ?_ hsum
  rw [← NNReal.coe_le_coe]
  push_cast
  rw [← Finset.sum_mul]
  refine mul_le_mul_of_nonneg_right (le_trans (le_of_eq ?_) hs) c.2
  exact Finset.sum_congr rfl fun j _ => Real.coe_toNNReal _ (sq_nonneg _)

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

section Vector

variable {B : ℕ}

lemma norm_pi_cases (Y : Fin B → ℝ) : ‖Y‖ = 0 ∨ ∃ b, ‖Y‖ = |Y b| := by
  rcases isEmpty_or_nonempty (Fin B) with h | h
  · left
    exact norm_eq_zero.2 (Subsingleton.elim _ _)
  · obtain ⟨b, -, hb⟩ := Finset.exists_max_image Finset.univ (fun b => ‖Y b‖) Finset.univ_nonempty
    right
    refine ⟨b, le_antisymm ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun b' => hb b' (Finset.mem_univ _)) ?_⟩
    simpa using norm_le_pi_norm Y b

lemma exp_norm_le (Y : Fin B → ℝ) {t : ℝ} (ht : 0 ≤ t) :
    Real.exp (t * ‖Y‖) ≤ 1 + ∑ b, Real.exp |t * Y b| := by
  rcases norm_pi_cases Y with h | ⟨b, h⟩
  · rw [h]
    simp only [mul_zero, Real.exp_zero, le_add_iff_nonneg_right]
    exact Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  · rw [h, show t * |Y b| = |t * Y b| by rw [abs_mul, abs_of_nonneg ht]]
    have := Finset.single_le_sum (f := fun b => Real.exp |t * Y b|) (fun _ _ => (Real.exp_pos _).le)
      (Finset.mem_univ b)
    linarith

/-- Pointwise: (1 + ‖Y‖)^q ≤ v^q q! e (1 + Σ_b exp |Y_b / v|) for v ≥ 1. -/
lemma one_add_norm_pow_le (Y : Fin B → ℝ) {v : ℝ} (hv : 1 ≤ v) (q : ℕ) :
    (1 + ‖Y‖) ^ q ≤ v ^ q * (q.factorial * Real.exp 1 * (1 + ∑ b, Real.exp |(1 / v) * Y b|)) := by
  have hv0 : 0 < v := by linarith
  have hx : 0 ≤ (1 / v) * ‖Y‖ := by positivity
  have h1 : 1 + ‖Y‖ ≤ v * (1 + (1 / v) * ‖Y‖) := by
    rw [mul_add, ← mul_assoc, mul_one_div_cancel hv0.ne', one_mul, mul_one]
    linarith
  have h2 : (1 + (1 / v) * ‖Y‖) ^ q ≤ q.factorial * Real.exp (1 + (1 / v) * ‖Y‖) := by
    have := Real.pow_div_factorial_le_exp (1 + (1 / v) * ‖Y‖) (by linarith) q
    rw [div_le_iff₀ (by positivity)] at this
    linarith
  calc (1 + ‖Y‖) ^ q ≤ (v * (1 + (1 / v) * ‖Y‖)) ^ q := by gcongr
    _ = v ^ q * (1 + (1 / v) * ‖Y‖) ^ q := mul_pow _ _ _
    _ ≤ v ^ q * (q.factorial * Real.exp (1 + (1 / v) * ‖Y‖)) := by gcongr
    _ = v ^ q * (q.factorial * Real.exp 1 * Real.exp ((1 / v) * ‖Y‖)) := by
      rw [Real.exp_add]
      ring
    _ ≤ v ^ q * (q.factorial * Real.exp 1 * (1 + ∑ b, Real.exp |(1 / v) * Y b|)) := by
      gcongr
      exact exp_norm_le Y (by positivity)

end Vector

section Moment

variable {n B : ℕ} {ν : Fin n → Measure ℝ} [∀ i, IsProbabilityMeasure (ν i)] {c : NNReal}

lemma continuous_wsum (X : Fin n → Fin B → ℝ) : Continuous (wsum X) :=
  continuous_pi fun _ => continuous_finsetSum _ fun j _ => (continuous_apply j).mul continuous_const

/-- Coordinate b of the weighted sum is sub-Gaussian with proxy (Σ_j ‖X_j‖²) c. -/
lemma hasSubgaussianMGF_wsum (hν : ∀ i, HasSubgaussianMGF id c (ν i)) (X : Fin n → Fin B → ℝ) (b : Fin B) :
    HasSubgaussianMGF (fun w => wsum X w b) ((∑ j, ‖X j‖ ^ 2).toNNReal * c) (Measure.pi ν) := by
  have hS : 0 ≤ ∑ j, ‖X j‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have := hasSubgaussianMGF_linear hν (fun j => X j b) (s := (∑ j, ‖X j‖ ^ 2).toNNReal) (by
    rw [Real.coe_toNNReal _ hS]
    refine Finset.sum_le_sum fun j _ => ?_
    have := norm_le_pi_norm (X j) b
    rw [Real.norm_eq_abs] at this
    exact sq_le_sq' (by linarith [abs_nonneg (X j b), le_abs_self (X j b), neg_abs_le (X j b)]) (by
      linarith [le_abs_self (X j b)]))
  simpa [wsum, mul_comm] using this

/-- **Moments of the weighted sum.** -/
theorem moment_wsum (hν : ∀ i, HasSubgaussianMGF id c (ν i)) (q : ℕ) (X : Fin n → Fin B → ℝ) :
    Integrable (fun w => (1 + ‖wsum X w‖) ^ q) (Measure.pi ν) ∧
      ∫ w, (1 + ‖wsum X w‖) ^ q ∂Measure.pi ν ≤ momentConst B q c * (1 + ∑ j, ‖X j‖ ^ 2) ^ q := by
  set S := ∑ j, ‖X j‖ ^ 2 with hSdef
  have hS : 0 ≤ S := Finset.sum_nonneg fun _ _ => sq_nonneg _
  set v := 1 + S with hv
  have hv1 : 1 ≤ v := by linarith
  have hexp : ∀ b, Integrable (fun w => Real.exp |(1 / v) * wsum X w b|) (Measure.pi ν) := fun b =>
    integrable_exp_abs_mul (hasSubgaussianMGF_wsum hν X b) _
  have hbound : ∀ b, ∫ w, Real.exp |(1 / v) * wsum X w b| ∂Measure.pi ν ≤ 2 * Real.exp (c / 2) := by
    intro b
    refine (integral_exp_abs_mul_le (hasSubgaussianMGF_wsum hν X b) _).trans ?_
    gcongr
    rw [NNReal.coe_mul, Real.coe_toNNReal _ hS]
    have hv0 : 0 < v := by linarith
    have : S * (1 / v) ^ 2 ≤ 1 := by
      rw [one_div, inv_pow, ← div_eq_mul_inv, div_le_one (by positivity)]
      nlinarith
    calc S * (c : ℝ) * (1 / v) ^ 2 = (S * (1 / v) ^ 2) * c := by ring
      _ ≤ 1 * (c : ℝ) := by gcongr
      _ = c := one_mul _
  have hpt : ∀ w, (1 + ‖wsum X w‖) ^ q ≤
      v ^ q * (q.factorial * Real.exp 1 * (1 + ∑ b, Real.exp |(1 / v) * wsum X w b|)) :=
    fun w => one_add_norm_pow_le (wsum X w) hv1 q
  have hsumint : Integrable (fun w => 1 + ∑ b, Real.exp |(1 / v) * wsum X w b|) (Measure.pi ν) :=
    (integrable_const 1).add (integrable_finsetSum _ fun b _ => hexp b)
  have hRint : Integrable (fun w => v ^ q * (q.factorial * Real.exp 1 *
      (1 + ∑ b, Real.exp |(1 / v) * wsum X w b|))) (Measure.pi ν) :=
    (hsumint.const_mul _).const_mul _
  have hLint : Integrable (fun w => (1 + ‖wsum X w‖) ^ q) (Measure.pi ν) := by
    refine hRint.mono' ?_ (ae_of_all _ fun w => ?_)
    · exact ((continuous_const.add (continuous_norm.comp (continuous_wsum X))).pow q).aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact hpt w
  refine ⟨hLint, (integral_mono hLint hRint hpt).trans ?_⟩
  rw [integral_const_mul, integral_const_mul, integral_add (integrable_const _)
    (integrable_finsetSum _ fun b _ => hexp b), integral_finsetSum _ fun b _ => hexp b, integral_const]
  simp only [probReal_univ, one_smul]
  have hsum : ∑ b, ∫ w, Real.exp |(1 / v) * wsum X w b| ∂Measure.pi ν ≤ B * (2 * Real.exp (c / 2)) := by
    refine (Finset.sum_le_sum fun b _ => hbound b).trans ?_
    simp
  unfold momentConst
  rw [mul_comm]
  gcongr
  have := Real.exp_pos 1
  nlinarith [mul_le_mul_of_nonneg_left hsum (mul_nonneg (Nat.cast_nonneg q.factorial) this.le)]

end Moment

end TensorEngine.Programs.Univ
