import TensorEngine.Proofs.DepthRay.Basic
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.DepthRay.InitLimit.Row

/-! Gaussian moments of the relu block and of its rmsnorm row. -/

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

open scoped ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx stdG matsLaw)
open Programs.Stab (ms_nonneg)

section ReluMoments

variable (σ : NNReal)

lemma relu_pow_four_le (z : ℝ) : Ops.relu z ^ 4 ≤ z ^ 4 := by
  have := Rules.TrainedDeep.relu_sq_le z
  have h0 : 0 ≤ Ops.relu z ^ 2 := sq_nonneg _
  calc Ops.relu z ^ 4 = (Ops.relu z ^ 2) ^ 2 := by ring
    _ ≤ (z ^ 2) ^ 2 := by gcongr
    _ = z ^ 4 := by ring

lemma integrable_relu_sq : Integrable (fun z : ℝ => Ops.relu z ^ 2) (gaussianReal 0 σ) :=
  (integrable_gauss_pow σ 2).mono' (measurable_relu.pow_const 2).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact Rules.TrainedDeep.relu_sq_le z)

lemma integrable_relu_four : Integrable (fun z : ℝ => Ops.relu z ^ 4) (gaussianReal 0 σ) :=
  (integrable_gauss_pow σ 4).mono' (measurable_relu.pow_const 4).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact relu_pow_four_le z)

lemma gauss_relu_four : ∫ z, Ops.relu z ^ 4 ∂gaussianReal 0 σ = 3 / 2 * (σ : ℝ) ^ 2 := by
  have hneg : ∫ z, Ops.relu (-z) ^ 4 ∂gaussianReal 0 σ = ∫ z, Ops.relu z ^ 4 ∂gaussianReal 0 σ := by
    have := integral_map (μ := gaussianReal 0 σ) (φ := fun z : ℝ => -z) (f := fun z : ℝ => Ops.relu z ^ 4)
      measurable_neg.aemeasurable (measurable_relu.pow_const 4).aestronglyMeasurable
    rw [gaussianReal_map_neg, neg_zero] at this
    exact this.symm
  have hneg' : Integrable (fun z : ℝ => Ops.relu (-z) ^ 4) (gaussianReal 0 σ) := by
    refine (integrable_gauss_pow σ 4).mono' ((measurable_relu.comp measurable_neg).pow_const 4).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    have := relu_pow_four_le (-z)
    rwa [neg_pow, show ((-1 : ℝ) ^ 4) = 1 by norm_num, one_mul] at this
  have hsum : ∫ z, (Ops.relu z ^ 4 + Ops.relu (-z) ^ 4) ∂gaussianReal 0 σ = 3 * (σ : ℝ) ^ 2 := by
    simp_rw [relu_pow_four_add]
    exact (integral_gauss_pow σ).2.2.2.2
  rw [integral_add (integrable_relu_four σ) hneg', hneg] at hsum
  linarith

end ReluMoments

section ReluRow

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

/-- ms(relu(Z r/√n)). -/
def reluM (r : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) : ℝ := (∑ i, Ops.relu (rowg r Z i) ^ 2) / n

/-- relu(g)² − ms r/2, the centred row statistic of the relu branch. -/
def reluA (r : Fin n → ℝ) (g : ℝ) : ℝ := Ops.relu g ^ 2 - ms r / 2

lemma measurable_reluA (r : Fin n → ℝ) : Measurable (reluA r) := by
  unfold reluA
  exact (measurable_relu.pow_const 2).sub measurable_const

lemma integral_relu_row (r : Fin n → ℝ) (i : Fin n) :
    ∫ Z, Ops.relu (rowg r Z i) ^ 2 ∂γn = ms r / 2 := by
  rw [integral_rowg r i (φ := fun z => Ops.relu z ^ 2) (measurable_relu.pow_const 2), gaussian_relu_sq]
  simp only [coe_msN]
  ring

lemma integral_relu_row_four (r : Fin n → ℝ) (i : Fin n) :
    ∫ Z, Ops.relu (rowg r Z i) ^ 4 ∂γn = 3 / 2 * ms r ^ 2 := by
  rw [integral_rowg r i (φ := fun z => Ops.relu z ^ 4) (measurable_relu.pow_const 4), gauss_relu_four]
  simp only [coe_msN]

lemma integrable_relu_row (r : Fin n → ℝ) (i : Fin n) :
    Integrable (fun Z => Ops.relu (rowg r Z i) ^ 2) γn :=
  integrable_rowg r i (φ := fun z => Ops.relu z ^ 2) (measurable_relu.pow_const 2) (integrable_relu_sq _)

lemma integral_reluA (r : Fin n → ℝ) (i : Fin n) : ∫ Z, reluA r (rowg r Z i) ∂γn = 0 := by
  unfold reluA
  rw [integral_sub (integrable_relu_row r i) (integrable_const _), integral_relu_row r i]
  simp

lemma integrable_reluA_sq (r : Fin n → ℝ) (i : Fin n) :
    Integrable (fun Z => reluA r (rowg r Z i) ^ 2) γn := by
  refine integrable_rowg r i ((measurable_reluA r).pow_const 2) ?_
  have e : (fun z : ℝ => reluA r z ^ 2) = fun z => Ops.relu z ^ 4 - ms r * Ops.relu z ^ 2 + (ms r / 2) ^ 2 := by
    funext z
    unfold reluA
    ring
  rw [e]
  have h1 : Integrable (fun z : ℝ => Ops.relu z ^ 4 - ms r * Ops.relu z ^ 2) (gaussianReal 0 (msN r)) :=
    (integrable_relu_four _).sub ((integrable_relu_sq _).const_mul _)
  exact h1.fun_add (integrable_const _)

lemma integral_reluA_sq (r : Fin n → ℝ) (i : Fin n) :
    ∫ Z, reluA r (rowg r Z i) ^ 2 ∂γn = 5 / 4 * ms r ^ 2 := by
  have e : ∀ Z, reluA r (rowg r Z i) ^ 2
      = Ops.relu (rowg r Z i) ^ 4 - ms r * Ops.relu (rowg r Z i) ^ 2 + (ms r / 2) ^ 2 := fun Z => by
    unfold reluA
    ring
  simp only [e]
  have i4 : Integrable (fun Z => Ops.relu (rowg r Z i) ^ 4) γn :=
    integrable_rowg r i (φ := fun z => Ops.relu z ^ 4) (measurable_relu.pow_const 4) (integrable_relu_four _)
  have i5 : Integrable (fun Z => Ops.relu (rowg r Z i) ^ 4 - ms r * Ops.relu (rowg r Z i) ^ 2) γn :=
    i4.sub ((integrable_relu_row r i).const_mul _)
  rw [integral_add i5 (integrable_const _),
    integral_sub i4 ((integrable_relu_row r i).const_mul _), integral_const_mul, integral_relu_row r i,
    integral_relu_row_four r i]
  simp
  ring

lemma memLp_reluA (r : Fin n → ℝ) (i : Fin n) : MemLp (fun Z => reluA r (rowg r Z i)) 2 γn :=
  (memLp_two_iff_integrable_sq ((measurable_reluA r).comp (measurable_rowg r i)).aestronglyMeasurable).2
    (integrable_reluA_sq r i)

lemma reluM_sub (hn : 0 < n) (r : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) :
    reluM r Z - ms r / 2 = (∑ i, reluA r (rowg r Z i)) / n := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  unfold reluM reluA
  rw [Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

lemma integrable_reluM (r : Fin n → ℝ) : Integrable (reluM r) γn :=
  (integrable_finsetSum _ fun i _ => integrable_relu_row r i).div_const _

/-- E ms(relu(Z r/√n)) = ms r / 2. -/
lemma integral_reluM (hn : 0 < n) (r : Fin n → ℝ) : ∫ Z, reluM r Z ∂γn = ms r / 2 := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  unfold reluM
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_relu_row r i]
  simp only [integral_relu_row r, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- Var ms(relu(Z r/√n)) = 5 (ms r)²/(4n). -/
lemma integral_reluM_var (hn : 0 < n) (r : Fin n → ℝ) :
    ∫ Z, (reluM r Z - ms r / 2) ^ 2 ∂γn = 5 / 4 * ms r ^ 2 / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h := integral_rowAvg_sq r (q := fun _ => reluA r) (fun _ => measurable_reluA r) (memLp_reluA r)
    (integral_reluA r)
  simp only [integral_reluA_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  simp_rw [reluM_sub hn]
  rw [h]
  field_simp

lemma integrable_reluM_var (hn : 0 < n) (r : Fin n → ℝ) :
    Integrable (fun Z => (reluM r Z - ms r / 2) ^ 2) γn := by
  have : MemLp (fun Z => reluM r Z - ms r / 2) 2 γn := by
    simp_rw [reluM_sub hn]
    exact memLp_rowAvg r (q := fun _ => reluA r) (memLp_reluA r)
  exact this.integrable_sq

lemma reluM_sq_eq (r : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) :
    reluM r Z ^ 2 = (reluM r Z - ms r / 2) ^ 2 + ms r * reluM r Z - (ms r / 2) ^ 2 := by ring

lemma integrable_reluM_sq (hn : 0 < n) (r : Fin n → ℝ) : Integrable (fun Z => reluM r Z ^ 2) γn := by
  simp only [reluM_sq_eq]
  exact ((integrable_reluM_var hn r).fun_add ((integrable_reluM r).const_mul _)).sub (integrable_const _)

lemma integral_reluM_sq (hn : 0 < n) (r : Fin n → ℝ) :
    ∫ Z, reluM r Z ^ 2 ∂γn = 5 / 4 * ms r ^ 2 / n + ms r ^ 2 / 4 := by
  simp only [reluM_sq_eq]
  have i1 : Integrable (fun Z => (reluM r Z - ms r / 2) ^ 2 + ms r * reluM r Z) γn :=
    (integrable_reluM_var hn r).fun_add ((integrable_reluM r).const_mul _)
  have i2 : Integrable (fun Z => ms r * reluM r Z) γn := (integrable_reluM r).const_mul _
  rw [integral_sub i1 (integrable_const _), integral_add (integrable_reluM_var hn r) i2, integral_reluM_var hn r,
    integral_const_mul, integral_reluM hn r]
  simp
  ring

end ReluRow

end TensorEngine.DepthRay
