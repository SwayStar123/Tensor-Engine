/- Conditional law of large numbers over the rows of one matrix (task 41), finite n. Given the inputs X_j ∈ ℝ^B
   (deterministic: the other matrices are fixed), row i of an n × n iid array has G-vars S_i = Σ_j W_ij X_j, independent
   across i. For row functions f_i with finite second moment, Chebyshev bounds the deviation of (1/n) Σ_i f_i(S_i)
   from its mean by (ε n)⁻² Σ_i E f_i(S_i)². Each coordinate of S_i is sub-Gaussian when the entries are
   (`hasSubgaussianMGF_rowS`). -/
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Univ.SubGaussian

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

variable {n B : ℕ}

/-- The G-vars of one row w of the matrix at inputs X: (S w)_b = Σ_j w_j X_j b. -/
def rowS (X : Fin n → Fin B → ℝ) (w : Fin n → ℝ) : Fin B → ℝ := fun b => ∑ j, w j * X j b

lemma measurable_rowS (X : Fin n → Fin B → ℝ) : Measurable (rowS X) := by
  refine measurable_pi_iff.2 fun b => ?_
  exact Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).mul_const _

section Law

variable (μ : Measure ℝ) [IsProbabilityMeasure μ]

/-- Row i of a block array has the law of one row. -/
lemma map_row (i : Fin n) : (blockLaw μ n).map (fun W => W i) = rowLaw μ n :=
  (measurePreserving_eval (fun _ : Fin n => rowLaw μ n) i).map_eq

/-- A function of row i, integrated over the array. -/
lemma integral_row (i : Fin n) {g : (Fin n → ℝ) → ℝ} (hg : Measurable g) :
    ∫ W, g (W i) ∂blockLaw μ n = ∫ w, g w ∂rowLaw μ n := by
  rw [← map_row μ i, integral_map (measurable_pi_apply i).aemeasurable hg.aestronglyMeasurable]

lemma integrable_row (i : Fin n) {g : (Fin n → ℝ) → ℝ} (hg : Measurable g) :
    Integrable (fun W => g (W i)) (blockLaw μ n) ↔ Integrable g (rowLaw μ n) := by
  rw [← map_row μ i, integrable_map_measure hg.aestronglyMeasurable (measurable_pi_apply i).aemeasurable]
  rfl

/-- **Conditional LLN.** The rows of the array are independent, so for row functions f_i the average
    (1/n) Σ_i f_i(S_i) deviates from (1/n) Σ_i E f_i(S_i) by ε with probability at most
    (ε n)⁻² Σ_i E f_i(S_i)². -/
theorem rows_lln (X : Fin n → Fin B → ℝ) {f : Fin n → (Fin B → ℝ) → ℝ} (hf : ∀ i, Measurable (f i))
    (hf2 : ∀ i, Integrable (fun w => f i (rowS X w) ^ 2) (rowLaw μ n)) {ε : ℝ} (hε : 0 < ε) :
    (blockLaw μ n).real {W | ε ≤ |(∑ i, f i (rowS X (W i))) / n
        - (∑ i, ∫ w, f i (rowS X w) ∂rowLaw μ n) / n|}
      ≤ (∑ i, ∫ w, f i (rowS X w) ^ 2 ∂rowLaw μ n) / (ε ^ 2 * n ^ 2) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Measure.real, not_le.2 hε]
  set Y : Fin n → (Fin n → Fin n → ℝ) → ℝ := fun i W => f i (rowS X (W i)) with hY
  have hm : ∀ i, Measurable fun w => f i (rowS X w) := fun i => (hf i).comp (measurable_rowS X)
  have hindep : iIndepFun Y (blockLaw μ n) :=
    iIndepFun_pi (μ := fun _ : Fin n => rowLaw μ n) (X := fun i w => f i (rowS X w))
      fun i => (hm i).aemeasurable
  have hmem : ∀ i, MemLp (Y i) 2 (blockLaw μ n) := fun i => by
    refine (memLp_two_iff_integrable_sq ((hm i).comp (measurable_pi_apply i)).aestronglyMeasurable).2 ?_
    exact (integrable_row μ i ((hm i).pow_const 2)).2 (hf2 i)
  have hE : ∀ i, ∫ W, Y i W ∂blockLaw μ n = ∫ w, f i (rowS X w) ∂rowLaw μ n := fun i =>
    integral_row μ i (hm i)
  have hEsq : ∀ i, ∫ W, Y i W ^ 2 ∂blockLaw μ n = ∫ w, f i (rowS X w) ^ 2 ∂rowLaw μ n := fun i =>
    integral_row μ i ((hm i).pow_const 2)
  have hnε : 0 < n * ε := mul_pos (Nat.cast_pos.2 hn) hε
  have hsum : MemLp (∑ i, Y i) 2 (blockLaw μ n) := memLp_finsetSum' _ fun i _ => hmem i
  have hcheb := meas_ge_le_variance_div_sq hsum hnε
  have hmean : (blockLaw μ n)[∑ i, Y i] = ∑ i, ∫ w, f i (rowS X w) ∂rowLaw μ n := by
    simp only [Finset.sum_apply]
    rw [integral_finsetSum _ fun i _ => (hmem i).integrable (by norm_num)]
    exact Finset.sum_congr rfl fun i _ => hE i
  have hvar : variance (∑ i, Y i) (blockLaw μ n) ≤ ∑ i, ∫ w, f i (rowS X w) ^ 2 ∂rowLaw μ n := by
    rw [IndepFun.variance_sum (fun i _ => hmem i) fun i _ j _ hij => hindep.indepFun hij]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← hEsq i]
    exact variance_le_expectation_sq (hmem i).aestronglyMeasurable
  have hset : {W | ε ≤ |(∑ i, f i (rowS X (W i))) / n - (∑ i, ∫ w, f i (rowS X w) ∂rowLaw μ n) / n|}
      = {W | n * ε ≤ |(∑ i, Y i) W - (blockLaw μ n)[∑ i, Y i]|} := by
    ext W
    simp only [Set.mem_ofPred_eq]
    rw [hmean]
    simp only [Finset.sum_apply, hY]
    rw [← sub_div, abs_div, Nat.abs_cast, mul_comm, le_div_iff₀ (Nat.cast_pos.2 hn)]
  rw [hset]
  refine ENNReal.toReal_le_of_le_ofReal (by positivity) (hcheb.trans (ENNReal.ofReal_le_ofReal ?_))
  rw [mul_pow, mul_comm]
  exact div_le_div_of_nonneg_right hvar (by positivity)

end Law

/-- Each coordinate b of the row G-vars is sub-Gaussian with proxy c Σ_j X_jb². -/
lemma hasSubgaussianMGF_rowS {μ : Measure ℝ} [IsProbabilityMeasure μ] {c : NNReal} (hc : HasSubgaussianMGF id c μ)
    (X : Fin n → Fin B → ℝ) (b : Fin B) :
    HasSubgaussianMGF (fun w => rowS X w b) (c * ∑ j, ‖X j b‖₊ ^ 2) (rowLaw μ n) := by
  have := hasSubgaussianMGF_form (ν := fun _ : Fin n => μ) (fun _ => hc) (e := id) Function.injective_id
    (fun j => X j b)
  simpa only [rowS, rowLaw, mul_comm, id_eq] using this

end TensorEngine.Programs.Univ
