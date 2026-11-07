import TensorEngine.Proofs.Readouts.AlignedAsymptotics
import TensorEngine.Proofs.Readouts.AlignedUpdate
import Mathlib.Probability.StrongLaw
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution

/-!
# A Gaussian alignment witness

For an update aligned with its input, `v = x` with i.i.d. standard Gaussian coordinates, `Q_d = mean(x_i²)`
is tight (Markov) and tends to `1` almost surely (strong law), hence in law: the hypotheses of
`aligned_change_vanishes`, `aligned_change_not_tight` and `aligned_change_diverges` hold with `M = 1`.
-/

namespace TensorEngine.Readouts

open MeasureTheory Filter Topology ProbabilityTheory

/-- I.i.d. standard Gaussian coordinates. -/
noncomputable abbrev gaussianSeq : Measure (ℕ → ℝ) := Measure.infinitePi fun _ => gaussianReal 0 1

/-- The self-alignment `Q_d(x, x)` of the first `d` coordinates. -/
noncomputable abbrev selfAlignment (d : ℕ) (ω : ℕ → ℝ) : ℝ := Q d (fun i => ω i) (fun i => ω i)

private lemma map_coord (i : ℕ) : gaussianSeq.map (fun ω => ω i) = gaussianReal 0 1 :=
  Measure.infinitePi_map_eval _ i

private lemma integrable_sq_coord (i : ℕ) : Integrable (fun ω : ℕ → ℝ => ω i ^ 2) gaussianSeq := by
  have h : Integrable (fun x : ℝ => x ^ 2) (gaussianSeq.map fun ω => ω i) := by
    rw [map_coord]
    simpa using (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable_sq
  exact h.comp_measurable (measurable_pi_apply i)

private lemma integral_sq_coord (i : ℕ) : ∫ ω, ω i ^ 2 ∂gaussianSeq = 1 := by
  have hv := variance_of_integral_eq_zero (μ := gaussianReal 0 1) (X := fun x : ℝ => x) aemeasurable_id'
    (by simp [integral_id_gaussianReal])
  rw [variance_fun_id_gaussianReal] at hv
  have h := integral_map (μ := gaussianSeq) (measurable_pi_apply i).aemeasurable
    (by fun_prop : AEStronglyMeasurable (fun x : ℝ => x ^ 2) (gaussianSeq.map fun ω => ω i))
  rw [map_coord] at h
  rw [← h, ← hv]
  simp

private lemma measurable_selfAlignment (d : ℕ) : Measurable (selfAlignment d) := by
  unfold selfAlignment Q
  fun_prop

private lemma selfAlignment_nonneg (d : ℕ) (ω : ℕ → ℝ) : 0 ≤ selfAlignment d ω := by
  unfold selfAlignment Q
  exact mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => mul_self_nonneg _)

private lemma integral_selfAlignment_le (d : ℕ) : ∫ ω, selfAlignment d ω ∂gaussianSeq ≤ 1 := by
  unfold selfAlignment Q
  rw [integral_const_mul, integral_finsetSum _ fun i _ => by simpa [sq] using integrable_sq_coord i]
  simp only [← sq, integral_sq_coord, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_one]
  rcases eq_or_ne (d : ℝ) 0 with h | h <;> simp [h]

private lemma selfAlignment_tight : BoundedInProb gaussianSeq selfAlignment := by
  intro ε hε
  refine ⟨ε⁻¹, fun d => ?_⟩
  have hint : Integrable (selfAlignment d) gaussianSeq := by
    unfold selfAlignment Q
    exact (integrable_finsetSum _ fun i _ => by simpa [sq] using integrable_sq_coord i).const_mul _
  have hmarkov := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ (selfAlignment_nonneg d)) hint ε⁻¹
  have hreal : gaussianSeq.real {ω | ε⁻¹ ≤ selfAlignment d ω} ≤ ε := by
    have h := hmarkov.trans (integral_selfAlignment_le d)
    rwa [← le_div_iff₀' (inv_pos.mpr hε), div_inv_eq_mul, one_mul] at h
  calc gaussianSeq {ω | ε⁻¹ < |selfAlignment d ω|}
      ≤ gaussianSeq {ω | ε⁻¹ ≤ selfAlignment d ω} := measure_mono fun ω hω => by
        simp only [Set.mem_ofPred_eq, abs_of_nonneg (selfAlignment_nonneg d ω)] at hω ⊢
        exact hω.le
    _ = ENNReal.ofReal (gaussianSeq.real {ω | ε⁻¹ ≤ selfAlignment d ω}) := by
        rw [ofReal_measureReal]
    _ ≤ ENNReal.ofReal ε := ENNReal.ofReal_le_ofReal hreal

private lemma selfAlignment_ae_tendsto :
    ∀ᵐ ω ∂gaussianSeq, Tendsto (fun d => selfAlignment d ω) atTop (𝓝 1) := by
  have hindep := iIndepFun_infinitePi (P := fun _ : ℕ => gaussianReal 0 1)
    (X := fun _ (x : ℝ) => x ^ 2) (fun _ => by fun_prop)
  have hident : ∀ i, IdentDistrib (fun ω : ℕ → ℝ => ω i ^ 2) (fun ω => ω 0 ^ 2) gaussianSeq gaussianSeq :=
    fun i => (show IdentDistrib (fun ω : ℕ → ℝ => ω i) (fun ω => ω 0) gaussianSeq gaussianSeq from
      ⟨(measurable_pi_apply i).aemeasurable, (measurable_pi_apply 0).aemeasurable, by
        rw [map_coord, map_coord]⟩).comp (by fun_prop : Measurable fun x : ℝ => x ^ 2)
  have h := strong_law_ae (μ := gaussianSeq) (fun i ω => ω i ^ 2) (integrable_sq_coord 0)
    (fun i j hij => hindep.indepFun hij) hident
  filter_upwards [h] with ω hω
  rw [integral_sq_coord] at hω
  convert hω using 2 with d
  simp [selfAlignment, Q, Fin.sum_univ_eq_sum_range (fun i => ω i * ω i), sq]

/-- `Q_d(x, x)` for i.i.d. standard Gaussian `x` is measurable, tight and converges in law to `1`. -/
theorem selfAlignment_witness :
    (∀ d, Measurable (selfAlignment d)) ∧ BoundedInProb gaussianSeq selfAlignment ∧
      Tendsto (fun d => ProbabilityMeasure.map (⟨gaussianSeq, inferInstance⟩ : ProbabilityMeasure (ℕ → ℝ))
          (selfAlignment d)) atTop
        (𝓝 (ProbabilityMeasure.map (⟨gaussianSeq, inferInstance⟩ : ProbabilityMeasure (ℕ → ℝ))
          (fun _ => (1 : ℝ)))) :=
  ⟨measurable_selfAlignment, selfAlignment_tight,
    (tendstoInDistribution_of_ae_tendsto (fun d => (measurable_selfAlignment d).aemeasurable)
      aemeasurable_const selfAlignment_ae_tendsto).tendsto⟩

end TensorEngine.Readouts
