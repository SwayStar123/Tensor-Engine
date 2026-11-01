import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

/-- Continuity at a deterministic limit suffices for the probability mapping theorem. -/
lemma continuousAt_comp_tendstoInMeasure_const {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) {u : ℕ → Ω → ℝ} {q : ℝ}
    (hu : TendstoInMeasure μ u atTop (fun _ => q)) {g : ℝ → ℝ}
    (hg : ContinuousAt g q) :
    TendstoInMeasure μ (fun n ω => g (u n ω)) atTop (fun _ => g q) := by
  rw [tendstoInMeasure_iff_dist] at hu ⊢
  intro ε hε
  obtain ⟨δ, hδ, hclose⟩ := Metric.continuousAt_iff.1 hg ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (hu δ hδ) (fun _ => zero_le) ?_
  intro n
  apply measure_mono
  intro ω hω
  by_contra hnot
  have hd : dist (u n ω) q < δ := lt_of_not_ge hnot
  exact (not_lt_of_ge hω) (hclose hd)

/-- The secant slope, filled in with the derivative at its removable singularity. -/
def deltaSlope (G : ℝ → ℝ) (q d : ℝ) : ℝ → ℝ :=
  Function.update (fun x => (G x - G q) / (x - q)) q d

lemma deltaSlope_at (G : ℝ → ℝ) (q d : ℝ) : deltaSlope G q d q = d := by
  simp [deltaSlope]

lemma measurable_deltaSlope {G : ℝ → ℝ} (hG : Measurable G) (q d : ℝ) :
    Measurable (deltaSlope G q d) := by
  have h : Measurable (fun x : ℝ => if x = q then d else (G x - G q) / (x - q)) :=
    Measurable.ite (measurableSet_eq_fun measurable_id measurable_const) measurable_const
      ((hG.sub_const _).div (measurable_id.sub_const _))
  have heq : deltaSlope G q d = (fun x => if x = q then d else (G x - G q) / (x - q)) := by
    funext x
    simp [deltaSlope, Function.update_apply]
  rw [heq]
  exact h

lemma deltaSlope_mul_sub (G : ℝ → ℝ) (q d x : ℝ) :
    deltaSlope G q d x * (x - q) = G x - G q := by
  by_cases hx : x = q
  · subst x
    simp
  · rw [deltaSlope, Function.update_of_ne hx]
    exact div_mul_cancel₀ _ (sub_ne_zero.mpr hx)

lemma deltaSlope_tendstoInMeasure {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) {u : ℕ → Ω → ℝ} {q d : ℝ} {G : ℝ → ℝ}
    (hu : TendstoInMeasure μ u atTop (fun _ => q)) (hG : HasDerivAt G d q) :
    TendstoInMeasure μ (fun n ω => deltaSlope G q d (u n ω)) atTop (fun _ => d) := by
  have h := continuousAt_comp_tendstoInMeasure_const μ hu hG.continuousAt_div
  simpa [deltaSlope] using h

section Delta

variable {Ω Ξ : Type*} [MeasurableSpace Ω] [MeasurableSpace Ξ]
variable (μ : Measure Ω) [IsProbabilityMeasure μ] (ν : Measure Ξ) [IsProbabilityMeasure ν]
variable {u : ℕ → Ω → ℝ} {q d : ℝ} {G : ℝ → ℝ} (a : ℕ → ℝ)
variable (hum : ∀ n, Measurable (u n)) (hu : TendstoInMeasure μ u atTop (fun _ => q))
variable (hGm : Measurable G) (hG : HasDerivAt G d q)

include hum hu hGm hG

/-- The scalar delta method allows any normalization and a limit on a different probability space. -/
theorem delta_method {Z : Ξ → ℝ}
    (hX : TendstoInDistribution (fun n ω => a n * (u n ω - q)) atTop Z (fun _ => μ) ν) :
    TendstoInDistribution (fun n ω => a n * (G (u n ω) - G q)) atTop
      (fun ξ => d * Z ξ) (fun _ => μ) ν := by
  have hs := deltaSlope_tendstoInMeasure μ hu hG
  have hsm : ∀ n, AEMeasurable (fun ω => deltaSlope G q d (u n ω)) μ :=
    fun n => ((measurable_deltaSlope hGm q d).comp (hum n)).aemeasurable
  have h := hX.continuous_comp_prodMk_of_tendstoInMeasure_const
    (g := fun p : ℝ × ℝ => p.1 * p.2) (by fun_prop) hs hsm
  convert h using 1
  · funext n ω
    dsimp
    rw [← deltaSlope_mul_sub G q d (u n ω)]
    ring
  · funext ξ
    dsimp
    ring

/-- Joint delta method: preserve the input fluctuation while adding a second fluctuation component. -/
theorem joint_delta_method {noise : ℕ → Ω → ℝ} {Z : Ξ → ℝ × ℝ}
    (hX : TendstoInDistribution (fun n ω => (noise n ω, a n * (u n ω - q))) atTop Z
      (fun _ => μ) ν) :
    TendstoInDistribution
      (fun n ω => (a n * (u n ω - q), noise n ω + a n * (G (u n ω) - G q))) atTop
      (fun ξ => ((Z ξ).2, (Z ξ).1 + d * (Z ξ).2)) (fun _ => μ) ν := by
  have hs := deltaSlope_tendstoInMeasure μ hu hG
  have hsm : ∀ n, AEMeasurable (fun ω => deltaSlope G q d (u n ω)) μ :=
    fun n => ((measurable_deltaSlope hGm q d).comp (hum n)).aemeasurable
  have h := hX.continuous_comp_prodMk_of_tendstoInMeasure_const
    (g := fun p : (ℝ × ℝ) × ℝ => (p.1.2, p.1.1 + p.1.2 * p.2)) (by fun_prop) hs hsm
  convert h using 1
  · funext n ω
    dsimp
    congr 1
    rw [← deltaSlope_mul_sub G q d (u n ω)]
    ring
  · funext ξ
    dsimp
    congr 1
    ring

end Delta

#print axioms delta_method
#print axioms joint_delta_method

end TensorEngine.CLT
