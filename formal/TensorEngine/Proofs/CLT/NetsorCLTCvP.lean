/- Domination and transport for convergence in probability. -/
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A random variable dominated by one that vanishes in probability, outside an event of vanishing
    probability, vanishes in probability. -/
lemma cvp_zero_of_dom {X U Z : ∀ n, Ω n → ℝ} {c δ : ℝ} (hδ : 0 < δ) (hZ : CvP μ Z c)
    (hU : CvP μ U 0) (hdom : ∀ n ω, |Z n ω - c| < δ → |X n ω| ≤ |U n ω|) : CvP μ X 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using (hZ δ hδ).add (hU ε hε)) (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => ?_)
  refine (measure_mono fun ω hω => ?_).trans (measure_union_le _ _)
  simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
  by_cases h : |Z n ω - c| < δ
  · exact Or.inr (hω.trans (hdom n ω h))
  · exact Or.inl (not_lt.1 h)

/-- A deterministic sequence tending to 0 vanishes in probability. -/
lemma cvp_of_tendsto {b : ℕ → ℝ} (hb : Tendsto b atTop (𝓝 0)) : CvP μ (fun n _ => b n) 0 := by
  refine CvP.of_le (fun _ _ => 0) (fun _ _ => tendsto_const_nhds) fun ε hε => ?_
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.mp hb ε hε
  filter_upwards [eventually_ge_atTop N] with n hn
  have he : ¬ ε ≤ |b n - 0| := by
    simpa only [Real.dist_eq] using (not_le_of_gt (hN n hn))
  have hempty : {ω : Ω n | ε ≤ |b n - 0|} = ∅ := Set.eq_empty_of_forall_notMem fun ω => he
  rw [hempty, measure_empty]

/-- A statistic of the first factor vanishes in probability under the product law as well. -/
lemma cvp_prod_fst {B : ℕ → Type*} [∀ n, MeasurableSpace (B n)] [∀ n, IsProbabilityMeasure (μ n)]
    (ν : ∀ n, Measure (B n)) [∀ n, IsProbabilityMeasure (ν n)] {X : ∀ n, Ω n → ℝ} {c : ℝ}
    (h : CvP μ X c) : CvP (fun n => (μ n).prod (ν n)) (fun n p => X n p.1) c :=
  CvP.transport (Ω' := fun n => Ω n × B n) (μ' := fun n => (μ n).prod (ν n)) (f := fun n p => p.1)
    (fun n => measurable_fst) (fun n => by rw [Measure.map_fst_prod, measure_univ, one_smul]) h

end TensorEngine.CLT
