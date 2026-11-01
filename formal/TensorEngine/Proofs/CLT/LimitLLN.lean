import TensorEngine.Proofs.CLT.VaryingLimit
import Mathlib.Analysis.SpecialFunctions.Sqrt

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
variable {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
variable {Ξ : Type*} [MeasurableSpace Ξ] {ν : Measure Ξ} [IsProbabilityMeasure ν]

/-- A distributional limit at a constant is convergence in probability, also on varying spaces. -/
theorem cvp_of_tendstoInDistribution_const {X : ∀ n, Ω n → ℝ} {c : ℝ}
    (hX : TendstoInDistribution X atTop (fun _ : Ξ => c) μ ν) : CvP μ X c := by
  intro ε hε
  let S : Set ℝ := {x | ε ≤ |x - c|}
  have hS : IsClosed S := isClosed_le continuous_const (continuous_abs.comp (continuous_id.sub continuous_const))
  have hc : c ∉ S := by simpa [S] using (not_le_of_gt hε)
  have h0 : (ν.map (fun _ : Ξ => c)) S = 0 := by
    rw [Measure.map_apply measurable_const hS.measurableSet]
    simp [Set.preimage, hc]
  have hboundary : (ν.map (fun _ : Ξ => c)) (frontier S) = 0 := by
    apply measure_mono_null hS.frontier_subset h0
  have ht := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' hX.tendsto hboundary
  simp only [ProbabilityMeasure.coe_mk, h0] at ht
  simpa only [Measure.map_apply_of_aemeasurable (hX.forall_aemeasurable _)
    hS.measurableSet, Set.preimage_ofPred_eq, S] using ht

/-- Any square-root scaled distributional limit forces the corresponding unscaled law of large numbers. -/
theorem cvp_of_sqrt_tendstoInDistribution {Q : ∀ n, Ω n → ℝ} {q : ℝ} {Z : Ξ → ℝ}
    (hQm : ∀ n, Measurable (Q n))
    (hQ : TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n * (Q n ω - q)) atTop Z μ ν) :
    CvP μ Q q := by
  let r : ℕ → ℝ := fun n => (Real.sqrt n)⁻¹
  have hr : Tendsto r atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have hrp : CvP μ (fun n _ => r n) 0 := by
    intro ε hε
    apply tendsto_const_nhds.congr'
    obtain ⟨N, hN⟩ := Metric.tendsto_atTop.mp hr ε hε
    filter_upwards [eventually_ge_atTop N] with n hn
    have he : ¬ ε ≤ |r n| := by
      simpa only [Real.dist_eq, sub_zero] using (not_le_of_gt (hN n hn))
    simp [he]
  have hs := varying_continuous_comp_prodMk_const hQ (fun _ => measurable_const) hrp
    (g := fun z : ℝ × ℝ => z.1 * z.2 + q) (by fun_prop)
  have hlimit : TendstoInDistribution Q atTop (fun _ : Ξ => q) μ ν := by
    refine ⟨fun n => (hQm n).aemeasurable, measurable_const.aemeasurable, ?_⟩
    have ht := hs.tendsto
    simp only [mul_zero, zero_add] at ht
    refine ht.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    apply Subtype.ext
    change (μ n).map (fun ω => Real.sqrt n * (Q n ω - q) * r n + q) = (μ n).map (Q n)
    congr 1
    funext ω
    have hn' : Real.sqrt (n : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by exact_mod_cast hn))
    dsimp [r]
    field_simp [hn']
    ring
  exact cvp_of_tendstoInDistribution_const hlimit

#print axioms cvp_of_tendstoInDistribution_const
#print axioms cvp_of_sqrt_tendstoInDistribution

end TensorEngine.CLT
