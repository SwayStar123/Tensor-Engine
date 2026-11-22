import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.TPCor.TP2b.Network
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs

private def constantNetwork : Network 1 1 1 0 0 0 :=
  oneMomentNetwork id (fun _ => 0) (fun _ _ => 1)

abbrev OneLayerDraw (n : ℕ) := Parameters 1 1 0 0 (n + 1) → ℝ

abbrev oneLayerLaw (n : ℕ) := stdG (Parameters 1 1 0 0 (n + 1))

/-- Both physical layers train in this instance of [T:581-588]. -/
def constantFeatureOutput (n : ℕ) (u : OneLayerDraw n) : ℝ :=
  output constantNetwork u (fun _ _ => 1)

theorem constant_feature_law (n : ℕ) :
    (oneLayerLaw n).map (constantFeatureOutput n) = gaussianReal 0 1 := by
  sorry

/-- Both Gaussian tails recur on the independent product in the width index. -/
theorem constant_feature_oscillates :
    ∀ᵐ ω ∂Measure.infinitePi oneLayerLaw,
      (∃ᶠ n in atTop, constantFeatureOutput n (ω n) < -1) ∧
      (∃ᶠ n in atTop, 1 < constantFeatureOutput n (ω n)) := by
  sorry

/- TP2b, thm:main [T:597]: "Then, for any $\xi$ and $t$, $f_t(\xi)$ converges almost surely to a random variable
   $\mathring f_t(\xi)$ as width $\to \infty$, such that". Take t = 0, ξ = 1, one hidden layer with the smooth
   constant gate 1, independent standard Gaussian u,v, NTK factors 1 and 1/√n, unit-step SGD and zero loss. -/
/-- TP2b `thm:main` [T:597] fails on independent widths already at initialization. -/
theorem independent_widths_no_output_limit :
    ∀ᵐ ω ∂Measure.infinitePi oneLayerLaw, ¬ ∃ z : ℝ,
      Tendsto (fun n => constantFeatureOutput n (ω n)) atTop (𝓝 z) := by
  filter_upwards [constant_feature_oscillates] with ω h
  rintro ⟨z, hz⟩
  by_cases h₀ : 0 ≤ z
  · exact h.1 ((hz.eventually (lt_mem_nhds (show (-1 : ℝ) < z by linarith))).mono
      fun _ hn => not_lt_of_ge hn.le)
  · exact h.2 ((hz.eventually (gt_mem_nhds (show z < (1 : ℝ) by linarith))).mono
      fun _ hn => not_lt_of_ge hn.le)

end TensorEngine.TPCor.TP2b
