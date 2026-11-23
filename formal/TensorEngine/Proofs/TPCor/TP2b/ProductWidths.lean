import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.Programs.K4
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

/-- The normalized sum is measurable in the reader weights. -/
private lemma measurable_constant_readout (n : ℕ) :
    Measurable (CLT.readout (fun _ : Fin (n + 1) => (1 : ℝ))) := by
  unfold CLT.readout
  exact (Finset.measurable_sum _ fun i _ =>
    (measurable_pi_apply i).mul_const (1 : ℝ)).div_const _

theorem constant_feature_law (n : ℕ) :
    (oneLayerLaw n).map (constantFeatureOutput n) = gaussianReal 0 1 := by
  let reader : Fin (n + 1) → Parameters 1 1 0 0 (n + 1) :=
    fun i => .inr (.inr (.inr i))
  have hinj : Function.Injective reader := fun _ _ h =>
    Sum.inr.inj (Sum.inr.inj (Sum.inr.inj h))
  have hproj : Measurable (fun (u : OneLayerDraw n) i => u (reader i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (reader i)
  have hmap : (oneLayerLaw n).map (fun (u : OneLayerDraw n) i => u (reader i)) =
      stdG (Fin (n + 1)) :=
    stdG_map_comp hinj
  change (oneLayerLaw n).map
    (CLT.readout (fun _ : Fin (n + 1) => (1 : ℝ)) ∘
      fun (u : OneLayerDraw n) i => u (reader i)) = _
  have hsum : (∑ _i : Fin (n + 1), (1 : ℝ) ^ 2) = ((n + 1 : ℕ) : ℝ) := by
    simp only [one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  have hn : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  rw [← Measure.map_map (measurable_constant_readout n) hproj, hmap, stdG_fin,
    CLT.readout_law, hsum, div_self hn, Real.toNNReal_one]

/-- Both Gaussian tails recur on the independent product in the width index. -/
theorem constant_feature_oscillates :
    ∀ᵐ ω ∂Measure.infinitePi oneLayerLaw,
      (∃ᶠ n in atTop, constantFeatureOutput n (ω n) < -1) ∧
      (∃ᶠ n in atTop, 1 < constantFeatureOutput n (ω n)) := by
  have houtput (n : ℕ) : Measurable (constantFeatureOutput n) := by
    change Measurable (CLT.readout (fun _ : Fin (n + 1) => (1 : ℝ)) ∘
      fun (u : OneLayerDraw n) (i : Fin (n + 1)) => u (.inr (.inr (.inr i))))
    exact (measurable_constant_readout n).comp
      (measurable_pi_iff.2 fun i => measurable_pi_apply _)
  have hrecurs (S : Set ℝ) (hS : MeasurableSet S) (hvol : volume S ≠ 0) :
      ∀ᵐ ω ∂Measure.infinitePi oneLayerLaw,
        ∃ᶠ n in atTop, constantFeatureOutput n (ω n) ∈ S := by
    let A (n : ℕ) : Set (OneLayerDraw n) := constantFeatureOutput n ⁻¹' S
    have hA (n : ℕ) : MeasurableSet (A n) := houtput n hS
    have hmass (n : ℕ) : oneLayerLaw n (A n) = gaussianReal 0 1 S := by
      rw [← constant_feature_law n, Measure.map_apply (houtput n) hS]
    have hne : gaussianReal 0 1 S ≠ 0 :=
      fun hzero => hvol (gaussianReal_absolutelyContinuous' 0 one_ne_zero hzero)
    have hsum : ∑' n, oneLayerLaw n (A n) = ⊤ := by
      simp_rw [hmass]
      exact ENNReal.tsum_const_eq_top_of_ne_zero hne
    exact ProgramsAS.ae_frequently_product (μ := oneLayerLaw) hA hsum
  exact (hrecurs (Set.Iio (-1)) measurableSet_Iio (by simp)).and
    (hrecurs (Set.Ioi 1) measurableSet_Ioi (by simp))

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
