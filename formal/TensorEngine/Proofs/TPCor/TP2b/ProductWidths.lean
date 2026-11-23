import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.TPCor.TP2b.Dynamics

open MeasureTheory ProbabilityTheory Filter Topology Matrix
open scoped MatrixOrder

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
  fun_prop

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

private theorem no_limit_of_two_tails {y : ℕ → ℝ}
    (h : (∃ᶠ n in atTop, y n < -1) ∧ (∃ᶠ n in atTop, 1 < y n)) :
    ¬ ∃ z : ℝ, Tendsto y atTop (𝓝 z) := by
  rintro ⟨z, hz⟩
  by_cases h₀ : 0 ≤ z
  · exact h.1 ((hz.eventually (lt_mem_nhds (show (-1 : ℝ) < z by linarith))).mono
      fun _ hn => not_lt_of_ge hn.le)
  · exact h.2 ((hz.eventually (gt_mem_nhds (show z < (1 : ℝ) by linarith))).mono
      fun _ hn => not_lt_of_ge hn.le)

/- TP2b, thm:main [T:597]: "Then, for any $\xi$ and $t$, $f_t(\xi)$ converges almost surely to a random variable
   $\mathring f_t(\xi)$ as width $\to \infty$, such that". Take t = 0, ξ = 1, one hidden layer with the smooth
   constant gate 1, independent standard Gaussian u,v, NTK factors 1 and 1/√n, unit-step SGD and zero loss.
   TP2b specifies no cross-width space. TP1 [L:4104]: "Let $\basespace$ be the product space obtained
   from multiplying together the corresponding probability space for each $n$." -/
/-- TP2b `thm:main` [T:597] fails on independent widths already at initialization. -/
theorem independent_widths_no_output_limit :
    ∀ᵐ ω ∂Measure.infinitePi oneLayerLaw, ¬ ∃ z : ℝ,
      Tendsto (fun n => constantFeatureOutput n (ω n)) atTop (𝓝 z) := by
  filter_upwards [constant_feature_oscillates] with ω h
  exact no_limit_of_two_tails h

/-- A positive GP variance forces oscillation of the executed output on the independent-width space. -/
theorem independent_widths_no_limit_of_pos_variance {d s e v M K b : ℕ}
    (N : Network d s e v M K) (x : Fin b → Input s d) (hN : N.Regular)
    {G : Matrix (Fin b) (Fin b) ℝ} (hG : G.PosSemidef)
    (hg : ∀ a a', CompleteLimit (fun n (w : Parameters d e v M n → ℝ) =>
      featureGram N x w a a') (G a a')) (a : Fin b) (ha : 0 < G a a) :
    ∀ᵐ ω ∂Measure.infinitePi (fun n => stdG (Parameters d e v M n)), ¬ ∃ z : ℝ,
      Tendsto (fun n => output N (ω n) (x a)) atTop (𝓝 z) := by
  let μ := fun n => stdG (Parameters d e v M n)
  let ν := noiseLaw d e v M b
  let Z := fun p : Noise d e v M b => (CFC.sqrt G *ᵥ p.2) a
  obtain ⟨u, hu, hlim⟩ := initial_readout_ae N x hN hG hg
  have hvar : ∑ j, (CFC.sqrt G a j) ^ 2 = G a a := by
    simpa only [Matrix.mul_apply, Matrix.transpose_apply, sq] using
      congrArg (fun A : Matrix (Fin b) (Fin b) ℝ => A a a) (CLT.sqrt_mul_transpose hG)
  have hrow : MeasurePreserving (fun z : Fin b → ℝ => (CFC.sqrt G *ᵥ z) a)
      (stdPi b) (gaussianReal 0 (G a a).toNNReal) := by
    refine ⟨by fun_prop, ?_⟩
    simpa only [Matrix.mulVec, dotProduct, mul_comm, hvar, stdPi] using
      Stab.map_sum_gaussian (fun j => CFC.sqrt G a j)
  have hZ : MeasurePreserving Z ν (gaussianReal 0 (G a a).toNNReal) :=
    hrow.comp measurePreserving_snd
  have hits (U : Set ℝ) (hU : IsOpen U) (hpos : volume U ≠ 0) :
      ∀ᵐ ω ∂Measure.infinitePi μ, ∃ᶠ n in atTop, output N (ω n) (x a) ∈ U := by
    let A := fun n => (fun w : Parameters d e v M n → ℝ => output N w (x a)) ⁻¹' U
    apply ProgramsAS.ae_frequently_product (A := A)
      (fun n => output_measurable N hN (x a) n hU.measurableSet)
    by_contra hsum
    have hav := ProgramsAS.ae_eventually_of_summable (μ := μ) (A := A) hsum ν u
      (fun n => (hu n).measurable) (fun n => (hu n).map_eq)
    have hm : ν (Z ⁻¹' U) ≠ 0 := by
      rw [hZ.measure_preimage hU.measurableSet.nullMeasurableSet]
      exact fun hzero => hpos (gaussianReal_absolutelyContinuous' 0
        (Real.toNNReal_pos.mpr ha).ne' hzero)
    obtain ⟨ω, hω, hconv, havoid⟩ := exists_mem_of_measure_ne_zero_of_ae hm (ae_restrict_of_ae (hlim.and hav))
    exact ((hconv a).eventually (hU.mem_nhds hω)).frequently havoid
  filter_upwards [hits (Set.Iio (-1)) isOpen_Iio (by simp),
    hits (Set.Ioi 1) isOpen_Ioi (by simp)] with ω hlo hhi
  exact no_limit_of_two_tails ⟨hlo, hhi⟩

end TensorEngine.TPCor.TP2b
