import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import TensorEngine.Proofs.Programs.OuterNG.Concentration

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS OuterRate

variable {M V d K : ℕ} (P : PrimitiveProgram M V d) (E : EntryLaws M)
    {f : (Fin (K + K) → ℝ) → ℝ} {c₀ : Fin d → ℝ}

/-- The same exceptional set works for all scalar values in a deterministic neighborhood [TP4b:5416-5430]. -/
theorem local_readout_control (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f) (c₀ : Fin d → ℝ) :
    ∃ (A : ℝ) (U : ∀ n, PrimitiveDraw M V n → ℝ), (∀ n, Measurable (U n)) ∧
      RootRate (drawLaw E V) U ∧ CvI InvSqRate (drawLaw E V) U 0 ∧
      ∀ n c x, ‖c - c₀‖ ≤ 1 →
        |P.avg f c x - P.encoded.ketAvg f c₀| ≤ A * ‖c - c₀‖ + |U n x| := by
  sorry

section WidthLaws

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → PrimitiveDraw M V n}
    {θ : ∀ n, Ω n → Fin d → ℝ}

/-- Transfer the uniform local estimate to the realized, possibly dependent initial scalars. -/
theorem readout_cvI (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvI I μ (fun n ω => θ n ω a) (c₀ a)) :
    CvI I μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) := by
  sorry

/-- Setup 2.6.4 in probability, with a smooth Avg readout [TP4b:1219-1239]. -/
theorem nongaussian_scalar_in_probability (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (c₀ a)) :
    CvP μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) :=
  readout_cvI P E hs hf rateIdeal_probRate hX hθ

/-- Complete initial scalars give complete scalar convergence, P73 (iii) for [TP4b:1073-1090]. -/
theorem nongaussian_scalar_complete (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvI SummableRate μ (fun n ω => θ n ω a) (c₀ a)) :
    CvI SummableRate μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) :=
  readout_cvI P E hs hf rateIdeal_summableRate hX hθ

/-- Uniform integrability at a random scalar input follows from the global polynomial envelope. -/
theorem readout_moment_bound (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) (μ n)) (hθ : ScalarMoments μ θ) (k : ℕ) :
    ∃ B : ℝ, ∀ n, Integrable (fun ω => |P.avg f (θ n ω) (X n ω)| ^ k) (μ n) ∧
      ∫ ω, |P.avg f (θ n ω) (X n ω)| ^ k ∂μ n ≤ B := by
  sorry

/-- A higher uniform absolute moment upgrades convergence in probability on varying width spaces. -/
theorem eLpNorm_of_moment {Y : ∀ n, Ω n → ℝ} {a p : ℝ} (hp : 1 ≤ p)
    {k : ℕ} (hk : p < k) (hm : ∀ n, AEMeasurable (Y n) (μ n))
    (hY : CvP μ Y a) (hM : ∃ B : ℝ, ∀ n, Integrable (fun ω => |Y n ω| ^ k) (μ n) ∧
      ∫ ω, |Y n ω| ^ k ∂μ n ≤ B) :
    (∀ n, MemLp (Y n) (ENNReal.ofReal p) (μ n)) ∧
      Tendsto (fun n => eLpNorm (fun ω => Y n ω - a) (ENNReal.ofReal p) (μ n)) atTop (𝓝 0) := by
  sorry

/-- Joint measurability allows evaluation at scalar inputs dependent on the primitive draw. -/
theorem measurable_readout (hf : Continuous f) (n : ℕ) :
    Measurable (fun z : VectorInput M V d n => P.avg f z.2 z.1) :=
  by
  unfold PrimitiveProgram.avg
  refine Measurable.div_const (Finset.measurable_fun_sum Finset.univ fun i _ => ?_) _
  exact hf.measurable.comp ((measurable_pi_apply i).comp (measurable_primitive_rows P K n))

/-- Every finite real p in [1,∞) is covered by the Lᵖ clause [TP4b:1219-1239]. -/
theorem nongaussian_scalar_lp (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) (μ n)) (hM : ScalarMoments μ θ)
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (c₀ a)) {p : ℝ} (hp : 1 ≤ p) :
    (∀ n, MemLp (fun ω => P.avg f (θ n ω) (X n ω)) (ENNReal.ofReal p) (μ n)) ∧
      Tendsto (fun n => eLpNorm (fun ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
        (ENNReal.ofReal p) (μ n)) atTop (𝓝 0) := by
  obtain ⟨k, hk⟩ := exists_nat_gt p
  have hY := nongaussian_scalar_in_probability P E hs hf hX hθ
  have hB := readout_moment_bound P E hs hf hX hm hM k
  have hmeas (n : ℕ) : AEMeasurable (fun ω => P.avg f (θ n ω) (X n ω)) (μ n) := by
    have hz : AEMeasurable (fun ω => ((X n ω, θ n ω) : VectorInput M V d n)) (μ n) :=
      (hX n).measurable.aemeasurable.prodMk (hm n)
    have hc : Continuous f := hf.1.continuous
    have hr := measurable_readout (K := K) (f := f) P hc n
    have h2 : AEMeasurable ((fun z : VectorInput M V d n => P.avg f z.2 z.1) ∘
        fun ω => ((X n ω, θ n ω) : VectorInput M V d n)) (μ n) := hr.comp_aemeasurable hz
    exact h2
  exact eLpNorm_of_moment hp hk hmeas hY hB

/-- A local linear error bound preserves complete root rates under a pullback of the error law. -/
theorem rootRate_of_local_bound {T : ℕ → Type*} [∀ n, MeasurableSpace (T n)]
    {ρ : ∀ n, Measure (T n)} {Z : ∀ n, Ω n → T n} (hZ : ∀ n, MeasurePreserving (Z n) (μ n) (ρ n))
    {U : ∀ n, T n → ℝ} (hU : RootRate ρ U)
    {H Y : ∀ n, Ω n → ℝ} (hH : RootRate μ H) {A : ℝ}
    (h : ∀ n ω, |H n ω| ≤ 1 → |Y n ω| ≤ A * |H n ω| + |U n (Z n ω)|) : RootRate μ Y := by
  sorry

/-- P74's coupling-free scalar rate transfers under complete-rate inputs [TP4b:1219-1239]. -/
theorem nongaussian_scalar_rate (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : RootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    RootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) := by
  obtain ⟨A, U, _, hu, _, h⟩ := local_readout_control P E hs hf c₀
  apply rootRate_of_local_bound hX hu hθ (A := A)
  intro n ω hn
  simpa only [abs_of_nonneg (norm_nonneg _)] using
    h n (θ n ω) (X n ω) (by simpa only [abs_of_nonneg (norm_nonneg _)] using hn)

end WidthLaws

variable {S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]
    {X : ∀ n, S → PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ}

/-- On the given space the summable fluctuation is eventually negligible on the scalar neighborhood. -/
theorem readout_ae_control (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) (c₀ : Fin d → ℝ) :
    ∃ (A : ℝ) (U : ℕ → S → ℝ), ASRootRate μ U ∧
      ∀ n c ω, ‖c - c₀‖ ≤ 1 →
        |P.avg f c (X n ω) - P.encoded.ketAvg f c₀| ≤ A * ‖c - c₀‖ + |U n ω| := by
  obtain ⟨A, U, _, hu, _, h⟩ := local_readout_control P E hs hf c₀
  exact ⟨A, fun n ω => U n (X n ω),
    asRootRate_of_complete (ρ := μ) hu X (fun n => (hX n).measurable) (fun n => (hX n).map_eq),
    fun n c ω hc => h n c (X n ω) hc⟩

/-- Setup 2.6.4 preserves a.s. convergence on the original probability space [TP4b:1219-1239]. -/
theorem nongaussian_scalar_ae (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => P.avg f (θ n ω) (X n ω)) atTop (𝓝 (P.encoded.ketAvg f c₀)) := by
  obtain ⟨A, U, hu, h⟩ := readout_ae_control P E hs hf hX c₀
  filter_upwards [hu, hθ] with ω hU ht
  have hzero := hU (1 / 2) (by norm_num)
  simp only [sub_self, Real.rpow_zero, one_mul] at hzero
  have hd := (ht.sub (tendsto_const_nhds (x := c₀))).norm
  simp only [sub_self, norm_zero] at hd
  apply tendsto_iff_norm_sub_tendsto_zero.2
  refine squeeze_zero' (g := fun n => A * ‖θ n ω - c₀‖ + |U n ω|)
    (Eventually.of_forall fun _ => norm_nonneg _) ?_ ?_
  · filter_upwards [hd.eventually (gt_mem_nhds zero_lt_one)] with n hn
    exact h n _ ω hn.le
  · simpa only [mul_zero, abs_zero, add_zero] using
      ((tendsto_const_nhds (x := A)).mul hd).add hzero.abs

/-- The moving-threshold a.s. conclusion uses the same coupling as its input rate [TP4b:1219-1239]. -/
theorem nongaussian_scalar_rate_as (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hθ : ASRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    ASRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) := by
  obtain ⟨A, U, hu, h⟩ := readout_ae_control P E hs hf hX c₀
  filter_upwards [hθ, hu] with ω hθω hUω
  have hsmall := hθω (1 / 2) (by norm_num)
  simp only [sub_self, Real.rpow_zero, one_mul] at hsmall
  intro ε hε
  let w (n : ℕ) : ℝ := (n : ℝ) ^ ((1 / 2 : ℝ) - ε)
  have hup : Tendsto (fun n => A * (w n * ‖θ n ω - c₀‖) + |w n * U n ω|) atTop (𝓝 0) := by
    simpa only [mul_zero, abs_zero, add_zero] using
      ((tendsto_const_nhds (x := A)).mul (hθω ε hε)).add (hUω ε hε).abs
  apply tendsto_zero_iff_norm_tendsto_zero.2
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ hup
  filter_upwards [hsmall.eventually (gt_mem_nhds zero_lt_one)] with n hn
  have hw : 0 ≤ w n := Real.rpow_nonneg (Nat.cast_nonneg n) _
  change ‖w n * (P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)‖ ≤ _
  simp only [Real.norm_eq_abs, abs_mul, abs_of_nonneg hw]
  calc
    _ ≤ w n * (A * ‖θ n ω - c₀‖ + |U n ω|) :=
      mul_le_mul_of_nonneg_left (h n _ ω hn.le) hw
    _ = _ := by ring

/-- All three scalar conclusions of Theorem 2.6.10 on the supplied Setup 2.6.4 space [TP4b:1219-1239]. -/
theorem nongaussian_master (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (hM : ScalarMoments (fun _ => μ) θ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    (∀ᵐ ω ∂μ, Tendsto (fun n => P.avg f (θ n ω) (X n ω)) atTop (𝓝 (P.encoded.ketAvg f c₀))) ∧
      (∀ p : ℝ, 1 ≤ p →
        (∀ n, MemLp (fun ω => P.avg f (θ n ω) (X n ω)) (ENNReal.ofReal p) μ) ∧
        Tendsto (fun n => eLpNorm (fun ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
          (ENNReal.ofReal p) μ) atTop (𝓝 0)) ∧
      (ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        ASRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)) := by
  refine ⟨nongaussian_scalar_ae P E hs hf hX hθ, fun p hp => ?_,
    nongaussian_scalar_rate_as P E hs hf hX⟩
  refine nongaussian_scalar_lp P E hs hf hX hm hM ?_ hp
  intro a
  have ht : TendstoInMeasure μ (fun n ω => θ n ω a) atTop (fun _ => c₀ a) :=
    tendstoInMeasure_of_tendsto_ae
      (fun n => ((measurable_pi_apply a).comp_aemeasurable (hm n)).aestronglyMeasurable)
      (hθ.mono fun _ h => tendsto_pi_nhds.1 h a)
  simpa only [CvP, Real.dist_eq] using tendstoInMeasure_iff_dist.1 ht

end TensorEngine.Programs.OuterNG
