import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.SynthesisNorm
import Mathlib.Probability.Kernel.CondDistrib
import Mathlib.MeasureTheory.Function.ConditionalExpectation.CondexpL2
import Mathlib.MeasureTheory.Function.SpecialFunctions.Inner

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

private lemma moment_eq_lp_pow {Ω H : Type*} [MeasurableSpace Ω] [NormedAddCommGroup H]
    {μ : Measure Ω} {F : Ω → H} {p : ℝ} (hp : 0 < p) (hF : AEStronglyMeasurable F μ) :
    (∫⁻ x, ‖F x‖ₑ ^ p ∂μ) = eLpNorm F (ENNReal.ofReal p) μ ^ p := by
  rw [eLpNorm_eq_eLpNorm' (ENNReal.ofReal_pos.2 hp).ne' ENNReal.ofReal_ne_top hF,
    ENNReal.toReal_ofReal hp.le]
  exact lintegral_rpow_enorm_eq_rpow_eLpNorm' hp

/-- Bounded Hilbert-space tests suffice to certify an Lᵖ upper bound. -/
lemma eLpNorm_le_of_bounded_inner {Ω H : Type*} [MeasurableSpace Ω]
    [NormedAddCommGroup H] [InnerProductSpace ℝ H] [MeasurableSpace H] [BorelSpace H]
    [SecondCountableTopology H] (μ : Measure Ω) [IsFiniteMeasure μ]
    {m : Ω → H} (hm : Measurable m) {p C : ℝ} (hp : 1 < p) (hC : 0 ≤ C)
    (htest : ∀ φ : Ω → H, Measurable φ → (∃ A : ℝ, ∀ z, ‖φ z‖ ≤ A) →
      |∫ z, ⟪φ z, m z⟫ ∂μ| ≤
        C * (eLpNorm φ (ENNReal.ofReal (p/(p-1))) μ).toReal) :
    eLpNorm m (ENNReal.ofReal p) μ ≤ ENNReal.ofReal C := by
  classical
  let q := p/(p-1)
  let p₀ := ENNReal.ofReal p
  let q₀ := ENNReal.ofReal q
  have hp₀ : 0 < p := zero_lt_one.trans hp
  have hp₁ : 0 < p-1 := sub_pos.2 hp
  have hp_ne : p₀ ≠ 0 := (ENNReal.ofReal_pos.2 hp₀).ne'
  let s (k : ℕ) := {z | ‖m z‖ ≤ (k : ℝ)}
  let F (k : ℕ) := (s k).indicator m
  have hs (k : ℕ) : MeasurableSet (s k) := measurableSet_le hm.norm measurable_const
  have hF (k : ℕ) : Measurable (F k) := hm.indicator (hs k)
  have hTrunc (k : ℕ) : eLpNorm (F k) p₀ μ ≤ ENNReal.ofReal C := by
    let f := F k
    let φ := fun z => ‖f z‖ ^ (p-2) • f z
    let x := eLpNorm f p₀ μ
    have hf : Measurable f := hF k
    have hfb (z : Ω) : ‖f z‖ ≤ (k : ℝ) := by
      by_cases hz : z ∈ s k
      · have hz' : ‖m z‖ ≤ (k : ℝ) := hz
        simpa only [f, F, Set.indicator_of_mem hz] using hz' 
      · simp only [f, F, Set.indicator_of_notMem hz, norm_zero, Nat.cast_nonneg]
    have hφ : Measurable φ := (hf.norm.pow_const _).smul hf
    have hφnorm (z : Ω) : ‖φ z‖ = ‖f z‖^(p-1) := by
      rcases eq_or_ne (f z) 0 with hz | hz
      · simp [φ, hz, Real.zero_rpow hp₁.ne']
      have hpos : 0 < ‖f z‖ := norm_pos_iff.2 hz
      rw [show ‖φ z‖ = ‖‖f z‖^(p-2)‖ * ‖f z‖ from norm_smul _ _,
        Real.norm_of_nonneg (Real.rpow_nonneg hpos.le _)]
      calc
        _ = ‖f z‖^(p-2) * ‖f z‖^(1:ℝ) := by rw [Real.rpow_one]
        _ = _ := by
          rw [← Real.rpow_add hpos]
          congr 1
          ring
    have hφb : ∃ A : ℝ, ∀ z, ‖φ z‖ ≤ A :=
      ⟨(k : ℝ)^(p-1), fun z => (hφnorm z).trans_le
        (Real.rpow_le_rpow (norm_nonneg _) (hfb z) hp₁.le)⟩
    have hInner (z : Ω) : ⟪φ z, m z⟫ = ‖f z‖^p := by
      by_cases hz : z ∈ s k
      · have hEq : f z = m z := Set.indicator_of_mem hz _
        rw [show ⟪φ z, m z⟫ = ‖f z‖^(p-2) * ⟪f z, m z⟫ from real_inner_smul_left _ _ _,
          ← hEq, real_inner_self_eq_norm_sq]
        rcases eq_or_ne (f z) 0 with hzero | hzero
        · simp [hzero, Real.zero_rpow hp₀.ne']
        rw [← Real.rpow_natCast, ← Real.rpow_add (norm_pos_iff.2 hzero)]
        congr 1
        ring
      · have hEq : f z = 0 := Set.indicator_of_notMem hz _
        simp [φ, hEq, Real.zero_rpow hp₀.ne']
    have hq : 0 ≤ q := div_nonneg hp₀.le hp₁.le
    have hpq : q₀ * ENNReal.ofReal (p-1) = p₀ := by
      unfold p₀ q₀
      rw [← ENNReal.ofReal_mul hq]
      congr 1
      exact div_mul_cancel₀ _ hp₁.ne'
    have hlp : eLpNorm φ q₀ μ = x^(p-1) := by
      rw [← eLpNorm_norm φ hφ.aestronglyMeasurable]
      simp_rw [hφnorm]
      rw [eLpNorm_norm_rpow f hf.aestronglyMeasurable hp₁, hpq]
    have hfLp : MemLp f p₀ μ :=
      MemLp.of_bound hf.aestronglyMeasurable (k : ℝ) (ae_of_all _ hfb)
    have hi : Integrable (fun z => ‖f z‖^p) μ := by
      have hi := hfLp.integrable_norm_rpow'
      rwa [ENNReal.toReal_ofReal hp₀.le] at hi
    have hmoment : ENNReal.ofReal (∫ z, ‖f z‖^p ∂μ) = x^p := by
      rw [ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun _ => by positivity)]
      have he : ∀ z, ENNReal.ofReal (‖f z‖^p) = ‖f z‖ₑ ^ p := by
        intro z
        rw [← ofReal_norm, ENNReal.ofReal_rpow_of_nonneg (norm_nonneg _) hp₀.le]
      simp_rw [he]
      exact moment_eq_lp_pow hp₀ hf.aestronglyMeasurable
    have ht := htest φ hφ hφb
    simp_rw [hInner] at ht
    rw [abs_of_nonneg (integral_nonneg (fun _ => by positivity)), hlp,
      ← ENNReal.toReal_rpow] at ht
    have hxmoment := congrArg ENNReal.toReal hmoment
    rw [ENNReal.toReal_ofReal (integral_nonneg (fun _ => by positivity)), ← ENNReal.toReal_rpow] at hxmoment
    have ht' : (x.toReal)^p ≤ C * (x.toReal)^(p-1) := hxmoment.symm.trans_le ht
    have hx : x.toReal ≤ C := by
      rcases eq_or_lt_of_le (ENNReal.toReal_nonneg (a := x)) with hz | hz
      · rw [← hz]
        exact hC
      · have he : (x.toReal)^p = x.toReal * (x.toReal)^(p-1) := by
          calc
            _ = (x.toReal)^(1+(p-1)) := by congr 1; ring
            _ = _ := by rw [Real.rpow_add hz, Real.rpow_one]
        rw [he] at ht'
        exact le_of_mul_le_mul_right ht' (Real.rpow_pos_of_pos hz _)
    exact (ENNReal.ofReal_toReal hfLp.eLpNorm_ne_top).symm.le.trans (ENNReal.ofReal_le_ofReal hx)
  let g (k : ℕ) (z : Ω) := ‖F k z‖ₑ ^ p
  have hg (k : ℕ) : Measurable (g k) := (hF k).enorm.pow_const _
  have hmono : Monotone g := by
    intro k l hkl z
    by_cases hz : z ∈ s k
    · have hz' : z ∈ s l := (show ‖m z‖ ≤ (k : ℝ) from hz).trans (by exact_mod_cast hkl)
      simp only [g, F, Set.indicator_of_mem hz, Set.indicator_of_mem hz', le_refl]
    · simp only [g, F, Set.indicator_of_notMem hz, enorm_zero, ENNReal.zero_rpow_of_pos hp₀, zero_le]
  have hgSup : (fun z => ‖m z‖ₑ ^ p) = fun z => ⨆ k, g k z := by
    funext z
    apply le_antisymm
    · obtain ⟨k, hk⟩ := exists_nat_ge ‖m z‖
      exact le_iSup_of_le k (by simp [g, F, Set.indicator_of_mem (show z ∈ s k from hk)])
    · refine iSup_le fun k => ?_
      by_cases hz : z ∈ s k <;> simp [g, F, hz, ENNReal.zero_rpow_of_pos hp₀]
  have hi : (∫⁻ z, ‖m z‖ₑ^p ∂μ) ≤ ENNReal.ofReal C ^ p := by
    rw [hgSup, lintegral_iSup hg hmono]
    refine iSup_le fun k => ?_
    exact (moment_eq_lp_pow hp₀ (hF k).aestronglyMeasurable).trans_le
      (ENNReal.rpow_le_rpow (hTrunc k) hp₀.le)
  have h := ENNReal.rpow_le_rpow hi (show 0 ≤ 1/p by positivity)
  rw [← ENNReal.rpow_mul, mul_one_div_cancel hp₀.ne', ENNReal.rpow_one] at h
  rwa [eLpNorm_eq_lintegral_rpow_enorm_toReal hp_ne ENNReal.ofReal_ne_top hm.aestronglyMeasurable,
    ENNReal.toReal_ofReal hp₀.le]

/-- Testing a kernel mean against a bounded function of its mark keeps the raw pairing. -/
lemma integral_inner_distribution_mean {Ω A H : Type*} [MeasurableSpace Ω] [MeasurableSpace A]
    [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    [MeasurableSpace H] [BorelSpace H] [StandardBorelSpace H] [SecondCountableTopology H]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {X : Ω → A} (hX : Measurable X)
    {v : Ω → H} (hv : MemLp v 2 μ) {φ : A → H} (hφ : Measurable φ)
    {C : ℝ} (hC : ∀ w, ‖φ w‖ ≤ C) :
    (∫ w, ⟪φ w, ∫ u, u ∂condDistrib v X μ w⟫ ∂μ.map X) = ∫ z, ⟪φ (X z), v z⟫ ∂μ := by
  let m := fun w => ∫ u, u ∂condDistrib v X μ w
  have hm : Measurable m :=
    (stronglyMeasurable_id.integral_kernel (κ := condDistrib v X μ)).measurable
  let f := φ ∘ X
  have hf : MemLp f 2 μ :=
    MemLp.of_bound (hφ.comp hX).aestronglyMeasurable C (ae_of_all _ fun z => hC (X z))
  let F := hf.toLp f
  let V := hv.toLp v
  have hF : AEStronglyMeasurable[MeasurableSpace.comap X inferInstance] F μ :=
    (hφ.comp (comap_measurable X)).aestronglyMeasurable.congr hf.coeFn_toLp.symm
  let W := (condExpL2 H ℝ hX.comap_le V : Ω →₂[μ] H)
  have hW : W =ᵐ[μ] m ∘ X :=
    (hv.condExpL2_ae_eq_condExp (𝕜 := ℝ) hX.comap_le).trans
      (condExp_ae_eq_integral_condDistrib' hX (hv.integrable (by norm_num)))
  have he := inner_condExpL2_eq_inner_fun (𝕜 := ℝ) hX.comap_le V F hF
  simp only [L2.inner_def] at he
  rw [integral_map hX.aemeasurable (hφ.inner hm).aestronglyMeasurable]
  calc
    _ = ∫ z, ⟪W z, F z⟫ ∂μ := by
      apply integral_congr_ae
      filter_upwards [hW, hf.coeFn_toLp] with z hz hz'
      rw [hz, hz']
      exact real_inner_comm _ _
    _ = ∫ z, ⟪V z, F z⟫ ∂μ := he
    _ = _ := by
      apply integral_congr_ae
      filter_upwards [hv.coeFn_toLp, hf.coeFn_toLp] with z hz hz'
      rw [hz, hz']
      exact real_inner_comm _ _

end TensorEngine.Programs.OuterNG.Transcript
