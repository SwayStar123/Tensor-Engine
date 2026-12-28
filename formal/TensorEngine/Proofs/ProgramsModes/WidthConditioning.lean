import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsModes.RowModel

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Rate

variable {A : ℕ → Type*} [∀ n, MeasurableSpace (A n)]
variable {μ : ∀ n, Measure (A n)} {X : ∀ n, A n → ℝ} {c : ℝ}

/-- Repeated draws at the same width are allowed along a diverging index map. -/
theorem MeanPower.reindex {r : ℕ} (h : MeanPower μ X c r) {s : ℕ → ℕ} (hs : Tendsto s atTop atTop) :
    MeanPower (fun m => μ (s m)) (fun m => X (s m)) c r :=
  ⟨hs.eventually h.1, h.2.comp hs⟩

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {W : ∀ n, Ω → A n} {B : ℕ → MeasurableSpace Ω}

/-- Conditional contraction applies separately at each width. -/
theorem condMean_l1_of_meanPower (hX : ∀ n, Measurable (X n)) (h₁ : MeanPower μ X c 1)
    (hW : ∀ n, MeasurePreserving (W n) P (μ n)) (hB : ∀ n, B n ≤ mΩ) :
    Tendsto (fun n => ∫ ω, |condExp (B n) P (X n ∘ W n) ω - c| ∂P) atTop (𝓝 0) := by
  simp only [MeanPower, pow_one] at h₁
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h₁.2
    (Eventually.of_forall fun n => integral_nonneg fun ω => abs_nonneg _) (h₁.1.mono fun n hn => ?_)
  -- Pull the integrable centered variable back from the width marginal.
  have hm : Measurable (fun a => X n a - c) := (hX n).sub measurable_const
  have herr : Integrable (fun ω => X n (W n ω) - c) P :=
    (hW n).integrable_comp_of_integrable ((integrable_norm_iff hm.aestronglyMeasurable).1 hn)
  have hraw : Integrable (X n ∘ W n) P :=
    (herr.add (integrable_const c)).congr
      (Eventually.of_forall fun ω => sub_add_cancel (X n (W n ω)) c)
  -- Each conditional expectation fixes the constant, so centering commutes with it a.e.
  have hcenter := condExp_sub hraw (integrable_const c) (B n)
  rw [condExp_const (hB n) c] at hcenter
  -- Contract the centered error on the coupling, then integrate under its width marginal.
  calc
    ∫ ω, |condExp (B n) P (X n ∘ W n) ω - c| ∂P
        = ∫ ω, |condExp (B n) P (fun ω => X n (W n ω) - c) ω| ∂P :=
          integral_congr_ae (hcenter.mono fun ω h => congrArg abs h.symm)
    _ ≤ ∫ ω, |X n (W n ω) - c| ∂P := integral_abs_condExp_le _
    _ = ∫ a, |X n a - c| ∂μ n := by
      rw [← (hW n).map_eq, integral_map (hW n).measurable.aemeasurable hm.abs.aestronglyMeasurable]

private lemma setIntegral_le_measure_rpow_of_fourth {α : Type*} [MeasurableSpace α]
    {ν : Measure α} [IsFiniteMeasure ν] {f : α → ℝ} (hf : Measurable f) (hf0 : ∀ x, 0 ≤ f x)
    (hi : Integrable (fun x => f x ^ 4) ν) (h₄ : (∫ x, f x ^ 4 ∂ν) ≤ 1) (s : Set α) :
    (∫ x in s, f x ∂ν) ≤ ν.real s ^ (3 / 4 : ℝ) := by
  have hpq : Real.HolderConjugate 4 (4 / 3) :=
    (Real.holderConjugate_iff_eq_conjExponent (show 1 < (4 : ℝ) by norm_num)).2 (by norm_num)
  have hLp : MemLp f (ENNReal.ofReal 4) ν := by
    apply (integrable_norm_rpow_iff (p := ENNReal.ofReal 4) hf.aestronglyMeasurable
      (by norm_num) ENNReal.ofReal_ne_top).1
    have hnorm (x : α) : ‖f x‖ = f x := Real.norm_of_nonneg (hf0 x)
    simpa only [ENNReal.toReal_ofReal (by norm_num : (0 : ℝ) ≤ 4), Real.rpow_ofNat, hnorm] using hi
  -- Hölder against the constant one on the restricted measure contributes the event probability.
  have hH := integral_mul_le_Lp_mul_Lq_of_nonneg (μ := ν.restrict s) hpq
    (f := f) (g := fun _ => (1 : ℝ)) (ae_of_all _ hf0) (ae_of_all _ fun _ => zero_le_one)
    (hLp.restrict s) (memLp_const 1)
  have hmoment : (∫ x in s, f x ^ 4 ∂ν) ≤ 1 :=
    (setIntegral_le_integral hi (ae_of_all _ fun x => pow_nonneg (hf0 x) 4)).trans h₄
  calc
    (∫ x in s, f x ∂ν) ≤ (∫ x in s, f x ^ 4 ∂ν) ^ (1 / 4 : ℝ) * ν.real s ^ (3 / 4 : ℝ) := by
      simpa only [mul_one, Real.rpow_ofNat, Real.one_rpow, setIntegral_const, smul_eq_mul,
        show (1 : ℝ) / (4 / 3) = 3 / 4 by norm_num] using hH
    _ ≤ 1 * ν.real s ^ (3 / 4 : ℝ) :=
      mul_le_mul_of_nonneg_right
        (Real.rpow_le_one (integral_nonneg fun x => pow_nonneg (hf0 x) 4) hmoment (by norm_num))
        (Real.rpow_nonneg measureReal_nonneg _)
    _ = _ := one_mul _

/-- Hölder on each bad event makes its first absolute error summable. -/
theorem summable_tail_integrals (hX : ∀ n, Measurable (X n)) (h₄ : MeanPower μ X c 4)
    (hrate : CvI InvSqRate μ X c) {δ : ℝ} (hδ : 0 < δ) [∀ n, IsProbabilityMeasure (μ n)] :
    Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n) := by
  obtain ⟨C, hC, hprob⟩ := hrate δ hδ
  have hseries : Summable (fun n : ℕ => (n : ℝ) ^ (-(3 / 2) : ℝ)) :=
    Real.summable_nat_rpow.2 (by norm_num)
  -- Compare only beyond the finite prefix where the fourth moment may fail to be integrable.
  apply (hseries.mul_left (C.toReal ^ (3 / 4 : ℝ))).of_norm_bounded_eventually_nat
  filter_upwards [h₄.1, h₄.2.eventually_lt_const (show (0 : ℝ) < 1 by norm_num),
    eventually_ge_atTop 1] with n hi hsmall hn
  let s := {a : A n | δ ≤ |X n a - c|}
  have hreal : (μ n).real s ≤ C.toReal / (n : ℝ) ^ 2 :=
    ENNReal.toReal_le_of_le_ofReal (div_nonneg ENNReal.toReal_nonneg (sq_nonneg _))
      ((hprob n hn).trans_eq (div_sq_eq hC (Nat.ne_of_gt hn)))
  rw [Real.norm_of_nonneg (integral_nonneg (μ := (μ n).restrict s) fun a => abs_nonneg (X n a - c))]
  calc
    (∫ a in s, |X n a - c| ∂μ n) ≤ (μ n).real s ^ (3 / 4 : ℝ) :=
      setIntegral_le_measure_rpow_of_fourth ((hX n).sub measurable_const).abs
        (fun a => abs_nonneg _) hi hsmall.le s
    _ ≤ (C.toReal / (n : ℝ) ^ 2) ^ (3 / 4 : ℝ) :=
      Real.rpow_le_rpow measureReal_nonneg hreal (by norm_num)
    _ = C.toReal ^ (3 / 4 : ℝ) * (n : ℝ) ^ (-(3 / 2) : ℝ) := by
      rw [Real.div_rpow ENNReal.toReal_nonneg (sq_nonneg _) _,
        ← Real.rpow_natCast_mul (Nat.cast_nonneg n) 2 (3 / 4),
        show ((2 : ℕ) : ℝ) * (3 / 4) = 3 / 2 by norm_num,
        Real.rpow_neg (Nat.cast_nonneg n) (3 / 2), div_eq_mul_inv]

/-- Conditional Markov: a deviation of the conditional mean costs a tail integral of the observable. -/
theorem condMean_deviation_mul_le_tail {m : MeasurableSpace Ω} (hm : m ≤ mΩ)
    {f : Ω → ℝ} (hfm : Measurable[mΩ] f) (hf : Integrable f P) (c : ℝ) {ε : ℝ} (hε : 0 < ε) :
    P.real {ω | ε ≤ |condExp m P f ω - c|} * (ε / 2) ≤
      ∫ ω in {ω | ε / 2 ≤ |f ω - c|}, |f ω - c| ∂P := by
  classical
  let D := {ω | ε ≤ |condExp m P f ω - c|}
  let Y := fun ω => |f ω - c|
  let s := {ω | ε / 2 ≤ Y ω}
  have hCE : Measurable[m] (condExp m P f) := stronglyMeasurable_condExp.measurable
  have hD : MeasurableSet[m] D := measurableSet_le measurable_const (hCE.sub measurable_const).abs
  -- Use the ambient σ-algebra for the tail event and its indicator under P.
  letI : MeasurableSpace Ω := mΩ
  have hs : MeasurableSet[mΩ] s := measurableSet_le measurable_const (hfm.sub measurable_const).abs
  have hYi : Integrable Y P := (hf.sub (integrable_const c)).abs
  have hTi : Integrable (s.indicator Y) P := hYi.indicator hs
  have hT0 : ∀ ω, 0 ≤ s.indicator Y ω := Set.indicator_nonneg (fun ω _ => abs_nonneg (f ω - c))
  -- Off the tail event, the absolute error is bounded by half the threshold.
  have hsplit (ω : Ω) : Y ω ≤ ε / 2 + s.indicator Y ω := by
    by_cases hω : ω ∈ s
    · rw [Set.indicator_of_mem hω]
      exact le_add_of_nonneg_left (half_pos hε).le
    · rw [Set.indicator_of_notMem hω, add_zero]
      exact le_of_lt (lt_of_not_ge hω)
  have hcenter := condExp_sub hf (integrable_const c) m
  rw [condExp_const hm c] at hcenter
  -- Localize conditional L¹ contraction to the conditioning-field event D.
  have hbound : P.real D * ε ≤ P.real D * (ε / 2) + ∫ ω, s.indicator Y ω ∂P := calc
    P.real D * ε = ∫ _ in D, ε ∂P := by rw [setIntegral_const, smul_eq_mul]
    _ ≤ ∫ ω in D, |condExp m P (f - fun _ => c) ω| ∂P := by
      apply setIntegral_mono_on_ae (integrable_const ε).integrableOn
        integrable_condExp.abs.integrableOn (hm D hD)
      filter_upwards [hcenter] with ω hω
      intro hωD
      change condExp m P (f - fun _ => c) ω = condExp m P f ω - c at hω
      change ε ≤ |condExp m P (f - fun _ => c) ω|
      rw [hω]
      exact hωD
    _ ≤ ∫ ω in D, Y ω ∂P := setIntegral_abs_condExp_le hD _
    _ ≤ ∫ ω in D, ε / 2 + s.indicator Y ω ∂P :=
      integral_mono hYi.integrableOn ((integrable_const _).add hTi.integrableOn) hsplit
    _ = P.real D * (ε / 2) + ∫ ω in D, s.indicator Y ω ∂P := by
      rw [integral_add (integrable_const _) hTi.integrableOn, setIntegral_const, smul_eq_mul]
    _ ≤ _ := add_le_add le_rfl (setIntegral_le_integral (s := D) hTi (ae_of_all P hT0))
  rw [integral_indicator hs] at hbound
  calc
    P.real D * (ε / 2) = P.real D * ε - P.real D * (ε / 2) := by ring
    _ ≤ ∫ ω in s, Y ω ∂P := sub_le_iff_le_add.mpr (hbound.trans_eq (add_comm _ _))

/-- Truncation and conditional Markov transfer summability to varying conditional means. -/
theorem condMean_complete_of_tails (hX : ∀ n, Measurable (X n)) (h₁ : MeanPower μ X c 1)
    (htail : ∀ δ > 0, Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n))
    (hW : ∀ n, MeasurePreserving (W n) P (μ n)) (hB : ∀ n, B n ≤ mΩ) :
    CvI SummableRate (fun _ : ℕ => P) (fun n => condExp (B n) P (X n ∘ W n)) c := by
  intro ε hε
  let D (n : ℕ) := {ω | ε ≤ |condExp (B n) P (X n ∘ W n) ω - c|}
  have hsum : Summable (fun n => P.real (D n)) := by
    apply ((htail (ε / 2) (half_pos hε)).div_const (ε / 2)).of_norm_bounded_eventually_nat
    filter_upwards [h₁.1] with n hn
    -- Use the same pointwise centered observable for the norm and its tail event.
    have hm : Measurable (fun a => X n a - c) := (hX n).sub measurable_const
    have habs : Integrable (fun a => |X n a - c|) (μ n) := by simpa only [pow_one] using hn
    have hi : Integrable (fun a => X n a - c) (μ n) :=
      (integrable_norm_iff hm.aestronglyMeasurable).1 habs
    have hdiff : Integrable (fun ω => (X n ∘ W n) ω - c) P := (hW n).integrable_comp_of_integrable hi
    have hF : Integrable (X n ∘ W n) P :=
      (hdiff.add (integrable_const c)).congr (ae_of_all _ fun ω => sub_add_cancel _ _)
    rw [Real.norm_of_nonneg measureReal_nonneg, le_div_iff₀ (half_pos hε)]
    -- Pull the tail integral back along this width's draw before applying the conditional bound.
    let s := {a : A n | ε / 2 ≤ |X n a - c|}
    have hs : MeasurableSet s := measurableSet_le measurable_const hm.abs
    calc
      P.real (D n) * (ε / 2) ≤ ∫ ω in (W n) ⁻¹' s, |X n (W n ω) - c| ∂P :=
        condMean_deviation_mul_le_tail (hB n) ((hX n).comp (hW n).measurable) hF c hε
      _ = ∫ a in s, |X n a - c| ∂μ n := by
        rw [← (hW n).map_eq]
        exact (setIntegral_map (f := fun a => |X n a - c|) hs
          hm.abs.aestronglyMeasurable (hW n).measurable.aemeasurable).symm
  -- All widths have finite probability, including the prefix outside the first-moment estimate.
  change ∑' n, P (D n) ≠ ∞
  have hreal (n : ℕ) : ENNReal.ofReal (P.real (D n)) = P (D n) := ofReal_measureReal (measure_ne_top P _)
  simpa only [hreal] using hsum.tsum_ofReal_ne_top

/-- Complete convergence and `netsor_plus_master_vardim_real_feedback_pl` strengthen TP3 [X:24] to width-dependent conditioning. -/
theorem conditional_modes_of_invSq [∀ n, IsProbabilityMeasure (μ n)]
    (hX : ∀ n, Measurable (X n)) (h₁ : MeanPower μ X c 1) (h₄ : MeanPower μ X c 4)
    (hrate : CvI InvSqRate μ X c) (hW : ∀ n, MeasurePreserving (W n) P (μ n))
    (hB : ∀ n, B n ≤ mΩ) :
    Tendsto (fun n => ∫ ω, |condExp (B n) P (X n ∘ W n) ω - c| ∂P) atTop (𝓝 0) ∧
      ∀ᵐ ω ∂P, Tendsto (fun n => condExp (B n) P (X n ∘ W n) ω) atTop (𝓝 c) := by
  have hs := condMean_complete_of_tails hX h₁
    (fun _ hδ => summable_tail_integrals hX h₄ hrate hδ) hW hB
  exact ⟨condMean_l1_of_meanPower hX h₁ hW hB,
    ProgramsAS.ae_tendsto_of_summable (μ := fun _ : ℕ => P)
      (X := fun n => condExp (B n) P (X n ∘ W n)) hs P (fun _ => id) (fun _ => measurable_id)
      (fun _ => Measure.map_id)⟩

/-- Conditional Markov and Cauchy–Schwarz: a deviation of the conditional mean costs the square root of the
    observable's tail times its centred second moment. -/
theorem condMean_deviation_le_sqrt_tail {m : MeasurableSpace Ω} (hm : m ≤ mΩ) {f : Ω → ℝ}
    (hfm : Measurable[mΩ] f) (hf : MemLp f 2 P) (c : ℝ) {ε : ℝ} (hε : 0 < ε) :
    P.real {ω | ε ≤ |condExp m P f ω - c|} ≤
      2 / ε * P.real {ω | ε / 2 ≤ |f ω - c|} ^ (1 / 2 : ℝ) * (∫ ω, |f ω - c| ^ 2 ∂P) ^ (1 / 2 : ℝ) := by
  let D := {ω | ε ≤ |condExp m P f ω - c|}
  let Y := fun ω => |f ω - c|
  let s := {ω | ε / 2 ≤ Y ω}
  have hfi : Integrable f P := hf.integrable one_le_two
  have hsub : MemLp (fun ω => f ω - c) 2 P := hf.sub (memLp_const c)
  have hY : MemLp Y (ENNReal.ofReal 2) P := by
    rw [ENNReal.ofReal_ofNat]
    simpa only [Y, Real.norm_eq_abs] using hsub.norm
  have hY2 : Integrable (fun ω => Y ω ^ 2) P := by
    simpa only [Y, ENNReal.toReal_ofNat, Real.rpow_ofNat, Real.norm_eq_abs] using
      hsub.integrable_norm_rpow two_ne_zero ENNReal.ofNat_ne_top
  -- Cauchy–Schwarz on the restricted measure pairs the centred error with the constant one.
  have hH := integral_mul_le_Lp_mul_Lq_of_nonneg (μ := P.restrict s) Real.HolderConjugate.two_two
    (f := fun _ => (1 : ℝ)) (g := Y) (ae_of_all _ fun _ => zero_le_one)
    (ae_of_all _ fun ω => abs_nonneg (f ω - c)) (memLp_const 1) (hY.restrict s)
  have htail : ∫ ω in s, Y ω ∂P ≤ P.real s ^ (1 / 2 : ℝ) * (∫ ω, Y ω ^ 2 ∂P) ^ (1 / 2 : ℝ) := calc
    ∫ ω in s, Y ω ∂P ≤ P.real s ^ (1 / 2 : ℝ) * (∫ ω in s, Y ω ^ 2 ∂P) ^ (1 / 2 : ℝ) := by
      simpa only [one_mul, mul_one, Real.rpow_ofNat, one_pow, setIntegral_const, smul_eq_mul]
        using hH
    _ ≤ P.real s ^ (1 / 2 : ℝ) * (∫ ω, Y ω ^ 2 ∂P) ^ (1 / 2 : ℝ) :=
      mul_le_mul_of_nonneg_left
        (Real.rpow_le_rpow (integral_nonneg fun ω => sq_nonneg (Y ω))
          (setIntegral_le_integral hY2 (ae_of_all _ fun ω => sq_nonneg (Y ω))) (by norm_num))
        (Real.rpow_nonneg measureReal_nonneg _)
  have hmarkov : P.real D * (ε / 2) ≤ P.real s ^ (1 / 2 : ℝ) * (∫ ω, Y ω ^ 2 ∂P) ^ (1 / 2 : ℝ) :=
    (condMean_deviation_mul_le_tail (mΩ := mΩ) hm hfm hfi c hε).trans htail
  have hcancel : 2 / ε * (ε / 2) = 1 := by
    rw [div_mul_div_comm, mul_comm (2 : ℝ) ε, div_self (mul_ne_zero hε.ne' two_ne_zero)]
  calc
    P.real D = P.real D * (2 / ε * (ε / 2)) := by rw [hcancel, mul_one]
    _ = 2 / ε * (P.real D * (ε / 2)) := by ring
    _ ≤ 2 / ε * (P.real s ^ (1 / 2 : ℝ) * (∫ ω, Y ω ^ 2 ∂P) ^ (1 / 2 : ℝ)) :=
      mul_le_mul_of_nonneg_left hmarkov (div_pos zero_lt_two hε).le
    _ = 2 / ε * P.real s ^ (1 / 2 : ℝ) * (∫ ω, Y ω ^ 2 ∂P) ^ (1 / 2 : ℝ) := (mul_assoc _ _ _).symm

#print axioms condMean_deviation_le_sqrt_tail

end TensorEngine.ProgramsModes
