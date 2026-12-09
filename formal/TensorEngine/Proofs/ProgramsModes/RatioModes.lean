import TensorEngine.Proofs.ProgramsModes.ClassRows
import TensorEngine.Proofs.VardimRate.BalancedTracking

/-! P444 T2(i): TP3's modes on ratio schedules `n_c(m) / w_m → ρ_c > 0` with `w_m → ∞`, beyond proportional
    widths, from (G1) `vardim_feedback_balanced_rate` and (UM) `uniform_moments_feedback`. -/

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)
  [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} {w : ℕ → ℝ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / w m) atTop (𝓝 (ρ a)))

include P hρ hn

/-- (G1) at a diverging normaliser with (UM) on the eventual box gives every integer mean. -/
theorem classAverage_ratio_powerMeans (hw : Tendsto w atTop atTop) (c : C) :
    (classRowModel S T c ρ n).PowerMeans := by
  have : Nonempty C := ⟨c⟩
  let D := classRowModel S T c ρ n
  have : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  rintro f ⟨Lf, pf, hf⟩ r hr
  obtain ⟨R, _, -, hbal⟩ := eventually_balanced_minDim hρ hn
  obtain ⟨q, hq⟩ : ∃ q, 2 * r = q + 1 := ⟨2 * r - 1, by omega⟩
  obtain ⟨V, hV⟩ := classAverage_moment_bound c P R hf (D.expectation f) q
  have hH : ∀ᶠ m in atTop, Integrable (fun W => |D.average f m W - D.expectation f| ^ (2 * r)) (D.law m) ∧
      ∫ W, |D.average f m W - D.expectation f| ^ (2 * r) ∂D.law m ≤ V := by
    rw [hq]
    exact hbal.mono fun m hm => hV (n m) (minDim (n m)) hm.1
  have hcvp : CvP D.law (D.average f) (D.expectation f) := by
    intro ε hε
    obtain ⟨K, hK, htail⟩ := feedback_ratio_tail S P hf c hρ n hn hε 1
    have hinv : Tendsto (fun m => (ENNReal.ofReal (w m))⁻¹) atTop (𝓝 0) := by
      have hz : Tendsto (fun m => ENNReal.ofReal (w m)⁻¹) atTop (𝓝 0) := by
        have h := ENNReal.tendsto_ofReal (tendsto_inv_atTop_zero.comp hw)
        rw [ENNReal.ofReal_zero] at h
        exact h
      exact hz.congr' ((hw.eventually (eventually_gt_atTop (0 : ℝ))).mono fun m hwm =>
        ENNReal.ofReal_inv_of_pos hwm)
    have hbound : Tendsto (fun m => K * (ENNReal.ofReal (w m))⁻¹) atTop (𝓝 0) := by
      simpa only [mul_zero] using ENNReal.Tendsto.const_mul hinv (Or.inr hK)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hbound
      (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [htail] with m hm
    rw [pow_one] at hm
    exact hm
  have hs := classRows_symmetric (ρ := ρ) (n := n) c P
  have hm (m : ℕ) : Measurable (D.average f m) :=
    D.measurable_average hf.continuous.measurable m (hs.measurable_row m)
  exact tendsto_integral_pow_of_cvp hcvp hm hr hH

/-- TP3's mean, conditional-L¹ and distinct-row modes [X:11-32], [X:103-116], [X:148-161] on every ratio schedule
    with diverging normaliser, at the limit at ρ. -/
theorem vardim_ratio_modes.{u} (hw : Tendsto w atTop atTop) (c : C) :
    RowModel.MeanModes.{u} (classRowModel S T c ρ n) := by
  have hwidth : Tendsto (fun m => n m c) atTop atTop :=
    (tendsto_natCast_atTop_iff (R := ℝ)).1 <|
      ((hn c).pos_mul_atTop (hρ c) hw).congr'
        ((hw.eventually (eventually_gt_atTop (0 : ℝ))).mono fun m hwm =>
          div_mul_cancel₀ (n m c : ℝ) hwm.ne')
  exact (classRowModel S T c ρ n).meanModes_of_estimates (plTests_testClass _) hwidth
    (classRows_symmetric c P) (classRows_integrable c P)
    (classAverage_ratio_powerMeans P hρ hn hw c)

/-- With Σ w_m⁻ˢ < ∞ for some s, (G1) at order 2s makes the square roots of the tails summable: conditional means
    converge a.s. under every coupling and every sequence of sub-σ-algebras. -/
theorem vardim_ratio_modes_as.{u} (hw : Tendsto w atTop atTop) (c : C) {s : ℕ}
    (hs : Summable fun m => (w m)⁻¹ ^ s) : RowModel.Modes.{u} (classRowModel S T c ρ n) := by
  have : Nonempty C := ⟨c⟩
  let D := classRowModel S T c ρ n
  have : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  have hmodes : RowModel.MeanModes.{u} D := vardim_ratio_modes.{u} P hρ hn hw c
  refine ⟨hmodes, ?_⟩
  intro f hf Ω mΩ Pr hPr W hW B hB
  obtain ⟨Lf, pf, hfl⟩ := hf
  let X (m : ℕ) := D.average f m
  let ℓ := D.expectation f
  have hX (m : ℕ) : Measurable (X m) :=
    D.measurable_average hfl.continuous.measurable m (hmodes.measurable_row m)
  refine ProgramsAS.ae_tendsto_of_summable (μ := fun _ : ℕ => Pr)
    (X := fun m => condExp (B m) Pr (X m ∘ W m)) ?_ Pr (fun _ => id) (fun _ => measurable_id)
    (fun _ => Measure.map_id)
  intro ε hε
  let E (m : ℕ) := {ω | ε ≤ |condExp (B m) Pr (X m ∘ W m) ω - ℓ|}
  have h2 := hmodes.averages f ⟨Lf, pf, hfl⟩ 2 (by norm_num)
  obtain ⟨K, hK, htail⟩ := feedback_ratio_tail S P hfl c hρ n hn (half_pos hε) (2 * s)
  have hsum : Summable (fun m => Pr.real (E m)) := by
    apply (hs.mul_left (2 / ε * K.toReal ^ (1 / 2 : ℝ))).of_norm_bounded_eventually_nat
    filter_upwards [h2.1, h2.2.eventually_lt_const (show (0 : ℝ) < 1 by norm_num), htail,
      hw.eventually (eventually_gt_atTop (0 : ℝ))] with m hint hsmall htm hwm
    have hdiff_m : Measurable (fun a => X m a - ℓ) := (hX m).sub measurable_const
    have hdiff_lp : MemLp (fun a => X m a - ℓ) 2 (D.law m) := by
      apply (integrable_norm_rpow_iff (p := 2) hdiff_m.aestronglyMeasurable
        two_ne_zero ENNReal.ofNat_ne_top).1
      simpa only [ENNReal.toReal_ofNat, Real.rpow_ofNat, Real.norm_eq_abs] using hint
    have hX_lp : MemLp (X m) 2 (D.law m) :=
      MemLp.ae_eq (Eventually.of_forall fun a => sub_add_cancel (X m a) ℓ)
        (hdiff_lp.add (memLp_const ℓ))
    have hXW_lp : MemLp (X m ∘ W m) 2 Pr := hX_lp.comp_measurePreserving (hW m)
    -- Conditional Markov and Cauchy–Schwarz trade the moving field for a square-root tail and L² factor.
    have hcond : Pr.real (E m) ≤
        2 / ε * Pr.real {ω | ε / 2 ≤ |(X m ∘ W m) ω - ℓ|} ^ (1 / 2 : ℝ) *
          (∫ ω, |(X m ∘ W m) ω - ℓ| ^ 2 ∂Pr) ^ (1 / 2 : ℝ) :=
      condMean_deviation_le_sqrt_tail (hB m) ((hX m).comp (hW m).measurable) hXW_lp ℓ hε
    let bad := {a | ε / 2 ≤ |X m a - ℓ|}
    have hbad : MeasurableSet bad := measurableSet_le measurable_const hdiff_m.abs
    have hprob_eq : Pr.real {ω | ε / 2 ≤ |(X m ∘ W m) ω - ℓ|} = (D.law m).real bad :=
      (map_measureReal_apply (hW m).measurable hbad).symm.trans
        (congrArg (fun ν : Measure (WIdx S (n m) → ℝ) => ν.real bad) (hW m).map_eq)
    have hmom_eq : (∫ ω, |(X m ∘ W m) ω - ℓ| ^ 2 ∂Pr) = ∫ a, |X m a - ℓ| ^ 2 ∂D.law m :=
      (integral_map (μ := Pr) (hW m).measurable.aemeasurable
        (hdiff_m.abs.pow_const 2).aestronglyMeasurable).symm.trans
        (congrArg (fun ν : Measure (WIdx S (n m) → ℝ) => ∫ a, |X m a - ℓ| ^ 2 ∂ν) (hW m).map_eq)
    have hrhs : K * ((ENNReal.ofReal (w m))⁻¹) ^ (2 * s) =
        ENNReal.ofReal (K.toReal * (w m)⁻¹ ^ (2 * s)) := by
      rw [ENNReal.ofReal_mul ENNReal.toReal_nonneg, ENNReal.ofReal_toReal hK,
        ENNReal.ofReal_pow (inv_nonneg.2 hwm.le), ENNReal.ofReal_inv_of_pos hwm]
    have hreal_tail : (D.law m).real bad ≤ K.toReal * (w m)⁻¹ ^ (2 * s) :=
      ENNReal.toReal_le_of_le_ofReal
        (mul_nonneg ENNReal.toReal_nonneg (pow_nonneg (inv_nonneg.2 hwm.le) _))
        (htm.trans_eq hrhs)
    have hsqrt_tail : (D.law m).real bad ^ (1 / 2 : ℝ) ≤ K.toReal ^ (1 / 2 : ℝ) * (w m)⁻¹ ^ s := calc
      (D.law m).real bad ^ (1 / 2 : ℝ) ≤ (K.toReal * (w m)⁻¹ ^ (2 * s)) ^ (1 / 2 : ℝ) :=
        Real.rpow_le_rpow measureReal_nonneg hreal_tail (by norm_num)
      _ = K.toReal ^ (1 / 2 : ℝ) * ((w m)⁻¹ ^ (2 * s)) ^ (1 / 2 : ℝ) :=
        Real.mul_rpow ENNReal.toReal_nonneg (pow_nonneg (inv_nonneg.2 hwm.le) _)
      _ = K.toReal ^ (1 / 2 : ℝ) * (w m)⁻¹ ^ s := by
        rw [← Real.rpow_natCast_mul (inv_nonneg.2 hwm.le) (2 * s) (1 / 2 : ℝ),
          Nat.cast_mul, Nat.cast_two,
          show (2 : ℝ) * (s : ℝ) * (1 / 2 : ℝ) = (s : ℝ) by ring,
          Real.rpow_natCast]
    have hmom_le : (∫ a, |X m a - ℓ| ^ 2 ∂D.law m) ^ (1 / 2 : ℝ) ≤ 1 :=
      Real.rpow_le_one (integral_nonneg fun a => sq_nonneg _) hsmall.le (by norm_num)
    rw [Real.norm_of_nonneg measureReal_nonneg]
    calc
      Pr.real (E m) ≤ 2 / ε * Pr.real {ω | ε / 2 ≤ |(X m ∘ W m) ω - ℓ|} ^ (1 / 2 : ℝ) *
          (∫ ω, |(X m ∘ W m) ω - ℓ| ^ 2 ∂Pr) ^ (1 / 2 : ℝ) := hcond
      _ = 2 / ε * (D.law m).real bad ^ (1 / 2 : ℝ) *
          (∫ a, |X m a - ℓ| ^ 2 ∂D.law m) ^ (1 / 2 : ℝ) := by rw [hprob_eq, hmom_eq]
      _ ≤ 2 / ε * (K.toReal ^ (1 / 2 : ℝ) * (w m)⁻¹ ^ s) * 1 :=
        mul_le_mul (mul_le_mul_of_nonneg_left hsqrt_tail (div_pos zero_lt_two hε).le) hmom_le
          (Real.rpow_nonneg (integral_nonneg fun a => sq_nonneg _) _)
          (mul_nonneg (div_pos zero_lt_two hε).le
            (mul_nonneg (Real.rpow_nonneg ENNReal.toReal_nonneg _)
              (pow_nonneg (inv_nonneg.2 hwm.le) _)))
      _ = 2 / ε * K.toReal ^ (1 / 2 : ℝ) * (w m)⁻¹ ^ s := by rw [mul_one, ← mul_assoc]
  have hreal (m : ℕ) : ENNReal.ofReal (Pr.real (E m)) = Pr (E m) :=
    ofReal_measureReal (measure_ne_top Pr _)
  simpa only [hreal] using hsum.tsum_ofReal_ne_top

#print axioms classAverage_ratio_powerMeans
#print axioms vardim_ratio_modes
#print axioms vardim_ratio_modes_as

end TensorEngine.ProgramsModes
