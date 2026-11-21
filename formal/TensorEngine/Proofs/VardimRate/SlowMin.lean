import TensorEngine.Proofs.Programs.Measurable.Controlled
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimReal.Coupled
import TensorEngine.Proofs.VardimReal.RealRecursion

/-! P72 CE 18 uses fresh matrices at distinct profiles with logarithmic output width. -/

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

/-- The rectangular ones-input program, with the orientation of its single use selectable. -/
def onesMatmulSpec (tr : Bool) : Spec Bool :=
  { witnessSpec with tr := fun _ => tr }

/-- The linear test reads the only G-var in its output class. -/
def onesMatmulAverage (tr : Bool) (n : Bool → ℕ) (W : WIdx (onesMatmulSpec tr) n → ℝ) : ℝ :=
  empiricalAverage (onesMatmulSpec tr) n (execute (onesMatmulSpec tr) n W 1)
    ((onesMatmulSpec tr).outputClass 0) (fun u => u 0)

/-- The forward witness and its test meet TP1's controlled-growth assumptions. -/
theorem slowMin_forward_controlled :
    (∀ k, witnessSpec.tr k = false) ∧
    Programs.Measurable.Controlled (witnessSpec.φ 0 0) ∧
    Programs.Measurable.Controlled (fun u : Fin 1 → ℝ => u 0) := by
  refine ⟨fun _ => rfl, Programs.Measurable.controlled_const 1, ?_⟩
  apply Programs.Measurable.controlled_norm.of_abs_le
  intro u
  simpa only [abs_norm, Real.norm_eq_abs] using norm_le_pi_norm u (0 : Fin 1)

/-- In either orientation each raw matrix entry contributes once with the original fan-in factor. -/
theorem onesMatmulAverage_eq_sum (tr : Bool) (n : Bool → ℕ) (W : WIdx (onesMatmulSpec tr) n → ℝ) :
    onesMatmulAverage tr n W =
      ∑ a, W a * (factor (onesMatmulSpec tr) n 0 / n ((onesMatmulSpec tr).outputClass 0)) := by
  sorry

/-- With s columns and t rows the average has variance 1/t forward and t/s² transposed. -/
theorem onesMatmulAverage_law (tr : Bool) (n : Bool → ℕ) (hn : ∀ c, 0 < n c) :
    MeasurePreserving (onesMatmulAverage tr n) (law (onesMatmulSpec tr) n)
      (gaussianReal 0 (if tr then (n true : ℝ) / (n false : ℝ) ^ 2 else (n true : ℝ)⁻¹).toNNReal) := by
  sorry

/-- The first output has only its centred Gaussian hat in the VarDim recursion. -/
theorem first_output_realLimit_coord {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ) :
    S.realLimit (T := 1) ρ (S.outputClass 0) (fun u => u 0) = 0 := by
  sorry

/-- Experiment k uses P72's m = k + 3, with m columns and ⌊log m⌋ rows. -/
def slowMinProfile (k : ℕ) (c : Bool) : ℕ :=
  if c then ⌊Real.log (↑(k + 3) : ℝ)⌋₊ else k + 3

theorem slowMinProfile_pos (k : ℕ) (c : Bool) : 0 < slowMinProfile k c := by
  sorry

theorem slowMinProfile_injective : Function.Injective slowMinProfile := by
  intro i j h
  exact Nat.add_right_cancel (show i + 3 = j + 3 from congrFun h false)

theorem slowMin_min_tendsto :
    Tendsto (fun k => min (slowMinProfile k false) (slowMinProfile k true)) atTop atTop := by
  sorry

/-- The independent product is over full Gaussian matrix experiments. -/
abbrev slowMinProduct : Measure (∀ k, WIdx witnessSpec (slowMinProfile k) → ℝ) :=
  Measure.infinitePi fun k => law witnessSpec (slowMinProfile k)

/-- P72 (51) gives the exact marginal before coupling across widths. -/
theorem slowMin_average_law (k : ℕ) :
    MeasurePreserving (onesMatmulAverage false (slowMinProfile k)) (law witnessSpec (slowMinProfile k))
      (gaussianReal 0 ((slowMinProfile k true : ℝ)⁻¹).toNNReal) :=
  onesMatmulAverage_law false (slowMinProfile k) (slowMinProfile_pos k)

/-- Integrating on [t, t + 1/t] and its reflection gives P72 (52). -/
theorem stdGaussian_abs_tail_lower (t : ℝ) (ht : 1 ≤ t) :
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi) *
      Real.exp (-t ^ 2 / 2) / t) ≤ gaussianReal 0 1 {z : ℝ | t ≤ |z|} := by
  let u := t + t⁻¹
  let s := Set.Ioo (-u) (-t) ∪ Set.Ioo t u
  have ht0 : 0 < t := zero_lt_one.trans_le ht
  have htu : t ≤ u := le_add_of_nonneg_right (inv_nonneg.mpr ht0.le)
  -- Expanding (t + 1/t)² adds 2 + 1/t², which is at most 3.
  have hu2 : u ^ 2 ≤ t ^ 2 + 3 := by
    have hi : (t⁻¹) ^ 2 ≤ 1 ^ 2 :=
      pow_le_pow_left₀ (inv_nonneg.mpr ht0.le) (inv_le_one_of_one_le₀ ht) 2
    dsimp only [u]
    nlinarith only [hi, mul_inv_cancel₀ ht0.ne']
  have hs : ∀ x ∈ s, t ≤ |x| ∧ |x| ≤ u := by
    intro x hx
    rcases hx with hx | hx
    · rw [abs_of_nonpos (hx.2.le.trans (neg_nonpos.mpr ht0.le))]
      exact ⟨by linarith [hx.2], by linarith [hx.1]⟩
    · rw [abs_of_nonneg (ht0.le.trans hx.1.le)]
      exact ⟨hx.1.le, hx.2.le⟩
  -- Each of the two disjoint intervals contributes its full length.
  have hdis : Disjoint (Set.Ioo (-u) (-t)) (Set.Ioo t u) := by
    refine Set.disjoint_left.mpr fun x hx hy => ?_
    linarith [hx.2, hy.1]
  have hvol : volume s = ENNReal.ofReal (2 * t⁻¹) := by
    change volume (Set.Ioo (-u) (-t) ∪ Set.Ioo t u) = _
    rw [measure_union hdis measurableSet_Ioo]
    simp only [Real.volume_Ioo]
    rw [← ENNReal.ofReal_add (sub_nonneg.mpr (neg_le_neg htu)) (sub_nonneg.mpr htu)]
    apply congrArg ENNReal.ofReal
    dsimp only [u]
    ring
  let c := (Real.sqrt (2 * Real.pi))⁻¹ * (Real.exp (-(3 : ℝ) / 2) * Real.exp (-t ^ 2 / 2))
  -- The same density lower bound holds on both intervals because the exponent uses x².
  have hpdf (x : ℝ) (hx : x ∈ s) : c ≤ gaussianPDFReal 0 1 x := by
    have hx2 : x ^ 2 ≤ t ^ 2 + 3 := calc
      x ^ 2 = |x| ^ 2 := (sq_abs x).symm
      _ ≤ u ^ 2 := pow_le_pow_left₀ (abs_nonneg x) (hs x hx).2 2
      _ ≤ _ := hu2
    dsimp only [c]
    rw [← Real.exp_add, gaussianPDFReal_def]
    simp only [NNReal.coe_one, mul_one, sub_zero]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith only [hx2])) (by positivity)
  have hc : 0 ≤ c := by
    dsimp only [c]
    positivity
  calc
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi) *
        Real.exp (-t ^ 2 / 2) / t) = ∫⁻ _ in s, ENNReal.ofReal c := by
      rw [setLIntegral_const, hvol, ← ENNReal.ofReal_mul hc]
      apply congrArg ENNReal.ofReal
      dsimp only [c]
      simp only [div_eq_mul_inv]
      ring
    _ ≤ ∫⁻ x in s, gaussianPDF 0 1 x := by
      refine setLIntegral_mono' (measurableSet_Ioo.union measurableSet_Ioo) fun x hx => ?_
      rw [gaussianPDF_def]
      exact ENNReal.ofReal_le_ofReal (hpdf x hx)
    _ = gaussianReal 0 1 s := (gaussianReal_apply 0 one_ne_zero s).symm
    _ ≤ _ := measure_mono fun x hx => (hs x hx).1

/-- P72 CE 18 gives an explicit tail bound at the logarithmic widths. -/
theorem slowMin_deviation_lower_bound (k : ℕ) :
    let m : ℝ := (k + 3 : ℕ)
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi * (m * Real.log m))) ≤
      law witnessSpec (slowMinProfile k) {W | 1 ≤ |onesMatmulAverage false (slowMinProfile k) W|} := by
  let m : ℝ := (k + 3 : ℕ)
  let d : ℝ := slowMinProfile k true
  have hm : 1 ≤ m := by
    change (1 : ℝ) ≤ (↑(k + 3) : ℝ)
    exact_mod_cast (show 1 ≤ k + 3 by omega)
  have hd : 1 ≤ d := by
    change (1 : ℝ) ≤ (↑(slowMinProfile k true) : ℝ)
    exact_mod_cast (show 1 ≤ slowMinProfile k true from slowMinProfile_pos k true)
  have hd0 : 0 < d := zero_lt_one.trans_le hd
  have hdlog : d ≤ Real.log m := by
    change (↑⌊Real.log m⌋₊ : ℝ) ≤ Real.log m
    exact Nat.floor_le (Real.log_nonneg hm)
  -- At the larger threshold √(log m), the exponential factor is exactly 1/√m.
  have hexp : Real.exp (-(Real.sqrt (Real.log m)) ^ 2 / 2) = (Real.sqrt m)⁻¹ := by
    rw [Real.sq_sqrt (Real.log_nonneg hm), neg_div, Real.exp_neg, Real.exp_half,
      Real.exp_log (zero_lt_one.trans_le hm)]
  let B := {x : ℝ | 1 ≤ |x|}
  have hB : MeasurableSet B := measurableSet_le measurable_const measurable_id.abs
  have hscale : (NNReal.sqrt (d⁻¹).toNNReal : ℝ) = (Real.sqrt d)⁻¹ := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ (inv_nonneg.mpr hd0.le), Real.sqrt_inv]
  calc
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi * (m * Real.log m))) =
        ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi) *
          Real.exp (-(Real.sqrt (Real.log m)) ^ 2 / 2) / Real.sqrt (Real.log m)) := by
      rw [hexp, Real.sqrt_mul (by positivity : 0 ≤ 2 * Real.pi),
        Real.sqrt_mul (zero_lt_one.trans_le hm).le]
      apply congrArg ENNReal.ofReal
      simp only [div_eq_mul_inv, mul_inv_rev]
      ring
    _ ≤ gaussianReal 0 1 {z : ℝ | Real.sqrt (Real.log m) ≤ |z|} :=
      stdGaussian_abs_tail_lower _ (Real.one_le_sqrt.mpr (hd.trans hdlog))
    _ ≤ gaussianReal 0 (d⁻¹).toNNReal B := by
      -- Scaling by 1/√d sends this entire tail into the unit-deviation event.
      rw [Limits.gaussianReal_eq_map_sqrt (d⁻¹).toNNReal,
        Measure.map_apply (measurable_const_mul _) hB]
      apply measure_mono
      intro z hz
      change 1 ≤ |(NNReal.sqrt (d⁻¹).toNNReal : ℝ) * z|
      rw [hscale, abs_mul, abs_of_nonneg (inv_nonneg.mpr (Real.sqrt_nonneg d)),
        one_le_inv_mul₀ (Real.sqrt_pos.mpr hd0)]
      exact (Real.sqrt_le_sqrt hdlog).trans hz
    _ = _ := ((slowMin_average_law k).measure_preimage hB.nullMeasurableSet).symm

/-- The logarithmic tail bound dominates a positive multiple of the harmonic series. -/
theorem slowMin_deviation_ge_harmonic :
    ∃ b : ℝ, 0 < b ∧ ∀ k : ℕ, ENNReal.ofReal (b / (k + 3 : ℕ)) ≤
      law witnessSpec (slowMinProfile k) {W | 1 ≤ |onesMatmulAverage false (slowMinProfile k) W|} := by
  let b : ℝ := 2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi)
  have hb : 0 < b := by
    dsimp only [b]
    positivity
  refine ⟨b, hb, ?_⟩
  intro k
  let m : ℝ := (k + 3 : ℕ)
  have hm : 1 < m := by
    change (1 : ℝ) < (↑(k + 3) : ℝ)
    exact_mod_cast (show 1 < k + 3 by omega)
  have hm0 : 0 < m := zero_lt_one.trans hm
  have hden0 : 0 < Real.sqrt (m * Real.log m) :=
    Real.sqrt_pos.2 (mul_pos hm0 (Real.log_pos hm))
  have hden : Real.sqrt (m * Real.log m) ≤ m := by
    apply (Real.sqrt_le_left hm0.le).2
    rw [pow_two]
    exact mul_le_mul_of_nonneg_left (Real.log_le_self hm0.le) hm0.le
  calc
    ENNReal.ofReal (b / m) ≤ ENNReal.ofReal (b / Real.sqrt (m * Real.log m)) :=
      ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_left hb.le hden0 hden)
    _ = ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) /
        Real.sqrt (2 * Real.pi * (m * Real.log m))) := by
      dsimp only [b]
      rw [div_div, Real.sqrt_mul (by positivity : 0 ≤ 2 * Real.pi)]
    _ ≤ _ := slowMin_deviation_lower_bound k

theorem slowMin_deviation_tsum :
    (∑' k, law witnessSpec (slowMinProfile k)
      {W | 1 ≤ |onesMatmulAverage false (slowMinProfile k) W|}) = ∞ := by
  sorry

/-- The second Borel–Cantelli lemma gives unit deviations infinitely often on the product space. -/
theorem slowMin_frequently_deviates :
    ∀ᵐ ω ∂slowMinProduct, ∃ᶠ k in atTop, 1 ≤ |onesMatmulAverage false (slowMinProfile k) (ω k)| := by
  sorry

/-- P72 CE 18 refutes the sufficiency of minimum-width growth for a.s. convergence in TP1 [L:3811]. -/
theorem vardim_slow_min_not_as :
    Function.Injective slowMinProfile ∧
    Tendsto (fun k => min (slowMinProfile k false) (slowMinProfile k true)) atTop atTop ∧
    (∀ ρ : Bool → ℝ, (∀ c, 0 < ρ c) → witnessSpec.realLimit (T := 1) ρ true (fun u => u 0) = 0) ∧
    (∀ᵐ ω ∂slowMinProduct,
      ¬ Tendsto (fun k => onesMatmulAverage false (slowMinProfile k) (ω k)) atTop (𝓝 0)) := by
  refine ⟨slowMinProfile_injective, slowMin_min_tendsto, fun ρ _ => first_output_realLimit_coord witnessSpec ρ, ?_⟩
  filter_upwards [slowMin_frequently_deviates] with ω hbad
  intro hlim
  obtain ⟨K, hK⟩ := Metric.tendsto_atTop.1 hlim 1 zero_lt_one
  apply hbad
  filter_upwards [eventually_ge_atTop K] with k hk
  simpa only [not_le, Real.dist_eq, sub_zero] using hK k hk

#print axioms vardim_slow_min_not_as

end TensorEngine.VardimRate
