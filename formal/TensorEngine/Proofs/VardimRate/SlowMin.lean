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
  sorry

/-- P72 CE 18 gives an explicit tail bound at the logarithmic widths. -/
theorem slowMin_deviation_lower_bound (k : ℕ) :
    let m : ℝ := (k + 3 : ℕ)
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi * (m * Real.log m))) ≤
      law witnessSpec (slowMinProfile k) {W | 1 ≤ |onesMatmulAverage false (slowMinProfile k) W|} := by
  sorry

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
  obtain ⟨b, hb, hlower⟩ := slowMin_deviation_ge_harmonic
  by_contra hfinite
  -- A finite total mass would make the real harmonic lower bound summable.
  have hscaled : Summable (fun k : ℕ => b / (k + 3 : ℕ)) := by
    refine Summable.of_nonneg_of_le (fun k => div_nonneg hb.le (Nat.cast_nonneg (k + 3))) ?_
      (ENNReal.summable_toReal hfinite)
    intro k
    exact (ENNReal.ofReal_le_iff_le_toReal (ENNReal.ne_top_of_tsum_ne_top hfinite k)).1 (hlower k)
  -- Remove the three-term shift and the nonzero constant to recover the harmonic series.
  apply Real.not_summable_one_div_natCast
  apply (summable_nat_add_iff (f := fun n : ℕ => 1 / (n : ℝ)) 3).1
  exact (summable_const_div_iff (f := fun k : ℕ => ((k + 3 : ℕ) : ℝ)) hb.ne').1 hscaled

/-- The second Borel–Cantelli lemma gives unit deviations infinitely often on the product space. -/
theorem slowMin_frequently_deviates :
    ∀ᵐ ω ∂slowMinProduct, ∃ᶠ k in atTop, 1 ≤ |onesMatmulAverage false (slowMinProfile k) (ω k)| := by
  let μ (k : ℕ) := law witnessSpec (slowMinProfile k)
  let A (k : ℕ) : Set (WIdx witnessSpec (slowMinProfile k) → ℝ) :=
    {W | 1 ≤ |onesMatmulAverage false (slowMinProfile k) W|}
  let B (k : ℕ) := {ω : ∀ j, WIdx witnessSpec (slowMinProfile j) → ℝ | ω k ∈ A k}
  have hA : ∀ k, MeasurableSet (A k) := fun k =>
    measurableSet_le measurable_const (slowMin_average_law k).measurable.abs
  have hB : ∀ k, MeasurableSet (B k) := fun k => (measurable_pi_apply k) (hA k)
  -- Each cylinder has the same mass as the deviation event at its own width.
  have hsum : (∑' k, slowMinProduct (B k)) = ∞ := by
    rw [← slowMin_deviation_tsum]
    exact tsum_congr fun k => (measurePreserving_eval_infinitePi μ k).measure_preimage
      (hA k).nullMeasurableSet
  -- Borel–Cantelli gives full measure to the limsup of these independent cylinders.
  have hlim : slowMinProduct (limsup B atTop) = 1 :=
    measure_limsup_eq_one hB (ProgramsAS.iIndepSet_coord (μ := μ) hA) hsum
  have hae : ∀ᵐ ω ∂slowMinProduct, ω ∈ limsup B atTop :=
    (mem_ae_iff_prob_eq_one (μ := slowMinProduct) (MeasurableSet.measurableSet_limsup hB)).2 hlim
  filter_upwards [hae] with ω hω
  exact (mem_limsup_iff_frequently_mem (s := B)).1 hω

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
