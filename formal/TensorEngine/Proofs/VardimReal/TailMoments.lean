import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Pow.Integral
import Mathlib.MeasureTheory.Function.LpSeminorm.TriangleInequality
import Mathlib.MeasureTheory.Integral.Gamma

open MeasureTheory Set Real

noncomputable section

namespace TensorEngine.VardimReal

/-- Gaussian-tail moment integral: `2a ∫₀^∞ s^(2a-1) e^{-s²/8} ds = 8^a a!`. -/
theorem gaussian_tail_moment_integral (a : ℕ) (ha : 1 ≤ a) :
    ENNReal.ofReal (2 * a) *
      ∫⁻ t in Ioi (0 : ℝ), ENNReal.ofReal (rexp (-(t ^ 2 / 8))) *
        ENNReal.ofReal (t ^ ((2 * a : ℝ) - 1)) = ENNReal.ofReal (8 ^ a * a.factorial) := by
  obtain ⟨m, rfl⟩ : ∃ m, a = m + 1 := ⟨a - 1, by lia⟩
  have hq : (-1 : ℝ) < 2 * ((m + 1 : ℕ) : ℝ) - 1 := by
    push_cast
    linarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m)]
  have hint := integrableOn_rpow_mul_exp_neg_mul_rpow hq two_pos (by norm_num : (0 : ℝ) < 1 / 8)
  have hnn : 0 ≤ᵐ[volume.restrict (Ioi (0 : ℝ))] fun t : ℝ =>
      t ^ ((2 * ((m + 1 : ℕ) : ℝ)) - 1) * rexp (-(1 / 8) * t ^ (2 : ℝ)) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    exact mul_nonneg (rpow_nonneg (le_of_lt ht) _) (exp_pos _).le
  have hval := integral_rpow_mul_exp_neg_mul_rpow two_pos hq (by norm_num : (0 : ℝ) < 1 / 8)
  have hconv : ∫⁻ t in Ioi (0 : ℝ), ENNReal.ofReal (rexp (-(t ^ 2 / 8))) *
        ENNReal.ofReal (t ^ ((2 * ((m + 1 : ℕ) : ℝ)) - 1)) =
      ENNReal.ofReal (∫ t in Ioi (0 : ℝ),
        t ^ ((2 * ((m + 1 : ℕ) : ℝ)) - 1) * rexp (-(1 / 8) * t ^ (2 : ℝ))) := by
    rw [ofReal_integral_eq_lintegral_ofReal hint hnn]
    refine setLIntegral_congr_fun measurableSet_Ioi fun t ht => ?_
    rw [← ENNReal.ofReal_mul (exp_pos _).le, mul_comm, rpow_two]
    congr 3
    ring
  rw [hconv, hval, ← ENNReal.ofReal_mul (by positivity)]
  congr 1
  have h1 : (1 / 8 : ℝ) ^ (-((2 * ((m + 1 : ℕ) : ℝ) - 1) + 1) / 2) = 8 ^ (m + 1) := by
    rw [show -((2 * ((m + 1 : ℕ) : ℝ) - 1) + 1) / 2 = -((m + 1 : ℕ) : ℝ) by ring, rpow_neg
      (by norm_num), rpow_natCast]
    simp
  have h2 : ((2 * ((m + 1 : ℕ) : ℝ) - 1) + 1) / 2 = (m : ℝ) + 1 := by
    push_cast
    ring
  rw [h1, h2, Real.Gamma_nat_eq_factorial, Nat.factorial_succ]
  push_cast
  ring

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- Layer-cake step of p7c (2.4): `E ((V-K)₊)^{2a} ≤ 8^a a!`. -/
theorem lintegral_pos_part_pow_le {V : Ω → ℝ} (hV : Measurable V) {K : ℝ}
    (htail : ∀ s : ℝ, 0 ≤ s → P {ω | K + s < V ω} ≤ ENNReal.ofReal (rexp (-(s ^ 2 / 8))))
    (a : ℕ) (ha : 1 ≤ a) :
    ∫⁻ ω, ENNReal.ofReal (max (V ω - K) 0 ^ ((2 * a : ℝ))) ∂P ≤
      ENNReal.ofReal (8 ^ a * a.factorial) := by
  have hY : Measurable fun ω => max (V ω - K) 0 := (hV.sub_const K).max measurable_const
  have hp : (0 : ℝ) < 2 * a := by
    have : (1 : ℝ) ≤ a := by exact_mod_cast ha
    linarith
  rw [lintegral_rpow_eq_lintegral_meas_lt_mul P (f := fun ω => max (V ω - K) 0)
    (Filter.Eventually.of_forall fun ω => (le_max_right _ _ : (0 : ℝ) ≤ max (V ω - K) 0))
    hY.aemeasurable hp, ← gaussian_tail_moment_integral a ha]
  gcongr ENNReal.ofReal _ * ?_
  refine setLIntegral_mono' measurableSet_Ioi fun t ht => ?_
  gcongr ?_ * _
  have : {ω | t < max (V ω - K) 0} = {ω | K + t < V ω} := by
    ext ω
    simp only [mem_ofPred_eq, lt_max_iff, not_lt_of_gt (mem_Ioi.1 ht), or_false]
    constructor <;> intro h <;> linarith
  rw [this]
  exact htail t (le_of_lt ht)

/-- Step of p7c (2.4): `‖(V-K)₊‖_{L^{2a}} ≤ 2√(2a)`, from `8^a a! ≤ (8a)^a`. -/
theorem eLpNorm_pos_part_le {V : Ω → ℝ} (hV : Measurable V) {K : ℝ}
    (htail : ∀ s : ℝ, 0 ≤ s → P {ω | K + s < V ω} ≤ ENNReal.ofReal (rexp (-(s ^ 2 / 8))))
    (a : ℕ) (ha : 1 ≤ a) :
    eLpNorm (fun ω => max (V ω - K) 0) (2 * a : ℕ) P ≤ ENNReal.ofReal (2 * √(2 * a)) := by
  have hY : Measurable fun ω => max (V ω - K) 0 := (hV.sub_const K).max measurable_const
  have hpos : (0 : ℝ) < 2 * a := by
    have : (1 : ℝ) ≤ a := by exact_mod_cast ha
    linarith
  have hne : ((2 * a : ℕ) : ENNReal) ≠ 0 := by
    exact_mod_cast (by lia : 2 * a ≠ 0)
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal hne (ENNReal.natCast_ne_top _)
    hY.aestronglyMeasurable, ENNReal.toReal_natCast]
  have hmom := lintegral_pos_part_pow_le hV htail a ha (P := P)
  have h1 : ∫⁻ ω, ‖max (V ω - K) 0‖ₑ ^ ((2 * a : ℕ) : ℝ) ∂P =
      ∫⁻ ω, ENNReal.ofReal (max (V ω - K) 0 ^ ((2 * a : ℝ))) ∂P := by
    refine lintegral_congr fun ω => ?_
    rw [Real.enorm_of_nonneg (le_max_right _ _), ENNReal.ofReal_rpow_of_nonneg (le_max_right _ _)
      (by positivity)]
    simp
  rw [h1]
  calc _ ≤ ENNReal.ofReal (8 ^ a * a.factorial) ^ (1 / ((2 * a : ℕ) : ℝ)) :=
        ENNReal.rpow_le_rpow hmom (by positivity)
    _ = ENNReal.ofReal ((8 ^ a * a.factorial) ^ (1 / ((2 * a : ℕ) : ℝ))) :=
        ENNReal.ofReal_rpow_of_nonneg (by positivity) (by positivity)
    _ ≤ _ := by
      refine ENNReal.ofReal_le_ofReal ?_
      have hfa : (a.factorial : ℝ) ≤ (a : ℝ) ^ a := by exact_mod_cast Nat.factorial_le_pow a
      have h8 : (8 ^ a * a.factorial : ℝ) ≤ (8 * a) ^ a := by
        rw [mul_pow]
        gcongr
      calc (8 ^ a * a.factorial : ℝ) ^ (1 / ((2 * a : ℕ) : ℝ))
          ≤ ((8 * a) ^ a : ℝ) ^ (1 / ((2 * a : ℕ) : ℝ)) :=
            rpow_le_rpow (by positivity) h8 (by positivity)
        _ = √(8 * a) := by
            rw [← rpow_natCast, ← rpow_mul (by positivity), Real.sqrt_eq_rpow]
            congr 1
            push_cast
            field_simp
        _ = 2 * √(2 * a) := by
            rw [show (8 : ℝ) * a = 2 ^ 2 * (2 * a) by ring, Real.sqrt_mul (by positivity),
              Real.sqrt_sq (by norm_num)]

variable [IsProbabilityMeasure P]

/-- p7c (2.4): `‖c+V‖_{L^{2a}} ≤ c+K+2√(2a)` for `c ≥ 0` (`c = 0` gives `‖V‖`, `c = 1` gives `‖1+V‖`). -/
theorem eLpNorm_add_const_le {V : Ω → ℝ} (hV : Measurable V) (hV0 : ∀ ω, 0 ≤ V ω) {K : ℝ}
    (hK : 0 ≤ K)
    (htail : ∀ s : ℝ, 0 ≤ s → P {ω | K + s < V ω} ≤ ENNReal.ofReal (rexp (-(s ^ 2 / 8))))
    (a : ℕ) (ha : 1 ≤ a) {c : ℝ} (hc : 0 ≤ c) :
    eLpNorm (fun ω => c + V ω) (2 * a : ℕ) P ≤ ENNReal.ofReal (c + K + 2 * √(2 * a)) := by
  have hY : Measurable fun ω => max (V ω - K) 0 := (hV.sub_const K).max measurable_const
  have hp : (1 : ENNReal) ≤ ((2 * a : ℕ) : ENNReal) := by exact_mod_cast (by lia : 1 ≤ 2 * a)
  have hle : eLpNorm (fun ω => c + V ω) (2 * a : ℕ) P ≤
      eLpNorm (fun ω => (c + K) + max (V ω - K) 0) (2 * a : ℕ) P := by
    refine eLpNorm_mono_real (by fun_prop) fun ω => ?_
    rw [Real.norm_of_nonneg (by linarith [hV0 ω])]
    linarith [le_max_left (V ω - K) 0]
  refine hle.trans ((eLpNorm_add_le (f := fun _ => c + K) (g := fun ω => max (V ω - K) 0) hp).trans ?_)
  rw [ENNReal.ofReal_add (by positivity) (by positivity)]
  gcongr
  · rw [eLpNorm_const _ (by exact_mod_cast (by lia : 2 * a ≠ 0)) (NeZero.ne P)]
    simp [Real.enorm_of_nonneg (by positivity : 0 ≤ c + K)]
  · exact eLpNorm_pos_part_le hV htail a ha

/-- `ν^a e^{-ν} ≤ a^a`, from `e^ν ≥ ν^a / a!`. -/
theorem pow_mul_exp_neg_le_pow (a : ℕ) {ν : ℝ} (hν : 0 ≤ ν) : ν ^ a * rexp (-ν) ≤ (a : ℝ) ^ a := by
  have h1 : ν ^ a ≤ a.factorial * rexp ν := by
    have := Real.pow_div_factorial_le_exp ν hν a
    rwa [div_le_iff₀ (by positivity), mul_comm] at this
  calc ν ^ a * rexp (-ν) ≤ a.factorial * rexp ν * rexp (-ν) := by gcongr
    _ = a.factorial := by
        rw [mul_assoc, ← Real.exp_add]
        simp
    _ ≤ (a : ℝ) ^ a := by exact_mod_cast Nat.factorial_le_pow a

#print axioms eLpNorm_pos_part_le
#print axioms eLpNorm_add_const_le
#print axioms pow_mul_exp_neg_le_pow

end TensorEngine.VardimReal
