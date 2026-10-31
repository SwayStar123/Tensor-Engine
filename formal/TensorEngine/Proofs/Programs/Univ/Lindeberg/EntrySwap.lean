/- Lindeberg swap, entry-wise (task 41, G11): the remainder of the second-order Taylor expansion of `F` in one entry
   `κ` of the matrices is dominated by `√n^{-3} ∫₀¹ |κ-entry|³ |∂³_κ F| (scaleAt κ θ ·) dθ` (`lineRem_le`), and, for
   standardised entry laws, the swap of the law of entry κ changes `E F` by at most the integral of the remainder
   under both laws (`abs_sub_integral_le`). -/
import TensorEngine.Proofs.Programs.Univ.Apriori.Deriv
import TensorEngine.Proofs.Programs.Univ.Apriori.Update
import TensorEngine.Proofs.Programs.Univ.Lindeberg.EntryTaylor

open MeasureTheory
open scoped ContDiff ENNReal

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ}

/-- The second-order Taylor remainder of `F` in the entry κ, at the point `update W κ 0`, evaluated at `x`. -/
def lineRem (F : (Idx M n → ℝ) → ℝ) (κ : Idx M n) (W : Idx M n → ℝ) (x : ℝ) : ℝ :=
  F (Function.update W κ x) - (F (Function.update W κ 0)
    + deriv (fun y => F (Function.update W κ y)) 0 * x
    + iteratedDeriv 2 (fun y => F (Function.update W κ y)) 0 / 2 * x ^ 2)

/-- The cubic weight `|W κ|³ |S (scaleAt κ θ W)|` that dominates the remainder. -/
def cubic (κ : Idx M n) (S : (Idx M n → ℝ) → ℝ) (θ : ℝ) (W : Idx M n → ℝ) : ℝ :=
  |W κ| ^ 3 * |S (scaleAt κ θ W)|

/-- Its integral over the segment `θ ∈ (0, 1]`. -/
def cubicInt (κ : Idx M n) (S : (Idx M n → ℝ) → ℝ) (W : Idx M n → ℝ) : ℝ≥0∞ :=
  ∫⁻ θ in Set.Ioc (0 : ℝ) 1, ENNReal.ofReal (cubic κ S θ W)

theorem continuous_scaleAt_uncurry (κ : Idx M n) :
    Continuous fun p : ℝ × (Idx M n → ℝ) => scaleAt κ p.1 p.2 :=
  continuous_snd.update κ (continuous_fst.mul ((continuous_apply κ).comp continuous_snd))

variable {F S : (Idx M n → ℝ) → ℝ} {κ : Idx M n}

theorem continuous_cubic (hS : Continuous S) (κ : Idx M n) :
    Continuous fun p : ℝ × (Idx M n → ℝ) => cubic κ S p.1 p.2 :=
  (((continuous_apply κ).comp continuous_snd).abs.pow 3).mul
    (hS.comp (continuous_scaleAt_uncurry κ)).abs

theorem measurable_cubicInt (hS : Continuous S) (κ : Idx M n) : Measurable (cubicInt κ S) :=
  Measurable.lintegral_prod_right' (f := fun p : (Idx M n → ℝ) × ℝ => ENNReal.ofReal (cubic κ S p.2 p.1))
    (ENNReal.measurable_ofReal.comp ((continuous_cubic hS κ).comp continuous_swap).measurable)

theorem contDiff_line (hF : ContDiff ℝ ∞ F) (κ : Idx M n) (W : Idx M n → ℝ) :
    ContDiff ℝ ∞ fun y => F (Function.update W κ y) :=
  hF.comp (contDiff_update ∞ W κ)

/-- The remainder is `√n^{-3} / 2` times the integral of the cubic weight along the segment. -/
theorem lineRem_le (hn : 1 ≤ n) (hF : ContDiff ℝ ∞ F) (κ : Idx M n) (W : Idx M n → ℝ) (x : ℝ) :
    ENNReal.ofReal |lineRem F κ W x|
      ≤ ENNReal.ofReal (1 / (2 * Real.sqrt n ^ 3)) * cubicInt κ (spd [κ, κ, κ] F)
        (Function.update W κ x) := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  have hT := taylor2_integral_bound ((contDiff_line hF κ W).of_le (by norm_num)) x
  have hthird : ∀ θ : ℝ, iteratedDeriv 3 (fun y => F (Function.update W κ y)) (θ * x)
      = spd [κ, κ, κ] F (scaleAt κ θ (Function.update W κ x)) / Real.sqrt n ^ 3 := fun θ => by
    have := spd_replicate_update hF κ W (θ * x) 3
    simp only [List.replicate_succ, List.replicate_zero] at this
    simp only [scaleAt, Function.update_self, Function.update_idem]
    rw [this]
    field_simp
  simp only [hthird] at hT
  have hSc : Continuous (spd [κ, κ, κ] F) := (hF.spd _).continuous
  have hg : Continuous fun θ : ℝ => cubic κ (spd [κ, κ, κ] F) θ (Function.update W κ x) :=
    (continuous_cubic hSc κ).comp (continuous_id.prodMk (continuous_const (y := Function.update W κ x)))
  have hcub : ∀ θ : ℝ, cubic κ (spd [κ, κ, κ] F) θ (Function.update W κ x)
      = |x| ^ 3 * |spd [κ, κ, κ] F (scaleAt κ θ (Function.update W κ x))| := fun θ => by simp [cubic]
  have key : |x| ^ 3 / 2 * ∫ θ in (0 : ℝ)..1,
        |spd [κ, κ, κ] F (scaleAt κ θ (Function.update W κ x)) / Real.sqrt n ^ 3|
      = 1 / (2 * Real.sqrt n ^ 3)
        * ∫ θ in (0 : ℝ)..1, cubic κ (spd [κ, κ, κ] F) θ (Function.update W κ x) := by
    simp_rw [hcub, abs_div, abs_pow, abs_of_pos hs, intervalIntegral.integral_const_mul,
      intervalIntegral.integral_div]
    field_simp
  have hnn : 0 ≤ ∫ θ in (0 : ℝ)..1, cubic κ (spd [κ, κ, κ] F) θ (Function.update W κ x) :=
    intervalIntegral.integral_nonneg zero_le_one fun θ _ => by unfold cubic; positivity
  calc ENNReal.ofReal |lineRem F κ W x|
      ≤ ENNReal.ofReal (1 / (2 * Real.sqrt n ^ 3)
        * ∫ θ in (0 : ℝ)..1, cubic κ (spd [κ, κ, κ] F) θ (Function.update W κ x)) :=
        ENNReal.ofReal_le_ofReal (hT.trans_eq key)
    _ = _ := by
      rw [ENNReal.ofReal_mul (by positivity), cubicInt, intervalIntegral.integral_of_le zero_le_one,
        ofReal_integral_eq_lintegral_ofReal (hg.integrableOn_Ioc)
          (Filter.Eventually.of_forall fun θ => by unfold cubic; positivity)]

section Swap

variable {m : ℕ → ℝ} {ρ : Measure ℝ}

/-- A standardised law kills the degree-2 Taylor polynomial, up to its constant and quadratic coefficients. -/
theorem integral_sub_quadratic {f : ℝ → ℝ} (hρ : InClass m ρ) (hv : ∫ x, x ^ 2 ∂ρ = 1) (hf : Integrable f ρ)
    (a b c : ℝ) : ∫ x, (f x - (a + b * x + c * x ^ 2)) ∂ρ = ∫ x, f x ∂ρ - (a + c) := by
  have := hρ.prob
  have h1 : Integrable (fun x : ℝ => x) ρ :=
    (integrable_norm_iff aestronglyMeasurable_id).1 (by simpa using (hρ.mom 1).1)
  have h2 : Integrable (fun x : ℝ => x ^ 2) ρ := by simpa using (hρ.mom 2).1
  have hp1 : Integrable (fun x : ℝ => a + b * x) ρ := (integrable_const a).add (h1.const_mul b)
  have hp : Integrable (fun x : ℝ => a + b * x + c * x ^ 2) ρ := hp1.add (h2.const_mul c)
  rw [integral_sub hf hp, integral_add hp1 (h2.const_mul c), integral_add (integrable_const a) (h1.const_mul b)]
  rw [integral_const_mul, integral_const_mul, hρ.mean, hv]
  simp

theorem integral_lineRem (hF : ContDiff ℝ ∞ F) {B : ℝ} (hB : ∀ W, |F W| ≤ B) (hρ : InClass m ρ)
    (hv : ∫ x, x ^ 2 ∂ρ = 1) (κ : Idx M n) (W : Idx M n → ℝ) :
    ∫ x, lineRem F κ W x ∂ρ = ∫ x, F (Function.update W κ x) ∂ρ
      - (F (Function.update W κ 0) + iteratedDeriv 2 (fun y => F (Function.update W κ y)) 0 / 2) := by
  have := hρ.prob
  exact integral_sub_quadratic hρ hv (Integrable.of_bound (C := B) (contDiff_line hF κ W).continuous.aestronglyMeasurable
    (ae_of_all _ fun x => by simpa using hB _)) _ _ _

/-- One law's share of the swap: the integral of the remainder is bounded by the cubic weight under that law. -/
theorem norm_integral_lineRem_le (hn : 1 ≤ n) (hF : ContDiff ℝ ∞ F) (κ : Idx M n) (W : Idx M n → ℝ) :
    ENNReal.ofReal ‖∫ x, lineRem F κ W x ∂ρ‖
      ≤ ENNReal.ofReal (1 / (2 * Real.sqrt n ^ 3))
        * ∫⁻ x, cubicInt κ (spd [κ, κ, κ] F) (Function.update W κ x) ∂ρ := by
  calc ENNReal.ofReal ‖∫ x, lineRem F κ W x ∂ρ‖
      ≤ ENNReal.ofReal (∫⁻ x, ENNReal.ofReal ‖lineRem F κ W x‖ ∂ρ).toReal :=
        ENNReal.ofReal_le_ofReal (norm_integral_le_lintegral_norm _)
    _ ≤ ∫⁻ x, ENNReal.ofReal ‖lineRem F κ W x‖ ∂ρ := ENNReal.ofReal_toReal_le
    _ ≤ ∫⁻ x, ENNReal.ofReal (1 / (2 * Real.sqrt n ^ 3))
        * cubicInt κ (spd [κ, κ, κ] F) (Function.update W κ x) ∂ρ :=
        lintegral_mono fun x => by simpa using lineRem_le hn hF κ W x
    _ = _ := lintegral_const_mul' _ _ ENNReal.ofReal_ne_top

/-- Swapping the law of entry κ from γ to μ changes `E F(update W κ ·)` by the cubic weights under both laws. -/
theorem abs_sub_integral_le (hn : 1 ≤ n) (hF : ContDiff ℝ ∞ F) {B : ℝ} (hB : ∀ W, |F W| ≤ B) {μ γ : Measure ℝ}
    (hμ : InClass m μ) (hγ : InClass m γ) (hμv : ∫ x, x ^ 2 ∂μ = 1) (hγv : ∫ x, x ^ 2 ∂γ = 1)
    (κ : Idx M n) (W : Idx M n → ℝ) :
    ENNReal.ofReal |∫ x, F (Function.update W κ x) ∂μ - ∫ x, F (Function.update W κ x) ∂γ|
      ≤ ENNReal.ofReal (1 / (2 * Real.sqrt n ^ 3))
        * (∫⁻ x, cubicInt κ (spd [κ, κ, κ] F) (Function.update W κ x) ∂μ
          + ∫⁻ x, cubicInt κ (spd [κ, κ, κ] F) (Function.update W κ x) ∂γ) := by
  have hdiff : ∫ x, F (Function.update W κ x) ∂μ - ∫ x, F (Function.update W κ x) ∂γ
      = ∫ x, lineRem F κ W x ∂μ - ∫ x, lineRem F κ W x ∂γ := by
    rw [integral_lineRem hF hB hμ hμv, integral_lineRem hF hB hγ hγv]
    ring
  rw [hdiff, mul_add]
  refine (ENNReal.ofReal_le_ofReal ((abs_sub _ _).trans_eq' rfl)).trans ?_
  rw [ENNReal.ofReal_add (abs_nonneg _) (abs_nonneg _)]
  exact add_le_add (norm_integral_lineRem_le hn hF κ W) (norm_integral_lineRem_le hn hF κ W)

end Swap

end TensorEngine.Programs.Univ
