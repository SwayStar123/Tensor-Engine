/- Lindeberg swap, entry-wise (task 41, G11): the remainder of the second-order Taylor expansion of `F` in one entry
   `κ` is dominated by `√n^{-3} ∫₀¹ |κ-entry|³ |∂³_κ F| (scaleAt κ θ ·) dθ` (`lineRem_le`). For two standardised
   entry laws in the class, swapping the law of entry κ then changes `E F` by at most `(m 6 + C) / (2 n² √n)`
   (`swap_step`), given the L² bound `C / n²` on `∂³_κ F` under every product law of the class (`hcubic`). -/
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

section Step

variable {C : ℝ} {ν : Idx M n → Measure ℝ}
  (hcubic : ∀ ν : Idx M n → Measure ℝ, (∀ e, InClass m (ν e)) → ∀ κ : Idx M n,
    Integrable (fun W => |spd [κ, κ, κ] F W| ^ 2) (prodLaw ν) ∧
      ∫ W, |spd [κ, κ, κ] F W| ^ 2 ∂prodLaw ν ≤ C / n ^ 2)
include hcubic

theorem nonneg_of_cubic (hn : 1 ≤ n) (hν : ∀ e, InClass m (ν e)) (κ : Idx M n) : 0 ≤ C := by
  by_contra h
  have h0 : 0 ≤ ∫ W, |spd [κ, κ, κ] F W| ^ 2 ∂prodLaw ν := integral_nonneg fun _ => by positivity
  have := div_neg_of_neg_of_pos (not_le.1 h) (pow_pos (Nat.cast_pos.2 hn) 2)
  linarith [(hcubic ν hν κ).2]

/-- The cubic weight at a fixed θ has L¹ norm O(1/n): AM-GM against `W κ ^ 6` and the L² bound on `∂³_κ F`. -/
theorem lintegral_cubic_le (hn : 1 ≤ n) (hF : ContDiff ℝ ∞ F) (hν : ∀ e, InClass m (ν e)) {ρ : Measure ℝ}
    (hρ : InClass m ρ) (κ : Idx M n) {θ : ℝ} (hθ : θ ∈ Set.Icc (0 : ℝ) 1) :
    ∫⁻ W, ENNReal.ofReal (cubic κ (spd [κ, κ, κ] F) θ W) ∂prodLaw (Function.update ν κ ρ)
      ≤ ENNReal.ofReal ((m 6 + C) / (2 * n)) := by
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hC0 := nonneg_of_cubic hcubic hn hν κ
  have hν' : ∀ e, InClass m (Function.update ν κ ρ e) := fun e => by
    by_cases h : e = κ
    · subst h
      simpa using hρ
    · simpa [h] using hν e
  have := fun e => (hν e).prob
  have := hρ.prob
  have := fun e => (hν' e).prob
  have hSc : Continuous (spd [κ, κ, κ] F) := (hF.spd _).continuous
  have hpt : ∀ W : Idx M n → ℝ, ENNReal.ofReal (cubic κ (spd [κ, κ, κ] F) θ W)
      ≤ ENNReal.ofReal (|W κ| ^ 6 / (2 * n))
        + ENNReal.ofReal (n / 2 * spd [κ, κ, κ] F (scaleAt κ θ W) ^ 2) := fun W => by
    rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    set a := |W κ|
    set b := |spd [κ, κ, κ] F (scaleAt κ θ W)|
    have hb : spd [κ, κ, κ] F (scaleAt κ θ W) ^ 2 = b ^ 2 := (sq_abs _).symm
    rw [cubic, hb, ← sub_nonneg]
    have : a ^ 6 / (2 * n) + n / 2 * b ^ 2 - a ^ 3 * b = (a ^ 3 - n * b) ^ 2 / (2 * n) := by
      field_simp
      ring
    rw [this]
    positivity
  have hU : Measurable fun W : Idx M n → ℝ => ENNReal.ofReal (|W κ| ^ 6 / (2 * n)) :=
    ENNReal.measurable_ofReal.comp (Continuous.measurable (by fun_prop))
  have hUb : ∫⁻ W, ENNReal.ofReal (|W κ| ^ 6 / (2 * n)) ∂prodLaw (Function.update ν κ ρ)
      ≤ ENNReal.ofReal (m 6 / (2 * n)) := by
    rw [lintegral_update hU]
    simp only [Function.update_self, lintegral_const, measure_univ, mul_one]
    have hint : Integrable (fun x : ℝ => |x| ^ 6 / (2 * n)) ρ := ((hρ.mom 6).1).div_const _
    rw [← ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun x => by positivity),
      integral_div]
    exact ENNReal.ofReal_le_ofReal (by gcongr; exact (hρ.mom 6).2)
  have hVb : ∫⁻ W, ENNReal.ofReal (n / 2 * spd [κ, κ, κ] F (scaleAt κ θ W) ^ 2)
      ∂prodLaw (Function.update ν κ ρ) ≤ ENNReal.ofReal (C / (2 * n)) := by
    have hmap := map_scaleAt (ν := Function.update ν κ ρ) κ θ
    have hν'' := inClass_update_map (γ := κ) hν' hθ
    set νs := Function.update (Function.update ν κ ρ) κ ((Function.update ν κ ρ κ).map (θ * ·)) with hνs
    have := fun e => (hν'' e).prob
    have hmeas : Measurable fun w : Idx M n → ℝ => ENNReal.ofReal (n / 2 * spd [κ, κ, κ] F w ^ 2) :=
      ENNReal.measurable_ofReal.comp (Continuous.measurable (by have := hSc; fun_prop))
    have hsc : Measurable (scaleAt κ θ : (Idx M n → ℝ) → _) := (contDiff_scaleAt κ θ).continuous.measurable
    calc _ = ∫⁻ w, ENNReal.ofReal (n / 2 * spd [κ, κ, κ] F w ^ 2) ∂(prodLaw (Function.update ν κ ρ)).map (scaleAt κ θ) :=
          (lintegral_map hmeas hsc).symm
      _ = ∫⁻ w, ENNReal.ofReal (n / 2 * spd [κ, κ, κ] F w ^ 2) ∂prodLaw νs := by rw [← hmap]; rfl
      _ ≤ ENNReal.ofReal (C / (2 * n)) := by
        obtain ⟨hI, hle⟩ := hcubic _ hν'' κ
        have hI' : Integrable (fun w => n / 2 * spd [κ, κ, κ] F w ^ 2) (prodLaw νs) := by
          simpa [sq_abs] using hI.const_mul ((n : ℝ) / 2)
        rw [← ofReal_integral_eq_lintegral_ofReal hI' (Filter.Eventually.of_forall fun w => by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        rw [integral_const_mul]
        have := mul_le_mul_of_nonneg_left (by simpa [sq_abs] using hle) (by positivity : (0 : ℝ) ≤ n / 2)
        refine this.trans_eq ?_
        field_simp
  calc _ ≤ ∫⁻ W, (ENNReal.ofReal (|W κ| ^ 6 / (2 * n))
        + ENNReal.ofReal (n / 2 * spd [κ, κ, κ] F (scaleAt κ θ W) ^ 2)) ∂prodLaw (Function.update ν κ ρ) :=
        lintegral_mono hpt
    _ = _ := lintegral_add_left hU _
    _ ≤ ENNReal.ofReal (m 6 / (2 * n)) + ENNReal.ofReal (C / (2 * n)) := add_le_add hUb hVb
    _ = _ := by
      rw [← ENNReal.ofReal_add ?_ (by positivity), add_div]
      exact div_nonneg (le_trans (integral_nonneg fun x => by positivity) (hρ.mom 6).2) (by positivity)

/-- Integrating θ out as well: `E cubicInt ≤ (m 6 + C) / (2n)` under the law with entry κ replaced by ρ. -/
theorem lintegral_cubicInt_le (hn : 1 ≤ n) (hF : ContDiff ℝ ∞ F) (hν : ∀ e, InClass m (ν e)) {ρ : Measure ℝ}
    (hρ : InClass m ρ) (κ : Idx M n) :
    ∫⁻ W, cubicInt κ (spd [κ, κ, κ] F) W ∂prodLaw (Function.update ν κ ρ)
      ≤ ENNReal.ofReal ((m 6 + C) / (2 * n)) := by
  have := fun e => (hν e).prob
  have := hρ.prob
  have hSc : Continuous (spd [κ, κ, κ] F) := (hF.spd _).continuous
  have hmeas : Measurable (Function.uncurry fun (W : Idx M n → ℝ) (θ : ℝ) =>
      ENNReal.ofReal (cubic κ (spd [κ, κ, κ] F) θ W)) :=
    ENNReal.measurable_ofReal.comp ((continuous_cubic hSc κ).comp continuous_swap).measurable
  unfold cubicInt
  rw [lintegral_lintegral_swap hmeas.aemeasurable]
  calc _ ≤ ∫⁻ _ in Set.Ioc (0 : ℝ) 1, ENNReal.ofReal ((m 6 + C) / (2 * n)) :=
        setLIntegral_mono' measurableSet_Ioc fun θ hθ =>
          lintegral_cubic_le hcubic hn hF hν hρ κ ⟨hθ.1.le, hθ.2⟩
    _ = _ := by simp

/-- Swapping the law of entry κ from γ to μ (both standardised, in the class) changes `E F` by `O(n^{-5/2})`. -/
theorem swap_step (hn : 1 ≤ n) (hF : ContDiff ℝ ∞ F) {B : ℝ} (hB : ∀ W, |F W| ≤ B) {μ γ : Measure ℝ}
    (hμ : InClass m μ) (hγ : InClass m γ) (hμv : ∫ x, x ^ 2 ∂μ = 1) (hγv : ∫ x, x ^ 2 ∂γ = 1)
    (hν : ∀ e, InClass m (ν e)) (κ : Idx M n) :
    |∫ W, F W ∂prodLaw (Function.update ν κ μ) - ∫ W, F W ∂prodLaw (Function.update ν κ γ)|
      ≤ (m 6 + C) / (2 * (n ^ 2 * Real.sqrt n)) := by
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn0
  have hC0 := nonneg_of_cubic hcubic hn hν κ
  have hm6 : 0 ≤ m 6 := le_trans (integral_nonneg fun x => by positivity) (hμ.mom 6).2
  have := fun e => (hν e).prob
  have := hμ.prob
  have := hγ.prob
  have hSc : Continuous (spd [κ, κ, κ] F) := (hF.spd _).continuous
  have hFi : ∀ (ρ : Measure ℝ) [IsProbabilityMeasure ρ], Integrable F (prodLaw (Function.update ν κ ρ)) :=
    fun ρ _ => Integrable.of_bound hF.continuous.aestronglyMeasurable B (ae_of_all _ fun W => by simpa using hB W)
  have hint : ∀ (ρ : Measure ℝ) [IsProbabilityMeasure ρ],
      Integrable (fun W => ∫ x, F (Function.update W κ x) ∂ρ) (prodLaw ν) := fun ρ _ =>
    ((measurePreserving_update ν κ ρ).integrable_comp_of_integrable (hFi ρ)).integral_prod_left
  have hG : ∀ (ρ : Measure ℝ) [SFinite ρ], Measurable fun W : Idx M n → ℝ =>
      ∫⁻ x, cubicInt κ (spd [κ, κ, κ] F) (Function.update W κ x) ∂ρ := fun ρ _ =>
    Measurable.lintegral_prod_right' (f := fun p : (Idx M n → ℝ) × ℝ =>
      cubicInt κ (spd [κ, κ, κ] F) (Function.update p.1 κ p.2))
      ((measurable_cubicInt hSc κ).comp measurable_update')
  have hGint : ∀ {ρ : Measure ℝ}, InClass m ρ → ∫⁻ W, ∫⁻ x, cubicInt κ (spd [κ, κ, κ] F)
      (Function.update W κ x) ∂ρ ∂prodLaw ν ≤ ENNReal.ofReal ((m 6 + C) / (2 * n)) := fun {ρ} hρ => by
    have := hρ.prob
    rw [← lintegral_update (measurable_cubicInt hSc κ)]
    exact lintegral_cubicInt_le hcubic hn hF hν hρ κ
  have hK : 0 ≤ (m 6 + C) / (2 * (n ^ 2 * Real.sqrt n)) := by positivity
  rw [integral_update (hFi μ), integral_update (hFi γ), ← integral_sub (hint μ) (hint γ),
    ← ENNReal.ofReal_le_ofReal_iff hK]
  have hnorm := norm_integral_le_lintegral_norm (μ := prodLaw ν)
    (fun W => ∫ x, F (Function.update W κ x) ∂μ - ∫ x, F (Function.update W κ x) ∂γ)
  calc _ ≤ ENNReal.ofReal (∫⁻ W, ENNReal.ofReal ‖∫ x, F (Function.update W κ x) ∂μ
          - ∫ x, F (Function.update W κ x) ∂γ‖ ∂prodLaw ν).toReal :=
        ENNReal.ofReal_le_ofReal (by simpa using hnorm)
    _ ≤ ∫⁻ W, ENNReal.ofReal ‖∫ x, F (Function.update W κ x) ∂μ - ∫ x, F (Function.update W κ x) ∂γ‖
          ∂prodLaw ν := ENNReal.ofReal_toReal_le
    _ ≤ ∫⁻ W, ENNReal.ofReal (1 / (2 * Real.sqrt n ^ 3))
          * (∫⁻ x, cubicInt κ (spd [κ, κ, κ] F) (Function.update W κ x) ∂μ
            + ∫⁻ x, cubicInt κ (spd [κ, κ, κ] F) (Function.update W κ x) ∂γ) ∂prodLaw ν :=
        lintegral_mono fun W => by simpa using abs_sub_integral_le hn hF hB hμ hγ hμv hγv κ W
    _ = ENNReal.ofReal (1 / (2 * Real.sqrt n ^ 3)) * (∫⁻ W, ∫⁻ x, cubicInt κ (spd [κ, κ, κ] F)
          (Function.update W κ x) ∂μ ∂prodLaw ν
          + ∫⁻ W, ∫⁻ x, cubicInt κ (spd [κ, κ, κ] F) (Function.update W κ x) ∂γ ∂prodLaw ν) := by
        rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left (hG μ)]
    _ ≤ ENNReal.ofReal (1 / (2 * Real.sqrt n ^ 3))
          * (ENNReal.ofReal ((m 6 + C) / (2 * n)) + ENNReal.ofReal ((m 6 + C) / (2 * n))) := by
        gcongr
        · exact hGint hμ
        · exact hGint hγ
    _ = _ := by
      rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul (by positivity)]
      congr 1
      field_simp
      rw [Real.sq_sqrt hn0.le]
      ring

end Step

end TensorEngine.Programs.Univ
