import Mathlib

/-!
p7c Lemma `adaptive_clipping_closes_moments`, eqs. (5.12)–(5.17): a `4q`-moment bound on clipped
approximants `z K` growing like `K^(4qP)` and an `L²` error decaying like `K^(-2a(q+1))` give a
`q`-moment bound on `y`, via the clipping level `K = t^(1/(2a))` and the layer-cake formula.
The coordinate average is the expectation under `μ ⊗ uniform(ι)`.
-/

open MeasureTheory Set Real
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

section Core

variable {X : Type*} [MeasurableSpace X] {ν : Measure X}

/-- Tail bound (5.17) at a deterministic level `t ≥ 1`, with clipping level `K = t^(1/(2a))`. -/
theorem clipped_tail_le {q a P : ℕ} (ha : 1 ≤ a) (hP : P ≤ a) {C₁ C₂ : ℝ} (hC₁ : 0 ≤ C₁)
    (hC₂ : 0 ≤ C₂) {Y : X → ℝ} {Z : ℝ → X → ℝ} (hZ : ∀ K, Measurable (Z K)) (hY : Measurable Y)
    (hmom : ∀ K : ℝ, 1 ≤ K →
      ∫⁻ x, ENNReal.ofReal (|Z K x| ^ (4 * q)) ∂ν ≤ ENNReal.ofReal (C₁ * K ^ (4 * q * P)))
    (herr : ∀ K : ℝ, 1 ≤ K →
      ∫⁻ x, ENNReal.ofReal ((Y x - Z K x) ^ 2) ∂ν ≤ ENNReal.ofReal (C₂ / K ^ (2 * a * (q + 1))))
    {t : ℝ} (ht : 1 ≤ t) :
    ν {x | t < |Y x|} ≤
      ENNReal.ofReal (2 ^ (4 * q) * C₁ * t ^ (-(2 * q : ℝ)) + 4 * C₂ * t ^ (-((q : ℝ) + 3))) := by
  have ht0 : 0 < t := by linarith
  set K := t ^ (1 / (2 * a : ℝ)) with hKdef
  have hK1 : 1 ≤ K := one_le_rpow ht (by positivity)
  have hK : K ^ (2 * a) = t := by
    rw [hKdef, ← rpow_natCast, ← rpow_mul ht0.le]
    have : (a : ℝ) ≠ 0 := by positivity
    have h1 : 1 / (2 * a : ℝ) * ((2 * a : ℕ) : ℝ) = 1 := by
      push_cast
      field_simp
    rw [h1, rpow_one]
  have hsub : {x | t < |Y x|} ⊆
      {x | ENNReal.ofReal ((t / 2) ^ (4 * q)) ≤ ENNReal.ofReal (|Z K x| ^ (4 * q))} ∪
        {x | ENNReal.ofReal ((t / 2) ^ 2) ≤ ENNReal.ofReal ((Y x - Z K x) ^ 2)} := by
    intro x hx
    by_cases hz : t / 2 ≤ |Z K x|
    · exact Or.inl (ENNReal.ofReal_le_ofReal (pow_le_pow_left₀ (by positivity) hz _))
    · have hlt : t / 2 < |Y x - Z K x| := by
        have := abs_sub_abs_le_abs_sub (Y x) (Z K x)
        simp only [mem_ofPred_eq] at hx
        linarith
      refine Or.inr (ENNReal.ofReal_le_ofReal ?_)
      rw [← sq_abs (Y x - Z K x)]
      exact pow_le_pow_left₀ (by positivity) hlt.le 2
  have hε (n : ℕ) : ENNReal.ofReal ((t / 2) ^ n) ≠ 0 := (ENNReal.ofReal_pos.2 (by positivity)).ne'
  have h1 : ν {x | ENNReal.ofReal ((t / 2) ^ (4 * q)) ≤ ENNReal.ofReal (|Z K x| ^ (4 * q))} ≤
      ENNReal.ofReal (2 ^ (4 * q) * C₁ * t ^ (-(2 * q : ℝ))) := by
    refine (meas_ge_le_lintegral_div (by fun_prop) (hε _) ENNReal.ofReal_ne_top).trans ?_
    refine (ENNReal.div_le_div_right (hmom K hK1) _).trans ?_
    rw [← ENNReal.ofReal_div_of_pos (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have hpow : K ^ (4 * q * P) ≤ t ^ (2 * q) := by
      calc K ^ (4 * q * P) ≤ K ^ (2 * a * (2 * q)) := pow_le_pow_right₀ hK1 (by nlinarith)
        _ = t ^ (2 * q) := by rw [pow_mul, hK]
    rw [show (2 * q : ℝ) = ((2 * q : ℕ) : ℝ) by norm_cast, rpow_neg ht0.le, rpow_natCast]
    calc C₁ * K ^ (4 * q * P) / (t / 2) ^ (4 * q) ≤ C₁ * t ^ (2 * q) / (t / 2) ^ (4 * q) := by
          gcongr
      _ = 2 ^ (4 * q) * C₁ * (t ^ (2 * q))⁻¹ := by
          rw [div_pow]
          field_simp
          ring
  have h2 : ν {x | ENNReal.ofReal ((t / 2) ^ 2) ≤ ENNReal.ofReal ((Y x - Z K x) ^ 2)} ≤
      ENNReal.ofReal (4 * C₂ * t ^ (-((q : ℝ) + 3))) := by
    refine (meas_ge_le_lintegral_div (by fun_prop) (hε _) ENNReal.ofReal_ne_top).trans ?_
    refine (ENNReal.div_le_div_right (herr K hK1) _).trans ?_
    rw [← ENNReal.ofReal_div_of_pos (by positivity)]
    refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
    rw [show (q : ℝ) + 3 = ((q + 3 : ℕ) : ℝ) by norm_cast, rpow_neg ht0.le, rpow_natCast,
      pow_mul, hK]
    field_simp
    ring
  calc ν {x | t < |Y x|} ≤ _ := measure_mono hsub
    _ ≤ _ := measure_union_le _ _
    _ ≤ _ := add_le_add h1 h2
    _ = _ := (ENNReal.ofReal_add (by positivity) (by positivity)).symm

/-- `∫₀¹ t^(q-1) dt = 1/q`, as a lintegral. -/
theorem lintegral_Ioc_rpow_sub_one {q : ℕ} (hq : 1 ≤ q) :
    ∫⁻ t in Ioc (0 : ℝ) 1, ENNReal.ofReal (t ^ ((q : ℝ) - 1)) = ENNReal.ofReal (1 / q) := by
  have hr : (-1 : ℝ) < (q : ℝ) - 1 := by
    have : (1 : ℝ) ≤ q := by exact_mod_cast hq
    linarith
  have hint : IntegrableOn (fun t : ℝ => t ^ ((q : ℝ) - 1)) (Ioc 0 1) :=
    (intervalIntegrable_iff_integrableOn_Ioc_of_le zero_le_one).1
      (intervalIntegral.intervalIntegrable_rpow' hr)
  have hnn : 0 ≤ᵐ[volume.restrict (Ioc (0 : ℝ) 1)] fun t : ℝ => t ^ ((q : ℝ) - 1) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht
    exact rpow_nonneg ht.1.le _
  rw [← ofReal_integral_eq_lintegral_ofReal hint hnn, ← intervalIntegral.integral_of_le zero_le_one,
    integral_rpow (Or.inl hr), sub_add_cancel, one_rpow,
    zero_rpow (by exact_mod_cast (show q ≠ 0 by lia)), sub_zero]

/-- `∫₁^∞ (A t^(-q-1) + B t^(-4)) dt = A/q + B/3`, as a lintegral. -/
theorem lintegral_Ioi_tail {q : ℕ} (hq : 1 ≤ q) {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) :
    ∫⁻ t in Ioi (1 : ℝ), ENNReal.ofReal (A * t ^ (-(q : ℝ) - 1) + B * t ^ (-4 : ℝ)) =
      ENNReal.ofReal (A / q + B / 3) := by
  have hq' : (1 : ℝ) ≤ q := by exact_mod_cast hq
  have hr : -(q : ℝ) - 1 < -1 := by linarith
  have hi1 := integrableOn_Ioi_rpow_of_lt hr one_pos
  have hi2 := integrableOn_Ioi_rpow_of_lt (by norm_num : (-4 : ℝ) < -1) one_pos
  have hnn : 0 ≤ᵐ[volume.restrict (Ioi (1 : ℝ))]
      fun t : ℝ => A * t ^ (-(q : ℝ) - 1) + B * t ^ (-4 : ℝ) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    have ht0 : (0 : ℝ) ≤ t := by linarith [mem_Ioi.1 ht]
    positivity
  have hint : IntegrableOn (fun t : ℝ => A * t ^ (-(q : ℝ) - 1) + B * t ^ (-4 : ℝ)) (Ioi 1) :=
    (hi1.const_mul A).add (hi2.const_mul B)
  rw [← ofReal_integral_eq_lintegral_ofReal hint hnn,
    integral_add (hi1.const_mul A) (hi2.const_mul B), integral_const_mul, integral_const_mul,
    integral_Ioi_rpow_of_lt hr one_pos, integral_Ioi_rpow_of_lt (by norm_num) one_pos, one_rpow,
    one_rpow, show -(q : ℝ) - 1 + 1 = -q by ring]
  congr 1
  have : (q : ℝ) ≠ 0 := by positivity
  field_simp
  ring

/-- Moment bound (5.13) on any probability space, from (5.14) and (5.15). -/
theorem moment_of_clipped_approx [IsProbabilityMeasure ν] {q a P : ℕ} (hq : 1 ≤ q) (ha : 1 ≤ a)
    (hP : P ≤ a) {C₁ C₂ : ℝ} (hC₁ : 0 ≤ C₁) (hC₂ : 0 ≤ C₂) {Y : X → ℝ} {Z : ℝ → X → ℝ}
    (hZ : ∀ K, Measurable (Z K)) (hY : Measurable Y)
    (hmom : ∀ K : ℝ, 1 ≤ K →
      ∫⁻ x, ENNReal.ofReal (|Z K x| ^ (4 * q)) ∂ν ≤ ENNReal.ofReal (C₁ * K ^ (4 * q * P)))
    (herr : ∀ K : ℝ, 1 ≤ K →
      ∫⁻ x, ENNReal.ofReal ((Y x - Z K x) ^ 2) ∂ν ≤ ENNReal.ofReal (C₂ / K ^ (2 * a * (q + 1)))) :
    ∫⁻ x, ENNReal.ofReal (|Y x| ^ q) ∂ν ≤
      ENNReal.ofReal (1 + 2 ^ (4 * q) * C₁ + 4 * q / 3 * C₂) := by
  have hq0 : (0 : ℝ) < q := by exact_mod_cast hq
  have hcake := lintegral_rpow_eq_lintegral_meas_lt_mul ν (f := fun x => |Y x|)
    (ae_of_all _ fun x => abs_nonneg _) hY.abs.aemeasurable hq0
  simp only [rpow_natCast] at hcake
  rw [hcake, ← Ioc_union_Ioi_eq_Ioi zero_le_one,
    lintegral_union measurableSet_Ioi Ioc_disjoint_Ioi_same]
  have h01 : ∫⁻ t in Ioc (0 : ℝ) 1, ν {x | t < |Y x|} * ENNReal.ofReal (t ^ ((q : ℝ) - 1)) ≤
      ENNReal.ofReal (1 / q) := by
    rw [← lintegral_Ioc_rpow_sub_one hq]
    refine setLIntegral_mono (by fun_prop) fun t _ => ?_
    calc ν {x | t < |Y x|} * ENNReal.ofReal (t ^ ((q : ℝ) - 1))
        ≤ 1 * ENNReal.ofReal (t ^ ((q : ℝ) - 1)) := by
          gcongr
          exact prob_le_one
      _ = _ := one_mul _
  have h1i : ∫⁻ t in Ioi (1 : ℝ), ν {x | t < |Y x|} * ENNReal.ofReal (t ^ ((q : ℝ) - 1)) ≤
      ENNReal.ofReal (2 ^ (4 * q) * C₁ / q + 4 * C₂ / 3) := by
    rw [← lintegral_Ioi_tail hq (by positivity : (0 : ℝ) ≤ 2 ^ (4 * q) * C₁)
      (by positivity : (0 : ℝ) ≤ 4 * C₂)]
    refine setLIntegral_mono (by fun_prop) fun t ht => ?_
    have ht1 : 1 ≤ t := (mem_Ioi.1 ht).le
    have ht0 : 0 < t := by linarith
    calc ν {x | t < |Y x|} * ENNReal.ofReal (t ^ ((q : ℝ) - 1))
        ≤ ENNReal.ofReal (2 ^ (4 * q) * C₁ * t ^ (-(2 * q : ℝ)) + 4 * C₂ * t ^ (-((q : ℝ) + 3))) *
            ENNReal.ofReal (t ^ ((q : ℝ) - 1)) := by
          gcongr
          exact clipped_tail_le ha hP hC₁ hC₂ hZ hY hmom herr ht1
      _ = _ := by
          have e1 : 2 ^ (4 * q) * C₁ * t ^ (-(2 * q : ℝ)) * t ^ ((q : ℝ) - 1) =
              2 ^ (4 * q) * C₁ * t ^ (-(q : ℝ) - 1) := by
            rw [mul_assoc, ← rpow_add ht0]
            ring_nf
          have e2 : 4 * C₂ * t ^ (-((q : ℝ) + 3)) * t ^ ((q : ℝ) - 1) = 4 * C₂ * t ^ (-4 : ℝ) := by
            rw [mul_assoc, ← rpow_add ht0]
            ring_nf
          rw [← ENNReal.ofReal_mul (by positivity), add_mul, e1, e2]
  refine (mul_le_mul_of_nonneg_left (add_le_add h01 h1i) zero_le).trans (le_of_eq ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul hq0.le]
  congr 1
  field_simp
  ring

end Core

variable {Ω ι : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [Fintype ι] [Nonempty ι]

/-- The coordinate average of `μ`-lintegrals is the lintegral under `μ ⊗ uniform(ι)`. -/
theorem lintegral_prod_uniform [MeasurableSpace ι] [MeasurableSingletonClass ι] [SFinite μ]
    {F : ι → Ω → ℝ} (hF : ∀ i, Measurable (F i)) (hF0 : ∀ i ω, 0 ≤ F i ω) :
    ∫⁻ p, ENNReal.ofReal (F p.2 p.1) ∂(μ.prod (PMF.uniformOfFintype ι).toMeasure) =
      ∫⁻ ω, ENNReal.ofReal ((∑ i, F i ω) / Fintype.card ι) ∂μ := by
  have hm : Measurable fun p : Ω × ι => ENNReal.ofReal (F p.2 p.1) :=
    measurable_from_prod_countable_left fun i => (hF i).ennreal_ofReal
  rw [lintegral_prod _ hm.aemeasurable]
  refine lintegral_congr fun ω => ?_
  simp only [lintegral_fintype, PMF.toMeasure_apply_singleton _ _ (measurableSet_singleton _),
    PMF.uniformOfFintype_apply]
  rw [← Finset.sum_mul, ← ENNReal.ofReal_sum_of_nonneg fun i _ => hF0 i ω,
    ENNReal.ofReal_div_of_pos (by exact_mod_cast Fintype.card_pos), ENNReal.ofReal_natCast,
    div_eq_mul_inv]

/-- p7c (5.13): coordinate-averaged `q`-moment of `y` from (5.14) and (5.15) for all `K ≥ 1`. -/
theorem adaptive_clipping_closes_moments [IsProbabilityMeasure μ] {q a P : ℕ} (hq : 1 ≤ q)
    (ha : 1 ≤ a) (hP : P ≤ a) {C₁ C₂ : ℝ} (hC₁ : 0 ≤ C₁) (hC₂ : 0 ≤ C₂) {y : ι → Ω → ℝ}
    {z : ℝ → ι → Ω → ℝ} (hy : ∀ i, Measurable (y i)) (hz : ∀ K i, Measurable (z K i))
    (hmom : ∀ K : ℝ, 1 ≤ K →
      ∫⁻ ω, ENNReal.ofReal ((∑ i, |z K i ω| ^ (4 * q)) / Fintype.card ι) ∂μ ≤
        ENNReal.ofReal (C₁ * K ^ (4 * q * P)))
    (herr : ∀ K : ℝ, 1 ≤ K →
      ∫⁻ ω, ENNReal.ofReal ((∑ i, (y i ω - z K i ω) ^ 2) / Fintype.card ι) ∂μ ≤
        ENNReal.ofReal (C₂ / K ^ (2 * a * (q + 1)))) :
    ∫⁻ ω, ENNReal.ofReal ((∑ i, |y i ω| ^ q) / Fintype.card ι) ∂μ ≤
      ENNReal.ofReal (1 + 2 ^ (4 * q) * C₁ + 4 * q / 3 * C₂) := by
  let _ : MeasurableSpace ι := ⊤
  have : MeasurableSingletonClass ι := ⟨fun _ => MeasurableSpace.measurableSet_top⟩
  have hY : Measurable fun p : Ω × ι => y p.2 p.1 := measurable_from_prod_countable_left hy
  rw [← lintegral_prod_uniform (F := fun i ω => |y i ω| ^ q) (fun i => (hy i).abs.pow_const _)
    fun _ _ => by positivity]
  refine moment_of_clipped_approx (ν := μ.prod (PMF.uniformOfFintype ι).toMeasure) hq ha hP hC₁ hC₂
    (Y := fun p => y p.2 p.1)
    (Z := fun K p => z K p.2 p.1) (fun K => measurable_from_prod_countable_left (hz K)) hY
    (fun K hK => ?_) fun K hK => ?_
  · rw [lintegral_prod_uniform (F := fun i ω => |z K i ω| ^ (4 * q))
      (fun i => (hz K i).abs.pow_const _) fun _ _ => by positivity]
    exact hmom K hK
  · rw [lintegral_prod_uniform (F := fun i ω => (y i ω - z K i ω) ^ 2)
      (fun i => ((hy i).sub (hz K i)).pow_const _) fun _ _ => by positivity]
    exact herr K hK

/-- Bochner form of (5.13): the averaged `q`-moment is integrable and bounded. -/
theorem adaptive_clipping_closes_moments_integral [IsProbabilityMeasure μ] {q a P : ℕ}
    (hq : 1 ≤ q) (ha : 1 ≤ a) (hP : P ≤ a) {C₁ C₂ : ℝ} (hC₁ : 0 ≤ C₁) (hC₂ : 0 ≤ C₂)
    {y : ι → Ω → ℝ} {z : ℝ → ι → Ω → ℝ} (hy : ∀ i, Measurable (y i))
    (hz : ∀ K i, Measurable (z K i))
    (hmom : ∀ K : ℝ, 1 ≤ K →
      ∫⁻ ω, ENNReal.ofReal ((∑ i, |z K i ω| ^ (4 * q)) / Fintype.card ι) ∂μ ≤
        ENNReal.ofReal (C₁ * K ^ (4 * q * P)))
    (herr : ∀ K : ℝ, 1 ≤ K →
      ∫⁻ ω, ENNReal.ofReal ((∑ i, (y i ω - z K i ω) ^ 2) / Fintype.card ι) ∂μ ≤
        ENNReal.ofReal (C₂ / K ^ (2 * a * (q + 1)))) :
    Integrable (fun ω => (∑ i, |y i ω| ^ q) / Fintype.card ι) μ ∧
      ∫ ω, (∑ i, |y i ω| ^ q) / Fintype.card ι ∂μ ≤ 1 + 2 ^ (4 * q) * C₁ + 4 * q / 3 * C₂ := by
  have hle := adaptive_clipping_closes_moments hq ha hP hC₁ hC₂ hy hz hmom herr
  have hnn : 0 ≤ᵐ[μ] fun ω => (∑ i, |y i ω| ^ q) / Fintype.card ι :=
    ae_of_all _ fun _ => by positivity
  have hm : AEStronglyMeasurable (fun ω => (∑ i, |y i ω| ^ q) / Fintype.card ι) μ :=
    ((Finset.measurable_sum _ fun i _ => (hy i).abs.pow_const _).div_const _).aestronglyMeasurable
  refine ⟨⟨hm, (hasFiniteIntegral_iff_ofReal hnn).2 (hle.trans_lt ENNReal.ofReal_lt_top)⟩, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae hnn hm]
  exact ENNReal.toReal_le_of_le_ofReal (by positivity) hle

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.adaptive_clipping_closes_moments
#print axioms TensorEngine.VardimReal.adaptive_clipping_closes_moments_integral
