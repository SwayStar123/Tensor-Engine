import TensorEngine.Proofs.VardimRate.BetaStar.EventRates
import TensorEngine.Proofs.VardimRate.BetaStar.ObservableDegrees
import TensorEngine.Proofs.VardimRate.BetaStar.RowEnvelope

open MeasureTheory ProbabilityTheory Finset Filter Set
open scoped ENNReal InnerProductSpace Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Coordinate maxima and polynomial envelope averages. -/
theorem envelope_probability (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R K : ℝ) (hR : 1 ≤ R) (hK : 0 < K) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ M₀ > (0 : ℝ), ∀ M ≥ M₀, ∀ δ c₀ : ℝ, 0 < δ → δ ≤ 1 → 0 < c₀ → c₀ ≤ 1 →
      P.EventRate R β (fun n => {x | ¬ P.EnvelopeGood n x p q K M δ
        (c₀ * (minDim n : ℝ) ^ β)}) := by
  let D := P.depth
  let β := exponent D p (P.outDegree p q)
  let r₁ := P.gramDegree p
  let r₂ := P.outputDegree p q
  have hr₁ : 0 < r₁ := by
    unfold r₁ gramDegree
    positivity
  have hr₂ : 0 < r₂ := by
    unfold r₂ outputDegree
    positivity
  have hβ : 0 < β := lt_min zero_lt_one (lt_min (by positivity) (by positivity))
  let F (r : ℕ) (z : Fin P.T → ℝ) := 1+‖z‖^r
  let m₁ := ∫ z, F r₁ z ∂Programs.stdPi P.T
  let m₂ := ∫ z, F r₂ z ∂Programs.stdPi P.T
  let m₀ := ∫ z : Fin P.T → ℝ, ‖z‖^2 ∂Programs.stdPi P.T
  obtain ⟨K₀,hK₀,b₀,hb₀,htail⟩ := centered_gaussian_tail P.T 2 (by decide) 1
  have hSq : ∀ u ≥ (0 : ℝ),
      (Programs.stdPi P.T) {z | u ≤ |‖z‖^2-m₀|} ≤ ENNReal.ofReal (K₀*Real.exp (-(b₀*u))) := by
    have h := (htail (fun z => ‖z‖^2) (by fun_prop)
      (fun z => by simp : ∀ z : Fin P.T → ℝ, |‖z‖^2| ≤ (1:ℝ)*(1+‖z‖^2))).2
    simpa only [m₀, Nat.cast_ofNat, div_self (by norm_num : (2:ℝ) ≠ 0), min_self, Real.rpow_one] using h
  let M₀ := 2 + |m₀| + |m₁| + |m₂|
  have hM₀ : 0 < M₀ := by
    unfold M₀
    positivity
  refine ⟨M₀,hM₀,?_⟩
  intro M hM δ c₀ _ _ hc₀ hc₁
  have hM1 : 1 ≤ M := by
    unfold M₀ at hM
    linarith [abs_nonneg m₀, abs_nonneg m₁, abs_nonneg m₂]
  have hM0 : m₀+1 ≤ M := by
    unfold M₀ at hM
    linarith [le_abs_self m₀, abs_nonneg m₁, abs_nonneg m₂]
  have hM_sq : m₀ + 1 ≤ M^2 := hM0.trans (by nlinarith [sq_nonneg (M-1)])
  let a := b₀*c₀/2
  have ha : 0 < a := half_pos (mul_pos hb₀ hc₀)
  have hpw : Tendsto (fun ν : ℕ => (ν : ℝ)^β) atTop atTop :=
    (tendsto_rpow_atTop hβ).comp tendsto_natCast_atTop_atTop
  have hYlim := hpw.const_mul_atTop hc₀
  obtain ⟨N₃,hN₃⟩ := eventually_atTop.1 (hYlim.eventually (eventually_ge_atTop (1:ℝ)))
  have habs : Tendsto (fun ν : ℕ => (ν : ℝ)*Real.exp (-(b₀*c₀/2*(ν:ℝ)^β))) atTop (𝓝 0) := by
    have h := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (1/β) (b₀*c₀/2)
      (half_pos (mul_pos hb₀ hc₀))).comp hpw
    convert h using 1
    funext ν
    simp only [Function.comp_apply, one_div, Real.rpow_rpow_inv (Nat.cast_nonneg ν) hβ.ne', neg_mul]
  obtain ⟨N₄,hN₄⟩ := eventually_atTop.1 (habs.eventually (Iio_mem_nhds zero_lt_one))
  let EM (c : C) (n : C → ℕ) : Set (P.Sample n) :=
    ⋃ i, {x | M*Real.sqrt (c₀*(minDim n:ℝ)^β) < ‖P.gaussianRow n x c i‖}
  have hMaxRate (c : C) : P.EventRate R β (EM c) := by
    have hK₀' := zero_lt_one.trans_le hK₀
    refine ⟨R*K₀,by positivity,a,ha,max N₃ N₄,?_⟩
    intro n hn hN
    let ν := minDim n
    let Y := c₀*(ν:ℝ)^β
    let w := Real.exp (-(a*(ν:ℝ)^β))
    have hY : 1 ≤ Y := hN₃ ν ((le_max_left _ _).trans hN)
    have habs' : (ν:ℝ)*w ≤ 1 := (hN₄ ν ((le_max_right _ _).trans hN)).le
    have hMax (i : Fin (n c)) :
        P.sampleLaw n {x | M*Real.sqrt Y < ‖P.gaussianRow n x c i‖} ≤
          ENNReal.ofReal (K₀*Real.exp (-(b₀*Y))) := by
      let S : Set (Fin (n c) → Fin P.T → ℝ) := {z | M*Real.sqrt Y < ‖z i‖}
      have hS : MeasurableSet S := measurableSet_lt measurable_const (measurable_pi_apply i).norm
      change P.sampleLaw n ((fun x => P.gaussianRow n x c) ⁻¹' S) ≤ _
      rw [P.gaussian_row_event n p q hp hn.pos c S hS]
      let S' := {u : Fin P.T → ℝ | Y ≤ |‖u‖^2-m₀|}
      have hS' : MeasurableSet S' := measurableSet_le measurable_const
        (((continuous_norm.pow 2).sub continuous_const).abs.measurable)
      refine (measure_mono (t := (fun z => z i) ⁻¹' S') ?_).trans ?_
      · intro z hz
        change M*Real.sqrt Y < ‖P.mask c (z i)‖ at hz
        change Y ≤ |‖z i‖^2-m₀|
        have hsq := pow_le_pow_left₀ (show 0 ≤ M*Real.sqrt Y by positivity)
          (hz.le.trans (P.norm_mask_le c (z i))) 2
        rw [mul_pow, Real.sq_sqrt (zero_le_one.trans hY)] at hsq
        have hpos : Y ≤ ‖z i‖^2-m₀ := by
          have h := mul_le_mul_of_nonneg_right hM_sq (zero_le_one.trans hY)
          nlinarith [mul_nonneg (show 0 ≤ m₀ by
            unfold m₀
            exact integral_nonneg fun _ => by positivity)
            (sub_nonneg.mpr hY)]
        exact hpos.trans (le_abs_self _)
      · rw [(measurePreserving_eval (fun _ : Fin (n c) => Programs.stdPi P.T) i).measure_preimage
          hS'.nullMeasurableSet]
        exact hSq Y (zero_le_one.trans hY)
    refine (measure_iUnion_fintype_le _ _).trans ((sum_le_sum fun i _ => hMax i).trans ?_)
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
      ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    apply ENNReal.ofReal_le_ofReal
    have hExp : Real.exp (-(b₀*Y)) = w*w := by
      unfold w a Y
      rw [← Real.exp_add]
      congr 1
      ring
    rw [hExp]
    calc
      _ ≤ (R*ν)*(K₀*(w*w)) := mul_le_mul_of_nonneg_right (hn.upper c) (by positivity)
      _ = R*K₀*((ν:ℝ)*w)*w := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (mul_le_of_le_one_right (by positivity) habs') (by positivity)
  obtain ⟨hβ₁,hβ₂,_⟩ := P.envelope_exponents p q
  have h₁ : m₁+1 ≤ M := by
    unfold M₀ at hM
    linarith [abs_nonneg m₀,le_abs_self m₁,abs_nonneg m₂]
  have h₂ : m₂+1 ≤ M := by
    unfold M₀ at hM
    linarith [abs_nonneg m₀,abs_nonneg m₁,le_abs_self m₂]
  have h (c : C) := P.eventRate_union (P.eventRate_union (hMaxRate c)
    (P.rowEnvelope_rate p q hp c hr₁ hβ₁)) (P.rowEnvelope_rate p q hp c hr₂ hβ₂)
  refine P.eventRate_mono (P.eventRate_finite_union univ _ (fun c _ => h c)) fun n x hx => ?_
  by_contra hh
  apply hx
  have hgood (c : C) : x ∉ EM c n ∪ {x | m₁+1 < P.rowAverage n x c (F r₁)} ∪
      {x | m₂+1 < P.rowAverage n x c (F r₂)} :=
    fun hc => hh (mem_iUnion.2 ⟨c,mem_iUnion.2 ⟨mem_univ _,hc⟩⟩)
  refine ⟨fun c i => le_of_not_gt fun hi => hgood c (.inl (.inl (mem_iUnion.2 ⟨i,hi⟩))),
    fun c => le_of_not_gt fun hc => hgood c (.inl (.inr (h₁.trans_lt hc))),
    fun c => le_of_not_gt fun hc => hgood c (.inr (h₂.trans_lt hc))⟩

end TensorEngine.VardimReal.BetaStar.Program
