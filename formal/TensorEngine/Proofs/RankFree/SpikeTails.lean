import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.RankFree.TransferDefs
import TensorEngine.Proofs.VardimRate.SlowMin

open Filter Finset MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- The relative count of independent hits is at least half its mean, up to the binomial Chebyshev tail. -/
lemma iid_hitFraction_small {n : ℕ} (hn : 0 < n) (ν : Measure ℝ) [IsProbabilityMeasure ν]
    {A : Set ℝ} (hA : MeasurableSet A) (hpos : 0 < ν.real A) :
    (Measure.pi fun _ : Fin n => ν)
      {u | (avg fun i => A.indicator (fun _ => (1 : ℝ)) (u i)) < ν.real A / 2} ≤
      ENNReal.ofReal (4 / ((n : ℝ) * ν.real A)) := by
  let f := A.indicator (fun _ : ℝ => (1 : ℝ))
  let μ : Measure (Row n) := Measure.pi fun _ : Fin n => ν
  let b := ν.real A
  have hf : MemLp f 2 ν := by
    exact (memLp_const (1 : ℝ)).indicator hA
  obtain ⟨havg, hmean, hvar⟩ := Limits.pi_avg ν hf hn
  have hfMean : ∫ z, f z ∂ν = b := integral_indicator_one hA
  have hvarf : ProbabilityTheory.variance f ν ≤ b := by
    refine (ProbabilityTheory.variance_le_expectation_sq hf.aestronglyMeasurable).trans_eq ?_
    have he : f ^ 2 = f := by
      funext z
      by_cases hz : z ∈ A <;> simp [f, hz]
    rw [he]
    exact hfMean
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hvar' : ProbabilityTheory.variance (fun u : Row n => avg fun i => f (u i)) μ ≤ b / n := by
    change ProbabilityTheory.variance (fun u : Row n => (∑ i, f (u i)) / n) μ ≤ b / n
    rw [hvar]
    exact div_le_div_of_nonneg_right hvarf hn'.le
  have htail := ProbabilityTheory.meas_ge_le_variance_div_sq havg (half_pos hpos)
  rw [hmean, hfMean] at htail
  refine (measure_mono (t := {u : Row n | b / 2 ≤ |(avg fun i => f (u i)) - b|}) ?_).trans
      (htail.trans (ENNReal.ofReal_le_ofReal ?_))
  · intro u hu
    change (avg fun i => f (u i)) < b / 2 at hu
    change b / 2 ≤ |(avg fun i => f (u i)) - b|
    rw [abs_of_nonpos (by linarith)]
    linarith
  · refine (div_le_div_of_nonneg_right hvar' (sq_nonneg _)).trans_eq ?_
    field_simp [hn'.ne', hpos.ne']
    norm_num [b, pow_two]

/-- For independent hits the relative count has the Markov upper tail. -/
lemma iid_hitFraction_large {n : ℕ} (hn : 0 < n) (ν : Measure ℝ) [IsProbabilityMeasure ν]
    {A : Set ℝ} (hA : MeasurableSet A) {B : ℝ} (hB : 0 < B) :
    (Measure.pi fun _ : Fin n => ν)
      {u | B < (avg fun i => A.indicator (fun _ => (1 : ℝ)) (u i))} ≤
      ENNReal.ofReal (ν.real A / B) := by
  let f := A.indicator (fun _ : ℝ => (1 : ℝ))
  let μ : Measure (Row n) := Measure.pi fun _ : Fin n => ν
  let Y (z : Row n) := avg fun i => f (z i)
  obtain ⟨hi, hm, _⟩ := Limits.pi_avg ν ((memLp_const (1 : ℝ)).indicator hA) hn
  have hnn : ∀ z, 0 ≤ Y z := by
    intro z
    unfold Y avg
    exact div_nonneg (Finset.sum_nonneg fun i _ => Set.indicator_nonneg (fun _ _ => zero_le_one) (z i))
      (Nat.cast_nonneg n)
  have h := mul_meas_ge_le_integral_of_nonneg (.of_forall hnn) (hi.integrable (by norm_num)) B
  change B * μ.real {z | B ≤ Y z} ≤ ∫ z, Y z ∂μ at h
  rw [show (∫ z, Y z ∂μ) = ν.real A from hm.trans (integral_indicator_one hA)] at h
  have hreal := (le_div_iff₀ hB).2 (by simpa only [mul_comm] using h)
  have hprob := ENNReal.ofReal_le_ofReal hreal
  rw [Measure.real, ENNReal.ofReal_toReal (measure_ne_top μ _)] at hprob
  refine (measure_mono (t := {z | B ≤ Y z}) ?_).trans hprob
  intro z hz
  change B ≤ Y z
  exact le_of_lt (show B < Y z from hz)
/-- Integrating over a one-sided Gaussian tail gives the same lower bound after reflection. -/
private lemma gaussian_one_sided_lower (t : ℝ) (ht : 1 ≤ t) :
    ENNReal.ofReal (Real.exp (-(3 : ℝ) / 2) / √(2 * Real.pi) * Real.exp (-t ^ 2 / 2) / t) ≤
      gaussianReal 0 1 (Set.Ici t) := by
  let ν := gaussianReal 0 1
  have hmap : ν.map (fun z : ℝ => -z) = ν := by
    have h := gaussianReal_map_const_mul (μ := (0 : ℝ)) (v := 1) (-1)
    simpa [ν] using h
  have hleft : ν (Set.Iic (-t)) = ν (Set.Ici t) := by
    have he := congrArg (fun m : Measure ℝ => m (Set.Ici t)) hmap
    rw [Measure.map_apply (by fun_prop) measurableSet_Ici] at he
    have hpre : (fun z : ℝ => -z) ⁻¹' Set.Ici t = Set.Iic (-t) := by
      ext z
      change t ≤ -z ↔ z ≤ -t
      constructor <;> intro h <;> linarith
    rwa [hpre] at he
  have he : {z : ℝ | t ≤ |z|} = Set.Iic (-t) ∪ Set.Ici t := by
    ext z
    change t ≤ |z| ↔ z ≤ -t ∨ t ≤ z
    rw [le_abs]
    constructor
    · rintro (h | h)
      · exact Or.inr h
      · left; linarith
    · rintro (h | h)
      · right; linarith
      · exact Or.inl h
  have hdisj : Disjoint (Set.Iic (-t)) (Set.Ici t) := by
    refine Set.disjoint_left.mpr fun z hz hz' => ?_
    change z ≤ -t at hz
    change t ≤ z at hz'
    linarith
  have h := TensorEngine.VardimRate.stdGaussian_abs_tail_lower t ht
  change _ ≤ ν {z : ℝ | t ≤ |z|} at h
  rw [he, measure_union hdisj measurableSet_Ici, hleft, ← two_mul] at h
  have h₀ : 0 ≤ Real.exp (-(3 : ℝ) / 2) / √(2 * Real.pi) * Real.exp (-t ^ 2 / 2) / t := by
    have ht' : 0 < t := zero_lt_one.trans_le ht
    positivity
  have h' : (2 : ℝ≥0∞) *
      ENNReal.ofReal (Real.exp (-(3 : ℝ) / 2) / √(2 * Real.pi) * Real.exp (-t ^ 2 / 2) / t)
      ≤ 2 * ν (Set.Ici t) := by
    rw [← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2)]
    rw [show ENNReal.ofReal (2 : ℝ) = 2 by norm_num]
    convert h using 1 <;> ring
  exact (ENNReal.mul_le_mul_iff_right (by norm_num : (2 : ℝ≥0∞) ≠ 0)
    (by norm_num : (2 : ℝ≥0∞) ≠ ⊤)).mp h'

/-- A logarithmic Gaussian threshold gives a polynomial lower tail with any slack exponent. -/
lemma gaussian_sqrt_log_tail_lower {a η : ℝ} (ha : 0 < a) (hη : 0 < η) :
    ∀ᶠ n : ℕ in atTop,
      ENNReal.ofReal ((n : ℝ) ^ (-(a / 2 + η))) ≤
        gaussianReal 0 1 (Set.Ici (√(a * Real.log (n : ℝ)))) := by
  let C := Real.exp (-(3 : ℝ) / 2) / √(2 * Real.pi)
  have hC : 0 < C := by dsimp [C]; positivity
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hlog := Real.tendsto_log_atTop.comp hcast
  have ht : Tendsto (fun n : ℕ => √(a * Real.log (n : ℝ))) atTop atTop :=
    Real.tendsto_sqrt_atTop.comp (hlog.const_mul_atTop ha)
  have hpow : Tendsto (fun n : ℕ => (n : ℝ) ^ η) atTop atTop := (tendsto_rpow_atTop hη).comp hcast
  have hsmall : ∀ᶠ x : ℝ in atTop, ‖Real.log x‖ ≤ (C / (2 * a)) * ‖x ^ η‖ :=
    (isLittleO_log_rpow_atTop hη).def (by positivity : 0 < C / (2 * a))
  filter_upwards [eventually_ge_atTop (1 : ℕ), ht.eventually_ge_atTop 1,
    hpow.eventually_ge_atTop (2 / C), hcast.eventually hsmall] with n hn ht₁ hP hlog'
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hp : (0 : ℝ) < n := zero_lt_one.trans_le hn'
  have hl₀ : 0 ≤ Real.log (n : ℝ) := Real.log_nonneg hn'
  let t := √(a * Real.log (n : ℝ))
  have htn : 0 < t := zero_lt_one.trans_le ht₁
  have htCap : t ≤ C * (n : ℝ) ^ η := by
    have h₂ := Real.sq_sqrt (mul_nonneg ha.le hl₀)
    have hlt : t ≤ 1 + a * Real.log (n : ℝ) := by
      change √(a * Real.log (n : ℝ)) ≤ _
      nlinarith only [h₂, sq_nonneg (√(a * Real.log (n : ℝ)) - 1/2)]
    rw [Real.norm_eq_abs, abs_of_nonneg hl₀, Real.norm_eq_abs,
      abs_of_nonneg (Real.rpow_nonneg hp.le _)] at hlog'
    have haLog : a * Real.log (n : ℝ) ≤ (C / 2) * (n : ℝ) ^ η := by
      have h := mul_le_mul_of_nonneg_left hlog' ha.le
      convert h using 1
      field_simp [ha.ne']
    have hs : 1 ≤ (C / 2) * (n : ℝ) ^ η := by
      have he := mul_le_mul_of_nonneg_left hP (show 0 ≤ C / 2 by positivity)
      convert he using 1
      field_simp [hC.ne']
    linarith only [hlt, haLog, hs]
  refine (ENNReal.ofReal_le_ofReal ?_).trans (gaussian_one_sided_lower t ht₁)
  have hExp : Real.exp (-t ^ 2 / 2) = (n : ℝ) ^ (-a / 2) := by
    dsimp [t]
    rw [Real.sq_sqrt (mul_nonneg ha.le hl₀), Real.rpow_def_of_pos hp]
    congr 1
    ring
  rw [hExp, show -(a / 2 + η) = (-a / 2) - η by ring, Real.rpow_sub hp]
  rw [le_div_iff₀ htn, div_mul_eq_mul_div]
  apply (div_le_iff₀ (Real.rpow_pos_of_pos hp η)).mpr
  convert mul_le_mul_of_nonneg_left htCap (Real.rpow_nonneg hp.le (-a / 2)) using 1 <;> ring

private lemma gaussianReal_map_neg_std :
    (gaussianReal 0 1).map (fun z : ℝ => -z) = gaussianReal 0 1 := by
  simpa only [neg_one_mul, mul_zero, neg_sq, one_pow, NNReal.mk_one, mul_one] using
    (gaussianReal_map_const_mul (μ := 0) (v := 1) (-1))

private lemma gaussianAbsTail_up {b : ℝ} (hb : 0 ≤ b) :
    gaussianReal 0 1 {z : ℝ | b ≤ |z|} ≤ ENNReal.ofReal (2 * Real.exp (-b ^ 2 / 2)) := by
  let ν := gaussianReal 0 1
  have hneg : ν {z : ℝ | z ≤ -b} = ν {z : ℝ | b ≤ z} := by
    have he := congrArg (fun μ : Measure ℝ => μ (Set.Ici b)) gaussianReal_map_neg_std
    rw [Measure.map_apply (by fun_prop) measurableSet_Ici] at he
    have hpre : (fun z : ℝ => -z) ⁻¹' Set.Ici b = Set.Iic (-b) := by
      ext z
      change b ≤ -z ↔ z ≤ -b
      constructor <;> intro h <;> linarith
    rwa [hpre] at he
  have hS : {z : ℝ | b ≤ |z|} = {z : ℝ | z ≤ -b} ∪ {z : ℝ | b ≤ z} := by
    ext z
    change b ≤ |z| ↔ z ≤ -b ∨ b ≤ z
    rw [le_abs]
    constructor
    · rintro (h | h)
      · exact Or.inr h
      · left; linarith
    · rintro (h | h)
      · right; linarith
      · exact Or.inl h
  have h := Stab.gaussian_tail (v := 1) (by norm_num) hb
  rw [hS, show ENNReal.ofReal (2 * Real.exp (-b ^ 2 / 2)) =
      ENNReal.ofReal (Real.exp (-b ^ 2 / 2)) + ENNReal.ofReal (Real.exp (-b ^ 2 / 2)) by
    rw [← ENNReal.ofReal_add (Real.exp_pos _).le (Real.exp_pos _).le, two_mul]]
  exact (measure_union_le _ _).trans (add_le_add (hneg.le.trans h) h)

lemma gaussian_max_power {δ : ℝ} (hδ : 0 < δ) :
    Rate.ProbRate fun n => stdPi n {z | ∃ i : Fin n, (n : ℝ) ^ δ < |z i|} := by
  let tail (n : ℕ) := ENNReal.ofReal (2 * Real.exp (-((n : ℝ) ^ δ) ^ 2 / 2))
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hc : 0 < 2 * δ := by positivity
  have hpow := (tendsto_rpow_atTop hc).comp hcast
  have hh := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (1 / (2 * δ)) (1 / 2) (by norm_num)).comp hpow
  have hh' : Tendsto (fun n : ℕ => (n : ℝ) * (2 * Real.exp (-((n : ℝ) ^ δ) ^ 2 / 2))) atTop (𝓝 0) := by
    have ht := (tendsto_const_nhds (x := (2 : ℝ)) (f := atTop)).mul hh
    rw [show (2 : ℝ) * 0 = 0 by ring] at ht
    refine ht.congr' ?_
    filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
    have hn' : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    simp only [Function.comp_apply]
    rw [← Real.rpow_mul hn', ← Real.rpow_mul_natCast hn',
      show (2 * δ) * (1 / (2 * δ)) = 1 by field_simp [hc.ne'],
      show δ * ((2 : ℕ) : ℝ) = 2 * δ by push_cast; ring, Real.rpow_one]
    ring
  have hlim : Rate.ProbRate fun n => (n : ℝ≥0∞) * tail n := by
    have ht := ENNReal.tendsto_ofReal hh'
    rw [ENNReal.ofReal_zero] at ht
    simpa only [Rate.ProbRate, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast, tail] using ht
  refine Rate.rateIdeal_probRate.mono (fun n => ?_) hlim
  have hsub : {z : Row n | ∃ i : Fin n, (n : ℝ) ^ δ < |z i|} ⊆
      ⋃ i : Fin n, {z : Row n | (n : ℝ) ^ δ ≤ |z i|} := by
    rintro z ⟨i, hi⟩
    exact Set.mem_iUnion.2 ⟨i, hi.le⟩
  refine (measure_mono hsub).trans ((measure_iUnion_fintype_le _ _).trans ?_)
  calc
    _ ≤ ∑ _i : Fin n, tail n := by
      apply Finset.sum_le_sum
      intro i _
      change stdPi n ((fun z : Row n => z i) ⁻¹' {z | (n : ℝ) ^ δ ≤ |z|}) ≤ _
      have hm : MeasurePreserving (fun z : Row n => z i) (stdPi n) (gaussianReal 0 1) :=
        measurePreserving_eval (μ := fun _ : Fin n => gaussianReal 0 1) i
      rw [← Measure.map_apply hm.measurable (measurableSet_le measurable_const measurable_abs), hm.map_eq]
      exact gaussianAbsTail_up (Real.rpow_nonneg (Nat.cast_nonneg n) _)
    _ = _ := by simp [nsmul_eq_mul]

/-- The empirical mean of iid standard Gaussians, scaled by sqrt(n), is standard Gaussian. -/
lemma stdPi_normalized_mean {n : ℕ} (hn : 0 < n) :
    MeasurePreserving (fun z : Row n => √(n : ℝ) * avg z) (stdPi n) (gaussianReal 0 1) := by
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  let f (z : Row n) := ∑ i, z i * (√(n : ℝ))⁻¹
  have hf : (fun z : Row n => √(n : ℝ) * avg z) = f := by
    funext z
    unfold avg f
    rw [← Finset.sum_mul]
    have hsq := Real.sq_sqrt hn'.le
    have hs := Real.sqrt_ne_zero'.2 hn'
    field_simp
    convert congrArg (fun x : ℝ => x * (∑ i, z i)) hsq using 1 <;> ring
  rw [hf]
  refine ⟨(Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).mul_const _), ?_⟩
  rw [show stdPi n = Measure.pi (fun _ : Fin n => gaussianReal 0 1) from rfl, Stab.map_sum_gaussian]
  have hV : (∑ _i : Fin n, ((√(n : ℝ))⁻¹) ^ 2) = 1 := by
    simp [inv_pow, Real.sq_sqrt hn'.le, nsmul_eq_mul, hn'.ne']
  rw [hV, Real.toNNReal_one]

lemma gaussian_mean_band {δ : ℝ} (hδ : 0 < δ) :
    Rate.ProbRate fun n => stdPi n {z |
      |avg z| ≤ (n : ℝ) ^ (-1/2 - δ) ∨ (n : ℝ) ^ (-1/2 + δ) ≤ |avg z|} := by
  let ν := gaussianReal 0 1
  let A (n : ℕ) : Set ℝ := Set.Icc (-((n : ℝ) ^ (-δ))) ((n : ℝ) ^ (-δ))
  let B (n : ℕ) : Set ℝ := {z | (n : ℝ) ^ δ ≤ |z|}
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hA : Rate.ProbRate fun n => ν (A n) := by
    let : NullSingletonClass ν := nullSingletonClass_gaussianReal one_ne_zero
    simpa [Rate.ProbRate, A, Function.comp_def] using
      (tendsto_measure_Icc ν 0).comp ((tendsto_rpow_neg_atTop hδ).comp hcast)
  have hB : Rate.ProbRate fun n => ν (B n) := by
    have hpow := ((tendsto_rpow_atTop hδ).comp hcast)
    have hpow' : Tendsto (fun n : ℕ => -((n : ℝ) ^ δ) ^ 2 / 2) atTop atBot := by
      have hs := (tendsto_pow_atTop (by decide : (2 : ℕ) ≠ 0)).comp hpow
      have hh := tendsto_neg_atTop_atBot.comp (hs.atTop_div_const (show 0 < (2:ℝ) by norm_num))
      simpa [Function.comp_def,neg_div] using hh
    have hw := (tendsto_const_nhds.mul (Real.tendsto_exp_atBot.comp hpow') :
      Tendsto (fun n : ℕ => 2 * Real.exp (-((n : ℝ) ^ δ) ^ 2 / 2)) atTop (𝓝 ((2 : ℝ) * 0)))
    have ht := ENNReal.tendsto_ofReal hw
    rw [mul_zero, ENNReal.ofReal_zero] at ht
    exact Rate.rateIdeal_probRate.mono (fun n => gaussianAbsTail_up (Real.rpow_nonneg (Nat.cast_nonneg n) _)) ht
  have hab := Rate.rateIdeal_probRate.add hA hB
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hab (.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
  have hp : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  let f (z : Row n) := √(n : ℝ) * avg z
  let hm := stdPi_normalized_mean (show 0 < n by omega)
  have hsub : {z : Row n | |avg z| ≤ (n : ℝ) ^ (-1/2 - δ) ∨ (n : ℝ) ^ (-1/2 + δ) ≤ |avg z|}
      ⊆ f ⁻¹' (A n ∪ B n) := by
    rintro z (hz | hz)
    · left
      change -((n : ℝ) ^ (-δ)) ≤ f z ∧ f z ≤ (n : ℝ) ^ (-δ)
      refine abs_le.mp ?_
      dsimp only [f]
      rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
      have h := mul_le_mul_of_nonneg_left hz (Real.sqrt_nonneg (n : ℝ))
      rw [Real.sqrt_eq_rpow]
      rwa [Real.sqrt_eq_rpow, ← Real.rpow_add hp, show (1/2 : ℝ) + (-1/2 - δ) = -δ by ring] at h
    · right
      change (n : ℝ) ^ δ ≤ |f z|
      dsimp only [f]
      rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
      have h := mul_le_mul_of_nonneg_left hz (Real.sqrt_nonneg (n : ℝ))
      rw [Real.sqrt_eq_rpow]
      rwa [Real.sqrt_eq_rpow, ← Real.rpow_add hp, show (1/2 : ℝ) + (-1/2 + δ) = δ by ring] at h
  refine (measure_mono hsub).trans ?_
  rw [← Measure.map_apply hm.measurable (measurableSet_Icc.union (measurableSet_le measurable_const measurable_abs)),
    hm.map_eq]
  exact measure_union_le _ _


/-- An array of independent standard Gaussians has standard Gaussian columns. -/
lemma weightLaw_column (n k : ℕ) (j : Fin k) :
    MeasurePreserving (fun E : Fin n → Row k => fun i => E i j) (Limits.weightLaw n k) (stdPi n) := by
  exact measurePreserving_pi (fun _ : Fin n => stdPi k) (fun _ : Fin n => gaussianReal 0 1)
    (fun _ => measurePreserving_eval (μ := fun _ : Fin k => gaussianReal 0 1) j)

lemma gaussian_positive_fraction :
    ∃ b > (0 : ℝ), Rate.ProbRate fun n => stdPi n {a |
      (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) < 4*b} := by
  let ν := gaussianReal 0 1
  let A : Set ℝ := {z | 1 ≤ |z|}
  have hAm : MeasurableSet A := measurableSet_le measurable_const measurable_abs
  have hμ : 0 < ν.real A := by
    have ht := TensorEngine.VardimRate.stdGaussian_abs_tail_lower 1 le_rfl
    apply ENNReal.toReal_pos _ (measure_ne_top ν _)
    apply ne_of_gt
    change _ ≤ ν A at ht
    exact (ENNReal.ofReal_pos.2 (by positivity)).trans_le ht
  refine ⟨ν.real A / 8, by positivity, ?_⟩
  have ht : Tendsto (fun n : ℕ => 4 / ((n : ℝ) * ν.real A)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop.atTop_mul_const hμ)
  have hlim := ENNReal.tendsto_ofReal ht
  rw [ENNReal.ofReal_zero] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim (.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
  have h := iid_hitFraction_small (show 0 < n by omega) ν hAm hμ
  have he : (fun z : ℝ => A.indicator (fun _ => (1 : ℝ)) z) =
      fun z => if 1 ≤ |z| then (1 : ℝ) else 0 := by
    funext z
    by_cases hz : 1 ≤ |z| <;> simp [A, hz]
  change stdPi n {a | (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) < 4*(ν.real A / 8)} ≤ _
  rw [show 4 * (ν.real A / 8) = ν.real A / 2 by ring]
  refine (measure_mono (t := {a : Row n |
    (avg fun i => A.indicator (fun _ => (1 : ℝ)) (a i)) < ν.real A / 2}) ?_).trans h
  intro a ha
  change (avg fun i => A.indicator (fun _ => (1 : ℝ)) (a i)) < ν.real A / 2
  have hE : (fun i => A.indicator (fun _ => (1 : ℝ)) (a i)) =
      (fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) :=
    funext fun i => congrFun he (a i)
  rwa [hE]

end TensorEngine.Programs.RankFree
