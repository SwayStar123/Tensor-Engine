import TensorEngine.Proofs.RankFree.SpikeTails
import TensorEngine.Proofs.ProgramsAS.Witness

open Filter Finset MeasureTheory ProbabilityTheory Topology
open scoped ENNReal Classical

noncomputable section
namespace TensorEngine.Programs.RankFree

/-- A deterministic width scale used to avoid conditioning the Gaussian hit counts
on the random ramp width. All the required exponents have strict slack. -/
def thresholdScale (n : ℕ) : ℝ := (n : ℝ) ^ (-(1/2000 : ℝ))

lemma thresholdScale_pow (n k : ℕ) :
    thresholdScale n ^ k = (n : ℝ) ^ (-(k : ℝ)/2000) := by
  rw [thresholdScale, ← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg n)]
  congr 1
  ring

lemma thresholdScale_pos {n : ℕ} (hn : 0 < n) : 0 < thresholdScale n :=
  Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn) _

lemma thresholdScale_zero : Tendsto thresholdScale atTop (𝓝 0) :=
  (tendsto_rpow_neg_atTop (by norm_num : (0 : ℝ) < 1/2000)).comp tendsto_natCast_atTop_atTop

def hitFraction {X : Type*} {n : ℕ} (S : Set X) (z : Fin n → X) : ℝ :=
  avg (fun i => S.indicator (fun _ => (1 : ℝ)) (z i))

private lemma iid_hits_small {X : Type*} [MeasurableSpace X] {n : ℕ} (hn : 0 < n)
    (ν : Measure X) [IsProbabilityMeasure ν]
    {A : Set X} (hA : MeasurableSet A) (hpos : 0 < ν.real A) :
    (Measure.pi fun _ : Fin n => ν)
      {u | (avg fun i => A.indicator (fun _ => (1 : ℝ)) (u i)) < ν.real A / 2} ≤
      ENNReal.ofReal (4 / ((n : ℝ) * ν.real A)) := by
  let f := A.indicator (fun _ : X => (1 : ℝ))
  let μ : Measure (Fin n → X) := Measure.pi fun _ : Fin n => ν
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
  have hvar' : ProbabilityTheory.variance (fun u : Fin n → X => avg fun i => f (u i)) μ ≤ b / n := by
    change ProbabilityTheory.variance (fun u : Fin n → X => (∑ i, f (u i)) / n) μ ≤ b / n
    rw [hvar]
    exact div_le_div_of_nonneg_right hvarf hn'.le
  have htail := ProbabilityTheory.meas_ge_le_variance_div_sq havg (half_pos hpos)
  rw [hmean, hfMean] at htail
  refine (measure_mono (t := {u : Fin n → X | b / 2 ≤ |(avg fun i => f (u i)) - b|}) ?_).trans
      (htail.trans (ENNReal.ofReal_le_ofReal ?_))
  · intro u hu
    change (avg fun i => f (u i)) < b / 2 at hu
    change b / 2 ≤ |(avg fun i => f (u i)) - b|
    rw [abs_of_nonpos (by linarith)]
    linarith
  · refine (div_le_div_of_nonneg_right hvar' (sq_nonneg _)).trans_eq ?_
    field_simp [hn'.ne', hpos.ne']
    norm_num [b, pow_two]

-- Width-dependent sets do not affect the binomial bound, provided their masses
-- are uniformly bounded below by a deterministic power of the width.
lemma threshold_hits_lower {X : Type*} [MeasurableSpace X]
    (ν : Measure X) [IsProbabilityMeasure ν] (A : ℕ → Set X)
    (hm : ∀ n, MeasurableSet (A n)) {b : ℕ} (hb : b < 2000) {c : ℝ} (hc : 0 < c)
    (hA : ∀ᶠ n in atTop, c * thresholdScale n ^ b ≤ ν.real (A n)) :
    Rate.ProbRate fun n => (Measure.pi fun _ : Fin n => ν)
      {z | hitFraction (A n) z < thresholdScale n ^ (b+1)} := by
  have hpower : Tendsto (fun n : ℕ => (n : ℝ) ^ (1-(b : ℝ)/2000)) atTop atTop :=
    (tendsto_rpow_atTop (by
      have hb' : (b : ℝ) < 2000 := by exact_mod_cast hb
      linarith)).comp
      tendsto_natCast_atTop_atTop
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal (4 / (c * (n : ℝ) ^ (1-(b : ℝ)/2000))))
      atTop (𝓝 0) := by
    have ht := tendsto_const_nhds.div_atTop (hpower.const_mul_atTop hc) (a := (4 : ℝ))
    simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (.of_forall fun _ => bot_le) ?_
  filter_upwards [hA, eventually_gt_atTop 0,
    thresholdScale_zero.eventually (Iio_mem_nhds (half_pos hc))] with n hnA hn hs
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hpos := thresholdScale_pos hn
  have hμ : 0 < ν.real (A n) := (mul_pos hc (pow_pos hpos _)).trans_le hnA
  have hcut : thresholdScale n ^ (b+1) ≤ ν.real (A n) / 2 := by
    rw [pow_succ]
    nlinarith only [hnA, mul_nonneg (pow_nonneg hpos.le b) (sub_nonneg.mpr hs.le)]
  refine (measure_mono (t := {z : Fin n → X |
     (avg fun i => (A n).indicator (fun _ => (1 : ℝ)) (z i)) < ν.real (A n)/2}) ?_).trans
      ((iid_hits_small hn ν (hm n) hμ).trans (ENNReal.ofReal_le_ofReal ?_))
  · intro z hz
    change hitFraction (A n) z < _ at hz
    change (avg fun i => (A n).indicator (fun _ => (1 : ℝ)) (z i)) < _
    exact hz.trans_le hcut
  · apply div_le_div_of_nonneg_left (by norm_num) (mul_pos hc (Real.rpow_pos_of_pos hn' _))
    calc
      _ = (n : ℝ) * (c * thresholdScale n ^ b) := by
        have he : 1 - (b : ℝ)/2000 = 1 + (-(b : ℝ)/2000) := by ring
        rw [thresholdScale_pow, he, Real.rpow_add hn', Real.rpow_one]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hnA hn'.le

private abbrev γ := gaussianReal 0 1

lemma threshold_low_rate :
    Rate.ProbRate fun n => stdPi n {z |
      hitFraction (Set.Ioo (-(thresholdScale n^1001/2)) (thresholdScale n^1001/2)) z <
        thresholdScale n^1002} := by
  obtain ⟨c, hc, hmass⟩ := TensorEngine.ProgramsAS.Witness.gauss_Ioo_ge
  apply threshold_hits_lower γ _ (fun _ => measurableSet_Ioo) (by decide : 1001 < 2000)
    (half_pos hc)
  filter_upwards [eventually_gt_atTop 0, thresholdScale_zero.eventually (Iio_mem_nhds zero_lt_one)] with n hn hs
  have hpos := pow_pos (thresholdScale_pos hn) 1001
  have hle := pow_le_one₀ (thresholdScale_pos hn).le hs.le (n := 1001)
  have hh := hmass _ (half_pos hpos) (by linarith)
  have h := ENNReal.toReal_mono (measure_ne_top γ _) hh
  rw [ENNReal.toReal_ofReal (by positivity)] at h
  exact (show c/2 * thresholdScale n^1001 = c * (thresholdScale n^1001 / 2) by ring).le.trans h

lemma threshold_high_rate :
    Rate.ProbRate fun n => stdPi n {z |
      thresholdScale n^998 < hitFraction (Set.Ioo (-(thresholdScale n^999)) (thresholdScale n^999)) z} := by
  have ht : Tendsto (fun n : ℕ => ENNReal.ofReal (2 * thresholdScale n)) atTop (𝓝 0) := by
    have h : Tendsto (fun n : ℕ => 2 * thresholdScale n) atTop (𝓝 ((2 : ℝ) * 0)) :=
      tendsto_const_nhds.mul thresholdScale_zero
    simpa using ENNReal.tendsto_ofReal h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  let A := Set.Ioo (-(thresholdScale n^999)) (thresholdScale n^999)
  have hs := thresholdScale_pos hn
  have h := iid_hitFraction_large hn γ (A := A) measurableSet_Ioo (pow_pos hs 998)
  refine h.trans (ENNReal.ofReal_le_ofReal ?_)
  have hm := ENNReal.toReal_mono (by finiteness)
    (TensorEngine.ProgramsAS.Witness.gauss_Ioo_le (δ := thresholdScale n^999))
  rw [ENNReal.toReal_ofReal (by positivity)] at hm
  refine (div_le_div_of_nonneg_right hm (pow_nonneg hs.le _)).trans_eq ?_
  rw [show 999 = 998+1 by decide, pow_succ]
  field_simp [hs.ne'] <;> ring

/-- A right interval abutting zero receives a uniformly linear Gaussian mass. -/
private lemma threshold_right_mass :
    ∃ c > (0 : ℝ), ∀ r : ℝ, 0 < r → r ≤ 1 →
      ENNReal.ofReal (c*r) ≤ γ (Set.Ioo 0 r) := by
  let c : ℝ := (√(2 * Real.pi))⁻¹ * Real.exp (-1/2)
  have hc : 0 < c := by dsimp [c]; positivity
  refine ⟨c, hc, fun r hr hr₁ => ?_⟩
  rw [gaussianReal_apply 0 one_ne_zero]
  calc
    _ = ∫⁻ _ in Set.Ioo 0 r, ENNReal.ofReal c := by
      rw [setLIntegral_const, Real.volume_Ioo, sub_zero, ← ENNReal.ofReal_mul hc.le]
    _ ≤ _ := by
      refine setLIntegral_mono' measurableSet_Ioo fun x hx => ?_
      rw [gaussianPDF_def]
      apply ENNReal.ofReal_le_ofReal
      have h : x ^ 2 ≤ 1 := (pow_le_pow_left₀ hx.1.le (hx.2.le.trans hr₁) 2).trans_eq (one_pow _)
      rw [gaussianPDFReal_def]
      simp only [NNReal.coe_one, mul_one, sub_zero, div_one]
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (by positivity)

private lemma threshold_negative_mass : 0 < γ.real (Set.Iic (-1)) := by
  have h := TensorEngine.ProgramsAS.Witness.gauss_Ioo_pos
  have he : γ.map (fun z : ℝ => -z) = γ := by
    simpa using gaussianReal_map_const_mul (μ := (0 : ℝ)) (v := 1) (-1)
  apply ENNReal.toReal_pos _ (measure_ne_top γ _)
  have hh : γ (Set.Ioo (1 : ℝ) 2) ≤ γ (Set.Iic (-1)) := by
    conv_rhs => rw [← he]
    rw [Measure.map_apply (show Measurable (fun z : ℝ => -z) by fun_prop) measurableSet_Iic]
    exact measure_mono fun z (hz : 1 < z ∧ z < 2) => neg_le_neg hz.1.le
  exact (h.trans_le hh).ne'

lemma threshold_rect_rate :
    Rate.ProbRate fun n => (Measure.pi fun _ : Fin n => γ.prod γ) {z |
      hitFraction (Set.Ioo 0 (thresholdScale n^216) ×ˢ Set.Iic (-1)) z < thresholdScale n^217} := by
  obtain ⟨c, hc, hmass⟩ := threshold_right_mass
  set d := γ.real (Set.Iic (-1))
  have hd : 0 < d := threshold_negative_mass
  apply threshold_hits_lower (γ.prod γ) _ (fun _ => measurableSet_Ioo.prod measurableSet_Iic)
    (by decide : 216 < 2000) (mul_pos hc hd)
  filter_upwards [eventually_gt_atTop 0, thresholdScale_zero.eventually (Iio_mem_nhds zero_lt_one)] with n hn hs
  have hpos := pow_pos (thresholdScale_pos hn) 216
  have hle := pow_le_one₀ (thresholdScale_pos hn).le hs.le (n := 216)
  have hh := ENNReal.toReal_mono (measure_ne_top γ _) (hmass _ hpos hle)
  rw [ENNReal.toReal_ofReal (by positivity)] at hh
  rw [Measure.real, Measure.prod_prod, ENNReal.toReal_mul]
  change c*d*thresholdScale n^216 ≤ γ.real (Set.Ioo 0 (thresholdScale n^216)) * d
  rw [mul_right_comm c d]
  exact mul_le_mul_of_nonneg_right hh hd.le

lemma threshold_columns_pair (n : ℕ) :
    MeasurePreserving (fun E : Fin n → Row 3 => fun i => (E i 0, E i 1))
      (Limits.weightLaw n 3) (Measure.pi fun _ : Fin n => γ.prod γ) := by
  have h : MeasurePreserving (StableDeg.firstCols (n := n) (by decide : 2 ≤ 3))
      (Limits.weightLaw n 3) (Limits.weightLaw n 2) :=
    ⟨StableDeg.measurable_firstCols _, StableDeg.weightLaw_map_firstCols _⟩
  have h' : MeasurePreserving (fun E : Fin n → Row 2 => fun i => (E i 0, E i 1))
      (Limits.weightLaw n 2) (Measure.pi fun _ : Fin n => γ.prod γ) :=
    measurePreserving_pi (fun _ => stdPi 2) (fun _ => γ.prod γ)
      (fun _ => measurePreserving_finTwoArrow γ)
  exact h'.comp h

lemma measurable_hitFraction {X : Type*} [MeasurableSpace X] {n : ℕ} {S : Set X}
    (hS : MeasurableSet S) : Measurable (hitFraction (n := n) S) := by
  unfold hitFraction avg
  exact (Finset.measurable_sum _ fun i _ =>
    ((measurable_const (a := (1 : ℝ))).indicator hS).comp
      (measurable_pi_apply i)).div_const _

/-- The baseline sign pairing is a centered bounded-variance sum. -/
lemma threshold_baseline_rate :
    Rate.ProbRate fun n => (Measure.pi fun _ : Fin n => γ.prod γ) {z |
      avg (fun i => (z i).2 * (if 0 < (z i).1 then 1 else 0)) < -(thresholdScale n^300)} := by
  let ν := γ.prod γ
  let q (z : ℝ) : ℝ := if 0 < z then 1 else 0
  let f (p : ℝ × ℝ) : ℝ := p.2 * q p.1
  have hq : Measurable q := measurable_const.indicator measurableSet_Ioi
  have hf : Measurable f := measurable_snd.mul (hq.comp measurable_fst)
  have hL : MemLp (fun p : ℝ × ℝ => p.2) 2 ν :=
    (memLp_id_gaussianReal 2).comp_measurePreserving measurePreserving_snd
  have hq' (x : ℝ) : |q x| ≤ 1 := by unfold q; split_ifs <;> norm_num
  have hf' : MemLp f 2 ν := hL.mono hf.aestronglyMeasurable (.of_forall fun p => by
    change ‖p.2 * q p.1‖ ≤ ‖p.2‖
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (hq' _))
  have hmean : ∫ p, f p ∂ν = 0 := by
    unfold f ν
    simp_rw [mul_comm _ (q _)]
    rw [integral_prod_mul q (fun x : ℝ => x)]
    rw [integral_id_gaussianReal, mul_zero]
  have hv : variance f ν ≤ 1 := by
    refine (variance_le_expectation_sq hf.aestronglyMeasurable).trans ?_
    have hI : Integrable (fun p : ℝ × ℝ => p.2 ^ 2) ν := by
      have h := hL.integrable_norm_pow (by decide : (2 : ℕ) ≠ 0)
      simpa only [Real.norm_eq_abs, sq_abs] using h
    have hle (p : ℝ × ℝ) : f p ^ 2 ≤ p.2 ^ 2 := by
      rw [← sq_abs (f p), ← sq_abs p.2]
      apply pow_le_pow_left₀ (abs_nonneg _)
      change |p.2 * q p.1| ≤ |p.2|
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (hq' _)
    refine (integral_mono_of_nonneg (.of_forall fun _ => sq_nonneg _) hI (.of_forall hle)).trans_eq ?_
    have hh := (measurePreserving_snd (μ := γ) (ν := γ))
    rw [← integral_map (μ := ν) (f := fun x : ℝ => x ^ 2) measurable_snd.aemeasurable
      (by fun_prop), hh.map_eq]
    simpa only [NNReal.coe_one] using TensorEngine.integral_sq_gaussianReal_zero 1
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal ((n : ℝ) ^ (-(7/10 : ℝ)))) atTop (𝓝 0) := by
    have h : Tendsto (fun n : ℕ => (n : ℝ) ^ (-(7/10 : ℝ))) atTop (𝓝 0) :=
      (tendsto_rpow_neg_atTop (by norm_num : (0 : ℝ) < 7/10)).comp
        (tendsto_natCast_atTop_atTop (R := ℝ))
    simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hs := pow_pos (thresholdScale_pos hn) 300
  obtain ⟨hLp, hm, hvar⟩ := Limits.pi_avg ν hf' hn
  have htail := meas_ge_le_variance_div_sq hLp hs
  rw [hm, hmean, hvar] at htail
  refine (measure_mono (t := {z : Fin n → ℝ × ℝ |
    thresholdScale n^300 ≤ |avg (fun i => f (z i)) - 0|}) ?_).trans
      (htail.trans (ENNReal.ofReal_le_ofReal ?_))
  · intro z hz
    change avg (fun i => f (z i)) < -(thresholdScale n ^ 300) at hz
    change thresholdScale n^300 ≤ |avg (fun i => f (z i)) - 0|
    have hz' := neg_abs_le (avg fun i => f (z i))
    rw [sub_zero]
    linarith
  · have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    refine (div_le_div_of_nonneg_right (div_le_div_of_nonneg_right hv hn'.le) (sq_nonneg _)).trans_eq ?_
    rw [thresholdScale_pow, ← Real.rpow_natCast, ← Real.rpow_mul hn'.le, div_div, one_div]
    conv_lhs =>
      enter [1, 1]
      rw [← Real.rpow_one (n : ℝ)]
    rw [← Real.rpow_add hn', ← Real.rpow_neg hn'.le]
    congr 1
    norm_num

end TensorEngine.Programs.RankFree
