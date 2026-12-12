import TensorEngine.Proofs.RankFree.CodedProbability

open MeasureTheory ProbabilityTheory Filter Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

set_option maxHeartbeats 1200000 in
/-- Polynomial width exponents for the aligned single-spike row. -/
lemma coded_scale_comparison {b c : ℝ} (hb : 0 < b) (hc : 0 < c) :
    ∀ᶠ n : ℕ in atTop,
      let T := (n : ℝ)^(1/100:ℝ)
      let r := c * ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ))
      2 ≤ n ∧ 2*T / √((n:ℝ)-1) ≤ b/2 ∧
      (b*c/32)*(n : ℝ)^(3/10:ℝ) ≤ b*r*√((n:ℝ)-1)/4 - 3*T*r := by
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hpow : ∀ᶠ n : ℕ in atTop, (n : ℝ)^(-(49/100:ℝ)) ≤ b/48 :=
    ((tendsto_rpow_neg_atTop (by norm_num : 0 < (49/100:ℝ))).comp hcast).eventually
      (Iic_mem_nhds (by positivity))
  filter_upwards [eventually_ge_atTop (2:ℕ), hpow] with n hn hp
  dsimp only
  let T := (n : ℝ)^(1/100:ℝ)
  let r := c * ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ))
  have hn₂ : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hn' : (0 : ℝ) < n := by linarith
  have hS : 0 < √((n : ℝ)-1) := Real.sqrt_pos_of_pos (by linarith)
  have hs : √(n : ℝ)/2 ≤ √((n : ℝ)-1) := by
    apply (Real.le_sqrt (by positivity) (by linarith)).2
    rw [div_pow, Real.sq_sqrt hn'.le]
    linarith
  have ht : T ≤ (b/48) * √(n : ℝ) := by
    have he : T = (n : ℝ)^(-(49/100:ℝ)) * √(n : ℝ) := by
      rw [Real.sqrt_eq_rpow, ← Real.rpow_add hn']
      norm_num [T]
    exact he.le.trans (mul_le_mul_of_nonneg_right hp (Real.sqrt_nonneg _))
  have hpr : 2*T / √((n:ℝ)-1) ≤ b/2 := by
    apply (div_le_iff₀ hS).2
    have h := mul_le_mul_of_nonneg_left hs (half_pos hb).le
    nlinarith only [h, ht, mul_pos hb (Real.sqrt_pos_of_pos hn')]
  have hr : (c/2)*(n : ℝ)^(-(1/5:ℝ)) ≤ r := by
    have hN : ((n + 2 : ℕ) : ℝ) ≤ 2*(n : ℝ) := by
      push_cast
      linarith
    have hN' : 0 < ((n+2:ℕ):ℝ) := by positivity
    have hP := Real.rpow_le_rpow_of_nonpos hN' hN (by norm_num : -(1/5:ℝ) ≤ 0)
    rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) hn'.le] at hP
    have h2 := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1:ℝ) ≤ 2)
      (by norm_num : (-1:ℝ) ≤ -(1/5:ℝ))
    rw [Real.rpow_neg_one] at h2
    have hh := mul_le_mul_of_nonneg_right h2 (Real.rpow_nonneg hn'.le (-(1/5:ℝ)))
    calc
      _ = c * ((2 : ℝ)⁻¹ * (n : ℝ)^(-(1/5:ℝ))) := by ring
      _ ≤ r := mul_le_mul_of_nonneg_left (hh.trans hP) hc.le
  change 2 ≤ n ∧ 2*T / √((n:ℝ)-1) ≤ b/2 ∧ _ ≤ b*r*√((n:ℝ)-1)/4 - 3*T*r
  refine ⟨hn,hpr, ?_⟩
  have hr₀ : 0 ≤ r := by
    dsimp [r]
    positivity
  have he : (b*c/32)*(n : ℝ)^(3/10:ℝ) =
      (b/16)*√(n:ℝ)*((c/2)*(n : ℝ)^(-(1/5:ℝ))) := by
    rw [Real.sqrt_eq_rpow]
    rw [show ∀ x y : ℝ, b/16*x*(c/2*y) = (b*c/32)*(x*y) by
      intros
      ring,
      ← Real.rpow_add hn']
    congr 1
    norm_num
  rw [he]
  refine (mul_le_mul_of_nonneg_left hr (by positivity)).trans ?_
  have h₁ := mul_le_mul_of_nonneg_left hs (show 0 ≤ b*r by positivity)
  have h₂ := mul_le_mul_of_nonneg_right ht (show 0 ≤ 3*r by positivity)
  linarith only [h₁,h₂]

private lemma coded_close_bound_scale {b c p : ℝ} (hb : 0 < b)
    (hc : 0 < c) (hc₀ : c ≤ 1/4) (hcp : c ≤ b*p/16) {n : ℕ} (hn : 0 < n) :
    (n : ℝ)*(2*(2*(c * ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ)))))^5 / b ≤ p/4 := by
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hpow : ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ)) ≤ (n : ℝ)^(-(1/5:ℝ)) :=
    Real.rpow_le_rpow_of_nonpos hn' (by exact_mod_cast Nat.le_add_right n 2) (by norm_num)
  have hB := pow_le_pow_left₀ (show 0 ≤ 4*c*((n+2 : ℕ) : ℝ)^(-(1/5:ℝ)) by positivity)
    (mul_le_mul_of_nonneg_left hpow (show 0 ≤ 4*c by positivity)) 5
  have he : (n:ℝ)*(4*c*(n:ℝ)^(-(1/5:ℝ)))^5 = (4*c)^5 := by
    rw [mul_pow, ← Real.rpow_mul_natCast hn'.le,
      show -(1/5:ℝ)*((5:ℕ):ℝ) = -1 by norm_num, Real.rpow_neg_one]
    field_simp
  have hbnd := mul_le_mul_of_nonneg_left hB hn'.le
  rw [he] at hbnd
  have h₁ : (4*c)^5 ≤ 4*c := by
    simpa only [pow_one] using pow_le_pow_of_le_one (show 0 ≤ 4*c by positivity)
      (show 4*c ≤ 1 by linarith) (by decide : 1 ≤ 5)
  apply (div_le_iff₀ hb).2
  calc
    _ = (n : ℝ)*(4*c*((n+2 : ℕ) : ℝ)^(-(1/5:ℝ)))^5 := by ring
    _ ≤ _ := hbnd.trans (h₁.trans (by linarith only [hcp]))

private def codedCloseRows {n : ℕ} (r : ℝ) (E : Fin n → Row 9) : ℝ :=
  let u (i : Fin n) : Row 5 := fun j => E i ⟨j.val+1, by omega⟩
  avg fun i => ∑ j ∈ univ.erase i, if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0

structure CodedGood {n : ℕ} (b c : ℝ) (E : Fin n → Row 9) : Prop where
  smallMean : (1/4 : ℝ) < √(n : ℝ) * avg (fun i => E i 0)
  largeMean : √(n : ℝ) * avg (fun i => E i 0) < 1/2
  onlyOne : ∃ i, |E i 6| < (1 : ℝ)/(32*n) ∧ ∀ j ≠ i, (1 : ℝ)/(4*n) ≤ |E j 6|
  maxSeed : ∀ i j, |E i j| ≤ (n : ℝ)^(1/100:ℝ)
  positive : 4*b ≤ avg (fun i => if 1 ≤ E i 7 then (1 : ℝ) else 0)
  sparsePairs : codedCloseRows (c * ((n+2:ℕ):ℝ)^(-(1/5:ℝ))) E ≤ b
  keyDistinct : Function.Injective (fun i => E i 1)

set_option maxHeartbeats 1200000 in
/-- The good coded-profile event has a fixed mass: the close-pair radius
is chosen after the positive mean/occupancy mass. -/
lemma coded_good_probability :
    ∃ b > (0 : ℝ), ∃ c > (0 : ℝ), c ≤ 1/4 ∧ ∃ p > (0 : ℝ≥0∞), ∀ᶠ n in atTop,
      p ≤ Limits.weightLaw n 9 {E | CodedGood b c E} := by
  obtain ⟨b,hb,hpos⟩ := gaussian_one_sided_positive_fraction
  obtain ⟨p,hp,hbase⟩ := gaussian_coded_base_event
  have hp' : p ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top ((hbase 1 one_pos).trans prob_le_one)
  let P := p.toReal
  have hP : 0 < P := ENNReal.toReal_pos hp.ne' hp'
  let c := min (1/4 : ℝ) (b*P/16)
  have hc : 0 < c := lt_min (by norm_num) (by positivity)
  have hc₁ : c ≤ 1/4 := min_le_left _ _
  have hc₂ : c ≤ b*P/16 := min_le_right _ _
  let μ (n : ℕ) := Limits.weightLaw n 9
  let A (n : ℕ) : Set (Fin n → Row 9) := {E |
    (1/4 : ℝ) < √(n : ℝ)*avg (fun i => E i 0) ∧ √(n : ℝ)*avg (fun i => E i 0) < 1/2 ∧
    ∃ i, |E i 6| < (1 : ℝ)/(32*n) ∧ ∀ j ≠ i, (1 : ℝ)/(4*n) ≤ |E j 6|}
  let C (n : ℕ) : Set (Fin n → Row 9) := {E | b < codedCloseRows (c*((n+2:ℕ):ℝ)^(-(1/5:ℝ))) E}
  let H (n : ℕ) : Set (Fin n → Row 9) := {E | (avg fun i => if 1 ≤ E i 7 then (1 : ℝ) else 0) < 4*b}
  let M (n : ℕ) : Set (Fin n → Row 9) := {E | ∃ j i, (n : ℝ)^(1/100:ℝ) < |E i j|}
  let J (n : ℕ) : Set (Fin n → Row 9) := {E | ¬ Function.Injective (fun i => E i 1)}
  have hH (n : ℕ) : μ n (H n) =
      stdPi n {a | (avg fun i => if 1 ≤ a i then (1 : ℝ) else 0) < 4*b} := by
    let S : Set (Row n) := {a | (avg fun i => if 1 ≤ a i then (1 : ℝ) else 0) < 4*b}
    have hi (i : Fin n) : Measurable (fun a : Row n => if 1 ≤ a i then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_le measurable_const (measurable_pi_apply i))
        measurable_const measurable_const
    have hs : MeasurableSet S :=
      measurableSet_lt ((Finset.measurable_sum _ fun i _ => hi i).div_const _) measurable_const
    exact (weightLaw_column n 9 7).measure_preimage hs.nullMeasurableSet
  have hJ (n : ℕ) : μ n (J n) = 0 := by
    have h := (weightLaw_column n 9 1).quasiMeasurePreserving.ae (stdPi_injective_ae n)
    exact ae_iff.mp h
  have hC (n : ℕ) (hn : 0 < n) : μ n (C n) ≤ ENNReal.ofReal (P/4) := by
    let r := c*((n+2:ℕ):ℝ)^(-(1/5:ℝ))
    let V (E : Fin n → Row 9) : Fin n → Row 5 := fun i j => E i ⟨j.val+1, by omega⟩
    have hP : MeasurePreserving V (μ n) (Limits.weightLaw n 5) := coded_feature_columns n
    let S : Set (Fin n → Row 5) := {u | b ≤ avg fun i => ∑ j ∈ univ.erase i,
      if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0}
    have hr (i j : Fin n) : Measurable (fun u : Fin n → Row 5 => if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_le (by fun_prop) measurable_const) measurable_const measurable_const
    have hSm : MeasurableSet S :=
      measurableSet_le measurable_const
        ((Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => hr i j).div_const _)
    have hsub : C n ⊆ V ⁻¹' S := fun _ h => le_of_lt (show b < _ from h)
    refine (measure_mono hsub).trans ?_
    rw [hP.measure_preimage hSm.nullMeasurableSet]
    exact (gaussian_close_pairs_markov hn (by positivity) hb).trans
      (ENNReal.ofReal_le_ofReal (coded_close_bound_scale hb hc hc₁ hc₂ hn))
  have hH' : Rate.ProbRate fun n => μ n (H n) := by simpa only [hH] using hpos
  have hM : Rate.ProbRate fun n => μ n (M n) := gaussian_max_array (by norm_num)
  refine ⟨b,hb,c,hc,hc₁,ENNReal.ofReal (P/2),ENNReal.ofReal_pos.mpr (by positivity),?_⟩
  filter_upwards [eventually_ge_atTop (1:ℕ),
    hH'.eventually (Iio_mem_nhds (ENNReal.ofReal_pos.2 (by positivity : 0 < P/8))),
    hM.eventually (Iio_mem_nhds (ENNReal.ofReal_pos.2 (by positivity : 0 < P/8)))] with n hn hHn hMn
  let G : Set (Fin n → Row 9) := {E | CodedGood b c E}
  have hsub : A n ⊆ G ∪ C n ∪ H n ∪ M n ∪ J n := by
    intro E he
    by_contra! h
    have hc' : E ∉ C n := fun he' => h (Or.inl (Or.inl (Or.inl (Or.inr he'))))
    have hh' : E ∉ H n := fun he' => h (Or.inl (Or.inl (Or.inr he')))
    have hm' : E ∉ M n := fun he' => h (Or.inl (Or.inr he'))
    have hj' : E ∉ J n := fun he' => h (Or.inr he')
    have hg : E ∈ G := by
      exact ⟨he.1, he.2.1, he.2.2, fun i j => le_of_not_gt (fun hij => hm' ⟨j,i,hij⟩),
        le_of_not_gt (show ¬ _ < 4*b from hh'), le_of_not_gt (show ¬ b < _ from hc'), not_not.mp hj'⟩
    exact h (Or.inl (Or.inl (Or.inl (Or.inl hg))))
  have hle : p ≤ μ n G + μ n (C n) + μ n (H n) + μ n (M n) + μ n (J n) := by
    refine (hbase n hn).trans ((measure_mono hsub).trans ?_)
    refine (measure_union_le _ _).trans (add_le_add ?_ le_rfl)
    refine (measure_union_le _ _).trans (add_le_add ?_ le_rfl)
    refine (measure_union_le _ _).trans (add_le_add ?_ le_rfl)
    exact measure_union_le _ _
  have hR := ENNReal.toReal_mono (by finiteness) hle
  rw [hJ, add_zero] at hR
  rw [ENNReal.toReal_add (by finiteness) (by finiteness), ENNReal.toReal_add (by finiteness) (by finiteness),
    ENNReal.toReal_add (by finiteness) (by finiteness)] at hR
  have hCr := (ENNReal.toReal_mono ENNReal.ofReal_ne_top (hC n hn)).trans_eq (ENNReal.toReal_ofReal (by positivity))
  have hHr := (ENNReal.toReal_mono ENNReal.ofReal_ne_top hHn.le).trans_eq (ENNReal.toReal_ofReal (by positivity))
  have hMr := (ENNReal.toReal_mono ENNReal.ofReal_ne_top hMn.le).trans_eq (ENNReal.toReal_ofReal (by positivity))
  apply (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top (μ n) G)).2
  change P / 2 ≤ (μ n G).toReal
  change P ≤ _ at hR
  linarith only [hR, hCr, hHr, hMr]

end TensorEngine.Programs.RankFree
