import TensorEngine.Proofs.RankFree.SpikeRegularity
import TensorEngine.Proofs.RankFree.SpikeTails

open Filter MeasureTheory ProbabilityTheory Topology
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

set_option maxHeartbeats 1200000 in
/-- For a typical feedback mean the moving cutoff lies between deterministic logarithmic thresholds. -/
private lemma movingThreshold_bracket {δ : ℝ} (hδ : 0 < δ) (hδ' : δ < 1 / 4) :
    ∀ᶠ n : ℕ in atTop, ∀ m : ℝ,
      (n : ℝ) ^ (-1/2 - δ / 8) < |m| → |m| < (n : ℝ) ^ (-1/2 + δ / 8) →
        √((1 - δ / 2) * Real.log (n : ℝ)) ≤ movingThreshold m ∧
        movingThreshold m + 1 ≤ √((1 + δ / 2) * Real.log (n : ℝ)) := by
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hL := Real.tendsto_log_atTop.comp hcast
  have hD : 0 < √(1 + δ / 2) - √(1 + δ / 3) :=
    sub_pos.mpr (Real.sqrt_lt_sqrt (by positivity) (by linarith))
  have hgap := (Real.tendsto_sqrt_atTop.comp hL).const_mul_atTop hD
  have hb := (tendsto_rpow_atTop (show 0 < δ/12 by positivity)).comp hcast
  have hbig := (tendsto_rpow_atTop (show 0 < 1 + δ / 4 by positivity)).comp hcast
  filter_upwards [eventually_ge_atTop (1 : ℕ), hgap.eventually_ge_atTop 1, hb.eventually_ge_atTop 2,
    hbig.eventually_ge_atTop (Real.exp 1)] with n hn hgap hnPow hnBig m hml hmh
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hnp : 0 < (n : ℝ) := zero_lt_one.trans_le hn'
  have hln : 0 ≤ Real.log (n : ℝ) := Real.log_nonneg hn'
  have hm : 0 < |m| := (Real.rpow_pos_of_pos hnp _).trans hml
  have hsq : 0 < m ^ 2 := sq_pos_of_ne_zero (abs_pos.mp hm)
  have hpow₀ : m ^ 2 ≤ (n : ℝ) ^ (-1 + δ/4) := by
    have h := pow_le_pow_left₀ (abs_nonneg m) hmh.le 2
    rwa [sq_abs, ← Real.rpow_mul_natCast hnp.le,
      show (-1/2 + δ/8) * ((2:ℕ):ℝ) = -1 + δ/4 by
        push_cast
        ring] at h
  have hpow₁ : (n : ℝ) ^ (-1 - δ/4) ≤ m ^ 2 := by
    have h := pow_le_pow_left₀ (Real.rpow_nonneg hnp.le _) hml.le 2
    rwa [sq_abs, ← Real.rpow_mul_natCast hnp.le,
      show (-1/2 - δ/8) * ((2:ℕ):ℝ) = -1 - δ/4 by
        push_cast
        ring] at h
  have hlower : (n : ℝ) ^ (1 - δ / 4) ≤ 1 / m ^ 2 := by
    have h := inv_anti₀ hsq hpow₀
    rwa [← Real.rpow_neg hnp.le, show -(-1 + δ/4) = 1 - δ/4 by ring, ← one_div] at h
  have hupper : 1 / m ^ 2 ≤ (n : ℝ) ^ (1 + δ / 4) := by
    have h := inv_anti₀ (Real.rpow_pos_of_pos hnp _) hpow₁
    rwa [← Real.rpow_neg hnp.le, show -(-1 - δ/4) = 1 + δ/4 by ring, ← one_div] at h
  have hup : Real.exp 1 + 1/m^2 ≤ (n:ℝ)^(1+δ/3) := by
    calc
      _ ≤ (n:ℝ)^(1+δ/4)+(n:ℝ)^(1+δ/4) := add_le_add hnBig hupper
      _ = 2*(n:ℝ)^(1+δ/4) := by ring
      _ ≤ (n:ℝ)^(δ/12)*(n:ℝ)^(1+δ/4) :=
        mul_le_mul_of_nonneg_right hnPow (Real.rpow_nonneg hnp.le _)
      _ = _ := by
        rw [← Real.rpow_add hnp]
        congr 1
        ring
  have hl : (1-δ/2)*Real.log (n:ℝ) ≤ Real.log (Real.exp 1 + 1/m^2) := by
    calc
      _ ≤ (1-δ/4)*Real.log (n:ℝ) := by nlinarith
      _ = Real.log ((n:ℝ)^(1-δ/4)) := by rw [Real.log_rpow hnp]
      _ ≤ _ := Real.log_le_log (Real.rpow_pos_of_pos hnp _) (hlower.trans (le_add_of_nonneg_left (Real.exp_pos _).le))
  have hu : movingThreshold m ≤ √((1+δ/3)*Real.log (n:ℝ)) := by
    unfold movingThreshold
    apply Real.sqrt_le_sqrt
    rw [← Real.log_rpow hnp]
    exact Real.log_le_log (by positivity) hup
  refine ⟨Real.sqrt_le_sqrt hl, ?_⟩
  have hg : 1 ≤ √((1 + δ / 2) * Real.log (n : ℝ)) - √((1 + δ / 3) * Real.log (n : ℝ)) := by
    rw [Real.sqrt_mul (by positivity : 0 ≤ 1 + δ/2), Real.sqrt_mul (by positivity : 0 ≤ 1 + δ/3), ← sub_mul]
    exact hgap
  linarith only [hu, hg]

set_option maxHeartbeats 1200000 in
/-- The saturated rows provide the lower occupancy band; the moving support provides the upper band. -/
lemma movingGate_plateau_band {δ : ℝ} (hδ : 0 < δ) (hδ' : δ < 1/4) :
    Rate.ProbRate fun n => stdPi n {z |
      (n : ℝ) ^ (-1/2 + δ) < avg (fun i => movingGate (z i) (avg z)) ∨
      (avg fun i => if movingGate (z i) (avg z) = 1 then (1 : ℝ) else 0) < (n : ℝ) ^ (-1/2 - δ)} := by
  let A (n : ℕ) : Set ℝ := Set.Ici (√((1 - δ/2) * Real.log (n : ℝ)))
  let B (n : ℕ) : Set ℝ := Set.Ici (√((1 + δ/2) * Real.log (n : ℝ)))
  let ν := gaussianReal 0 1
  let cnt {n : ℕ} (S : Set ℝ) (z : Row n) := avg (fun i => S.indicator (fun _ => (1 : ℝ)) (z i))
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hmuUp (n : ℕ) (hn : 0 < n) :
      ν.real (A n) ≤ (n : ℝ) ^ (-1/2 + δ/4) := by
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have h₀ : 0 ≤ (1 : ℝ) - δ/2 := by linarith
    have h := Stab.gaussian_tail (v := 1) (by norm_num) (Real.sqrt_nonneg ((1 - δ/2) * Real.log (n : ℝ)))
    have hEq : Real.exp (-(√((1 - δ/2) * Real.log (n : ℝ))) ^ 2/2) =
        (n : ℝ)^(-1/2+δ/4) := by
      rw [Real.sq_sqrt (mul_nonneg h₀ (Real.log_nonneg h₁)), Real.rpow_def_of_pos hn']
      congr 1
      ring
    rw [hEq] at h
    exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top h).trans_eq
      (ENNReal.toReal_ofReal (Real.rpow_nonneg hn'.le _))
  have hmuLo : ∀ᶠ n : ℕ in atTop, (n : ℝ)^(-1/2-δ/2) ≤ ν.real (B n) := by
    have hl := gaussian_sqrt_log_tail_lower (a := 1 + δ/2) (η := δ/4) (by positivity) (by positivity)
    filter_upwards [hl] with n hn
    have he : -(((1 : ℝ) + δ/2) / 2 + δ/4) = -1/2 - δ/2 := by ring
    rw [he] at hn
    exact (ENNReal.toReal_ofReal (Real.rpow_nonneg (Nat.cast_nonneg n) _)).symm.trans_le
      (ENNReal.toReal_mono (measure_ne_top ν _) hn)
  have hUpper : Rate.ProbRate fun n =>
      stdPi n {z | (n : ℝ) ^ (-1/2 + δ) < cnt (A n) z} := by
    have hlim := ENNReal.tendsto_ofReal ((tendsto_rpow_neg_atTop (show 0 < 3*δ/4 by positivity)).comp hcast)
    rw [ENNReal.ofReal_zero] at hlim
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim (.of_forall fun _ => bot_le) ?_
    filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
    have hp : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
    refine (iid_hitFraction_large (show 0 < n by omega) ν measurableSet_Ici (Real.rpow_pos_of_pos hp _)).trans
      (ENNReal.ofReal_le_ofReal ?_)
    refine (div_le_div_of_nonneg_right (hmuUp n (show 0 < n by omega)) (Real.rpow_nonneg hp.le _)).trans_eq ?_
    rw [← Real.rpow_sub hp]
    congr 1
    ring
  have hLower : Rate.ProbRate fun n =>
      stdPi n {z | cnt (B n) z < (n : ℝ)^(-1/2-δ)} := by
    have hdiv := (tendsto_rpow_atTop (show 0 < δ/2 by positivity)).comp hcast
    have hlim := ENNReal.tendsto_ofReal (tendsto_const_nhds.mul
      ((tendsto_rpow_neg_atTop (show 0 < 1/2-δ/2 by linarith)).comp hcast) :
        Tendsto (fun n : ℕ => 4 * (n : ℝ)^(-(1/2-δ/2))) atTop (𝓝 ((4:ℝ)*0)))
    rw [mul_zero, ENNReal.ofReal_zero] at hlim
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim (.of_forall fun _ => bot_le) ?_
    filter_upwards [eventually_ge_atTop (1 : ℕ), hmuLo, hdiv.eventually_ge_atTop 2] with n hn hμ hdiv
    have hp : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
    have hF : (n : ℝ)^(-1/2-δ) ≤ ν.real (B n) / 2 := by
      apply (le_div_iff₀ (by norm_num : (0:ℝ)<2)).2
      have hpow' : 2 ≤ (n : ℝ) ^ (δ/2) := hdiv
      have hm := mul_le_mul_of_nonneg_left hpow' (Real.rpow_nonneg hp.le (-1/2-δ))
      rw [← Real.rpow_add hp, show (-1/2-δ) + δ/2 = -1/2-δ/2 by ring] at hm
      exact (by simpa only [mul_comm (2:ℝ)] using hm.trans hμ)
    refine (measure_mono (fun z hz => lt_of_lt_of_le hz hF)).trans
      ((iid_hitFraction_small (show 0 < n by omega) ν measurableSet_Ici ((Real.rpow_pos_of_pos hp _).trans_le hμ)).trans
        (ENNReal.ofReal_le_ofReal ?_))
    have he : (n:ℝ) * (n:ℝ)^(-1/2-δ/2) = (n:ℝ)^(1/2-δ/2) := by
      conv_lhs =>
        lhs
        rw [← Real.rpow_one (n : ℝ)]
      rw [← Real.rpow_add hp]
      congr 1
      ring
    rw [Real.rpow_neg hp.le, ← div_eq_mul_inv, ← he]
    exact div_le_div_of_nonneg_left (by norm_num) (by positivity) (mul_le_mul_of_nonneg_left hμ hp.le)
  have hRate := Rate.rateIdeal_probRate.add (Rate.rateIdeal_probRate.add hUpper hLower)
    (gaussian_mean_band (show 0 < δ/8 by positivity))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hRate (.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_ge_atTop (1 : ℕ), movingThreshold_bracket hδ hδ'] with n hn1 hn
  let S₁ : Set (Row n) := {z | (n : ℝ)^(-1/2+δ) < cnt (A n) z}
  let S₂ : Set (Row n) := {z | cnt (B n) z < (n : ℝ)^(-1/2-δ)}
  let S₃ : Set (Row n) := {z | |avg z| ≤ (n : ℝ)^(-1/2-δ/8) ∨ (n : ℝ)^(-1/2+δ/8) ≤ |avg z|}
  refine (measure_mono (t := (S₁ ∪ S₂) ∪ S₃) ?_).trans
    ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
  intro z hz
  by_cases hbad : z ∈ S₃
  · exact Or.inr hbad
  · left
    have hb₀ : (n : ℝ)^(-1/2-δ/8) < |avg z| := lt_of_not_ge (fun h => hbad (Or.inl h))
    have hb₁ : |avg z| < (n : ℝ)^(-1/2+δ/8) := lt_of_not_ge (fun h => hbad (Or.inr h))
    obtain ⟨hlo, hhi⟩ := hn (avg z) hb₀ hb₁
    have hn' : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
    have hne : avg z ≠ 0 := abs_pos.mp ((Real.rpow_pos_of_pos hn' _).trans hb₀)
    rcases hz with hu | hl
    · left
      refine hu.trans_le (avg_le_avg fun i => ?_)
      by_cases hzi : z i ∈ A n
      · rw [Set.indicator_of_mem hzi]
        exact (movingGate_bounds _ _).2
      · rw [Set.indicator_of_notMem hzi]
        have hi : z i ≤ movingThreshold (avg z) := (lt_of_not_ge hzi).le.trans hlo
        simp [movingGate, hne, Real.smoothTransition.zero_of_nonpos (sub_nonpos.mpr hi)]
    · right
      refine (avg_le_avg fun i => ?_).trans_lt hl
      by_cases hi : z i ∈ B n
      · have hzi : 1 ≤ z i - movingThreshold (avg z) := by
          change √((1 + δ/2) * Real.log (n : ℝ)) ≤ z i at hi
          linarith only [hhi, hi]
        simp [Set.indicator_of_mem hi, movingGate, hne, Real.smoothTransition.one_of_one_le hzi]
      · rw [Set.indicator_of_notMem hi]
        split_ifs <;> norm_num

end TensorEngine.Programs.RankFree
