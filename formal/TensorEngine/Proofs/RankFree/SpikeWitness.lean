import Mathlib.Analysis.SpecialFunctions.SmoothTransition
import Mathlib.Basic.Real.Sign
import TensorEngine.Proofs.RankFree.WitnessRegularity
import TensorEngine.Proofs.RankFree.PrefixLaw
import TensorEngine.Proofs.RankFree.SpikeReadout
import TensorEngine.Proofs.RankFree.SpikeReplay
import TensorEngine.Proofs.RankFree.SpikeTails
import TensorEngine.Proofs.RankFree.GrowthBounds
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.ClipMom.Seed
import Mathlib.Analysis.MeanInequalitiesPow

open Filter MeasureTheory ProbabilityTheory Topology
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

private def movingThreshold (m : ℝ) : ℝ := √(Real.log (Real.exp 1 + 1 / m ^ 2))

private lemma movingThreshold_mono {a b : ℝ} (ha : 0 < |a|) (hb : |a| ≤ |b|) :
    movingThreshold b ≤ movingThreshold a := by
  apply Real.sqrt_le_sqrt
  apply Real.log_le_log (by positivity)
  apply add_le_add_right
  rw [one_div, one_div]
  exact inv_anti₀ (sq_pos_of_ne_zero (abs_pos.mp ha)) (by
    rw [← sq_abs a, ← sq_abs b]
    exact pow_le_pow_left₀ ha.le hb _)

private lemma movingThreshold_tendsto : Tendsto movingThreshold (𝓝[>] 0) atTop := by
  have h : Tendsto (fun r : ℝ => (r⁻¹) ^ 2) (𝓝[>] 0) atTop :=
    (tendsto_pow_atTop two_ne_zero).comp tendsto_inv_nhdsGT_zero
  have h' : Tendsto (fun r : ℝ => Real.exp 1 + 1 / r ^ 2) (𝓝[>] 0) atTop := by
    apply tendsto_atTop_mono _ h
    intro r
    simpa only [one_div, ← inv_pow] using
      le_add_of_nonneg_left (a := (r⁻¹ : ℝ) ^ 2) (Real.exp_pos 1).le
  exact Real.tendsto_sqrt_atTop.comp (Real.tendsto_log_atTop.comp h')

/-- Counterexample 3.2: a threshold moving to infinity as the feedback mean approaches zero. -/
def movingGate (u m : ℝ) : ℝ :=
  if m = 0 then 0 else Real.smoothTransition (u - movingThreshold m)

/-- Counterexample 3.2 with an optional fourth multiplication by an independent matrix. -/
def spikeProgram (extra : Bool) (γ : ℝ) : Program 2 (if extra then 4 else 3) 1 where
  mat := fun k => if k = 3 then 1 else 0
  tr := fun k => k == 2
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := by
    intro l hl
    cases extra <;> decide
  φ := fun k (u, θ) => if k = 0 then 1 else if k = 1 then movingGate (eg u 0) (eg θ 0)
    else if k = 2 then Real.sign (eg u 1) * |eg u 1| ^ γ else (eg u 2) ^ 2
  scalar := fun _ => .inl fun (u, _) => eg u 0

lemma movingGate_measurable : Measurable (fun v : ℝ × ℝ => movingGate v.1 v.2) := by
  unfold movingGate movingThreshold
  apply Measurable.ite (measurableSet_eq_fun measurable_snd measurable_const) measurable_const
  fun_prop

lemma movingGate_bounds (u m : ℝ) : 0 ≤ movingGate u m ∧ movingGate u m ≤ 1 := by
  unfold movingGate
  split_ifs
  · norm_num
  · exact ⟨Real.smoothTransition.nonneg _, Real.smoothTransition.le_one _⟩

/-- The moving threshold makes the gate identically zero on each fixed row neighborhood as m → 0. -/
lemma movingGate_oscillation {k l : ℕ} (j a : ℕ) {ν : Measure (Row k)} [IsProbabilityMeasure ν]
    {θ : Row l} (hθ : eg θ a = 0) :
    Oscillation 0 (fun w : Row k × Row l => movingGate (eg w.1 j) (eg w.2 a)) ν θ := by
  let D (r : ℝ) (u : Row k) : ℝ := if movingThreshold r - r < eg u j then 1 else 0
  have hm (r : ℝ) : Measurable (D r) := Measurable.ite
    (measurableSet_lt measurable_const (Measurable.measurable_eg _ _)) measurable_const measurable_const
  have hb (r : ℝ) (u : Row k) : 0 ≤ D r u ∧ D r u ≤ 1 := by unfold D; split_ifs <;> norm_num
  refine ⟨1, zero_lt_one, 1, zero_le_one, D,
    fun r _ => ⟨hm r, fun u => ⟨(hb r u).1, by simpa using (hb r u).2⟩⟩, ?_, ?_⟩
  · have ht : Tendsto (fun r => movingThreshold r - r) (𝓝[>] 0) atTop := by
      apply tendsto_atTop.2
      intro b
      have hlt : ∀ᶠ r : ℝ in 𝓝[>] 0, r < 1 := nhdsWithin_le_nhds (Iio_mem_nhds zero_lt_one)
      filter_upwards [tendsto_atTop.1 movingThreshold_tendsto (b + 1), hlt] with r hr hr'
      linarith
    have H : Tendsto (fun r => ∫ u, D r u ∂ν) (𝓝[>] 0) (𝓝 (∫ _u : Row k, (0 : ℝ) ∂ν)) := by
      apply tendsto_integral_filter_of_dominated_convergence (fun _ => 1)
        (Filter.Eventually.of_forall fun r => (hm r).aestronglyMeasurable)
        (Filter.Eventually.of_forall fun r => Filter.Eventually.of_forall fun u => by
          simpa only [Real.norm_eq_abs, abs_of_nonneg (hb r u).1] using (hb r u).2) (integrable_const 1)
      filter_upwards with u
      apply tendsto_const_nhds.congr'
      filter_upwards [(tendsto_atTop.1 ht (eg u j))] with r hr
      simp [D, not_lt.mpr hr]
    simpa using H
  · filter_upwards with u r hr v b hv hbb
    have h0 : movingGate (eg u j) (eg θ a) = 0 := by simp [movingGate, hθ]
    change |movingGate (eg v j) (eg b a) - movingGate (eg u j) (eg θ a)| ≤ D r u
    rw [h0, sub_zero, abs_of_nonneg (movingGate_bounds _ _).1]
    by_cases hcut : movingThreshold r - r < eg u j
    · simpa only [D, if_pos hcut] using (movingGate_bounds (eg v j) (eg b a)).2
    · have hm' : |eg b a| ≤ r := by
        simpa only [hθ, sub_zero] using (abs_eg_sub_le_norm b θ a).trans hbb
      have hrow := (abs_eg_sub_le_norm v u j).trans hv
      have ht : eg v j ≤ movingThreshold r := by linarith only [le_of_not_gt hcut, (abs_le.mp hrow).2]
      by_cases hzero : eg b a = 0
      · simp [movingGate, hzero, D, hcut]
      · have hs := movingThreshold_mono (abs_pos.mpr hzero) (hm'.trans_eq (abs_of_pos hr.1).symm)
        simp [movingGate, hzero, D, hcut, Real.smoothTransition.zero_of_nonpos (sub_nonpos.mpr (ht.trans hs))]

private lemma abs_signed_rpow_sub_le {γ : ℝ} (hγ : 0 < γ) (hγ' : γ < 1) (a b : ℝ) :
    |Real.sign a * |a| ^ γ - Real.sign b * |b| ^ γ| ≤ 2 * |a - b| ^ γ := by
  have hpos (x : ℝ) (hx : 0 ≤ x) : Real.sign x * |x| ^ γ = x ^ γ := by
    rcases hx.eq_or_lt with h | h
    · subst x
      simp [Real.zero_rpow hγ.ne']
    · simp [Real.sign_of_pos h, abs_of_pos h]
  have hneg (x : ℝ) (hx : x ≤ 0) : Real.sign x * |x| ^ γ = -(-x) ^ γ := by
    have h := hpos (-x) (neg_nonneg.mpr hx)
    rw [Real.sign_neg, abs_neg, neg_mul] at h
    linarith only [h]
  have hsingle (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) : |x ^ γ - y ^ γ| ≤ |x - y| ^ γ := by
    wlog hxy : y ≤ x generalizing x y
    · rw [abs_sub_comm (x ^ γ), abs_sub_comm x]
      exact this y x hy hx (le_of_not_ge hxy)
    rw [abs_of_nonneg (sub_nonneg.mpr (Real.rpow_le_rpow hy hxy hγ.le)), abs_of_nonneg (sub_nonneg.mpr hxy)]
    have hh := Real.rpow_add_le_add_rpow (sub_nonneg.mpr hxy) hy hγ.le hγ'.le
    rw [sub_add_cancel] at hh
    linarith only [hh]
  rcases le_total a 0 with ha | ha <;> rcases le_total b 0 with hb | hb
  · rw [hneg a ha, hneg b hb, show -(-a) ^ γ - -(-b) ^ γ = -((-a) ^ γ - (-b) ^ γ) by ring,
      abs_neg]
    have hh := hsingle (-a) (-b) (neg_nonneg.mpr ha) (neg_nonneg.mpr hb)
    rw [neg_sub_neg, abs_sub_comm b a] at hh
    exact hh.trans (le_mul_of_one_le_left (Real.rpow_nonneg (abs_nonneg _) _)
      (show (1 : ℝ) ≤ 2 by norm_num))
  · rw [hneg a ha, hpos b hb, show -(-a) ^ γ - b ^ γ = -((-a) ^ γ + b ^ γ) by ring,
      abs_neg, abs_of_nonneg (add_nonneg (Real.rpow_nonneg (neg_nonneg.mpr ha) _) (Real.rpow_nonneg hb _)),
      abs_of_nonpos (sub_nonpos.mpr (ha.trans hb)), neg_sub]
    have h₁ : (-a) ^ γ ≤ (b - a) ^ γ :=
      Real.rpow_le_rpow (neg_nonneg.mpr ha) (by linarith only [hb]) hγ.le
    have h₂ : b ^ γ ≤ (b - a) ^ γ := Real.rpow_le_rpow hb (by linarith only [ha]) hγ.le
    linarith only [h₁, h₂]
  · rw [hpos a ha, hneg b hb, sub_neg_eq_add,
      abs_of_nonneg (add_nonneg (Real.rpow_nonneg ha _) (Real.rpow_nonneg (neg_nonneg.mpr hb) _)),
      abs_of_nonneg (sub_nonneg.mpr (hb.trans ha))]
    have h₁ : a ^ γ ≤ (a - b) ^ γ := Real.rpow_le_rpow ha (by linarith only [hb]) hγ.le
    have h₂ : (-b) ^ γ ≤ (a - b) ^ γ :=
      Real.rpow_le_rpow (neg_nonneg.mpr hb) (by linarith only [ha]) hγ.le
    linarith only [h₁, h₂]
  · rw [hpos a ha, hpos b hb]
    exact (hsingle a b ha hb).trans (le_mul_of_one_le_left (Real.rpow_nonneg (abs_nonneg _) _)
      (show (1 : ℝ) ≤ 2 by norm_num))

lemma signed_rpow_hcont {k l : ℕ} (j : ℕ) {γ : ℝ} (hγ : 0 < γ) (hγ' : γ < 1)
    (ν : Measure (Row k)) (θ : Row l) :
    HCont 1 (fun w : Row k × Row l => Real.sign (eg w.1 j) * |eg w.1 j| ^ γ) ν θ := by
  have hg : Measurable (fun u : Row k => eg u j) := Measurable.measurable_eg _ _
  have hsign : Measurable Real.sign := by
    unfold Real.sign
    exact Measurable.ite (measurableSet_lt measurable_id measurable_const)
      measurable_const (Measurable.ite (measurableSet_lt measurable_const measurable_id)
        measurable_const measurable_const)
  refine ⟨((hsign.comp hg).mul (hg.abs.pow_const _)).comp measurable_fst,
    ⟨1, zero_lt_one, 1, zero_le_one, fun u _ _ => ?_⟩, ?_⟩
  · rw [one_mul, pow_one, abs_mul, abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
    have ha : |Real.sign (eg u j)| ≤ 1 := by unfold Real.sign; split_ifs <;> norm_num
    refine (mul_le_of_le_one_left (Real.rpow_nonneg (abs_nonneg _) _) ha).trans ?_
    by_cases h : |eg u j| ≤ 1
    · exact (Real.rpow_le_rpow (abs_nonneg _) h hγ.le).trans (by simp [norm_nonneg])
    · exact ((Real.rpow_le_rpow_of_exponent_le (le_of_not_ge h) hγ'.le).trans_eq (Real.rpow_one _)).trans
        ((abs_eg_le_norm u j).trans (le_add_of_nonneg_left zero_le_one))
  · let w (r : ℝ) := 2 * r ^ γ
    refine oscillation_of_modulus w ?_ ?_ ?_ ?_
    · intro r hr
      have hh := Real.rpow_le_rpow hr.1.le hr.2 hγ.le
      refine ⟨mul_nonneg (by norm_num) (Real.rpow_nonneg hr.1.le _), ?_⟩
      dsimp only [w]
      simpa only [Real.one_rpow, mul_one] using
        mul_le_mul_of_nonneg_left hh (show 0 ≤ (2 : ℝ) by norm_num)
    · have hc : ContinuousAt (fun r : ℝ => r ^ γ) 0 :=
        continuousAt_id.rpow_const (Or.inr hγ.le)
      exact continuousAt_const.mul hc
    · simp [w, Real.zero_rpow hγ.ne']
    · intro u r hr v a hv _
      refine (abs_signed_rpow_sub_le hγ hγ' (eg v j) (eg u j)).trans ?_
      have h₁ : 2 * |eg v j - eg u j| ^ γ ≤ w r :=
        mul_le_mul_of_nonneg_left
          (Real.rpow_le_rpow (abs_nonneg _) ((abs_eg_sub_le_norm v u j).trans hv) hγ.le)
          (by norm_num)
      have h₀ : 0 ≤ w r := mul_nonneg (by norm_num) (Real.rpow_nonneg hr.1.le _)
      exact h₁.trans (le_mul_of_one_le_right h₀ (by simp [norm_nonneg]))

private lemma spike_star_one (extra : Bool) (γ : ℝ) : (spikeProgram extra γ).star 1 0 = 0 := by
  let P := spikeProgram extra γ
  have hφ0 : P.frozen 1 0 = fun _ => 1 := by
    rw [P.frozen_gate_eq 1 0 (by decide)]
    rfl
  have hm (a : ℕ) : Measurable (P.frozen 1 a) := by
    by_cases h : a = 0
    · subst a
      rw [hφ0]
      exact measurable_const
    · rw [P.frozen_gate_outside 1 a (by omega)]
      exact measurable_const
  change P.star 1 0 = 0
  have hcount : 0 < count 1 P.stage 1 := by
    change 0 < count 1 (fun _ => 1) 1
    decide
  rw [star_eq_of_lt P hcount]
  change (∫ u : Row 1, u 0 ∂(P.law 1)) = 0
  rw [Program.law, Measurable.integral_limLaw_one hm (by simp [hφ0]) (measurable_pi_apply _)]
  simp [integral_id_gaussianReal]

lemma spike_linear_hypotheses {γ : ℝ} (hγ : 0 < γ) (hγ' : γ < 1) :
    (spikeProgram false γ).gateCont (fun _ => 1) ∧ (spikeProgram false γ).scalarCont (fun _ => 2) := by
  let P := spikeProgram false γ
  have hφ0 : P.frozen 1 0 = fun _ => 1 := by rw [P.frozen_gate_eq 1 0 (by decide)]; rfl
  have hm (a : ℕ) : Measurable (P.frozen 1 a) := by
    by_cases h : a = 0
    · subst a
      rw [hφ0]
      exact measurable_const
    · rw [P.frozen_gate_outside 1 a (by omega)]
      exact measurable_const
  haveI : IsProbabilityMeasure (P.law 1) := Measurable.isProbabilityMeasure_limLaw hm 1
  have hs0 : P.star 1 0 = 0 := spike_star_one false γ
  have hθ : eg (fun l : Fin (count 1 P.stage 1) => P.star 1 l) 0 = 0 := hs0
  constructor
  · intro k hk
    change k < 3 at hk
    interval_cases k
    · change HCont 1 (fun _ : Row 0 × Row (count 1 P.stage 0) => 1) _ _
      exact ⟨measurable_const, ⟨1, zero_lt_one, 1, zero_le_one, by
        intro u a _
        simp [norm_nonneg]⟩,
        1, zero_lt_one, 0, le_rfl, (fun _ _ => 0), (by simp), (by simp), Filter.Eventually.of_forall (by simp)⟩
    · change HCont 1 (fun w : Row 1 × Row (count 1 P.stage 1) => movingGate (eg w.1 0) (eg w.2 0)) _ _
      have hMeas : Measurable (fun w : Row 1 × Row (count 1 P.stage 1) => (eg w.1 0, eg w.2 0)) :=
        ((Measurable.measurable_eg _ _).comp measurable_fst).prodMk
          ((Measurable.measurable_eg _ _).comp measurable_snd)
      have hG : HCont 0 (fun w : Row 1 × Row (count 1 P.stage 1) => movingGate (eg w.1 0) (eg w.2 0))
          (P.law 1) (fun l => P.star 1 l) :=
        ⟨movingGate_measurable.comp hMeas, ⟨1, zero_lt_one, 1, zero_le_one, fun u a _ => by
          simpa only [pow_zero, mul_one, abs_of_nonneg (movingGate_bounds _ _).1] using (movingGate_bounds (eg u 0) (eg a 0)).2⟩,
          movingGate_oscillation 0 0 hθ⟩
      exact hG.mono_degree (by decide)
    · exact signed_rpow_hcont 1 hγ hγ' _ _
  · intro l hl
    have he : l = 0 := by omega
    subst l
    have hp : Measurable.PolyMoments (P.law 1) :=
      Measurable.polyMoments_limLaw hm (fun a => by
        by_cases ha : a = 0
        · subst a; rw [hφ0]; exact Measurable.PolyBounded.const _
        · rw [P.frozen_gate_outside 1 a (by omega)]; exact Measurable.PolyBounded.const _) 1
    change HCont 2 (fun w : Row 1 × Row 0 => eg w.1 0) (P.law 1) (fun l => P.star 1 l)
    have hlp : LocalPL 1 (fun w : Row 1 × Row 0 => eg w.1 0) (fun l => P.star 1 l) := by
      simpa only [Bool.false_eq_true, ite_false, zero_add] using
        localPL_add_eg (k := 1) (p := 1) 0 0 (fun l : Fin 0 => P.star 1 l) false
    exact local_pl_hcont hp hlp

section SpikeGrowth
set_option maxHeartbeats 1200000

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
      show (-1/2 + δ/8) * ((2:ℕ):ℝ) = -1 + δ/4 by push_cast; ring] at h
  have hpow₁ : (n : ℝ) ^ (-1 - δ/4) ≤ m ^ 2 := by
    have h := pow_le_pow_left₀ (Real.rpow_nonneg hnp.le _) hml.le 2
    rwa [sq_abs, ← Real.rpow_mul_natCast hnp.le,
      show (-1/2 - δ/8) * ((2:ℕ):ℝ) = -1 - δ/4 by push_cast; ring] at h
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
      _ = _ := by rw [← Real.rpow_add hnp]; congr 1; ring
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

/-- The saturated rows provide the lower occupancy band; the moving support provides the upper band. -/
private lemma movingGate_plateau_band {δ : ℝ} (hδ : 0 < δ) (hδ' : δ < 1/4) :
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
      conv_lhs => lhs; rw [← Real.rpow_one (n : ℝ)]
      rw [← Real.rpow_add hp]
      congr 1
      ring
    rw [Real.rpow_neg hp.le, ← div_eq_mul_inv, ← he]
    exact div_le_div_of_nonneg_left (by norm_num) (by positivity) (mul_le_mul_of_nonneg_left hμ hp.le)
  have hRate := Rate.rateIdeal_probRate.add (Rate.rateIdeal_probRate.add hUpper hLower) (gaussian_mean_band (show 0 < δ/8 by positivity))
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
    have hne : avg z ≠ 0 := abs_pos.mp ((Real.rpow_pos_of_pos (by exact_mod_cast (show 0 < n by omega) : 0 < (n : ℝ)) _).trans hb₀)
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

private def signPow (γ u : ℝ) : ℝ := Real.sign u * |u| ^ γ

private lemma signPow_mul_pos (γ : ℝ) {b : ℝ} (hb : 0 < b) (u : ℝ) :
    signPow γ (b * u) = b ^ γ * signPow γ u := by
  unfold signPow
  have hs : Real.sign (b*u) = Real.sign u := by
    rcases lt_trichotomy u 0 with h | rfl | h
    · rw [Real.sign_of_neg (mul_neg_of_pos_of_neg hb h), Real.sign_of_neg h]
    · simp
    · rw [Real.sign_of_pos (mul_pos hb h), Real.sign_of_pos h]
  rw [hs, abs_mul, abs_of_pos hb, Real.mul_rpow hb.le (abs_nonneg _)]
  ring

private lemma self_mul_signPow {γ : ℝ} (hγ : 0 < γ) (u : ℝ) : u * signPow γ u = |u| ^ (γ + 1) := by
  unfold signPow
  have he : u * Real.sign u = |u| := by
    rcases lt_trichotomy u 0 with hn | rfl | hp
    · simp [Real.sign_of_neg hn, abs_of_neg hn]
    · simp
    · simp [Real.sign_of_pos hp, abs_of_pos hp]
  rw [← mul_assoc, he]
  by_cases h : u = 0
  · subst u
    simp [Real.zero_rpow (show γ + 1 ≠ 0 by linarith)]
  · rw [Real.rpow_add_one (abs_pos.mpr h).ne', mul_comm]

/-- The pairing with the revealed standard Gaussian column survives the small same-class drift. -/
private lemma signed_pairing_lower {n : ℕ} (hn : 0 < n)
    {γ η T : ℝ} (hγ : 0 < γ) (hγ' : γ < 1) (hη : 0 ≤ η) (hT : 0 ≤ T)
    (a z : Row n) (ha : ∀ i, |a i| ≤ T) (hz : ∀ i, |z i| ≤ T) :
    (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) - 2 * η ^ γ * T ^ (γ + 1) ≤
      ip a (fun i => signPow γ (a i + η * z i)) := by
  let C := 2 * η ^ γ * T ^ (γ + 1)
  have hC : ∀ i, |a i * (signPow γ (a i + η * z i) - signPow γ (a i))| ≤ C := by
    intro i
    rw [abs_mul]
    have he := abs_signed_rpow_sub_le hγ hγ' (a i + η * z i) (a i)
    simp only [add_sub_cancel_left, abs_mul, abs_of_nonneg hη, Real.mul_rpow hη (abs_nonneg _)] at he
    change |signPow γ (a i + η * z i) - signPow γ (a i)| ≤ _ at he
    have hs := mul_le_mul_of_nonneg_left he (abs_nonneg (a i))
    refine hs.trans ?_
    have hpow := Real.rpow_le_rpow (abs_nonneg (z i)) (hz i) hγ.le
    calc
      _ ≤ T * (2 * (η ^ γ * T ^ γ)) :=
        mul_le_mul (ha i) (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hpow
          (Real.rpow_nonneg hη _)) (by norm_num))
          (by positivity) hT
      _ = _ := by
        dsimp [C]
        by_cases h : T = 0
        · subst T
          simp [Real.zero_rpow (show γ + 1 ≠ 0 by linarith)]
        · rw [Real.rpow_add_one h]
          ring
  have hbound (i : Fin n) : (if 1 ≤ |a i| then (1 : ℝ) else 0) - C ≤
      a i * signPow γ (a i + η * z i) := by
    have h₀ : (if 1 ≤ |a i| then (1 : ℝ) else 0) ≤ a i * signPow γ (a i) := by
      rw [self_mul_signPow hγ]
      split_ifs with h
      · exact Real.one_le_rpow h (by linarith)
      · exact Real.rpow_nonneg (abs_nonneg _) _
    have h₁ := (neg_le_neg (hC i)).trans (neg_abs_le _)
    linarith only [h₀, h₁]
  have h := avg_le_avg hbound
  change _ ≤ avg (fun i => a i * signPow γ (a i + η * z i))
  have he (f : Row n) : (avg fun i => f i - C) = avg f - C := by
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    unfold avg
    rw [Finset.sum_sub_distrib, sub_div]
    simp [Finset.sum_const, Fintype.card_fin, nsmul_eq_mul, mul_comm, hn']
  rw [he] at h
  exact h

/-- Specialize the finite replay formula at the moving cutoff and signed power. -/
private lemma spike_replay_formula {n : ℕ} (hn : 0 < n) (γ : ℝ) (E : Fin n → Row 3) :
    let P := spikeProgram false γ
    let z : Row n := fun i => E i 0
    let a : Row n := fun i => E i 1
    let ξ : Row n := fun i => E i 2
    let w : Row n := fun i => movingGate (z i) (avg z)
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    let q : Row n := fun i => r i / π
    let Y : Row n := fun i => signPow γ (m * z i + π * a i)
    let β := √(ip Y Y)
    0 < π → 0 < β →
      GenX.colOf (GenX.resGen P.mat P.tr P.input 3 E) 2 =
        fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ) := by
  dsimp only
  let P := spikeProgram false γ
  let z : Row n := fun i => E i 0
  let a : Row n := fun i => E i 1
  let ξ : Row n := fun i => E i 2
  let w : Row n := fun i => movingGate (z i) (avg z)
  let m := avg w
  let r : Row n := fun i => w i - m
  let π := √(ip r r)
  let q : Row n := fun i => r i / π
  let Y : Row n := fun i => signPow γ (m * z i + π * a i)
  let β := √(ip Y Y)
  let F := initCol E
  let G := GenX.resGen P.mat P.tr P.input 2 F
  let c := cls P.mat P.tr
  have hx : P.input 0 (fun _ : Fin n => (Fin.elim0 : Row 0)) = fun _ => 1 := by rfl
  have h₀₁ : c 0 = c 1 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₀₁' : c 0 ≠ oppClass P.mat P.tr 1 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₀₂ : c 0 = oppClass P.mat P.tr 2 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₁₂ : c 1 = oppClass P.mat P.tr 2 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₀₂' : c 0 ≠ c 2 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₁₂' : c 1 ≠ c 2 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have hEmp (H : Fin n → Row 1) : P.emp H 0 = avg (fun i => H i 0) := by
    have hcount : 0 < count 1 P.stage 1 := by
      change 0 < count 1 (fun _ => 1) 1
      decide
    rw [emp_eq_of_lt P H hcount]
    rfl
  have hGate : P.input 1 (fun i _ => z i) = w := by
    funext i
    change movingGate (z i) (P.emp (fun i _ => z i) 0) = w i
    rw [hEmp]
  have hpair := (replay_two_same P.mat P.tr P.input hn.ne' h₀₁ h₀₁' hx F).1
  change (let w := P.input 1 (fun i _ => z i)
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    GenX.colOf G 1 = m • z + π • a) at hpair
  rw [hGate] at hpair
  have hY : P.input 2 G = Y := by
    funext i
    change signPow γ (G i 1) = Y i
    have h := congrFun hpair i
    change G i 1 = m * z i + π * a i at h
    rw [h]
  have h := replay_three_flip P.mat P.tr P.input hn.ne' h₀₁ h₀₁' h₀₂ h₁₂ h₀₂' h₁₂' hx E
  dsimp only at h
  change (let w := P.input 1 (fun i _ => z i)
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    let q : Row n := fun i => r i / π
    let Y := P.input 2 G
    let β := √(ip Y Y)
    0 < π → 0 < β → GenX.colOf (GenX.resGen P.mat P.tr P.input 3 E) 2 =
      fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)) at h
  rw [hGate, hY] at h
  exact h

/-- A bounded ramp with many saturated rows has its centered energy between a plateau
lower bound and its mean. -/
private lemma plateau_variance {n : ℕ} (w : Row n)
    (hw : ∀ i, 0 ≤ w i ∧ w i ≤ 1) (hm : avg w ≤ 1 / 2) :
    let r : Row n := fun i => w i - avg w
    (avg fun i => if w i = 1 then (1 : ℝ) else 0) / 4 ≤ ip r r ∧ ip r r ≤ avg w := by
  dsimp only
  constructor
  · rw [div_eq_mul_inv, mul_comm, ← avg_mul_const]
    apply avg_le_avg
    intro i
    change 4⁻¹ * (if w i = 1 then (1 : ℝ) else 0) ≤ (w i - avg w) * (w i - avg w)
    split_ifs with hi
    · rw [hi]
      nlinarith [sq_nonneg (1/2 - avg w), show 0 ≤ 1/2 - avg w from sub_nonneg.mpr hm]
    · simp [mul_self_nonneg]
  · by_cases hn : n = 0
    · subst n
      simp [ip, avg]
    have he : ip (fun i => w i - avg w) (fun i => w i - avg w) =
        avg (fun i => w i * w i) - (avg w)^2 := by
      have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
      unfold ip avg
      let S := ∑ i, w i
      change (∑ i, (w i - S / n) * (w i - S / n)) / n = (∑ i, w i * w i) / n - (S / n)^2
      simp_rw [show ∀ i, (w i - S / n) * (w i - S / n) =
        w i * w i + (-(2 * (S / n)) * w i + (S / n)^2) by intro i; ring]
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      change (_ + (-(2 * (S / n)) * S + ↑n * (S / n)^2)) / n = _
      field_simp
      ring
    rw [he]
    exact (sub_le_self _ (sq_nonneg _)).trans (avg_le_avg fun i => by
      simpa only [one_mul] using mul_le_mul_of_nonneg_right (hw i).2 (hw i).1)

/-- A uniform coordinate bound also bounds the normalized square norm. -/
private lemma sqrt_ip_le {n : ℕ} {T : ℝ} (hT : 0 ≤ T) (v : Row n)
    (hv : ∀ i, |v i| ≤ T) : √(ip v v) ≤ T := by
  rw [Real.sqrt_le_iff]
  refine ⟨hT, ?_⟩
  change (avg fun i => v i * v i) ≤ T ^ 2
  calc
    _ ≤ avg (fun _ : Fin n => T^2) := avg_le_avg fun i => by
      have h := pow_le_pow_left₀ (abs_nonneg (v i)) (hv i) 2
      rwa [sq_abs, pow_two] at h
    _ = T^2 * avg (fun _ : Fin n => (1 : ℝ)) := by rw [← avg_mul_const]; simp
    _ ≤ _ := (mul_le_mul_of_nonneg_left avg_one_le_one (sq_nonneg T)).trans_eq (mul_one _)

private lemma abs_ip_le {n : ℕ} (v w : Row n) {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hv : ∀ i, |v i| ≤ A) (hw : ∀ i, |w i| ≤ B) : |ip v w| ≤ A * B := by
  unfold ip
  rw [abs_div, abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  apply (div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg n)).trans
  change avg (fun i => |v i * w i|) ≤ _
  calc
    _ ≤ avg (fun _ : Fin n => A * B) := avg_le_avg fun i => by
      rw [abs_mul]
      exact mul_le_mul (hv i) (hw i) (abs_nonneg _) hA
    _ = A * B * avg (fun _ : Fin n => (1 : ℝ)) := by rw [← avg_mul_const]; simp
    _ ≤ _ := (mul_le_mul_of_nonneg_left avg_one_le_one (mul_nonneg hA hB)).trans_eq (mul_one _)

/-- Explicit good-event estimate for the moving-threshold spike. The constants are
kept separate from the polynomial asymptotic comparisons. -/
private lemma spike_good_lower {n : ℕ} (hn : 0 < n) {p γ T b : ℝ}
    (hp : 0 < p) (hγ : 0 < γ) (hγ' : γ < 1) (hT : 0 ≤ T) (hb : 0 < b)
    (z a ξ w : Row n) (hw : ∀ i, 0 ≤ w i ∧ w i ≤ 1)
    (hz : ∀ i, |z i| ≤ T) (ha : ∀ i, |a i| ≤ T) (hξ : ∀ i, |ξ i| ≤ T)
    (hocc : 4 * b ≤ avg (fun i => if 1 ≤ |a i| then (1 : ℝ) else 0))
    (hm : avg w ≤ 1/2) :
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    let η := m / π
    let Y : Row n := fun i => signPow γ (m * z i + π * a i)
    let β := √(ip Y Y)
    let q : Row n := fun i => r i / π
    let G : Row n := fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)
    0 < π → η ≤ 1 → 2 * η ^ γ * T ^ (γ + 1) ≤ b →
    (2 * T) ^ γ * (T * (2 * η)) ≤ b → 3 * ((2 * T) ^ γ * T) * π ≤ b / 2 →
    0 < β ∧
    (avg fun i => if w i = 1 then (1 : ℝ) else 0) * ((b / 2) * π ^ (γ - 1)) ^ p ≤
      avg (fun i => |G i| ^ p) := by
  dsimp only
  let m := avg w
  let r : Row n := fun i => w i - m
  let π := √(ip r r)
  let η := m / π
  let Y : Row n := fun i => signPow γ (m * z i + π * a i)
  let β := √(ip Y Y)
  let q : Row n := fun i => r i / π
  let G : Row n := fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)
  change 0 < π → η ≤ 1 → _ → _ → _ → 0 < β ∧ _ ≤ avg (fun i => |G i| ^ p)
  intro hπ hη hpair hproj herror
  have hη₀ : 0 ≤ η := div_nonneg (avg_nonneg fun i => (hw i).1) hπ.le
  have hπp := Real.rpow_pos_of_pos hπ γ
  have hY (i : Fin n) : Y i = π ^ γ * signPow γ (a i + η * z i) := by
    unfold Y
    rw [show m*z i + π*a i = π * (a i + η*z i) by dsimp [η]; field_simp [hπ.ne']; ring,
      signPow_mul_pos γ hπ]
  have hco : 3 * b * π ^ γ ≤ ip a Y := by
    have hp₁ := signed_pairing_lower hn hγ hγ' hη₀ hT a z ha hz
    rw [show ip a Y = π ^ γ * ip a (fun i => signPow γ (a i + η * z i)) by
      change avg (fun i => a i * Y i) = π ^ γ * avg _
      simp_rw [hY, mul_left_comm (a _), avg_mul_const]]
    rw [mul_comm (3 * b)]
    apply mul_le_mul_of_nonneg_left _ hπp.le
    linarith only [hp₁, hocc, hpair]
  have hcap (i : Fin n) : |Y i| ≤ π ^ γ * (2 * T) ^ γ := by
    have hnorm : |a i + η * z i| ≤ 2 * T := by
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_of_nonneg hη₀]
      have hηz : η * |z i| ≤ T := (mul_le_mul_of_nonneg_right hη (abs_nonneg _)).trans (by simpa using hz i)
      linarith only [ha i, hηz]
    rw [hY, abs_mul, abs_of_pos hπp]
    apply mul_le_mul_of_nonneg_left _ hπp.le
    unfold signPow
    rw [abs_mul, abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
    have hsign : |Real.sign (a i + η * z i)| ≤ 1 := by
      rcases lt_trichotomy (a i + η * z i) 0 with h | h | h <;> simp [Real.sign_of_neg, Real.sign_of_pos, h]
    exact (mul_le_mul_of_nonneg_right hsign (Real.rpow_nonneg (abs_nonneg _) _)).trans
      (by simpa only [one_mul] using Real.rpow_le_rpow (abs_nonneg _) hnorm hγ.le)
  have hC : 0 ≤ π ^ γ * (2*T)^γ := by positivity
  have hβ₁ : β ≤ π ^ γ * (2*T)^γ := sqrt_ip_le hC Y hcap
  have hβ₀ : 0 < β := by
    have hNZ : Y ≠ 0 := by
      intro h
      rw [h, ip_zero_right] at hco
      exact (not_le.mpr (mul_pos (by positivity) hπp)) hco
    exact Real.sqrt_pos_of_pos (lt_of_le_of_ne (ip_self_nonneg Y) (fun h => hNZ (eq_zero_of_ip_self Y h.symm)))
  have hb₁ : |ip z Y| ≤ T * (π ^ γ * (2*T)^γ) := abs_ip_le z Y hT hC hz hcap
  have hd : 2*b*π^γ ≤ ip a Y - β * (T * (2 * avg w / π)) := by
    have hfac : 2 * avg w / π = 2 * η := by dsimp [η, m]; ring
    rw [hfac]
    have h₁ := mul_le_mul_of_nonneg_right hβ₁ (show 0 ≤ T * (2 * η) by positivity)
    have h₂ := mul_le_mul_of_nonneg_left hproj hπp.le
    linarith only [h₁.trans (by convert h₂ using 1 <;> ring), hco]
  have hpoint (i : Fin n) (hi : w i = 1) : (b/2) * π ^ (γ-1) ≤ |G i| := by
    refine le_trans ?_ (active_spike_coordinate w ξ hn (fun j => (hw j).1) hπ hT hξ hm
      hβ₀.le (by positivity : 0 ≤ 2*b*π^γ) hd i hi)
    have hE : |ip z Y| + β * (2*T) ≤ π ^ γ * (3 * ((2 * T) ^ γ * T)) := by
      have h := add_le_add hb₁ (mul_le_mul_of_nonneg_right hβ₁ (show 0 ≤ 2*T by positivity))
      convert h using 1 <;> ring
    rw [Real.rpow_sub hπ, Real.rpow_one]
    apply (le_sub_iff_add_le).2
    refine (add_le_add_right hE _).trans ?_
    have h := mul_le_mul_of_nonneg_left herror (show 0 ≤ π ^ γ / π by positivity)
    apply (le_of_sub_nonpos ?_)
    convert sub_nonpos.mpr h using 1 <;> field_simp [hπ.ne'] <;> ring
  refine ⟨hβ₀, ?_⟩
  rw [mul_comm, ← avg_mul_const]
  apply avg_le_avg
  intro i
  split_ifs with hi
  · rw [mul_one]
    exact Real.rpow_le_rpow (by positivity) (hpoint i hi) hp.le
  · rw [mul_zero]
    exact Real.rpow_nonneg (abs_nonneg _) _

private lemma eventually_mul_rpow_le {C B e : ℝ} (hB : 0 < B) (he : e < 0) :
    ∀ᶠ n : ℕ in atTop, C * (n : ℝ) ^ e ≤ B := by
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have ht := (tendsto_rpow_neg_atTop (neg_pos.mpr he)).comp hcast
  have h : Tendsto (fun n : ℕ => C * (n : ℝ) ^ e) atTop (𝓝 0) := by
    simpa only [Function.comp_def, neg_neg, mul_zero] using ht.const_mul C
  exact h.eventually (Iic_mem_nhds hB)

/-- On simultaneous width-uniform counting and maximum events, the moment
exceeds any fixed threshold. -/
private lemma spike_growth_on_good {p γ b : ℝ} (hp : 2 < p) (hγ : 0 < γ)
    (hγp : γ < (p - 2) / p) (hb : 0 < b) :
    ∃ δ > (0 : ℝ), δ < 1/4 ∧ ∀ B : ℝ, ∀ᶠ n : ℕ in atTop,
      ∀ (E : Fin n → Row 3),
        let z : Row n := fun i => E i 0
        let a : Row n := fun i => E i 1
        let ξ : Row n := fun i => E i 2
        let w : Row n := fun i => movingGate (z i) (avg z)
        let T := (n : ℝ)^δ
        avg w ≤ (n : ℝ)^(-1/2 + δ) →
        (n : ℝ)^(-1/2 - δ) ≤ (avg fun i => if w i = 1 then (1 : ℝ) else 0) →
        4*b ≤ (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) →
        (∀ i, |z i| ≤ T) → (∀ i, |a i| ≤ T) → (∀ i, |ξ i| ≤ T) →
        B < avg (fun i => |GenX.colOf (GenX.resGen (spikeProgram false γ).mat
            (spikeProgram false γ).tr (spikeProgram false γ).input 3 E) 2 i|^p) := by
  have hp₀ : 0 < p := by linarith
  have hpγ : p * γ < p - 2 := by linarith only [(lt_div_iff₀ hp₀).mp hγp]
  have hγ₁ : γ < 1 := by
    by_contra! h
    have h := mul_le_mul_of_nonneg_left h hp₀.le
    linarith
  let a₀ := p * (1 - γ) / 4 - 1/2
  let A := 1 + p * (1 - γ)
  have ha₀ : 0 < a₀ := by dsimp [a₀]; linarith
  have hA : 0 < A := by dsimp [A]; positivity
  let δ := min (1/32 : ℝ) (min (γ / (8 * (3*γ+1))) (a₀ / (2*A)))
  have hδ : 0 < δ := lt_min (by norm_num) (lt_min (by positivity) (by positivity))
  have hδ₀ : δ ≤ 1/32 := min_le_left _ _
  have hδ₁ : δ * (3*γ+1) ≤ γ/8 := by
    have h : δ ≤ γ / (8 * (3*γ+1)) :=
      (min_le_right _ _).trans (min_le_left _ _)
    apply (le_div_iff₀ (by positivity : 0 < 3 * γ + 1)).mp
    convert h using 1 <;> field_simp [show (3*γ+1 : ℝ) ≠ 0 by positivity] <;> ring
  have hδ₂ : δ * A ≤ a₀ / 2 := by
    have h : δ ≤ a₀ / (2*A) := (min_le_right _ _).trans (min_le_right _ _)
    apply (le_div_iff₀ hA).mp
    convert h using 1 <;> ring
  have hγdecay : 0 > (-1/4 + 2*δ)*γ + (γ+1)*δ := by nlinarith only [hδ₁, hγ]
  have hηdecay : 0 > -1/4+2*δ := by linarith
  have hprojdecay : 0 > (γ+1)*δ + (-1/4+2*δ) := by
    nlinarith only [hδ₀, hδ, hγ₁, mul_pos (sub_pos.mpr hγ₁) hδ]
  have herrdecay : 0 > (γ+1)*δ + (-1/4+δ) := by linarith
  let e := -1/2 - δ + p*((-1/4 + δ)*(γ-1))
  have he : 0 < e := by
    have heq : e = a₀ - δ * A := by dsimp [e, a₀, A]; ring
    linarith only [hδ₂, ha₀, heq]
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hevent := ((tendsto_rpow_atTop he).comp hcast).const_mul_atTop (Real.rpow_pos_of_pos (half_pos hb) p)
  refine ⟨δ, hδ, (by linarith), fun B => ?_⟩
  filter_upwards [eventually_ge_atTop (1 : ℕ),
    ((tendsto_rpow_atTop hδ).comp hcast).eventually_ge_atTop 4,
    eventually_mul_rpow_le (C := 1) (by norm_num : (0 : ℝ) < 1/2) (show -1/2 + δ < 0 by linarith),
    eventually_mul_rpow_le (C := 2) hb hγdecay,
    eventually_mul_rpow_le (C := 2 * (2 : ℝ)^γ) hb hprojdecay,
    eventually_mul_rpow_le (C := 3 * (2 : ℝ)^γ) (half_pos hb) herrdecay,
    hevent.eventually (eventually_gt_atTop B)] with n hn hfour hmean hpair hproj herr hB
  intro E
  dsimp only
  let z : Row n := fun i => E i 0
  let a : Row n := fun i => E i 1
  let ξ : Row n := fun i => E i 2
  let w : Row n := fun i => movingGate (z i) (avg z)
  let T := (n : ℝ)^δ
  let m := avg w
  let r : Row n := fun i => w i - m
  let π := √(ip r r)
  let η := m / π
  let Y : Row n := fun i => signPow γ (m*z i+π*a i)
  let β := √(ip Y Y)
  let q : Row n := fun i => r i / π
  let G : Row n := fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)
  change m ≤ _ → (n : ℝ)^(-1/2-δ) ≤ (avg fun i => if w i = 1 then (1 : ℝ) else 0) →
    4*b ≤ (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) →
    (∀ i, |z i| ≤ T) → (∀ i, |a i| ≤ T) → (∀ i, |ξ i| ≤ T) → _
  intro hm ha₀ hcount hz ha hξ
  have hn' : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  have hn₁ : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hm' : m ≤ 1/2 := hm.trans (by simpa using hmean)
  have hVar := plateau_variance w (fun i => movingGate_bounds _ _) hm'
  have hπlo : (n : ℝ)^(-1/4-δ) ≤ π := by
    have hT : 0 < T := Real.rpow_pos_of_pos hn' _
    have hv := (div_le_div_of_nonneg_right ha₀ (by norm_num : (0:ℝ) ≤ 4)).trans hVar.1
    apply (Real.le_sqrt (Real.rpow_nonneg hn'.le _) (ip_self_nonneg r)).2
    refine le_trans ?_ hv
    rw [← Real.rpow_mul_natCast hn'.le, show (-1/4-δ)*((2:ℕ):ℝ) = -1/2-δ-δ by push_cast; ring,
      Real.rpow_sub hn']
    exact div_le_div_of_nonneg_left (Real.rpow_nonneg hn'.le _) (by norm_num) hfour
  have hπ : 0 < π := (Real.rpow_pos_of_pos hn' _).trans_le hπlo
  have hπhi : π ≤ (n : ℝ)^(-1/4+δ) := by
    refine Real.sqrt_le_iff.2 ⟨Real.rpow_nonneg hn'.le _, hVar.2.trans (hm.trans ?_)⟩
    rw [← Real.rpow_mul_natCast hn'.le]
    apply Real.rpow_le_rpow_of_exponent_le hn₁
    push_cast
    linarith
  have hη₀ : 0 ≤ η := div_nonneg (avg_nonneg fun i => (movingGate_bounds _ _).1) hπ.le
  have hηpow : η ≤ (n : ℝ)^(-1/4+2*δ) := by
    calc
      _ ≤ (n : ℝ)^(-1/2+δ) / (n : ℝ)^(-1/4-δ) := div_le_div₀
        (Real.rpow_nonneg hn'.le _) hm (Real.rpow_pos_of_pos hn' _) hπlo
      _ = _ := by rw [← Real.rpow_sub hn']; congr 1 <;> ring
  have hη : η ≤ 1 := hηpow.trans (Real.rpow_le_one_of_one_le_of_nonpos hn₁ hηdecay.le)
  have hE₁ : 2 * η^γ * T^(γ+1) ≤ b := by
    refine le_trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hη₀ hηpow hγ.le) (by norm_num)) (by positivity)) ?_
    dsimp [T]
    rw [← Real.rpow_mul hn'.le, ← Real.rpow_mul hn'.le, mul_assoc, ← Real.rpow_add hn']
    simpa only [mul_comm δ (γ+1)] using hpair
  have hE₂ : (2*T)^γ * (T * (2*η)) ≤ b := by
    have ht : 0 ≤ T := Real.rpow_nonneg hn'.le _
    refine le_trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left hηpow (by norm_num)) ht) (by positivity)) ?_
    rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) ht]
    dsimp [T]
    rw [show ∀ x y z d : ℝ, (x*y)*(z*(2*d)) = (2*x)*(y*z*d) by intros; ring,
      ← Real.rpow_mul hn'.le, ← Real.rpow_add hn', ← Real.rpow_add hn']
    convert hproj using 1
    congr 1
    ring
  have hE₃ : 3 * ((2*T)^γ*T)*π ≤ b/2 := by
    refine le_trans (mul_le_mul_of_nonneg_left hπhi (by positivity)) ?_
    rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) (Real.rpow_nonneg hn'.le _)]
    dsimp [T]
    rw [show ∀ x y z d : ℝ, 3 * (x*y*z)*d = (3*x)*(y*z*d) by intros; ring,
      ← Real.rpow_mul hn'.le, ← Real.rpow_add hn', ← Real.rpow_add hn']
    convert herr using 1
    congr 1
    ring
  have hgood := spike_good_lower (show 0 < n by omega) hp₀ hγ hγ₁
    (Real.rpow_nonneg hn'.le _) hb z a ξ w (fun i => movingGate_bounds _ _)
    hz ha hξ hcount hm' hπ hη hE₁ hE₂ hE₃
  obtain ⟨hβ, hG⟩ := hgood
  rw [spike_replay_formula (show 0 < n by omega) γ E hπ (show 0 < β from hβ)]
  change B < avg (fun i => |G i|^p)
  refine lt_of_lt_of_le hB (le_trans ?_ hG)
  have hmul : (n : ℝ) ^ e * ((b/2)^p) =
      (n : ℝ)^(-1/2 - δ) * ((b/2) * (n : ℝ)^((-1/4+δ)*(γ-1)))^p := by
    rw [Real.mul_rpow (half_pos hb).le (Real.rpow_nonneg hn'.le _), ← Real.rpow_mul hn'.le]
    rw [show e = (-1/2-δ) + ((-1/4+δ)*(γ-1))*p by dsimp [e]; ring, Real.rpow_add hn']
    ring
  rw [Function.comp_apply, mul_comm, hmul]
  refine mul_le_mul ha₀ (Real.rpow_le_rpow (by positivity) ?_ hp₀.le) (by positivity)
    (avg_nonneg fun i => by split_ifs <;> norm_num)
  apply mul_le_mul_of_nonneg_left _ (half_pos hb).le
  rw [Real.rpow_mul hn'.le]
  exact Real.rpow_le_rpow_of_nonpos hπ hπhi (by linarith)

lemma spike_diverges {p γ : ℝ} (hp : 2 < p) (hγ : 0 < γ) (hγp : γ < (p - 2) / p) :
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
      (avg fun i => |(spikeProgram false γ).rows 3 n W i 2| ^ p) ≤ B} := by
  obtain ⟨b, hb, hCount⟩ := gaussian_positive_fraction
  obtain ⟨δ, hδ, hδ', hGood⟩ := spike_growth_on_good hp hγ hγp hb
  have hγ' : γ < 1 := hγp.trans (by
    apply (div_lt_iff₀ (show 0 < p by linarith)).2
    linarith)
  let P := spikeProgram false γ
  obtain ⟨hφ, hψ⟩ := spike_linear_hypotheses (γ := γ) hγ hγ'
  have hX : GenX.Meas P.input := input_measurable P ∅ (degree_program_mixed P hφ hψ)
  intro B
  let S (n : ℕ) : Set (Fin n → Row 3) :=
    {G | (avg fun i => |G i 2| ^ p) ≤ B}
  have hS (n : ℕ) : MeasurableSet (S n) := by
    apply measurableSet_le _ measurable_const
    unfold avg
    fun_prop
  let col {n : ℕ} (j : Fin 3) (E : Fin n → Row 3) : Row n := fun i => E i j
  let H (n : ℕ) : Set (Row n) := {z |
    (n : ℝ)^(-1/2+δ) < avg (fun i => movingGate (z i) (avg z)) ∨
    (avg fun i => if movingGate (z i) (avg z) = 1 then (1 : ℝ) else 0) < (n : ℝ)^(-1/2-δ)}
  let C (n : ℕ) : Set (Row n) := {a | (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) < 4*b}
  let M (n : ℕ) : Set (Row n) := {z | ∃ i, (n : ℝ)^δ < |z i|}
  have hMm (n : ℕ) : MeasurableSet (M n) := by
    have hU : M n = ⋃ i : Fin n, {z : Row n | (n : ℝ)^δ < |z i|} := by
      ext z
      simp [M]
    rw [hU]
    exact MeasurableSet.iUnion fun i => measurableSet_lt measurable_const (measurable_pi_apply i).abs
  have hCm (n : ℕ) : MeasurableSet (C n) := by
    apply measurableSet_lt _ measurable_const
    exact (Finset.measurable_sum _ fun i _ =>
      Measurable.ite (measurableSet_le measurable_const (measurable_pi_apply i).abs)
        measurable_const measurable_const).div_const _
  have hHm (n : ℕ) : MeasurableSet (H n) := by
    have hAvg : Measurable (avg (n := n)) := by unfold avg; fun_prop
    have hw (i : Fin n) : Measurable (fun z : Row n => movingGate (z i) (avg z)) :=
      movingGate_measurable.comp ((measurable_pi_apply i).prodMk hAvg)
    have hW : Measurable (fun z : Row n => avg (fun i => movingGate (z i) (avg z))) :=
      (Finset.measurable_sum _ fun i _ => hw i).div_const _
    have hSat (i : Fin n) : Measurable (fun z : Row n =>
        if movingGate (z i) (avg z) = 1 then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_eq_fun (hw i) measurable_const) measurable_const measurable_const
    have hCount : Measurable (fun z : Row n =>
        avg fun i => if movingGate (z i) (avg z) = 1 then (1 : ℝ) else 0) :=
      (Finset.measurable_sum _ fun i _ => hSat i).div_const _
    exact (measurableSet_lt measurable_const hW).union (measurableSet_lt hCount measurable_const)
  have hM := gaussian_max_power hδ
  have hPlateau := movingGate_plateau_band hδ hδ'
  have hUnion : Rate.ProbRate (fun n => (stdPi n) (H n) + (stdPi n) (C n) +
      (stdPi n) (M n) + (stdPi n) (M n) + (stdPi n) (M n)) :=
    Rate.rateIdeal_probRate.add (Rate.rateIdeal_probRate.add
      (Rate.rateIdeal_probRate.add (Rate.rateIdeal_probRate.add hPlateau hCount) hM) hM) hM
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hUnion (.of_forall fun _ => bot_le) ?_
  filter_upwards [hGood B] with n hn
  have hle (T : Set (Row n)) (hm : MeasurableSet T) (j : Fin 3) :
      Limits.weightLaw n 3 (col j ⁻¹' T) = stdPi n T :=
    (weightLaw_column n 3 j).measure_preimage hm.nullMeasurableSet
  have hLaw : matsLaw 2 n ((P.rows 3 n) ⁻¹' S n) =
      Limits.weightLaw n 3 ((GenX.resGen P.mat P.tr P.input 3) ⁻¹' S n) := by
    rw [← Measure.map_apply (ClipMom.measurable_gvarsT (mat := P.mat) (tr := P.tr) hX 3) (hS n),
      GenX.resampleGen_law P.mat P.tr P.input hX,
      Measure.map_apply (GenX.measurable_resGen P.mat P.tr P.input hX 3) (hS n)]
  change matsLaw 2 n ((P.rows 3 n) ⁻¹' S n) ≤ _
  rw [hLaw]
  let A₀ := col 0 ⁻¹' H n
  let A₁ := col 1 ⁻¹' C n
  let A₂ := col 0 ⁻¹' M n
  let A₃ := col 1 ⁻¹' M n
  let A₄ := col 2 ⁻¹' M n
  refine (measure_mono (t := A₀ ∪ A₁ ∪ A₂ ∪ A₃ ∪ A₄) ?_).trans ?_
  · intro E hbad
    by_contra! hc
    have h₀ : E ∉ A₀ := fun h => hc (Or.inl (Or.inl (Or.inl (Or.inl h))))
    have h₁ : E ∉ A₁ := fun h => hc (Or.inl (Or.inl (Or.inl (Or.inr h))))
    have h₂ : E ∉ A₂ := fun h => hc (Or.inl (Or.inl (Or.inr h)))
    have h₃ : E ∉ A₃ := fun h => hc (Or.inl (Or.inr h))
    have h₄ : E ∉ A₄ := fun h => hc (Or.inr h)
    have hzL := le_of_not_gt (fun h => h₀ (Or.inl h))
    have hzU := le_of_not_gt (fun h => h₀ (Or.inr h))
    have ha : 4*b ≤ (avg fun i => if 1 ≤ |col 1 E i| then (1 : ℝ) else 0) :=
      le_of_not_gt (show ¬ (avg fun i => if 1 ≤ |col 1 E i| then (1 : ℝ) else 0) < 4*b from h₁)
    have hz (i : Fin n) : |col 0 E i| ≤ (n : ℝ)^δ := le_of_not_gt (fun h => h₂ ⟨i, h⟩)
    have hA (i : Fin n) : |col 1 E i| ≤ (n : ℝ)^δ := le_of_not_gt (fun h => h₃ ⟨i, h⟩)
    have hξ (i : Fin n) : |col 2 E i| ≤ (n : ℝ)^δ := le_of_not_gt (fun h => h₄ ⟨i, h⟩)
    exact not_lt_of_ge hbad (hn E hzL hzU ha hz hA hξ)
  · refine (measure_union_le _ _).trans (add_le_add ?_ (by exact (hle (M n) (hMm n) 2).le))
    refine (measure_union_le _ _).trans (add_le_add ?_ (by exact (hle (M n) (hMm n) 1).le))
    refine (measure_union_le _ _).trans (add_le_add ?_ (by exact (hle (M n) (hMm n) 0).le))
    exact (measure_union_le _ _).trans (add_le_add (hle (H n) (hHm n) 0).le (hle (C n) (hCm n) 1).le)

end SpikeGrowth

private lemma spike_emp_same {n j : ℕ} (γ : ℝ) (G : Fin n → Row j) (l : ℕ) :
    (spikeProgram true γ).emp G l = (spikeProgram false γ).emp G l := by
  unfold Program.emp
  rw [Program.scalars, Program.scalars]
  change ((if l < count 1 (fun _ => 1) j then _ else 0) : ℝ) =
    (if l < count 1 (fun _ => 1) j then _ else 0)
  by_cases h : l < count 1 (fun _ => 1) j
  · rw [if_pos h, if_pos h]
    rfl
  · rw [if_neg h, if_neg h]

private lemma spike_prefix_compare (γ : ℝ) {n j : ℕ} (hj : j ≤ 3) (W W' : Draw 2 n)
    (hb : blk W (0 : Fin 2) = blk W' (0 : Fin 2)) :
    (spikeProgram true γ).rows j n W = (spikeProgram false γ).rows j n W' := by
  induction j with
  | zero => rfl
  | succ j ih =>
    have hj' : j < 3 := hj
    let P : Program 2 4 1 := spikeProgram true γ
    let Q : Program 2 3 1 := spikeProgram false γ
    have hrow : P.rows j n W = Q.rows j n W' := ih hj'.le
    have hmat : P.mat j = 0 := by simp [P, spikeProgram, hj'.ne]
    have hblock : blk W (P.mat j) = blk W' (Q.mat j) := by
      rw [hmat, show Q.mat j = 0 from hmat, hb]
    have hX : GenX.xin P.input (Q.rows j n W') j = GenX.xin Q.input (Q.rows j n W') j := by
      simp only [GenX.xin, dite_eq_left le_rfl]
      funext i
      change P.input j (Q.rows j n W') i = Q.input j (Q.rows j n W') i
      simp only [Program.input, ite_eq_left hj', ite_eq_left (show j < 4 by omega)]
      have he : (fun l : Fin (count 1 P.stage j) => P.emp (Q.rows j n W') l) =
          fun l : Fin (count 1 P.stage j) => Q.emp (Q.rows j n W') l := funext fun l => spike_emp_same γ _ l
      rw [he]
      rfl
    change GenX.gvarsT P.mat P.tr P.input n (j + 1) W =
      GenX.gvarsT Q.mat Q.tr Q.input n (j + 1) W'
    change GenX.gvarsT P.mat P.tr P.input n j W = GenX.gvarsT Q.mat Q.tr Q.input n j W' at hrow
    simp only [GenX.gvarsT, hrow, hblock]
    exact congrArg (fun x : Row n => fun i => Fin.snoc (α := fun _ => ℝ) (Q.rows j n W' i)
      ((if Q.tr j then Ops.linearT (1 / √(n : ℝ)) (blk W' (Q.mat j)) x
        else Ops.linear (1 / √(n : ℝ)) (blk W' (Q.mat j)) x) i)) hX

private lemma spike_prefix_join (γ : ℝ) {n j : ℕ} (hj : j ≤ 3)
    (a : Fin n → Row n) (b : Univ.Rest 2 n (1 : Fin 2) → ℝ) :
    (spikeProgram true γ).rows j n (Univ.join 1 a b) =
    (spikeProgram false γ).rows j n (Univ.join 1 0 b) := by
  apply spike_prefix_compare γ hj
  funext i l
  simp [blk, Univ.join]

private lemma spike_extra_join {n : ℕ} (a : Fin n → Row n)
    (b : Univ.Rest 2 n (1 : Fin 2) → ℝ) :
    (fun i => (spikeProgram true (1 / 4)).rows 4 n (Univ.join 1 a b) i 3) =
      Ops.linear (1 / √(n : ℝ)) a
        (fun i => ((spikeProgram false (1 / 4)).rows 3 n (Univ.join 1 0 b) i 2) ^ 2) := by
  let P : Program 2 4 1 := spikeProgram true (1 / 4)
  let Q : Program 2 3 1 := spikeProgram false (1 / 4)
  let W := Univ.join (1 : Fin 2) a b
  have hrow : P.rows 3 n W = Q.rows 3 n (Univ.join 1 0 b) := spike_prefix_join _ le_rfl a b
  change (fun i => GenX.gvarsT P.mat P.tr P.input n 4 W i (Fin.last 3)) = _
  rw [ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.input W]
  have hblock : blk W (1 : Fin 2) = a := by
    funext i j
    simp [W, Univ.join, blk]
  have hin : P.input 3 (P.rows 3 n W) =
      (fun i => ((spikeProgram false (1 / 4)).rows 3 n (Univ.join 1 0 b) i 2) ^ 2) := by
    rw [hrow]
    rfl
  change (ClipMom.act P.mat P.tr W 3 (P.input 3 (P.rows 3 n W))) = _
  rw [hin]
  change Ops.linear (1 / √(n : ℝ)) (blk W 1) _ = _
  rw [hblock]

private lemma spike_extra_expReadout :
    Conv Rate.ProbRate (fun n W => avg fun i =>
      Real.exp (-((spikeProgram true (1 / 4)).rows 4 n W i 3) ^ 2)) 0 := by
  let Q : Program 2 3 1 := spikeProgram false (1 / 4)
  let Ω (n : ℕ) := Univ.Rest 2 n (1 : Fin 2) → ℝ
  let μ (n : ℕ) := Univ.restLaw (gaussianReal 0 1) 2 n 1
  let x (n : ℕ) (b : Ω n) : Row n := fun i => (Q.rows 3 n (Univ.join 1 0 b) i 2) ^ 2
  let S (n : ℕ) := Univ.splitEquiv (n := n) (1 : Fin 2)
  have hsplit (n : ℕ) : MeasurePreserving (S n) (matsLaw 2 n) ((Limits.weightLaw n n).prod (μ n)) :=
    Univ.measurePreserving_split (n := n) (gaussianReal 0 1) (1 : Fin 2)
  have hX := input_measurable Q ∅ (degree_program_mixed Q
    (spike_linear_hypotheses (γ := 1 / 4) (by norm_num) (by norm_num)).1
    (spike_linear_hypotheses (γ := 1 / 4) (by norm_num) (by norm_num)).2)
  have hjoin (n : ℕ) : Measurable (fun b : Ω n => Univ.join 1 (0 : Fin n → Row n) b) := by
    have hp : Measurable (fun b : Ω n => ((0 : Fin n → Row n), b)) :=
      measurable_const.prodMk measurable_id
    have hm := (S n).symm.measurable.comp hp
    change Measurable (fun b => (S n).symm ((0 : Fin n → Row n), b)) at hm
    simpa only [S, Univ.splitEquiv_symm_apply] using hm
  have hx (n : ℕ) : Measurable (x n) := by
    apply measurable_pi_iff.2
    intro i
    exact (((measurable_pi_apply (2 : Fin 3)).comp ((measurable_pi_apply i).comp
      (ClipMom.measurable_gvarsT (mat := Q.mat) (tr := Q.tr) hX 3))).comp (hjoin n)).pow_const _
  have hdiv (B : ℝ) : Rate.ProbRate fun n => μ n {b | Stab.ms (x n b) ≤ B} := by
    have htail := spike_diverges (p := 4) (γ := 1 / 4) (by norm_num) (by norm_num) (by norm_num) B
    have hprob (n : ℕ) : μ n {b | Stab.ms (x n b) ≤ B} =
        matsLaw 2 n {W | (avg fun i => |Q.rows 3 n W i 2| ^ (4 : ℝ)) ≤ B} := by
      let A : Set (Ω n) := {b | Stab.ms (x n b) ≤ B}
      have hm : MeasurableSet A := by
        apply measurableSet_le _ measurable_const
        unfold Stab.ms
        fun_prop
      have hmp := (measurePreserving_snd (μ := Limits.weightLaw n n) (ν := μ n)).comp (hsplit n)
      rw [← hmp.map_eq, Measure.map_apply hmp.measurable hm]
      congr 1
      ext W
      have hjoinW : Univ.join 1 (S n W).1 (S n W).2 = W := by
        rw [← Univ.splitEquiv_symm_apply]
        exact (S n).symm_apply_apply W
      have hp := spike_prefix_join (1 / 4) (by decide : 3 ≤ 3) (S n W).1 (S n W).2
      have hqp : (spikeProgram false (1 / 4)).rows 3 n W = Q.rows 3 n (Univ.join 1 0 (S n W).2) := by
        rw [hjoinW] at hp
        exact (spike_prefix_compare (1 / 4) (by decide : 3 ≤ 3) W W rfl).symm.trans hp
      change Stab.ms (x n (S n W).2) ≤ B ↔ (avg fun i => |Q.rows 3 n W i 2| ^ (4 : ℝ)) ≤ B
      have hpow (z : ℝ) : |z| ^ (4 : ℝ) = (z ^ 2) ^ 2 := by
        rw [show (4 : ℝ) = ((2 * 2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast,
          (even_two_mul 2).pow_abs, pow_mul]
      simp only [x, Stab.ms, avg, ← hqp, hpow, Q]
    simpa only [hprob] using htail
  have hc := fresh_expReadout_cv μ x hx hdiv
  have hp (n : ℕ) : MeasurePreserving (fun W => ((S n W).2, (S n W).1)) (matsLaw 2 n)
      ((μ n).prod (Limits.weightLaw n n)) := Measure.measurePreserving_swap.comp (hsplit n)
  apply Rate.CvI.congr _ (hc.transport Rate.rateIdeal_probRate (fun n => (hp n).measurable) (fun n => (hp n).map_eq))
  intro n W
  have he : Univ.join 1 (S n W).1 (S n W).2 = W := by
    rw [← Univ.splitEquiv_symm_apply]
    exact (S n).symm_apply_apply W
  have h := spike_extra_join (S n W).1 (S n W).2
  rw [he] at h
  exact (congrArg expReadout h).symm

set_option maxHeartbeats 800000 in
lemma extra_bounded_test_fails :
    Conv Rate.ProbRate (fun n W => avg fun i =>
      Real.exp (-((spikeProgram true (1 / 4)).rows 4 n W i 3) ^ 2)) 0 ∧
    (∫ u, Real.exp (-(u 3) ^ 2) ∂(spikeProgram true (1 / 4)).law 4) = 1 := by
  constructor
  · exact spike_extra_expReadout
  · let P : Program 2 4 1 := spikeProgram true (1 / 4)
    have hs : P.star 1 0 = 0 := spike_star_one true (1 / 4)
    have hpoly (k : ℕ) : Measurable (P.frozen 4 k) ∧ Measurable.PolyBounded (P.frozen 4 k) := by
      by_cases hk : k < 4
      · rw [P.frozen_gate_eq 4 k hk]
        interval_cases k
        · change Measurable (fun _ : Row 0 => 1) ∧ Measurable.PolyBounded (fun _ : Row 0 => 1)
          exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
        · have hz : (fun u => P.φ 1 (u, fun l => P.star 1 l)) = fun _ => 0 := by
            funext u
            change movingGate (eg u 0) (P.star 1 0) = 0
            simp [movingGate, hs]
          rw [hz]
          exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
        · have h := signed_rpow_hcont 1 (by norm_num : (0 : ℝ) < 1 / 4) (by norm_num)
            (0 : Measure (Row 2)) (fun l : Fin (count 1 P.stage 2) => P.star 2 l)
          obtain ⟨hm, ⟨ρ, hρ, A, hA, h⟩, _⟩ := h
          let θ : Row (count 1 P.stage 2) := fun l => P.star 2 l
          have hθ : Measurable (fun u : Row 2 => (u, θ)) :=
            measurable_id.prodMk measurable_const
          exact ⟨hm.comp hθ, A, 1,
            fun u => h u (fun l : Fin (count 1 P.stage 2) => P.star 2 l) (by simpa using hρ.le)⟩
        · change Measurable (fun u : Row 3 => (eg u 2) ^ 2) ∧
            Measurable.PolyBounded (fun u : Row 3 => (eg u 2) ^ 2)
          refine ⟨(Measurable.measurable_eg _ _).pow_const _, 1, 2, fun u => ?_⟩
          change |eg u 2 ^ 2| ≤ 1 * (1 + ‖u‖) ^ 2
          rw [one_mul, abs_of_nonneg (sq_nonneg _), ← sq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) ((abs_eg_le_norm u 2).trans (le_add_of_nonneg_left zero_le_one)) _
      · rw [P.frozen_gate_outside 4 k (Nat.le_of_not_lt hk)]
        exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
    let X : GenX.InMap := Measurable.rowX 1 (P.frozen 4)
    have hx (k n : ℕ) (W : Draw 2 n) (i : Fin n) :
        X k (P.frozenRows k n W) i = P.frozen 4 k (P.frozenRows k n W i) := by
      simp [X, Measurable.rowX]
    have hlast (k n : ℕ) (W : Draw 2 n) (h : X k (P.frozenRows k n W) = 0) :
        (fun i => P.frozenRows (k + 1) n W i (Fin.last k)) = 0 := by
      change (fun i => GenX.gvarsT P.mat P.tr X n (k+1) W i (Fin.last k)) = 0
      rw [ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) X, h]
      funext i
      cases ht : P.tr k <;> simp [ClipMom.act, ht, Ops.linear_apply, Ops.linearT_apply]
    have h₁ (n : ℕ) (W : Draw 2 n) : (fun i => P.frozenRows 2 n W i 1) = 0 := by
      apply hlast 1 n W
      funext i
      rw [hx, P.frozen_gate_eq 4 1 (by decide)]
      change movingGate (eg (P.frozenRows 1 n W i) 0) (P.star 1 0) = 0
      simp [movingGate, hs]
    have h₂ (n : ℕ) (W : Draw 2 n) : (fun i => P.frozenRows 3 n W i 2) = 0 := by
      apply hlast 2 n W
      funext i
      rw [hx, P.frozen_gate_eq 4 2 (by decide)]
      have hi := congrFun (h₁ n W) i
      change P.frozenRows 2 n W i 1 = 0 at hi
      change Real.sign (eg (P.frozenRows 2 n W i) 1) * |eg (P.frozenRows 2 n W i) 1| ^ (1 / 4 : ℝ) = 0
      rw [show eg (P.frozenRows 2 n W i) 1 = 0 from hi]
      simp
    have h₃ (n : ℕ) (W : Draw 2 n) : (fun i => P.frozenRows 4 n W i 3) = 0 := by
      apply hlast 3 n W
      funext i
      rw [hx, P.frozen_gate_eq 4 3 (by decide)]
      have hi := congrFun (h₂ n W) i
      change P.frozenRows 3 n W i 2 = 0 at hi
      change (eg (P.frozenRows 3 n W i) 2) ^ 2 = 0
      rw [show eg (P.frozenRows 3 n W i) 2 = 0 from hi]
      simp
    let f (u : Row 4) := Real.exp (-(u 3) ^ 2)
    have hf : Measurable f := by
      unfold f
      fun_prop
    have hfp : Measurable.PolyBounded f := by
      refine ⟨1, 0, fun u => ?_⟩
      simp only [f, pow_zero, mul_one, abs_of_pos (Real.exp_pos _)]
      exact Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sq_nonneg _))
    have hAvg := (frozen_stats P le_rfl hpoly).average f hf hfp
    have hOne {n : ℕ} (hn : 1 ≤ n) (W : Draw 2 n) : avg (fun i => f (P.frozenRows 4 n W i)) = 1 := by
      have hz (i : Fin n) : P.frozenRows 4 n W i 3 = 0 := congrFun (h₃ n W) i
      have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
      simp [f, hz, avg, nsmul_eq_mul, div_self hn']
    apply Measurable.eq_of_invSqRate (matsLaw 2) (fun n W => avg (fun i => f (P.frozenRows 4 n W i)))
    · exact fun ε hε => (hAvg ε hε).invSqRate
    · intro ε hε
      exact (Rate.FastRate.mono (fun n hn => by simp [hOne hn, not_le_of_gt hε]) Rate.FastRate.zero).invSqRate

end TensorEngine.Programs.RankFree
