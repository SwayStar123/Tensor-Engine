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

def movingThreshold (m : ℝ) : ℝ := √(Real.log (Real.exp 1 + 1 / m ^ 2))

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

/-- A threshold moving to infinity as the feedback mean approaches zero. -/
def movingGate (u m : ℝ) : ℝ :=
  if m = 0 then 0 else Real.smoothTransition (u - movingThreshold m)

/-- Moving-gate program with an optional fourth multiplication by an independent matrix. -/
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
  have hb (r : ℝ) (u : Row k) : 0 ≤ D r u ∧ D r u ≤ 1 := by
    unfold D
    split_ifs <;> norm_num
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

lemma abs_signed_rpow_sub_le {γ : ℝ} (hγ : 0 < γ) (hγ' : γ ≤ 1) (a b : ℝ) :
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
    have hh := Real.rpow_add_le_add_rpow (sub_nonneg.mpr hxy) hy hγ.le hγ'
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

lemma signed_rpow_hcont {k l : ℕ} (j : ℕ) {γ : ℝ} (hγ : 0 < γ) (hγ' : γ ≤ 1)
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
    have ha : |Real.sign (eg u j)| ≤ 1 := by
      unfold Real.sign
      split_ifs <;> norm_num
    refine (mul_le_of_le_one_left (Real.rpow_nonneg (abs_nonneg _) _) ha).trans ?_
    by_cases h : |eg u j| ≤ 1
    · exact (Real.rpow_le_rpow (abs_nonneg _) h hγ.le).trans (by simp [norm_nonneg])
    · exact ((Real.rpow_le_rpow_of_exponent_le (le_of_not_ge h) hγ').trans_eq (Real.rpow_one _)).trans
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

lemma spike_star_one (extra : Bool) (γ : ℝ) : (spikeProgram extra γ).star 1 0 = 0 := by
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

lemma spike_prefix_hypotheses (extra : Bool) {γ : ℝ} (hγ : 0 < γ) (hγ' : γ ≤ 1) :
    let P := spikeProgram extra γ
    (∀ k < 3, HCont 1 (P.φ k) (P.law k) (fun l => P.star k l)) ∧ P.scalarCont (fun _ => 2) := by
  dsimp only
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
  haveI : IsProbabilityMeasure (P.law 1) := Measurable.isProbabilityMeasure_limLaw hm 1
  have hs0 : P.star 1 0 = 0 := spike_star_one extra γ
  have hθ : eg (fun l : Fin (count 1 P.stage 1) => P.star 1 l) 0 = 0 := hs0
  constructor
  · intro k hk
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
          simpa only [pow_zero, mul_one, abs_of_nonneg (movingGate_bounds _ _).1] using
            (movingGate_bounds (eg u 0) (eg a 0)).2⟩,
          movingGate_oscillation 0 0 hθ⟩
      exact hG.mono_degree (by decide)
    · exact signed_rpow_hcont 1 hγ hγ' _ _
  · intro l hl
    have he : l = 0 := by omega
    subst l
    have hp : Measurable.PolyMoments (P.law 1) :=
      Measurable.polyMoments_limLaw hm (fun a => by
        by_cases ha : a = 0
        · subst a
          rw [hφ0]
          exact Measurable.PolyBounded.const _
        · rw [P.frozen_gate_outside 1 a (by omega)]
          exact Measurable.PolyBounded.const _) 1
    change HCont 2 (fun w : Row 1 × Row 0 => eg w.1 0) (P.law 1) (fun l => P.star 1 l)
    have hlp : LocalPL 1 (fun w : Row 1 × Row 0 => eg w.1 0) (fun l => P.star 1 l) := by
      simpa only [Bool.false_eq_true, ite_false, zero_add] using
        localPL_add_eg (k := 1) (p := 1) 0 0 (fun l : Fin 0 => P.star 1 l) false
    exact local_pl_hcont hp hlp

lemma spike_linear_hypotheses {γ : ℝ} (hγ : 0 < γ) (hγ' : γ ≤ 1) :
    (spikeProgram false γ).gateCont (fun _ => 1) ∧ (spikeProgram false γ).scalarCont (fun _ => 2) :=
  spike_prefix_hypotheses false hγ hγ'

end TensorEngine.Programs.RankFree
