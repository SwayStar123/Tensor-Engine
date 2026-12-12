import TensorEngine.Proofs.VardimRate.BorelTails.FullSchedules

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Either stretched scale dominates every inverse power above unit width. -/
lemma scale_inverse_power (H : TailScale) (hH : H.Valid) (a : ℝ) (ha : 0 < a)
    (s : ℕ) (hs : 0 < (s : ℝ)) :
    ∃ K ≥ (0 : ℝ), ∀ x ≥ (1 : ℝ), Real.exp (-(a * H.eval x)) ≤ K / x^s := by
  have hlog := H.eventually_log hH s a hs ha
  obtain ⟨N, hN⟩ := eventually_atTop.1 hlog
  let K := (max 1 N)^s
  have hK : 1 ≤ K := one_le_pow₀ (le_max_left _ _)
  refine ⟨K, zero_le_one.trans hK, fun x hx₁ => ?_⟩
  have hx := zero_lt_one.trans_le hx₁
  apply (le_div_iff₀ (pow_pos hx s)).2
  by_cases h : N ≤ x
  · refine le_trans ?_ hK
    rw [Real.exp_neg, inv_mul_le_iff₀ (Real.exp_pos _), mul_one]
    rw [← Real.log_le_log_iff (pow_pos hx _) (Real.exp_pos _), Real.log_pow, Real.log_exp]
    exact hN x h
  · have hp : 0 ≤ H.eval x := by
      cases H with
      | power β => exact Real.rpow_nonneg hx.le _
      | logarithmic γ => exact Real.rpow_nonneg (Real.log_nonneg (by linarith)) _
    exact (mul_le_of_le_one_left (pow_pos hx _).le
      (Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg ha.le hp)))).trans
        (pow_le_pow_left₀ hx.le ((le_of_not_ge h).trans (le_max_right _ _)) s)

/-- Once-per-profile BC on the box, without any independence assumptions. -/
lemma distinct_profiles_of_upper (P : Observable C) (R : ℝ)
    (H : TailScale) (hH : H.Valid) (z : (C → ℕ) → ℝ)
    (hU : ∀ ε > (0 : ℝ), Upper P (box R) z H.eval ε)
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : (C → ℕ) → Ω → ℝ)
    (hX : ∀ n ∈ box R, Measurable (X n))
    (hlaw : ∀ n ∈ box R, μ.map (X n) = (law P.spec n).map (average P n))
    (hm : ∀ n ∈ box R, Measurable (average P n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => X n ω - z n)
      (profileAtTop C ⊓ 𝓟 (box R)) (𝓝 0) := by
  by_cases hR : 1 ≤ R
  case neg =>
    have he : box (C := C) R = ∅ := Set.eq_empty_of_forall_notMem fun n hn =>
      hR (show Balanced n R (minDim n) from hn).R_one_le
    simp [he]
  let s := Fintype.card C + 1
  have hs := balanced_profile_sum (C := C) R hR s (Nat.lt_succ_self _)
  have hu := ae_uniform_of_profile_tails hs μ (fun n ω => |X n.val ω - z n.val|) (by
    intro ε hε
    obtain ⟨K, hK, a, ha, ht⟩ := hU ε hε
    obtain ⟨A, hA, hpow⟩ := scale_inverse_power H hH a ha s (Nat.cast_pos.2 (Nat.succ_pos _))
    refine ⟨ENNReal.ofReal (K*A), ENNReal.ofReal_ne_top, fun n => ?_⟩
    have hle (n : box (C := C) R) :
        μ {ω | ε ≤ |X n.val ω - z n.val|} ≤
          ENNReal.ofReal (K * Real.exp (-(a * H.eval (minDim n.val)))) := by
      have hB : MeasurableSet {y : ℝ | ε ≤ |y - z n.val|} :=
        measurableSet_le measurable_const ((measurable_id.sub_const _).abs)
      calc
        μ {ω | ε ≤ |X n.val ω - z n.val|} =
            μ.map (X n.val) {y | ε ≤ |y - z n.val|} :=
          (Measure.map_apply (hX n.val n.property) hB).symm
        _ = (law P.spec n.val).map (average P n.val) {y | ε ≤ |y - z n.val|} :=
          congrArg (fun ν : Measure ℝ => ν {y | ε ≤ |y - z n.val|}) (hlaw n.val n.property)
        _ = tail P n.val (z n.val) ε := Measure.map_apply (hm n.val n.property) hB
        _ ≤ _ := ht n.val n.property
    refine (hle n).trans ((ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left
      (hpow _ n.property.one_le) hK.le)).trans_eq ?_)
    rw [← mul_div_assoc, div_eq_mul_inv, ENNReal.ofReal_mul (mul_nonneg hK.le hA),
      ENNReal.ofReal_inv_of_pos (pow_pos (zero_lt_one.trans_le n.property.one_le) _),
      ENNReal.ofReal_pow (Nat.cast_nonneg _), ENNReal.ofReal_natCast, ENNReal.inv_pow])
  filter_upwards [hu] with ω hω
  apply Metric.tendsto_nhds.2
  intro ε hε
  obtain ⟨N,hN⟩ := hω ε hε
  rw [eventually_inf_principal]
  filter_upwards [(tendsto_comap : Tendsto minDim (profileAtTop C) atTop).eventually_ge_atTop N]
    with n hn hnR
  simpa only [Real.dist_eq, sub_zero] using hN ⟨n,hnR⟩ hn

/-- No occurrence summability condition is needed when each repeated profile reuses its one draw. -/
lemma distinct_ratio_of_upper (P : Observable C)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r)
    (H : TailScale) (hH : H.Valid) (z : (C → ℕ) → ℝ)
    (hU : ∀ R ≥ (1 : ℝ), ∀ ε > (0 : ℝ), Upper P (box R) z H.eval ε)
    (hz : Tendsto (fun m => z (n m)) atTop (𝓝 (center P r)))
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (X : (C → ℕ) → Ω → ℝ)
    (hm : ∀ n, Measurable (average P n)) (hX : ∀ n, Measurable (X n))
    (hlaw : ∀ n, μ.map (X n) = (law P.spec n).map (average P n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => X (n m) ω) atTop (𝓝 (center P r)) := by
  obtain ⟨R, hR, hnR⟩ := ratio_eventually_box hn
  filter_upwards [distinct_profiles_of_upper P R H hH z (hU R hR) μ X
    (fun s _ => hX s) (fun s _ => hlaw s) (fun s _ => hm s)] with ω hω
  have ht := (hω.comp hnR).add hz
  simpa only [zero_add, Function.comp_apply, sub_add_cancel] using ht

/-- Both classes give moving-centre estimates on every balanced box. -/
private lemma distinct_estimates (P : Observable C)
    (hP : (∃ q b : ℝ, 1 ≤ q ∧ 0 ≤ b ∧ Polynomial P q b ∧ 1 ≤ P.D) ∨ FullControlled P) :
    (∀ n, Measurable (average P n)) ∧
    ContinuousOn (center P) {r | ∀ c, 0 < r c} ∧
    ∃ H : TailScale, H.Valid ∧ ∀ R ≥ (1 : ℝ), ∀ ε > (0 : ℝ),
      Upper P (box R) (fun n => center P (minimumRatios n)) H.eval ε := by
  rcases hP with ⟨q,b,hq,hb,hp,hd⟩ | ⟨h,hh,hh₂,hp,hf⟩
  · exact ⟨observable_average_measurable P hp.1 hp.2.2.1,
      continuousOn_realLimit P.spec hp.1
        (fun k hk => (hp.2.1 k hk).polyBounded (zero_le_one.trans hq)) P.cls hp.2.2.1
        (hp.2.2.2.polyBounded hb), _, polynomial_exponent_valid P.D hq hb,
      fun R hR ε hε => vardim_borel_stretched_balanced P q b hq hb hp hd R ε hR hε⟩
  · refine ⟨observable_average_measurable P hp.1 hp.2.2.1, ?_, .logarithmic (2/h),
      (lt_div_iff₀ hh).2 (by simpa using hh₂), fun R _ ε hε => ?_⟩
    · exact (continuousOn_const (c := center P (fun _ => 1))).congr
        fun r hr => realLimit_eq_one _ hf hr P.cls P.test
    obtain ⟨K,hK,a,ha,hu⟩ := vardim_borel_controlled_log_rate P h hh hh₂ hp hf ε hε
    refine ⟨K,hK,a,ha,fun n hn => ?_⟩
    have hn' : Balanced n R (minDim n) := hn
    have hr : ∀ i, 0 < minimumRatios n i := fun i =>
      zero_lt_one.trans_le ((minimumRatios_normal hn'.pos).1 i)
    change tail P n (center P (minimumRatios n)) ε ≤ _
    rw [center, realLimit_eq_one _ hf hr]
    exact hu n hn'.pos

/-- One draw per profile tracks the population centre uniformly on each box. -/
theorem vardim_borel_distinct_profiles_box (P : Observable C)
    (hP : (∃ q b : ℝ, 1 ≤ q ∧ 0 ≤ b ∧ Polynomial P q b ∧ 1 ≤ P.D) ∨ FullControlled P)
    (R : ℝ) (hR : 1 ≤ R) {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : (C → ℕ) → Ω → ℝ)
    (hX : ∀ n ∈ box R, Measurable (X n))
    (hlaw : ∀ n ∈ box R, μ.map (X n) = (law P.spec n).map (average P n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => X n ω - center P (minimumRatios n))
      (profileAtTop C ⊓ 𝓟 (box R)) (𝓝 0) := by
  obtain ⟨hm, _, H, hH, hu⟩ := distinct_estimates P hP
  exact distinct_profiles_of_upper P R H hH _ (hu R hR) μ X hX hlaw (fun n _ => hm n)

/-- Repeating profiles costs nothing when the field reuses the draw. -/
theorem vardim_borel_distinct_ratio_as (P : Observable C)
    (hP : (∃ q b : ℝ, 1 ≤ q ∧ 0 ≤ b ∧ Polynomial P q b ∧ 1 ≤ P.D) ∨ FullControlled P)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r)
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (X : (C → ℕ) → Ω → ℝ)
    (hX : ∀ n, Measurable (X n))
    (hlaw : ∀ n, μ.map (X n) = (law P.spec n).map (average P n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => X (n m) ω) atTop (𝓝 (center P r)) := by
  obtain ⟨hm, hc, H, hH, hu⟩ := distinct_estimates P hP
  refine distinct_ratio_of_upper P hn H hH _ hu ?_ μ X hm hX hlaw
  exact schedule_center P hc hn

/-- A nonconstant Gaussian mean admits the once-per-profile coupling and all its box-rate hypotheses. -/
lemma distinct_gaussian_instance :
    let P : Observable Unit := oneRow () id
    let Ω := (Unit → ℕ) → ℝ
    let z := fun n => center P (minimumRatios n)
    ∃ μ : Measure Ω,
      (∀ n, Measurable (average P n)) ∧
      (∀ n, Measurable fun ω : Ω => ω n) ∧
      (∀ n, μ.map (fun ω => ω n) = (law P.spec n).map (average P n)) ∧
      (TailScale.power 1).Valid ∧
      ∀ R ≥ (1 : ℝ), ∀ ε > (0 : ℝ), Upper P (box R) z (TailScale.power 1).eval ε := by
  let P : Observable Unit := oneRow () id
  obtain ⟨hp, hf⟩ := onesSpec_program () 0
  have hm := observable_average_measurable P hp.toMeas (measurable_pi_apply (0 : Fin 1))
  let ν := fun n => (law P.spec n).map (average P n)
  have : ∀ n, IsProbabilityMeasure (ν n) := fun n =>
    (Measure.isProbabilityMeasure_map_iff (hm n).aemeasurable).2 inferInstance
  refine ⟨Measure.infinitePi ν, hm, measurable_pi_apply,
    fun n => (measurePreserving_eval_infinitePi ν n).map_eq, ⟨one_pos, le_rfl⟩, ?_⟩
  intro R _ ε hε
  obtain ⟨a, ha, K, hu⟩ := vardim_forward_stretched_rate (onesSpec ()) hp hf ()
    (fun u => u 0) (Programs.pseudoLipschitz_coord 0) ε hε
  refine ⟨(K:ℝ)+1, by positivity, a, ha, fun n hn => ?_⟩
  have hn' : Balanced n R (minDim n) := hn
  have hr : ∀ i, 0 < minimumRatios n i :=
    fun i => div_pos (Nat.cast_pos.2 (hn'.pos i)) (zero_lt_one.trans_le hn'.one_le)
  have he : VardimReal.forwardExponent 1 0 0 = 1 := by norm_num [VardimReal.forwardExponent]
  rw [he] at hu
  change tail P n ((onesSpec ()).realLimit (T := 1) (minimumRatios n) () (fun u => u 0)) ε ≤ _
  rw [Forward.realLimit_eq_one _ hf hr, ENNReal.ofReal_mul (by positivity)]
  refine (hu n hn'.pos).trans (mul_le_mul' ?_ le_rfl)
  rw [← ENNReal.ofReal_coe_nnreal]
  exact ENNReal.ofReal_le_ofReal (le_add_of_nonneg_right zero_le_one)

#print axioms vardim_borel_distinct_ratio_as
#print axioms vardim_borel_distinct_profiles_box

end TensorEngine.VardimReal.BorelTails
