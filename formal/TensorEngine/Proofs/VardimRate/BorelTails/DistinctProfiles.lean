import TensorEngine.Proofs.VardimRate.BorelTails.Schedule
import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow
import TensorEngine.Proofs.VardimRate.Shared

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

omit [DecidableEq C] in
/-- A box shell has polynomially many profiles, so its stretched and log-stretched costs are summable. -/
lemma box_cost_sum (R : ℝ) (H : TailScale) (hH : H.Valid) (a : ℝ) (ha : 0 < a) :
    Summable fun n : box (C := C) R => Real.exp (-(a * H.eval (minDim n.val))) := by
  classical
  by_cases hR : 1 ≤ R
  case neg =>
    have : IsEmpty (box (C := C) R) := ⟨fun n => hR (show Balanced n.val R (minDim n.val) from n.property).R_one_le⟩
    letI : Fintype (box (C := C) R) := Fintype.ofIsEmpty
    exact (hasSum_fintype _).summable
  let s := Fintype.card C + 1
  have hs : 0 < (s : ℝ) := Nat.cast_pos.2 (Nat.succ_pos _)
  have hlog : ∀ᶠ x : ℝ in atTop, (s : ℝ) * Real.log x ≤ a * H.eval x := by
    cases H with
    | power β =>
      filter_upwards [(isLittleO_log_rpow_atTop hH.1).def (div_pos ha hs),
        eventually_gt_atTop 0] with x h hx
      simp only [Real.norm_eq_abs, abs_of_nonneg (Real.rpow_nonneg hx.le β)] at h
      apply le_trans (mul_le_mul_of_nonneg_left ((le_abs_self _).trans h) hs.le)
      rw [← mul_assoc, mul_div_cancel₀ _ hs.ne']
      exact le_rfl
    | logarithmic γ =>
      have ht : Tendsto (fun x : ℝ => Real.log (2+x)) atTop atTop :=
        Real.tendsto_log_atTop.comp (tendsto_atTop_mono (fun x : ℝ => show x ≤ 2+x by linarith) tendsto_id)
      filter_upwards [((tendsto_rpow_atTop (sub_pos.2 hH)).comp ht).eventually_ge_atTop
        ((s : ℝ)/a), eventually_gt_atTop 0] with x h hx
      have hx' : 0 < Real.log (2+x) := Real.log_pos (by linarith)
      have hm := mul_le_mul_of_nonneg_right ((div_le_iff₀' ha).1 h) hx'.le
      change _ ≤ a * Real.log (2+x) ^ (γ-1) * Real.log (2+x) at hm
      rw [mul_assoc, ← Real.rpow_add_one hx'.ne', sub_add_cancel] at hm
      exact (mul_le_mul_of_nonneg_left (Real.log_le_log hx (show x ≤ 2 + x by linarith)) hs.le).trans hm
  obtain ⟨N, hN⟩ := eventually_atTop.1 hlog
  have hsum := ENNReal.summable_toReal (balanced_profile_sum (C := C) R hR s (Nat.lt_succ_self _))
  let K := (max 1 N)^s
  have hK : 1 ≤ K := one_le_pow₀ (le_max_left _ _)
  refine Summable.of_nonneg_of_le (fun _ => (Real.exp_pos _).le) ?_ (hsum.mul_left K)
  intro n
  have hn : Balanced n.val R (minDim n.val) := n.property
  let x := (minDim n.val : ℝ)
  have hx : 0 < x := zero_lt_one.trans_le hn.one_le
  simp only [ENNReal.toReal_pow, ENNReal.toReal_inv, ENNReal.toReal_natCast, inv_pow, ← div_eq_mul_inv]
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

omit [DecidableEq C] in
/-- Convert a finite probability sum over a box into eventual uniform tracking on its minimum-width filter. -/
lemma box_bc (R : ℝ) (z : (C → ℕ) → ℝ) {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : (C → ℕ) → Ω → ℝ) (_hX : ∀ n ∈ box R, Measurable (X n))
    (hs : ∀ ε > (0 : ℝ), (∑' n : box (C := C) R, μ {ω | ε ≤ |X n.val ω - z n.val|}) ≠ ∞) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => X n ω - z n)
      (profileAtTop C ⊓ 𝓟 (box R)) (𝓝 0) := by
  have hfin (k : ℕ) : ∀ᵐ ω ∂μ, {n : box (C := C) R |
      1 / ((k : ℝ) + 1) ≤ |X n.val ω - z n.val|}.Finite :=
    ae_finite_setOfPred_mem (s := fun n : box (C := C) R =>
      {ω | 1 / ((k : ℝ) + 1) ≤ |X n.val ω - z n.val|}) (hs _ (by positivity))
  filter_upwards [ae_all_iff.2 hfin] with ω hω
  apply Metric.tendsto_nhds.2
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
  obtain ⟨N, hN⟩ := ((hω k).image (fun n => minDim n.val)).bddAbove
  rw [eventually_inf_principal]
  filter_upwards [(tendsto_comap : Tendsto minDim (profileAtTop C) atTop).eventually_gt_atTop N]
    with n hn hnR
  rw [Real.dist_eq, sub_zero]
  by_contra! hbad
  exact hn.not_ge (hN ⟨⟨n, hnR⟩, hk.le.trans hbad, rfl⟩)

/-- Once-per-profile BC on the box, without any independence assumptions. -/
theorem vardim_borel_distinct_profiles_box (P : Observable C) (R : ℝ)
    (H : TailScale) (hH : H.Valid) (z : (C → ℕ) → ℝ)
    (hU : ∀ ε > (0 : ℝ), Upper P (box R) z H.eval ε)
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : (C → ℕ) → Ω → ℝ)
    (hX : ∀ n ∈ box R, Measurable (X n))
    (hlaw : ∀ n ∈ box R, μ.map (X n) = (law P.spec n).map (average P n))
    (hm : ∀ n ∈ box R, Measurable (average P n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => X n ω - z n)
      (profileAtTop C ⊓ 𝓟 (box R)) (𝓝 0) := by
  have hs : ∀ ε > (0 : ℝ), (∑' n : box (C := C) R, μ {ω | ε ≤ |X n.val ω - z n.val|}) ≠ ∞ := by
    intro ε hε
    obtain ⟨K, hK, a, ha, ht⟩ := hU ε hε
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
    exact ne_top_of_le_ne_top ((box_cost_sum (C := C) R H hH a ha).mul_left K).tsum_ofReal_ne_top
      (ENNReal.tsum_le_tsum hle)
  exact box_bc R z μ X hX hs

/-- No occurrence summability condition is needed when each repeated profile reuses its one draw. -/
theorem vardim_borel_distinct_ratio_as (P : Observable C)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r)
    (H : TailScale) (hH : H.Valid) (z : (C → ℕ) → ℝ)
    (hU : ∀ R ≥ (1 : ℝ), ∀ ε > (0 : ℝ), Upper P (box R) z H.eval ε)
    (hz : Tendsto (fun m => z (n m)) atTop (𝓝 (center P r)))
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (X : (C → ℕ) → Ω → ℝ)
    (hm : ∀ n, Measurable (average P n)) (hX : ∀ n, Measurable (X n))
    (hlaw : ∀ n, μ.map (X n) = (law P.spec n).map (average P n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => X (n m) ω) atTop (𝓝 (center P r)) := by
  obtain ⟨R, hR, hnR⟩ := ratio_eventually_box hn
  filter_upwards [vardim_borel_distinct_profiles_box P R H hH z (hU R hR) μ X
    (fun s _ => hX s) (fun s _ => hlaw s) (fun s _ => hm s)] with ω hω
  have ht := (hω.comp hnR).add hz
  simpa only [zero_add, Function.comp_apply, sub_add_cancel] using ht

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
