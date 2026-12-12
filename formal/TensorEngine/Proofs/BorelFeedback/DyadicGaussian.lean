import TensorEngine.Proofs.BorelFeedback.DyadicCode
import TensorEngine.Proofs.BorelFeedback.Envelope

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

private lemma normal_density_le_arctan_deriv (u : ℝ) :
    gaussianPDFReal 0 1 u ≤ 2 * ((1 / (1 + u^2)) / Real.pi) := by
  let t := u^2/2
  have ht : 0 ≤ t := by
    dsimp [t]
    positivity
  have hq := Real.quadratic_le_exp_of_nonneg ht
  have hP : 1+u^2 ≤ (3/2:ℝ)*Real.exp t := by
    have hu : u^2 = 2*t := by
      dsimp [t]
      ring
    rw [hu]
    nlinarith [sq_nonneg (t-1)]
  have hE : Real.exp (-t) * (1+u^2) ≤ 3/2 := by
    refine (mul_le_mul_of_nonneg_left hP (Real.exp_pos _).le).trans_eq ?_
    rw [mul_left_comm, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
  let s := Real.sqrt (2*Real.pi)
  have hs : 0 < s := Real.sqrt_pos.2 (by positivity)
  have hsq : s^2 = 2*Real.pi := Real.sq_sqrt (by positivity)
  have hsp : s ≤ 8/3 := by
    by_contra H
    have hz : 8/3 < s := not_le.1 H
    have hm : (8/3:ℝ)^2 ≤ s^2 := pow_le_pow_left₀ (by norm_num) hz.le 2
    linarith [Real.pi_lt_d2]
  have he : Real.pi / s = s/2 := (div_eq_iff hs.ne').2 (by nlinarith [hsq])
  have hπ : Real.pi / s ≤ 4/3 := by
    rw [he]
    linarith
  rw [gaussianPDFReal]
  simp only [NNReal.coe_one, mul_one, sub_zero]
  rw [show -(u^2) / 2 = -t by
    dsimp [t]
    ring]
  change s⁻¹ * Real.exp (-t) ≤ _
  simp only [div_div, ← mul_div_assoc, mul_one]
  refine (le_div_iff₀ (by positivity)).2 ?_
  calc
    s⁻¹ * Real.exp (-t) * ((1+u^2)*Real.pi) =
        (Real.exp (-t) * (1+u^2)) * (Real.pi/s) := by ring
    _ ≤ (3/2:ℝ)*(4/3) := mul_le_mul hE hπ (by positivity) (by norm_num)
    _ = _ := by norm_num

/-- The law of the squashed Gaussian has Borel set masses at most twice Lebesgue measure. -/
private lemma gaussianReal_preimage_arctan_le (B : Set ℝ) (hB : MeasurableSet B) :
    gaussianReal 0 1 ((fun x : ℝ => 1/2 + Real.arctan x / Real.pi) ⁻¹' B) ≤ 2 * volume B := by
  let f (x : ℝ) := 1/2 + Real.arctan x/Real.pi
  let D (x : ℝ) := (1/(1+x^2))/Real.pi
  let S := f ⁻¹' B
  have hf : Continuous f := continuous_const.add (Real.continuous_arctan.div_const _)
  have hf' : ∀ x, HasDerivAt f (D x) x := fun x =>
    ((Real.hasDerivAt_arctan x).div_const _).const_add _
  have hs : StrictMono f := fun a b h => by
    unfold f
    linarith [((div_lt_div_iff_of_pos_right Real.pi_pos).2 (Real.arctan_strictMono h))]
  have hS : MeasurableSet S := hB.preimage hf.measurable
  have hJ : volume (f '' S) = ∫⁻ x in S, ENNReal.ofReal |D x| := by
    simpa only [mul_one, lintegral_const, Measure.restrict_apply_univ, one_mul] using
      lintegral_image_eq_lintegral_abs_deriv_mul hS (fun x _ => (hf' x).hasDerivWithinAt)
        hs.injective.injOn (fun _ => 1)
  change gaussianReal 0 1 S ≤ _
  rw [gaussianReal_apply _ one_ne_zero]
  calc
    _ ≤ ∫⁻ x in S, 2 * ENNReal.ofReal |D x| := by
      apply lintegral_mono
      intro x
      change gaussianPDF 0 1 x ≤ 2 * ENNReal.ofReal |D x|
      rw [show (2:ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul (by norm_num)]
      exact ENNReal.ofReal_le_ofReal ((normal_density_le_arctan_deriv x).trans
        (mul_le_mul_of_nonneg_left (le_abs_self (D x)) (by norm_num)))
    _ = 2 * volume (f '' S) := by rw [lintegral_const_mul' _ _ (by norm_num), hJ]
    _ ≤ 2 * volume B :=
      mul_le_mul_right (measure_mono (μ := (volume : Measure ℝ)) (Set.image_preimage_subset f B)) 2

private lemma oscLevel_mass_factor (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) :
    r * (2 : ℝ) ^ oscLevel r ≤ Real.sqrt r + r := by
  let x := Real.logb 2 (1/r)/2
  by_cases hx : 1 ≤ x
  · have hk : oscLevel r = ⌊x⌋₊ := by
      unfold oscLevel
      exact max_eq_right (Nat.le_floor (n := 1) (by simpa [x] using hx))
    have hpow : (2 : ℝ) ^ oscLevel r ≤ Real.sqrt (1/r) := by
      rw [hk, ← Real.rpow_natCast]
      calc
        _ ≤ (2 : ℝ) ^ x := Real.rpow_le_rpow_of_exponent_le (by norm_num) (Nat.floor_le (by linarith))
        _ = Real.sqrt (1/r) := by
          have hx' : x = Real.logb 2 (1/r) * (1/2) := by
            dsimp [x]
            ring
          rw [Real.sqrt_eq_rpow, hx',
            Real.rpow_mul (by norm_num : (0:ℝ) ≤ 2),
            Real.rpow_logb (by norm_num) (by norm_num) (by positivity)]
    have he : r * Real.sqrt (1/r) = Real.sqrt r := by
      rw [Real.sqrt_div (by norm_num : (0:ℝ) ≤ 1), Real.sqrt_one, mul_one_div]
      exact (div_eq_iff (Real.sqrt_pos.2 hr).ne').2 (by
        rw [← sq, Real.sq_sqrt hr.le])
    exact ((mul_le_mul_of_nonneg_left hpow hr.le).trans_eq he).trans (le_add_of_nonneg_right hr.le)
  · have hk : oscLevel r = 1 := by
      unfold oscLevel
      rw [show Nat.floor (Real.logb 2 (1/r)/2) = 0 from Nat.floor_eq_zero.2 (lt_of_not_ge hx)]
      rfl
    rw [hk, pow_one]
    have hs : Real.sqrt r ≤ 1 := by simpa using Real.sqrt_le_sqrt hr₁
    nlinarith [Real.sq_sqrt hr.le, mul_nonneg (Real.sqrt_nonneg r) (sub_nonneg.2 hs)]

/-- The endpoints contribute half intervals, so the count is the number of bins. -/
private lemma gaussian_bad_grid (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) :
    (gaussianReal 0 1).real
      {u | ¬ ∀ v : ℤ, r / Real.pi < |squash u - (v:ℝ)/(2:ℝ)^(oscLevel r)|} ≤
      (4/Real.pi) * (Real.sqrt r+r) := by
  let d : ℕ := 2 ^ oscLevel r
  let e := r / Real.pi
  have hd : 0 < d := by
    dsimp [d]
    positivity
  have he : 0 ≤ e := div_nonneg hr.le Real.pi_pos.le
  let band (i : Fin (d-1)) : Set ℝ :=
    Set.Icc (((i.val+1:ℕ):ℝ)/d-e) (((i.val+1:ℕ):ℝ)/d+e)
  let B := (Set.Icc 0 e ∪ Set.Icc (1-e) 1) ∪ ⋃ i, band i
  have hm : MeasurableSet B :=
    (measurableSet_Icc.union measurableSet_Icc).union (MeasurableSet.iUnion fun _ => measurableSet_Icc)
  have hsub : {u | ¬ ∀ v : ℤ, e < |squash u - (v:ℝ)/(2:ℝ)^(oscLevel r)|} ⊆ squash ⁻¹' B := by
    intro u hu
    obtain ⟨v, hv⟩ := not_forall.mp hu
    have h : |squash u - (v:ℝ)/(d:ℝ)| ≤ e := by
      change ¬ e < _ at hv
      simpa [d] using not_lt.mp hv
    obtain ⟨hl, hu'⟩ := abs_le.mp h
    obtain ⟨hx0, hx1⟩ := squash_open u
    change squash u ∈ B
    by_cases hv0 : v ≤ 0
    · have hz : (v:ℝ)/(d:ℝ) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by exact_mod_cast hv0) (by positivity)
      exact Or.inl (Or.inl ⟨hx0.le, by linarith⟩)
    by_cases hv1 : (d:ℤ) ≤ v
    · have hz : 1 ≤ (v:ℝ)/(d:ℝ) := (one_le_div (by exact_mod_cast hd)).2 (by exact_mod_cast hv1)
      exact Or.inl (Or.inr ⟨by linarith, hx1.le⟩)
    have hvcast : (v.toNat:ℤ) = v := Int.toNat_of_nonneg (by omega)
    have hvnat : 0 < v.toNat := by omega
    have hvd : v.toNat < d := by omega
    let i : Fin (d-1) := ⟨v.toNat-1, by omega⟩
    have hcast : ((i.val+1:ℕ):ℝ) = (v:ℝ) := by
      have hh : i.val + 1 = v.toNat := by
        dsimp [i]
        omega
      rw [hh]
      exact_mod_cast hvcast
    apply Or.inr
    refine Set.mem_iUnion.2 ⟨i, ?_⟩
    unfold band
    rw [hcast]
    exact ⟨by linarith, by linarith⟩
  have hband (i : Fin (d-1)) : volume (band i) = ENNReal.ofReal (2*e) := by
    unfold band
    rw [Real.volume_Icc]
    congr 1
    ring
  have hB : volume B ≤ ENNReal.ofReal (2*e*(d:ℝ)) := by
    calc
      _ ≤ volume (Set.Icc 0 e) + volume (Set.Icc (1-e) 1) + ∑' i, volume (band i) :=
        (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) (measure_iUnion_le _))
      _ = _ := by
        simp only [Real.volume_Icc, sub_zero, sub_sub_cancel, hband, tsum_fintype,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        rw [← ENNReal.ofReal_natCast (d-1), ← ENNReal.ofReal_mul (Nat.cast_nonneg _),
          ← ENNReal.ofReal_add he he, ← ENNReal.ofReal_add (add_nonneg he he) (by positivity),
          Nat.cast_sub (by omega : 1 ≤ d), Nat.cast_one]
        congr 1
        ring
  have hmass : gaussianReal 0 1
      {u | ¬ ∀ v : ℤ, e < |squash u - (v:ℝ)/(2:ℝ)^(oscLevel r)|} ≤ ENNReal.ofReal (4*e*d) := by
    calc
      _ ≤ gaussianReal 0 1 (squash ⁻¹' B) := measure_mono hsub
      _ ≤ 2 * volume B := gaussianReal_preimage_arctan_le B hm
      _ ≤ 2 * ENNReal.ofReal (2*e*d) := by gcongr
      _ = _ := by
        rw [show (2:ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul (by norm_num)]
        congr 1
        ring
  have hf := (ENNReal.toReal_le_toReal (measure_ne_top _ _) ENNReal.ofReal_ne_top).2 hmass
  rw [ENNReal.toReal_ofReal (by positivity)] at hf
  refine hf.trans ?_
  change 4 * (r/Real.pi) * ((2 ^ oscLevel r : ℕ):ℝ) ≤ _
  push_cast
  rw [show 4 * (r/Real.pi) * (2:ℝ)^oscLevel r = (4/Real.pi)*(r*(2:ℝ)^oscLevel r) by ring]
  exact mul_le_mul_of_nonneg_left (oscLevel_mass_factor r hr hr₁) (by positivity)

lemma code_envelope_gaussian (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) (q : ℝ) (hq : 1 ≤ q) :
    (∫ u, (codeEnvelope r u) ^ q ∂gaussianReal 0 1) ≤
      2 ^ q * (2 : ℝ) ^ (-q * (Nat.factorial (binIndex (oscLevel r + 1) 0) : ℝ))
        + (4 / Real.pi) * (Real.sqrt r + r) := by
  let B : Set ℝ := {u | ¬ ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r|}
  let a := (Nat.factorial (binIndex (oscLevel r+1) 0) : ℤ)
  let c := 2*(2:ℝ)^(-a)
  have hm : MeasurableSet B := by
    have h : {u | ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r|} =
        ⋂ v : ℤ, {u | r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r|} := by
      ext u
      simp
    change MeasurableSet ({u | ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r|} : Set ℝ)ᶜ
    rw [h]
    exact (MeasurableSet.iInter fun v => measurableSet_lt measurable_const
      (continuous_squash.measurable.sub_const _).abs).compl
  have hpt (u : ℝ) : (codeEnvelope r u)^q ≤ c^q + B.indicator (fun _ => (1:ℝ)) u := by
    classical
    by_cases hu : u ∈ B
    · have hbad : ¬ ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r| := hu
      rw [Set.indicator_of_mem hu]
      simp only [codeEnvelope, if_neg hbad, Real.one_rpow]
      exact le_add_of_nonneg_left (by positivity)
    · have hgood : ∀ v : ℤ, r/Real.pi < |squash u-(v:ℝ)/(2:ℝ)^oscLevel r| := not_not.mp hu
      rw [Set.indicator_of_notMem hu, add_zero]
      simp [codeEnvelope, hgood, c, a]
  have hi : Integrable (fun u => (codeEnvelope r u)^q) (gaussianReal 0 1) := by
    have he := code_envelope_pointwise r hr hr₁
    have hm' := (Real.continuous_rpow_const (zero_le_one.trans hq)).measurable.comp he.1
    refine (integrable_const 1).mono' hm'.aestronglyMeasurable (ae_of_all _ fun u => ?_)
    have hu := (he.2 u).1
    rw [Real.norm_of_nonneg (Real.rpow_nonneg hu.1 q)]
    simpa only [Real.one_rpow] using Real.rpow_le_rpow hu.1 hu.2 (le_trans zero_le_one hq)
  calc
    _ ≤ ∫ u, c^q + B.indicator (fun _ => (1:ℝ)) u ∂gaussianReal 0 1 :=
      integral_mono hi ((integrable_const _).add ((integrable_const _).indicator hm)) hpt
    _ = c^q + (gaussianReal 0 1).real B := by
      rw [integral_add (integrable_const _) ((integrable_const _).indicator hm), integral_const,
        probReal_univ, one_smul, integral_indicator_const 1 hm, smul_eq_mul, mul_one]
    _ ≤ _ := by
      have hc : c^q = 2 ^ q * (2 : ℝ) ^ (-q * (Nat.factorial (binIndex (oscLevel r + 1) 0) : ℝ)) := by
        dsimp [c, a]
        rw [Real.mul_rpow (by norm_num) (by positivity), ← Real.rpow_intCast,
          ← Real.rpow_mul (by norm_num : (0:ℝ) ≤ 2)]
        push_cast
        ring_nf
      rw [hc]
      exact add_le_add le_rfl (gaussian_bad_grid r hr hr₁)

lemma code_oscillation : CodeOscillation :=
  ⟨code_borel, code_bounded, code_continuous_off_dyadics, fun r hr hr₁ =>
    ⟨(code_envelope_pointwise r hr hr₁).1, (code_envelope_pointwise r hr hr₁).2,
      code_envelope_gaussian r hr hr₁⟩⟩

/-- The code is an (H2)(b) observable of a coordinate with the identity population surrogate. -/
def CodeH2b : Prop :=
  H2b ((gaussianReal 0 1).map (fun z (_ : Fin 1) => z))
    (ContinuousLinearMap.id ℝ (Row 1)) (0 : Row 0)
    (fun x => independentMoment (x.1.2 0))

lemma code_h2b (h : CodeOscillation) : CodeH2b := by
  let f : ℝ → Row 1 := fun z _ => z
  let ν := (gaussianReal 0 1).map f
  let D : ℝ → Row 1 → ℝ := fun r u => codeEnvelope r (u 0)
  have hf : Measurable f := measurable_pi_iff.2 fun _ => measurable_id
  letI : IsProbabilityMeasure ν :=
    (Measure.isProbabilityMeasure_map_iff hf.aemeasurable).2 inferInstance
  have hDm (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) : Measurable (D r) :=
    ((h.2.2.2 r hr hr₁).1).comp (measurable_pi_apply _)
  have hDb (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) (u : Row 1) : D r u ∈ Set.Icc 0 1 :=
    ((h.2.2.2 r hr hr₁).2.1 (u 0)).1
  have hDi (r : ℝ) (hr : 0 < r) (hr₁ : r ≤ 1) : Integrable (D r) ν :=
    (integrable_const 1).mono' (hDm r hr hr₁).aestronglyMeasurable (ae_of_all _ fun u => by
      rw [Real.norm_of_nonneg (hDb r hr hr₁ u).1]
      exact (hDb r hr hr₁ u).2)
  have hvan : Tendsto (fun r => ∫ u, D r u ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
    let F := 𝓝[Set.Ioi (0:ℝ)] 0
    have hp : ∀ᶠ r : ℝ in F, 0 < r := self_mem_nhdsWithin
    have hp₁ : ∀ᶠ r : ℝ in F, r ≤ 1 := nhdsWithin_le_nhds (Iic_mem_nhds one_pos)
    have hInv : Tendsto (fun r : ℝ => 1/r) F atTop := by simpa [one_div] using tendsto_inv_nhdsGT_zero
    have hLog := (Real.tendsto_logb_atTop (by norm_num : 1 < (2 : ℝ))).comp hInv
    have hLog' : Tendsto (fun r : ℝ => Real.logb 2 (1/r)/2) F atTop := hLog.atTop_div_const (by norm_num)
    have hlevel : Tendsto (fun r => oscLevel r + 1) F atTop := by
      refine tendsto_atTop.2 fun n => ?_
      filter_upwards [(tendsto_nat_floor_atTop.comp hLog').eventually (eventually_ge_atTop n)] with r hr
      exact hr.trans ((le_max_right _ _).trans (Nat.le_succ _))
    have hl := (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0:ℝ) ≤ 1/2)
      (by norm_num)).comp hlevel
    have hs : Tendsto (fun r : ℝ => Real.sqrt r + r) F (𝓝 0) := by
      simpa using (((Real.continuous_sqrt.tendsto 0).add tendsto_id).mono_left nhdsWithin_le_nhds)
    have hdecay : Tendsto (fun r : ℝ => 2*(1/2:ℝ)^(oscLevel r+1) + (4/Real.pi)*(Real.sqrt r+r))
        F (𝓝 0) := by
      simpa using (hl.const_mul 2).add (hs.const_mul (4/Real.pi))
    apply squeeze_zero' _ _ hdecay
    · filter_upwards [hp,hp₁] with r hr hr₁
      exact integral_nonneg fun u => (hDb r hr hr₁ u).1
    · filter_upwards [hp,hp₁] with r hr hr₁
      rw [integral_map hf.aemeasurable (hDm r hr hr₁).aestronglyMeasurable]
      have h := (h.2.2.2 r hr hr₁).2.2 1 le_rfl
      simp only [Real.rpow_one] at h
      have hFact : oscLevel r + 1 ≤ Nat.factorial (binIndex (oscLevel r+1) 0) :=
        ((show oscLevel r + 1 < (2:ℕ)^(oscLevel r+1) from Nat.lt_pow_self (by norm_num)).le.trans
          (Nat.le_add_right _ _)).trans (Nat.self_le_factorial _)
      have hm : (2:ℝ)^(-1 * (Nat.factorial (binIndex (oscLevel r+1) 0) : ℝ)) ≤
          (1/2:ℝ)^(oscLevel r+1) := by
        rw [show (1/2:ℝ)^(oscLevel r+1) = (2:ℝ)^(-((oscLevel r+1:ℕ):ℝ)) by
          rw [Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2), Real.rpow_natCast, one_div, inv_pow]]
        rw [neg_one_mul]
        exact Real.rpow_le_rpow_of_exponent_le (by norm_num) (neg_le_neg (by exact_mod_cast hFact))
      exact h.trans (add_le_add_left (mul_le_mul_of_nonneg_left hm (by norm_num : (0:ℝ) ≤ 2)) _)
  have hE : Envelope ν 1 D := ⟨one_pos, ⟨1, 0, fun r hr hr₁ =>
    ⟨hDm r hr hr₁, fun u => ⟨(hDb r hr hr₁ u).1, by simpa using (hDb r hr hr₁ u).2⟩⟩⟩,
    hDi, hvan⟩
  refine ⟨1, 1, 0, ∅, D, h.1.comp ((measurable_pi_apply 0).comp
    (measurable_snd.comp measurable_fst)), hE, MeasurableSet.empty, measure_empty, ?_, ?_⟩
  · intro u v t ht
    simpa only [abs_of_nonneg (h.2.1 (v 0)).1, pow_zero, mul_one] using (h.2.1 (v 0)).2
  · intro r hr hr₁ u hu v t hv ht
    refine ((h.2.2.2 r hr hr₁).2.1 (u 0)).2 (v 0) ?_
    change ‖v-u‖ ≤ r at hv
    exact (by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (v-u) 0 : _ ≤ ‖v-u‖).trans hv

end TensorEngine.BorelFeedback
