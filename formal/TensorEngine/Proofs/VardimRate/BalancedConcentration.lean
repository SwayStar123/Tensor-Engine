import TensorEngine.Proofs.BlockDepthTwo.EventMean
import TensorEngine.Proofs.VardimPL.Master
import TensorEngine.Proofs.VardimRate.BalancedLocalization

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

/-- P72 Proposition 11 chooses the clipping height after fixing the Lipschitz degree. -/
def clippingHeight (d N : ℕ) : ℝ := (N : ℝ) ^ (1 / (4 * ((d : ℝ) + 1)))

variable {C : Type} [DecidableEq C] (S : Spec C) {T p pψ : ℕ} {L Lψ R : ℝ}
    {ψ : (Fin T → ℝ) → ℝ}

private lemma coordinate_pow_le_prefix_moments {n : C → ℕ} {N : ℕ} (hn : Balanced n R N)
    (q : ℕ) (W : WIdx S n → ℝ) (k : Fin T) (i : Fin (n (S.outputClass k))) :
    |outVec S n W k i| ^ q ≤ (R * N) * ∑ j : Fin T, empMoment S n W j q := by
  have hc : (0 : ℝ) < n (S.outputClass k) := Nat.cast_pos.mpr (hn.pos _)
  -- Undo the class average before bounding its width by R times the minimum width.
  calc
    |outVec S n W k i| ^ q ≤ ∑ a, |outVec S n W k a| ^ q :=
      Finset.single_le_sum (f := fun a => |outVec S n W k a| ^ q)
        (fun a _ => pow_nonneg (abs_nonneg _) q) (Finset.mem_univ i)
    _ = (n (S.outputClass k) : ℝ) * empMoment S n W k q := by
      rw [empMoment, mul_div_cancel₀ _ hc.ne']
    _ ≤ (R * N) * ∑ j : Fin T, empMoment S n W j q :=
      mul_le_mul (hn.upper _) (Finset.single_le_sum (f := fun j : Fin T => empMoment S n W j q)
        (fun j _ => empMoment_nonneg n W j q) (Finset.mem_univ k)) (empMoment_nonneg n W k q)
        (mul_nonneg (zero_le_one.trans hn.R_one_le) (Nat.cast_nonneg N))

/-- The spectral tail in P72 (27) and empirical moments control the full exceptional set in (34). -/
theorem localization_failure_rate (P : PLProgram S T L p) (hR : 1 ≤ R) (d s : ℕ) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      law S n (localizationEvent S n R (clippingHeight d N) T)ᶜ ≤
        ENNReal.ofReal (D * (N : ℝ) ^ (-(s : ℤ))) := by
  classical
  let q := 4 * (d + 1) * (s + 1)
  obtain ⟨M, hM⟩ := uniform_moments_pl (R := R) S P
  let V := R * ∑ k : Fin T, |M k q|
  have hR0 : 0 ≤ R := zero_le_one.trans hR
  have hV : 0 ≤ V := mul_nonneg hR0 (Finset.sum_nonneg fun k _ => abs_nonneg _)
  refine ⟨(s : ℝ) ^ s + V, add_nonneg (pow_nonneg (Nat.cast_nonneg s) s) hV, ?_⟩
  intro n N hn
  have hN : (0 : ℝ) < N := lt_of_lt_of_le zero_lt_one hn.one_le
  have hNs : 0 < (N : ℝ) ^ s := pow_pos hN s
  -- This moment order pays for the width factor even at s = 0.
  have hheight : clippingHeight d N ^ q = (N : ℝ) ^ (s + 1) := by
    have hd : 4 * ((d : ℝ) + 1) ≠ 0 := by positivity
    have he : 1 / (4 * ((d : ℝ) + 1)) * (q : ℝ) = ((s + 1 : ℕ) : ℝ) := by
      simp only [q, Nat.cast_mul, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat]
      rw [← mul_assoc, div_mul_cancel₀ _ hd, one_mul]
    rw [clippingHeight, ← Real.rpow_mul_natCast (Nat.cast_nonneg N), he, Real.rpow_natCast]
  let F := fun W : WIdx S n → ℝ => R * ∑ k : Fin T, empMoment S n W k q
  have hF0 (W : WIdx S n → ℝ) : 0 ≤ F W :=
    mul_nonneg hR0 (Finset.sum_nonneg fun k _ => empMoment_nonneg n W k q)
  have hm (k : Fin T) := hM n N hn k k.isLt q
  have hI : Integrable F (law S n) :=
    (integrable_finsetSum Finset.univ fun k _ => (hm k).1).const_mul R
  -- The expected sum has a width-independent bound, so one Markov bound covers the prefix.
  have hmean : (∫ W, F W ∂law S n) ≤ V := by
    dsimp only [F, V]
    rw [integral_const_mul, integral_finsetSum _ fun k _ => (hm k).1]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ =>
      (hm k).2.trans (le_abs_self _)) hR0
  have hmark : law S n {W | (N : ℝ) ^ s ≤ F W} ≤ ENNReal.ofReal (V / (N : ℝ) ^ s) :=
    (Programs.Univ.meas_ge_le_ofReal_integral hI hF0 hNs).trans
      (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hmean hNs.le))
  let A := operatorEvent S n (Kstar R ((S.M : ℝ) + 1))
  have hsub : (localizationEvent S n R (clippingHeight d N) T)ᶜ ⊆
      Aᶜ ∪ {W | (N : ℝ) ^ s ≤ F W} := by
    intro W hW
    by_cases ha : W ∈ A
    · right
      have hbad : ¬ ∀ k : Fin T, ∀ i : Fin (n (S.outputClass k)),
          |outVec S n W k i| ≤ clippingHeight d N := fun h => hW ⟨ha, h⟩
      push_neg at hbad
      obtain ⟨k, i, hi⟩ := hbad
      -- A single coordinate above the clipping height forces F to exceed the Markov threshold.
      refine le_of_mul_le_mul_left ?_ hN
      calc
        (N : ℝ) * (N : ℝ) ^ s = clippingHeight d N ^ q := by rw [hheight, pow_succ, mul_comm]
        _ ≤ |outVec S n W k i| ^ q :=
          pow_le_pow_left₀ (Real.rpow_nonneg (Nat.cast_nonneg N) _) hi.le q
        _ ≤ (R * N) * ∑ j : Fin T, empMoment S n W j q := coordinate_pow_le_prefix_moments S hn q W k i
        _ = (N : ℝ) * F W := by rw [mul_comm R (N : ℝ), mul_assoc]
    · exact Or.inl ha
  -- Absorb the exponential operator tail into the same inverse power of N.
  have hexp : 1 / 2 * Real.exp (-(2 * (N : ℝ))) ≤ (s : ℝ) ^ s / (N : ℝ) ^ s := calc
    _ ≤ Real.exp (-(2 * (N : ℝ))) := by linarith [Real.exp_pos (-(2 * (N : ℝ)))]
    _ ≤ Real.exp (-(N : ℝ)) := Real.exp_le_exp.mpr (by linarith)
    _ ≤ (s : ℝ) ^ s / (N : ℝ) ^ s := (le_div_iff₀ hNs).mpr (by
      rw [mul_comm]
      exact pow_mul_exp_neg_le_pow s hN.le)
  have hop : law S n Aᶜ ≤ ENNReal.ofReal ((s : ℝ) ^ s / (N : ℝ) ^ s) :=
    (operatorEvent_compl_Kstar S n hn (J := (S.M : ℝ) + 1) (le_add_of_nonneg_right zero_le_one)
      (le_add_of_nonneg_left (Nat.cast_nonneg S.M))).trans (ENNReal.ofReal_le_ofReal hexp)
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add hop hmark).trans ?_))
  rw [← ENNReal.ofReal_add (div_nonneg (pow_nonneg (Nat.cast_nonneg s) s) hNs.le)
    (div_nonneg hV hNs.le), ← add_div, zpow_neg, zpow_natCast, div_eq_mul_inv]

/-- The original class average has a common second-moment budget throughout the box, P72 (35). -/
theorem balanced_average_second_moment (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) :
    ∃ V : ℝ, 0 ≤ V ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      Integrable (fun W => (executedAverage S n c ψ W) ^ 2) (law S n) ∧
        (∫ W, (executedAverage S n c ψ W) ^ 2 ∂law S n) ≤ V := by
  obtain ⟨M, hM⟩ := uniform_moments_pl (R := R) S P
  let e := pψ * 2 + 1
  let G := (|ψ 0| + |Lψ|) ^ 2 * ((T : ℝ) + 1) ^ e
  have hG : 0 ≤ G := by
    dsimp [G]
    positivity
  refine ⟨max 0 (G * (1 + ∑ j : Fin T, M j (e + 1))), le_max_left _ _, ?_⟩
  intro n N hn
  -- The square needs empirical moments of order 2pψ + 2 in every instruction.
  have hpt (W : WIdx S n → ℝ) : (executedAverage S n c ψ W) ^ 2 ≤
      G * (1 + ∑ j : Fin T, empMoment S n W j (e + 1)) := by
    simpa only [sub_zero, one_add_one_eq_two, sq_abs] using
      pow_abs_empiricalAverage_sub_le S hψ 0 (hn.pos c) 1 W
  have hmom (j : Fin T) := hM n N hn j j.isLt (e + 1)
  have hsum : Integrable (fun W => ∑ j : Fin T, empMoment S n W j (e + 1)) (law S n) :=
    integrable_finsetSum _ fun j _ => (hmom j).1
  have hI : Integrable (fun W => G * (1 + ∑ j : Fin T, empMoment S n W j (e + 1))) (law S n) :=
    ((integrable_const 1).add hsum).const_mul G
  -- Continuity gives measurability, and the integrable sum dominates the square.
  have hc : Continuous (executedAverage S n c ψ) := continuous_empiricalAverage S P hψ.continuous c
  have hi : Integrable (fun W => (executedAverage S n c ψ W) ^ 2) (law S n) :=
    hI.mono' (hc.pow 2).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact hpt W)
  refine ⟨hi, (integral_mono hi hI hpt).trans ?_⟩
  apply le_trans ?_ (le_max_right _ _)
  -- Integrate the finite sum and use each instruction's uniform moment bound.
  rw [integral_const_mul, integral_add (integrable_const 1) hsum,
    integral_finsetSum _ fun j _ => (hmom j).1, integral_const, probReal_univ, one_smul]
  gcongr with j
  exact (hmom j).2

private theorem abs_mean_sub_le_of_eqOn {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {A F : Ω → ℝ} {G : Set Ω} {K : ℝ}
    (hG : MeasurableSet G) (heq : Set.EqOn F A G) (hA : MemLp A 2 μ)
    (hF : AEStronglyMeasurable F μ) (hK : ∀ x, |F x| ≤ K) :
    |(∫ x, A x ∂μ) - ∫ x, F x ∂μ| ≤
      Real.sqrt (∫ x, A x ^ 2 ∂μ) * Real.sqrt (μ.real Gᶜ) + K * μ.real Gᶜ := by
  have hKn : ∀ x, ‖F x‖ ≤ K := fun x => by simpa only [Real.norm_eq_abs] using hK x
  have hiA : Integrable A μ := hA.integrable (by norm_num)
  have hiF : Integrable F μ := Integrable.of_bound hF K (ae_of_all μ hKn)
  -- Cancel the common integral on the good event.
  rw [← integral_add_compl hG hiA, ← integral_add_compl hG hiF,
    setIntegral_congr_fun (μ := μ) hG heq, add_sub_add_left_eq_sub, ← Real.norm_eq_abs]
  refine (norm_sub_le _ _).trans (add_le_add ?_ ?_)
  · -- Cauchy–Schwarz bounds the exceptional integral using the full second moment.
    have hcs := BlockDepthTwo.integral_abs_indicator_le hA hG.compl
    rw [integral_indicator hG.compl] at hcs
    rw [Real.norm_eq_abs]
    exact abs_integral_le_integral_abs.trans hcs
  · exact norm_setIntegral_le_of_norm_le_const (measure_lt_top μ Gᶜ) (fun x _ => hKn x)

/-- P72 (36) compares the two finite-width means by integrating on the exceptional set. -/
theorem localization_mean_error (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (s : ℕ) :
    ∃ E : ℝ, 0 ≤ E ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      |(∫ W, executedAverage S n c ψ W ∂law S n) -
        ∫ W, localizedAverage S n R (clippingHeight (p * T + pψ) N) c ψ W ∂law S n| ≤
        E * (N : ℝ) ^ (-(s : ℤ)) := by
  let d := p * T + pψ
  obtain ⟨V, hV, hmoment⟩ := balanced_average_second_moment S P hψ hR c
  obtain ⟨K, hK, hbound⟩ := localizedAverage_abs_le S hψ
  obtain ⟨D, hD, hfail⟩ := localization_failure_rate S P hR d (2 * (s + 1))
  refine ⟨Real.sqrt V * Real.sqrt D + K * D, by positivity, fun n N hn => ?_⟩
  let x : ℝ := N
  let B := clippingHeight d N
  let G := localizationEvent S n R B T
  let A := executedAverage S n c ψ
  let F := localizedAverage S n R B c ψ
  let μ := law S n
  have hx : 1 ≤ x := hn.one_le
  have hx0 : 0 < x := zero_lt_one.trans_le hx
  have hB : 1 ≤ B := Real.one_le_rpow hx (by positivity : 0 ≤ 1 / (4 * ((d : ℝ) + 1)))
  have hB0 : 0 ≤ B := zero_le_one.trans hB
  -- The coordinate constraints are finite intersections of measurable comparisons.
  have hG : MeasurableSet G := by
    unfold G localizationEvent
    refine (measurableSet_operatorEvent S n _).inter ?_
    simp only [Set.setOf_forall]
    exact MeasurableSet.iInter fun k => MeasurableSet.iInter fun i =>
      measurableSet_le (P.continuous_outVec n k.isLt i).abs.measurable measurable_const
  obtain ⟨hiA, hVn⟩ := hmoment n N hn
  have hA : MemLp A 2 μ :=
    (memLp_two_iff_integrable_sq
      (continuous_empiricalAverage S (N := n) P hψ.continuous c).aestronglyMeasurable).2 hiA
  -- The clipped execution is continuous in the projected seed.
  have htest : Continuous (clipTest B ψ) := hψ.continuous.comp
    (continuous_pi fun j => continuous_const.max (continuous_const.min (continuous_apply j)))
  have hproj : Continuous (projectedWeights S n R) :=
    (PiLp.continuous_ofLp 2 _).comp
      ((spectralProjection_retraction S n R).1.continuous.comp (PiLp.continuous_toLp 2 _))
  have hF : Continuous F :=
    (continuous_empiricalAverage (S.clipped B) (N := n) (P.clipped hB0).toPL htest c).comp hproj
  -- Write the exceptional probability with a real exponent for the two rate comparisons.
  let t := -(2 * ((s : ℝ) + 1))
  have hmass : μ.real Gᶜ ≤ D * x ^ t := by
    have h : μ.real Gᶜ ≤ D * x ^ (-((2 * (s + 1) : ℕ) : ℤ)) :=
      ENNReal.toReal_le_of_le_ofReal (mul_nonneg hD (zpow_nonneg hx0.le _)) (hfail n N hn)
    rw [← Real.rpow_neg_natCast] at h
    simpa only [t, Nat.cast_mul, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat] using h
  have hsqrt : Real.sqrt (μ.real Gᶜ) ≤ Real.sqrt D * x ^ (-(s : ℝ)) := by
    calc
      _ ≤ Real.sqrt (D * x ^ t) := Real.sqrt_le_sqrt hmass
      _ = Real.sqrt D * x ^ (t * (1 / 2)) := by
        rw [Real.sqrt_mul hD, Real.sqrt_eq_rpow (x ^ t), Real.rpow_mul hx0.le t (1 / 2)]
      _ ≤ _ := by
        apply mul_le_mul_of_nonneg_left _ (Real.sqrt_nonneg D)
        apply Real.rpow_le_rpow_of_exponent_le hx
        dsimp only [t]
        linarith only []
  -- The test degree costs at most a quarter power of the width in (35).
  have hheight : B ^ (pψ + 1) ≤ x ^ (1 / 4 : ℝ) := by
    have hp : (pψ : ℝ) ≤ (d : ℝ) := by exact_mod_cast (Nat.le_add_left pψ (p * T))
    change (x ^ (1 / (4 * ((d : ℝ) + 1)))) ^ (pψ + 1) ≤ _
    rw [← Real.rpow_mul_natCast hx0.le]
    apply Real.rpow_le_rpow_of_exponent_le hx
    rw [div_mul_eq_mul_div, one_mul, div_le_iff₀ (by positivity : (0 : ℝ) < 4 * ((d : ℝ) + 1)),
      Nat.cast_add, Nat.cast_one]
    linarith only [hp]
  have hclip : B ^ (pψ + 1) * μ.real Gᶜ ≤ D * x ^ (-(s : ℝ)) := by
    calc
      _ ≤ x ^ (1 / 4 : ℝ) * (D * x ^ t) :=
        mul_le_mul hheight hmass measureReal_nonneg (Real.rpow_nonneg hx0.le _)
      _ = D * x ^ (1 / 4 + t) := by
        rw [Real.rpow_add hx0 (1 / 4) t]
        ring
      _ ≤ _ := by
        apply mul_le_mul_of_nonneg_left _ hD
        apply Real.rpow_le_rpow_of_exponent_le hx
        dsimp only [t]
        linarith only [Nat.cast_nonneg (α := ℝ) s]
  -- Factor the common inverse power out of the two exceptional-set bounds.
  calc
    _ ≤ Real.sqrt (∫ W, A W ^ 2 ∂μ) * Real.sqrt (μ.real Gᶜ) +
          K * B ^ (pψ + 1) * μ.real Gᶜ :=
      abs_mean_sub_le_of_eqOn hG (localizedAverage_eq_on S P n c R hB0) hA
        hF.aestronglyMeasurable (hbound n c R B hB)
    _ ≤ Real.sqrt V * (Real.sqrt D * x ^ (-(s : ℝ))) + K * (D * x ^ (-(s : ℝ))) := by
      rw [mul_assoc K]
      exact add_le_add (mul_le_mul (Real.sqrt_le_sqrt hVn) hsqrt
        (Real.sqrt_nonneg _) (Real.sqrt_nonneg V)) (mul_le_mul_of_nonneg_left hclip hK)
    _ = (Real.sqrt V * Real.sqrt D + K * D) * x ^ (-(s : ℤ)) := by
      rw [Real.rpow_neg_natCast x s]
      ring

/-- Markov's inequality applied to P72 Lemma 10 on the Euclidean raw weight space. -/
theorem gaussian_seed_lipschitz_tail (n : C → ℕ) {F : (WIdx S n → ℝ) → ℝ} {D u : ℝ}
    (hD : 0 ≤ D) (hu : 0 < u)
    (hF : ∀ W W', |F W - F W'| ≤ D * Real.sqrt (∑ i, (W i - W' i) ^ 2))
    (k : ℕ) (hk : 1 ≤ k) :
    law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} ≤
      ENNReal.ofReal (((k : ℝ) * D / u) ^ (2 * k)) := by
  let e := MeasurableEquiv.toLp 2 (WIdx S n → ℝ)
  let μ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (WIdx S n))
  let G : EuclideanSpace ℝ (WIdx S n) → ℝ := F ∘ e.symm
  have hμ : (law S n).map e = μ := map_law_toLp S
  -- In Euclidean coordinates the raw seed distance gives a global Lipschitz bound.
  have hG : LipschitzWith ⟨D, hD⟩ G := by
    have hOn : LipschitzOnWith ⟨D, hD⟩ G Set.univ :=
      lipschitzOnWith_ofLp S (A := Set.univ) (f := F) hD (fun W _ W' _ => hF W W')
    exact lipschitzOnWith_univ.mp hOn
  let m := ∫ x, G x ∂μ
  have hm : m = ∫ W, F W ∂law S n := by
    simp only [m, ← hμ, integral_map_equiv, G, Function.comp_apply, e.symm_apply_apply]
  -- The even power removes the absolute value in the Gaussian moment estimate.
  have hmoment : (∫ x, |G x - m| ^ (2 * k) ∂μ) ≤ ((k : ℝ) * D) ^ (2 * k) := by
    simp only [(even_two_mul k).pow_abs]
    exact Poincare.integral_centered_pow_le_of_lipschitzWith
      (E := EuclideanSpace ℝ (WIdx S n)) (f := G) (K := ⟨D, hD⟩) hG k hk
  calc
    law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} = μ {x | u ≤ |G x - m|} := by
      simp only [hm, ← hμ, e.map_apply, Set.preimage_ofPred_eq, G, Function.comp_apply,
        e.symm_apply_apply]
    _ ≤ μ {x | u ^ (2 * k) ≤ |G x - m| ^ (2 * k)} :=
      measure_mono fun x hx => pow_le_pow_left₀ hu.le hx _
    -- Apply Markov at the powered threshold.
    _ ≤ ENNReal.ofReal ((∫ x, |G x - m| ^ (2 * k) ∂μ) / u ^ (2 * k)) :=
      Programs.Univ.meas_ge_le_ofReal_integral
        (Poincare.integrable_abs_pow (E := EuclideanSpace ℝ (WIdx S n)) hG m (2 * k))
        (fun x => pow_nonneg (abs_nonneg _) _) (pow_pos hu _)
    _ ≤ _ := by
      rw [div_pow]
      exact ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hmoment (pow_pos hu _).le)

/-- The clipping height in P72 (34) makes the Gaussian moment of order (4s) sufficient in (37). -/
theorem localized_centered_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {u : ℝ} (hu : 0 < u) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      let F := localizedAverage S n R (clippingHeight (p * T + pψ) N) c ψ
      law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} ≤
        ENNReal.ofReal (K * (N : ℝ) ^ (-(s : ℤ))) := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · refine ⟨1, zero_le_one, fun n N _ => ?_⟩
    simp only [Nat.cast_zero, neg_zero, zpow_zero, mul_one, ENNReal.ofReal_one]
    exact prob_le_one
  obtain ⟨H, hH, hLip⟩ := localizedAverage_lipschitz S P hψ hR c
  let d := p * T + pψ
  let k := 2 * s
  have hk : 1 ≤ k := by
    change 1 ≤ 2 * s
    omega
  refine ⟨((k : ℝ) * H / u) ^ (2 * k), by positivity, fun n N hn => ?_⟩
  let B := clippingHeight d N
  let a := (N : ℝ) ^ (-(1 / 4) : ℝ)
  have hN : 0 < (N : ℝ) := lt_of_lt_of_le zero_lt_one hn.one_le
  have hB : 1 ≤ B :=
    Real.one_le_rpow hn.one_le (show 0 ≤ 1 / (4 * ((d : ℝ) + 1)) by positivity)
  -- The clipping cost has exponent d / (4(d + 1)), at most one quarter.
  have hBpow : B ^ d ≤ (N : ℝ) ^ (1 / 4 : ℝ) := by
    dsimp only [B, clippingHeight]
    rw [← Real.rpow_mul_natCast hN.le]
    apply Real.rpow_le_rpow_of_exponent_le hn.one_le
    rw [div_mul_eq_mul_div₀, div_le_iff₀ (by positivity : (0 : ℝ) < 4 * ((d : ℝ) + 1))]
    linarith
  have hfactor : H * B ^ d / Real.sqrt N ≤ H * a := by
    calc
      H * B ^ d / Real.sqrt N ≤ H * (N : ℝ) ^ (1 / 4 : ℝ) / Real.sqrt N :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hBpow hH) (Real.sqrt_nonneg _)
      _ = H * a := by
        -- Combine the two width powers by subtracting their real exponents.
        dsimp only [a]
        rw [Real.sqrt_eq_rpow, mul_div_assoc, ← Real.rpow_sub hN,
          show (1 / 4 : ℝ) - 1 / 2 = -(1 / 4) by norm_num]
  -- Averaging leaves a factor N^(-1/4) in the Lipschitz constant.
  have htail := gaussian_seed_lipschitz_tail S n (F := localizedAverage S n R B c ψ)
    (mul_nonneg hH (show 0 ≤ a from Real.rpow_nonneg hN.le _)) hu
    (fun W W' => (hLip n N hn B hB W W').trans
      (mul_le_mul_of_nonneg_right hfactor (Real.sqrt_nonneg _))) k hk
  -- Raising the width factor to the Gaussian moment order 2k = 4s gives N^(-s).
  have ha : a ^ (2 * k) = (N : ℝ) ^ (-(s : ℤ)) := by
    have he : (-(1 / 4) : ℝ) * ((2 * k : ℕ) : ℝ) = -(s : ℝ) := by
      simp only [k, Nat.cast_mul, Nat.cast_ofNat]
      ring
    -- Convert to an integer power only after combining the real exponents.
    calc
      a ^ (2 * k) = (N : ℝ) ^ ((-(1 / 4) : ℝ) * ((2 * k : ℕ) : ℝ)) :=
        (Real.rpow_mul_natCast hN.le (-(1 / 4)) (2 * k)).symm
      _ = (N : ℝ) ^ (-(s : ℝ)) := by rw [he]
      _ = (N : ℝ) ^ (-(s : ℤ)) := Real.rpow_neg_natCast (N : ℝ) s
  refine htail.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  rw [show (k : ℝ) * (H * a) / u = ((k : ℝ) * H / u) * a by ring, mul_pow, ha]

/-- P72 Proposition 11 (37) controls deviations from the finite-width mean at every positive balanced width. -/
theorem balanced_centered_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      law S n {W | ε ≤ |executedAverage S n c ψ W - ∫ W', executedAverage S n c ψ W' ∂law S n|} ≤
        ENNReal.ofReal (K * (N : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨D, hD, hbad⟩ := localization_failure_rate S P hR (p * T + pψ) s
  obtain ⟨E, hE, hmean⟩ := localization_mean_error S P hψ hR c s
  obtain ⟨K, hK, htail⟩ := localized_centered_rate S P hψ hR c (half_pos hε) s
  refine ⟨D + K + 2 * E / ε, by positivity, fun n N hn => ?_⟩
  let a := (N : ℝ) ^ (-(s : ℤ))
  let B := clippingHeight (p * T + pψ) N
  let A := executedAverage S n c ψ
  let F := localizedAverage S n R B c ψ
  let G := localizationEvent S n R B T
  have ha : 0 ≤ a := by
    dsimp [a]
    positivity
  have hB : 0 ≤ B := Real.rpow_nonneg (Nat.cast_nonneg _) _
  by_cases h : |(∫ W, A W ∂law S n) - ∫ W, F W ∂law S n| < ε / 2
  · have hin : {W | ε ≤ |A W - ∫ W', A W' ∂law S n|} ⊆
        Gᶜ ∪ {W | ε / 2 ≤ |F W - ∫ W', F W' ∂law S n|} := by
      intro W hW
      by_cases hg : W ∈ G
      · right
        have he : F W = A W := localizedAverage_eq_on S P n c R hB hg
        have ht := abs_sub_le (A W) (∫ W', F W' ∂law S n) (∫ W', A W' ∂law S n)
        rw [abs_sub_comm (∫ W', F W' ∂law S n) (∫ W', A W' ∂law S n)] at ht
        change ε ≤ |A W - ∫ W', A W' ∂law S n| at hW
        change ε / 2 ≤ |F W - ∫ W', F W' ∂law S n|
        rw [he]
        linarith
      · exact Or.inl hg
    refine (measure_mono hin).trans ((measure_union_le _ _).trans ?_)
    refine (add_le_add (hbad n N hn) (htail n N hn)).trans ?_
    change ENNReal.ofReal (D * a) + ENNReal.ofReal (K * a) ≤ _
    rw [← ENNReal.ofReal_add (mul_nonneg hD ha) (mul_nonneg hK ha)]
    apply ENNReal.ofReal_le_ofReal
    change D * a + K * a ≤ (D + K + 2 * E / ε) * a
    rw [← add_mul]
    exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (by positivity)) ha
  · have he : ε / 2 ≤ E * a := (le_of_not_gt h).trans (hmean n N hn)
    have hone : 1 ≤ (2 * E / ε) * a := by
      -- Clear the positive threshold and double the bound for half the threshold.
      rw [div_mul_eq_mul_div, le_div_iff₀ hε, one_mul, mul_assoc]
      calc
        ε = 2 * (ε / 2) := by ring
        _ ≤ 2 * (E * a) := mul_le_mul_of_nonneg_left he (by norm_num)
    refine (prob_le_one).trans (ENNReal.one_le_ofReal.mpr (hone.trans ?_))
    exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_left (add_nonneg hD hK)) ha

end TensorEngine.VardimRate
