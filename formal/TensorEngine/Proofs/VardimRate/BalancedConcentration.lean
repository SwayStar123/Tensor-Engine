import TensorEngine.Proofs.BlockDepthTwo.EventMean
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.ProgramsModes.ClassRows
import TensorEngine.Proofs.ProgramsModes.VarDim
import TensorEngine.Proofs.VardimRate.BalancedProjection

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {T p : ℕ} {L R : ℝ}

/-- Two means agree up to the second moment and the bound on the exceptional set where the integrands differ. -/
theorem abs_mean_sub_le_of_eqOn {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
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

omit [DecidableEq C] in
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

open ProgramsModes

variable {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}

/-- The clipped program and test (moment reads included) averaged at the projected seed. -/
def projectedClassAverage (c : C) (N : C → ℕ) (R U : ℝ) (f : (Fin (T + T) → ℝ) → ℝ)
    (W : WIdx S N → ℝ) : ℝ :=
  classAverage (S.clipped U) T c N (clipTest U f) (projectedWeights S N R W)

/-- The surrogate is globally Lipschitz with constant `O((1 + U)^e / √ν)` throughout the box. -/
theorem projectedClassAverage_lipschitz (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (c : C) (R : ℝ) :
    ∃ H : ℝ, 0 ≤ H ∧ ∃ e : ℕ, ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 1 ≤ U → ∀ W W',
      |projectedClassAverage S c N R U f W - projectedClassAverage S c N R U f W'| ≤
        H * (1 + U) ^ e / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  obtain ⟨H, e, h⟩ := clippedClassAverage_lipschitz P c R _ (Kstar_nonneg R ((S.M : ℝ) + 1)) f Lf pf hf
  refine ⟨|H|, abs_nonneg H, e, fun N ν U hB hU W W' => ?_⟩
  refine (h N ν U hB hU _ (projectedWeights_mem S N R W) _ (projectedWeights_mem S N R W')).trans ?_
  have hU0 : 0 ≤ 1 + U := by linarith
  exact mul_le_mul (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self H) (pow_nonneg hU0 e))
    (Real.sqrt_nonneg _)) (projectedWeights_dist_le S N R W W') (Real.sqrt_nonneg _) (by positivity)

/-- On the operator and bounded-read events the surrogate is the class average itself. -/
theorem projectedClassAverage_eq {N : C → ℕ} {R U : ℝ} (hU : 0 ≤ U) {W : WIdx S N → ℝ}
    (hW : W ∈ operatorEvent S N (Kstar R ((S.M : ℝ) + 1)) ∩ boundedReads S T N U) (c : C)
    (f : (Fin (T + T) → ℝ) → ℝ) : projectedClassAverage S c N R U f W = classAverage S T c N f W := by
  rw [projectedClassAverage, projectedWeights_eq S N hW.1, classAverage_clipped_eq hU hW.2]

/-- Clipping bounds the surrogate everywhere by `O(U^(pf+1))`. -/
theorem abs_projectedClassAverage_le (hf : Limits.PseudoLipschitz f Lf pf) (c : C) (N : C → ℕ) (R : ℝ) {U : ℝ}
    (hU : 1 ≤ U) (W : WIdx S N → ℝ) :
    |projectedClassAverage S c N R U f W| ≤ (|f 0| + |Lf|) * 2 ^ (pf + 1) * U ^ (pf + 1) := by
  have hU0 : 0 ≤ U := zero_le_one.trans hU
  have hrow (u : Fin (T + T) → ℝ) : |clipTest U f u| ≤ (|f 0| + |Lf|) * 2 ^ (pf + 1) * U ^ (pf + 1) := by
    calc
      |clipTest U f u| ≤ (|f 0| + |Lf|) * (1 + ‖fun j => Limits.clip U (u j)‖) ^ (pf + 1) := hf.growth _
      _ ≤ (|f 0| + |Lf|) * (2 * U) ^ (pf + 1) := mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (by linarith only [hU, Limits.norm_clip_le hU0 u]) _) (by positivity)
      _ = _ := by rw [mul_pow, ← mul_assoc]
  exact Programs.Univ.abs_avg_le (by positivity) fun i => hrow _

/-- The bounded-read event of a jointly continuous program is measurable. -/
theorem measurableSet_boundedReads (P : FeedbackPLProgram S T L p) (N : C → ℕ) (U : ℝ) :
    MeasurableSet (boundedReads S T N U) := by
  have hφ := fun k (hk : k < T) => P.continuous_input hk
  have hψ := fun b (hb : b < T) => P.continuous_moment hb
  simp only [boundedReads, Set.ofPred_forall, Set.ofPred_and]
  exact MeasurableSet.iInter fun k => (measurableSet_le (continuous_outMoment_of N hφ hψ k.isLt).abs.measurable
    measurable_const).inter (MeasurableSet.iInter fun i =>
      measurableSet_le (continuous_outVec_of N hφ hψ k.isLt i).abs.measurable measurable_const)

omit [DecidableEq C] in
/-- The operator tail e^(-2ν) is `O(ν^(-a))` at every order. -/
theorem operatorEvent_compl_rate {N : C → ℕ} {ν : ℝ} (hB : Balanced N R ν) (a : ℕ) :
    law S N (operatorEvent S N (Kstar R ((S.M : ℝ) + 1)))ᶜ ≤ ENNReal.ofReal ((a : ℝ) ^ a * ν ^ (-(a : ℤ))) := by
  have hν : 0 < ν := zero_lt_one.trans_le hB.one_le
  have hνa : 0 < ν ^ a := pow_pos hν a
  have hexp : 1 / 2 * Real.exp (-(2 * ν)) ≤ (a : ℝ) ^ a * ν ^ (-(a : ℤ)) := by
    have h := pow_mul_exp_neg_le_pow a (ν := 2 * ν) (by positivity)
    have h2 : ν ^ a ≤ (2 * ν) ^ a := pow_le_pow_left₀ hν.le (by linarith) a
    rw [zpow_neg, zpow_natCast, ← div_eq_mul_inv, le_div_iff₀ hνa]
    nlinarith [Real.exp_pos (-(2 * ν)), mul_le_mul_of_nonneg_right h2 (Real.exp_pos (-(2 * ν))).le]
  exact (operatorEvent_compl_Kstar S N hB (J := (S.M : ℝ) + 1) (le_add_of_nonneg_right zero_le_one)
    (le_add_of_nonneg_left (Nat.cast_nonneg _))).trans (ENNReal.ofReal_le_ofReal hexp)

/-- The operator tail and Markov on the read moments: the surrogate disagrees with the average with probability
    `O(ν^(-a))` once `U^q ≥ ν^(a+1)`. -/
theorem feedback_localization_failure (P : FeedbackPLProgram S T L p) (hR : 1 ≤ R) (q a : ℕ) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 0 < U → ν ^ (a + 1) ≤ U ^ q →
      law S N (operatorEvent S N (Kstar R ((S.M : ℝ) + 1)) ∩ boundedReads S T N U)ᶜ ≤
        ENNReal.ofReal (D * ν ^ (-(a : ℤ))) := by
  obtain ⟨H, hH, hreads⟩ := boundedReads_compl_le P R q
  refine ⟨(a : ℝ) ^ a + R * H, by positivity, fun N ν U hB hU hq => ?_⟩
  have hν : 0 < ν := zero_lt_one.trans_le hB.one_le
  have hinv : ν ^ (-(a : ℤ)) = (ν ^ a)⁻¹ := by rw [zpow_neg, zpow_natCast]
  -- The cutoff's q-th power pays for the width factor of the union over coordinates.
  have hread : R * ν * H / U ^ q ≤ R * H * ν ^ (-(a : ℤ)) := by
    rw [hinv, div_le_iff₀ (pow_pos hU q)]
    calc
      R * ν * H = R * H * (ν ^ a)⁻¹ * ν ^ (a + 1) := by
        field_simp
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hq (by positivity)
  rw [Set.compl_inter]
  refine (measure_union_le _ _).trans ((add_le_add (operatorEvent_compl_rate S hB a)
    ((hreads N ν U hB hU).trans (ENNReal.ofReal_le_ofReal hread))).trans_eq ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_mul]

/-- P72 Proposition 11 (37) for jointly pseudo-Lipschitz feedback and tests that read the moments: tails around
    the finite-width mean at every order, uniformly over a balanced box. -/
theorem feedback_balanced_centered_rate (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν →
      law S N {W | ε ≤ |classAverage S T c N f W - ∫ W', classAverage S T c N f W' ∂law S N|} ≤
        ENNReal.ofReal (K * ν ^ (-(s : ℤ))) := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · refine ⟨1, zero_le_one, fun N ν _ => ?_⟩
    simp only [Nat.cast_zero, neg_zero, zpow_zero, mul_one, ENNReal.ofReal_one]
    exact prob_le_one
  obtain ⟨H, hH, e, hLip⟩ := projectedClassAverage_lipschitz S P hf c R
  let d : ℕ := e + pf + 1
  let δ : ℝ := 1 / (4 * d)
  let a : ℕ := 2 * s + 2
  obtain ⟨D, hD, hfail⟩ := feedback_localization_failure S P hR (4 * d * (2 * s + 3)) a
  obtain ⟨V, hV⟩ := classAverage_moment_bound c P R hf 0 1
  let k := 2 * s
  let Kb := (|f 0| + |Lf|) * 2 ^ (pf + 1)
  let E := Real.sqrt V * Real.sqrt D + Kb * D
  let Kt := ((k : ℝ) * (H * 2 ^ e) / (ε / 2)) ^ (2 * k)
  refine ⟨D + Kt + 2 * E / ε, by positivity, fun N ν hB => ?_⟩
  have hν1 : 1 ≤ ν := hB.one_le
  have hν : 0 < ν := zero_lt_one.trans_le hν1
  have hd : (0 : ℝ) < d := by positivity
  let U := ν ^ δ
  have hU : 1 ≤ U := Real.one_le_rpow hν1 (by positivity)
  have hU0 : 0 < U := zero_lt_one.trans_le hU
  -- Powers of the cutoff in powers of ν.
  have hUpow (m : ℕ) : U ^ m = ν ^ (m / (4 * d : ℝ)) := by
    rw [← Real.rpow_mul_natCast hν.le]
    congr 1
    simp only [δ]
    ring
  have hδ (m : ℕ) (hm : m ≤ d) : (m : ℝ) / (4 * d) ≤ 1 / 4 := by
    rw [div_le_iff₀ (by positivity)]
    have : (m : ℝ) ≤ d := by exact_mod_cast hm
    linarith
  let x := ν ^ (-(s : ℤ))
  have hx : 0 ≤ x := zpow_nonneg hν.le _
  have hxa : ν ^ (-(a : ℤ)) ≤ x := zpow_le_zpow_right₀ hν1 (by omega)
  -- (a) The surrogate agrees with the average off an O(ν^(-a)) event.
  let G := operatorEvent S N (Kstar R ((S.M : ℝ) + 1)) ∩ boundedReads S T N U
  have hq : ν ^ (a + 1) ≤ U ^ (4 * d * (2 * s + 3)) := by
    rw [hUpow, ← Real.rpow_natCast]
    apply Real.rpow_le_rpow_of_exponent_le hν1
    rw [le_div_iff₀ (by positivity)]
    push_cast [a]
    nlinarith
  have hG := hfail N ν U hB hU0 hq
  -- (b) The surrogate is Lipschitz with constant H 2^e ν^(-1/4).
  let A := classAverage S T c N f
  let F := projectedClassAverage S c N R U f
  have hFlip (W W' : WIdx S N → ℝ) : |F W - F W'| ≤ H * 2 ^ e * ν ^ (-(1 / 4) : ℝ) *
      Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
    refine (hLip N ν U hB hU W W').trans (mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _))
    have h1 : (1 + U) ^ e ≤ 2 ^ e * ν ^ ((e : ℝ) / (4 * d)) := by
      rw [← hUpow, ← mul_pow]
      exact pow_le_pow_left₀ (by linarith) (by linarith) e
    have h2 : ν ^ ((e : ℝ) / (4 * d)) / Real.sqrt ν ≤ ν ^ (-(1 / 4) : ℝ) := by
      rw [Real.sqrt_eq_rpow, ← Real.rpow_sub hν]
      exact Real.rpow_le_rpow_of_exponent_le hν1 (by linarith [hδ e (by omega)])
    calc
      H * (1 + U) ^ e / Real.sqrt ν ≤ H * (2 ^ e * ν ^ ((e : ℝ) / (4 * d))) / Real.sqrt ν :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left h1 hH) (Real.sqrt_nonneg _)
      _ = H * 2 ^ e * (ν ^ ((e : ℝ) / (4 * d)) / Real.sqrt ν) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by positivity)
  -- (c) The Gaussian Poincaré tail of the surrogate at order 2k = 4s.
  have htail := gaussian_seed_lipschitz_tail S N (F := F) (by positivity) (half_pos hε) hFlip k
    (by omega)
  have hpow : (ν ^ (-(1 / 4) : ℝ)) ^ (2 * k) = x := by
    rw [← Real.rpow_mul_natCast hν.le]
    change _ = ν ^ (-(s : ℤ))
    rw [← Real.rpow_intCast]
    congr 1
    simp only [k]
    push_cast
    ring
  have htail' : law S N {W | ε / 2 ≤ |F W - ∫ W', F W' ∂law S N|} ≤ ENNReal.ofReal (Kt * x) := by
    refine htail.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
    rw [← hpow, ← mul_pow]
    ring
  -- (d) The two finite-width means differ by O(ν^(-s)).
  have hmass : (law S N).real Gᶜ ≤ D * ν ^ (-(a : ℤ)) :=
    ENNReal.toReal_le_of_le_ofReal (mul_nonneg hD (zpow_nonneg hν.le _)) hG
  have hGm : MeasurableSet G :=
    (measurableSet_operatorEvent S N _).inter (measurableSet_boundedReads S P N U)
  have hAc : Continuous A := continuous_classAverage c (fun _ h => P.continuous_input h)
    (fun _ h => P.continuous_moment h) N hf.continuous
  obtain ⟨hAi, hAV⟩ := hV N ν hB
  simp only [sub_zero, one_add_one_eq_two, sq_abs] at hAi hAV
  have hA2 : MemLp A 2 (law S N) := (memLp_two_iff_integrable_sq hAc.aestronglyMeasurable).2 hAi
  have hFc : Continuous F := by
    have hproj : Continuous (projectedWeights S N R) :=
      (PiLp.continuous_ofLp 2 _).comp
        ((spectralProjection_retraction S N R).1.continuous.comp (PiLp.continuous_toLp 2 _))
    have hP' := P.clipped hU0.le
    exact (continuous_classAverage c (fun _ h => hP'.continuous_input h) (fun _ h => hP'.continuous_moment h) N
      (hf.continuous.comp (continuous_pi fun j =>
        continuous_const.max (continuous_const.min (continuous_apply j))))).comp hproj
  have hcmp := abs_mean_sub_le_of_eqOn hGm (fun W hW => projectedClassAverage_eq S hU0.le hW c f) hA2
    hFc.aestronglyMeasurable (abs_projectedClassAverage_le S hf c N R hU)
  have hsqrt : Real.sqrt ((law S N).real Gᶜ) ≤ Real.sqrt D * x := by
    have h : Real.sqrt (D * ν ^ (-(a : ℤ))) = Real.sqrt D * ν ^ (-((s + 1 : ℕ) : ℤ)) := by
      rw [Real.sqrt_mul hD, ← Real.sqrt_sq (zpow_nonneg hν.le (-((s + 1 : ℕ) : ℤ))), ← zpow_natCast,
        ← zpow_mul]
      congr 3
      push_cast [a]
      ring
    refine (Real.sqrt_le_sqrt hmass).trans (h.le.trans (mul_le_mul_of_nonneg_left
      (zpow_le_zpow_right₀ hν1 (by omega)) (Real.sqrt_nonneg D)))
  have hclip : U ^ (pf + 1) * (law S N).real Gᶜ ≤ D * x := by
    have hUν : U ^ (pf + 1) ≤ ν := by
      rw [hUpow]
      exact (Real.rpow_le_rpow_of_exponent_le hν1 ((hδ (pf + 1) (by omega)).trans (by norm_num))).trans_eq
        (Real.rpow_one ν)
    have hνa : ν * ν ^ (-(a : ℤ)) ≤ x := by
      rw [← zpow_one_add₀ hν.ne']
      exact zpow_le_zpow_right₀ hν1 (by omega)
    calc
      _ ≤ ν * (D * ν ^ (-(a : ℤ))) := mul_le_mul hUν hmass measureReal_nonneg hν.le
      _ = D * (ν * ν ^ (-(a : ℤ))) := by ring
      _ ≤ D * x := mul_le_mul_of_nonneg_left hνa hD
  have hmean : |(∫ W, A W ∂law S N) - ∫ W, F W ∂law S N| ≤ E * x := by
    refine hcmp.trans ?_
    calc
      _ ≤ Real.sqrt V * (Real.sqrt D * x) + Kb * (D * x) := by
        rw [mul_assoc Kb]
        exact add_le_add (mul_le_mul (Real.sqrt_le_sqrt hAV) hsqrt (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
          (mul_le_mul_of_nonneg_left hclip (by positivity))
      _ = E * x := by ring
  -- (e) Either the means are close and both tails apply, or the bound exceeds one.
  by_cases h : |(∫ W, A W ∂law S N) - ∫ W, F W ∂law S N| < ε / 2
  · have hin : {W | ε ≤ |A W - ∫ W', A W' ∂law S N|} ⊆
        Gᶜ ∪ {W | ε / 2 ≤ |F W - ∫ W', F W' ∂law S N|} := by
      intro W hW
      by_cases hg : W ∈ G
      · right
        have he : F W = A W := projectedClassAverage_eq S hU0.le hg c f
        change ε ≤ |A W - ∫ W', A W' ∂law S N| at hW
        change ε / 2 ≤ |F W - ∫ W', F W' ∂law S N|
        rw [he]
        linarith [abs_sub_le (A W) (∫ W', F W' ∂law S N) (∫ W', A W' ∂law S N),
          abs_sub_comm (∫ W', F W' ∂law S N) (∫ W', A W' ∂law S N)]
      · exact Or.inl hg
    refine (measure_mono hin).trans ((measure_union_le _ _).trans ((add_le_add hG htail').trans ?_))
    rw [← ENNReal.ofReal_add (mul_nonneg hD (zpow_nonneg hν.le _)) (by positivity)]
    apply ENNReal.ofReal_le_ofReal
    nlinarith [mul_le_mul_of_nonneg_left hxa hD, mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * E / ε) hx]
  · have he : ε / 2 ≤ E * x := (le_of_not_gt h).trans hmean
    have hone : 1 ≤ (2 * E / ε) * x := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hε, one_mul, mul_assoc]
      linarith
    refine prob_le_one.trans (ENNReal.one_le_ofReal.mpr (hone.trans ?_))
    nlinarith [mul_nonneg (by positivity : (0 : ℝ) ≤ D + Kt) hx]

end TensorEngine.VardimRate
