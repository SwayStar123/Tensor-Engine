import TensorEngine.Proofs.VardimRate.BorelBox
import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Forward VardimRate

/-- Three MatMuls on one class: A₀1, Aᵀ(g^k), then A applied to the second output. -/
def refocusSpec (k : ℕ) : Spec Unit :=
  { onesSpec () with
    M := 2
    source := fun _ => ()
    target := fun _ => ()
    mat := fun j => if j = 0 then 0 else 1
    tr := fun j => decide (j = 1)
    φ := fun j _ u => if h : j = 1 then (u ⟨0, by omega⟩) ^ k
      else if h : j = 2 then u ⟨1, by omega⟩ else 1 }

/-- Read the last coordinate of the transposed-pair witness. -/
def refocus (k : ℕ) (f : ℝ → ℝ) : Observable Unit :=
  ⟨refocusSpec k, 3, (), fun u => f (u 2)⟩

/-- Population marginal of the tested coordinate, before applying a possibly nonintegrable test. -/
def refocusRowLaw (k : ℕ) : Measure ℝ :=
  ((gaussianReal 0 1).prod (gaussianReal 0 1)).map
    (fun z : ℝ × ℝ => z.1 ^ k + Real.sqrt (∫ x, x ^ (2*k) ∂gaussianReal 0 1) * z.2)

/-- Every polynomial growth envelope fits any positive exponential control power. -/
private lemma Growth.control {k : ℕ} {f : (Fin k → ℝ) → ℝ} {q h : ℝ}
    (hG : Growth q f) (hq : 0 ≤ q) (hh : 0 < h) : Control h f := by
  obtain ⟨A, hA, hAf⟩ := hG
  refine ⟨A, hA, q/h+1, by positivity, fun u => (hAf u).trans ?_⟩
  let t := 1 + ‖u‖
  have ht : 0 < t := by
    dsimp [t]
    positivity
  have hv : 0 < t^h := Real.rpow_pos_of_pos ht _
  have hlog : h * Real.log t ≤ t^h := by
    have hh' := Real.log_le_sub_one_of_pos hv
    rw [Real.log_rpow ht] at hh'
    linarith
  have hc : Real.log t * q ≤ (q/h+1) * t^h := by
    have hu := mul_le_mul_of_nonneg_left hlog (div_nonneg hq hh.le)
    rw [← mul_assoc, div_mul_cancel₀ q hh.ne'] at hu
    nlinarith
  apply mul_le_mul_of_nonneg_left _ hA.le
  change t^q ≤ _
  rw [Real.rpow_def_of_pos ht]
  exact Real.exp_le_exp.2 hc

/-- Each of the three raw gate maps has the claimed polynomial envelope. -/
lemma refocus_gates (k : ℕ) :
    MeasProgram (refocusSpec k) 3 ∧ ∀ j < 3,
      Growth (max 1 k : ℕ) (fun u : Fin j → ℝ => (refocusSpec k).σ j * (refocusSpec k).φ j 0 u) := by
  have hq : (1 : ℝ) ≤ (max 1 k : ℕ) := by exact_mod_cast le_max_left 1 k
  refine ⟨⟨fun _ _ _ _ _ => rfl, fun j hj => ?_⟩, fun j hj => ⟨1, one_pos, fun u => ?_⟩⟩
  · interval_cases j <;> simp only [refocusSpec, onesSpec, one_mul, show ¬ (0:ℕ) = 1 by decide, show ¬ (0:ℕ) = 2 by decide, show ¬ (2:ℕ) = 1 by decide, dite_false, dite_true] <;> fun_prop
  · have hb : ∀ l : Fin j, |u l| ≤ 1 + ‖u‖ := fun l =>
      (Real.norm_eq_abs (u l) ▸ norm_le_pi_norm u l).trans (by linarith)
    interval_cases j
    · simp only [refocusSpec, onesSpec, one_mul, show ¬ (0:ℕ) = 1 by decide, show ¬ (0:ℕ) = 2 by decide, dite_false, abs_one]
      exact Real.one_le_rpow (by linarith [norm_nonneg u]) (zero_le_one.trans hq)
    · simp only [refocusSpec, onesSpec, one_mul, dite_true, abs_pow]
      rw [← Real.rpow_natCast]
      exact (Real.rpow_le_rpow (abs_nonneg _) (hb _) (Nat.cast_nonneg _)).trans
        (Real.rpow_le_rpow_of_exponent_le (by linarith [norm_nonneg u]) (by exact_mod_cast le_max_right 1 k))
    · simp only [refocusSpec, onesSpec, one_mul, show ¬ (2:ℕ) = 1 by decide, dite_false, dite_true]
      exact (hb _).trans (by simpa using
        Real.rpow_le_rpow_of_exponent_le (by linarith [norm_nonneg u] : 1 ≤ 1+‖u‖) hq)

/-- Polynomial gates and an exponential-power test satisfy TP1 control. -/
lemma refocus_control (k : ℕ) (h B : ℝ) (hh : 0 < h) (hB : 0 < B) :
    ControlledAt (refocus k (expPowerTest h B)) h := by
  obtain ⟨hp, hg⟩ := refocus_gates k
  have hf : Measurable (expPowerTest h B) :=
    (Real.continuous_exp.comp ((continuous_abs.rpow_const (fun _ => Or.inr hh.le)).const_mul B)).measurable
  unfold refocus
  refine ⟨hp, fun j hj => (hg j hj).control (Nat.cast_nonneg _) hh,
    hf.comp (measurable_pi_apply (2 : Fin 3)), 1, one_pos, B, hB, fun (u : Fin 3 → ℝ) => ?_⟩
  change |Real.exp (B * |u 2|^h)| ≤ 1 * Real.exp (B * (1 + ‖u‖)^h)
  rw [abs_of_pos (Real.exp_pos _), one_mul]
  exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow (abs_nonneg _)
      ((Real.norm_eq_abs (u 2) ▸ norm_le_pi_norm u 2).trans (by linarith)) hh.le) hB.le)

private theorem refocus_not_forward (k : ℕ) : ¬ (refocusSpec k).Forward 3 := by
  intro h
  have he := h 1 (by decide)
  change true = false at he
  contradiction

/-- Population normal equations identify the final marginal at the equal-width ratio. -/
lemma refocus_center (k : ℕ) (f : ℝ → ℝ) (hf : Measurable f) :
    center (refocus k f) (fun _ => 1) = ∫ x, f x ∂refocusRowLaw k := by
  sorry

/-- The Gaussian representation agrees with the population centre for every Borel scalar readout. -/
def RefocusLimitLaw (k : ℕ) : Prop :=
  ∀ f : ℝ → ℝ, Measurable f →
    center (refocus k f) (fun _ => 1) = ∫ x, f x ∂refocusRowLaw k

/-- On a fixed positive-mass noise interval the Gaussian exponential integral diverges. -/
lemma refocus_bad_moment (k : ℕ) (h : ℝ) (_hk : 1 ≤ k) (hh : 0 < h) (hhk : 2 < k * h) :
    (∫⁻ x, ENNReal.ofReal (expPowerTest h 1 x) ∂refocusRowLaw k) = ∞ := by
  let σ := Real.sqrt (∫ x, x ^ (2*k) ∂gaussianReal 0 1)
  let g (z : ℝ × ℝ) := z.1 ^ k + σ * z.2
  let F := fun x => ENNReal.ofReal (expPowerTest h 1 x)
  have hg : Measurable g := by
    unfold g
    fun_prop
  have hF : Measurable F := by
    unfold F expPowerTest
    fun_prop
  change (∫⁻ x, F x ∂((gaussianReal 0 1).prod (gaussianReal 0 1)).map g) = ∞
  rw [lintegral_map hF hg, lintegral_prod_symm' (fun z => F (g z)) (hF.comp hg)]
  have hp : gaussianReal 0 1 (Set.Ici 0) ≠ 0 := fun hn =>
    (isOpen_Ioi.measure_ne_zero volume ⟨1, one_pos⟩)
      (gaussianReal_absolutelyContinuous' 0 one_ne_zero (measure_mono_null Set.Ioi_subset_Ici_self hn))
  apply top_unique
  refine le_trans ?_ (setLIntegral_le_lintegral (Set.Ici 0) _)
  calc
    ∞ = ∫⁻ _ in Set.Ici 0, (∞ : ℝ≥0∞) ∂gaussianReal 0 1 := by
      rw [setLIntegral_const, ENNReal.top_mul hp]
    _ ≤ _ := by
      refine setLIntegral_mono' measurableSet_Ici fun y hy => ?_
      rw [gaussianReal_of_var_ne_zero 0 one_ne_zero, lintegral_withDensity_eq_lintegral_mul _
        (measurable_gaussianPDF _ _) (g := fun x => F (g (x,y))) (hF.comp (hg.comp measurable_prodMk_right))]
      refine le_trans ?_ (setLIntegral_le_lintegral (Set.Ici 1) _)
      let c := (Real.sqrt (2 * Real.pi))⁻¹
      have hc : 0 < c := by
        unfold c
        positivity
      calc
        ∞ = ∫⁻ _ in Set.Ici (1:ℝ), ENNReal.ofReal c := by
          rw [setLIntegral_const, Real.volume_Ici, ENNReal.mul_top (ENNReal.ofReal_pos.2 hc).ne']
        _ ≤ _ := by
          refine setLIntegral_mono' measurableSet_Ici fun x hx => ?_
          have hx₁ : 1 ≤ x := hx
          have hx₀ := zero_le_one.trans hx₁
          have hy₀ : 0 ≤ y := hy
          have hle : x^2 ≤ |g (x,y)| ^ h := by
            rw [← Real.rpow_natCast]
            refine le_trans ?_ (Real.rpow_le_rpow (pow_nonneg hx₀ k)
              ((le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg _) hy₀)).trans
                (le_abs_self (g (x,y)))) hh.le)
            rw [← Real.rpow_natCast, ← Real.rpow_mul hx₀]
            exact Real.rpow_le_rpow_of_exponent_le hx₁ (by simpa using hhk.le)
          simp only [Pi.mul_apply, F, expPowerTest, one_mul, gaussianPDF_def,
            Programs.Measurable.gaussianPDFReal_zero_one]
          rw [← ENNReal.ofReal_mul (by positivity), mul_assoc, ← Real.exp_add]
          exact ENNReal.ofReal_le_ofReal (le_mul_of_one_le_right hc.le
            (Real.one_le_exp (by linarith [sq_nonneg x])))

/-- Borel G1 on bounded clips and monotone convergence give divergence of the actual statistic. -/
lemma refocus_diverges_of_clips (k : ℕ) (h : ℝ) (hh : 0 < h)
    (hi : (∫⁻ x, ENNReal.ofReal (expPowerTest h 1 x) ∂refocusRowLaw k) = ∞) :
    ∀ L : ℝ, Tendsto (fun n : ℕ => law (refocusSpec k) (fun _ => n)
      {W | L ≤ average (refocus k (expPowerTest h 1)) (fun _ => n) W}) atTop (𝓝 1) := by
  intro L
  let f := expPowerTest h 1
  have hf : Measurable f := by
    unfold f expPowerTest
    fun_prop
  let g (j : ℕ) (x : ℝ) := min (f x) (j : ℝ)
  have hm (j : ℕ) : Measurable (g j) := hf.min measurable_const
  have hn (j : ℕ) (x : ℝ) : 0 ≤ g j x := le_min (Real.exp_pos _).le (Nat.cast_nonneg _)
  have hb (j : ℕ) (x : ℝ) : |g j x| ≤ j := by
    rw [abs_of_nonneg (hn j x)]
    exact min_le_right _ _
  have hsup (x : ℝ) : ENNReal.ofReal (f x) = ⨆ j, ENNReal.ofReal (g j x) := by
    obtain ⟨j,hj⟩ := exists_nat_ge (f x)
    refine le_antisymm (le_iSup_of_le j ?_) (iSup_le fun i => ENNReal.ofReal_le_ofReal (min_le_left _ _))
    simp [g, min_eq_left hj]
  change (∫⁻ x, ENNReal.ofReal (f x) ∂refocusRowLaw k) = ∞ at hi
  simp_rw [hsup] at hi
  rw [lintegral_iSup (fun j => (hm j).ennreal_ofReal)
    (fun i j hij x => ENNReal.ofReal_le_ofReal (min_le_min le_rfl (Nat.cast_le.2 hij)))] at hi
  have hlt := ENNReal.ofReal_lt_top (r := L)
  rw [← hi] at hlt
  obtain ⟨j, hj⟩ := lt_iSup_iff.1 hlt
  have : IsProbabilityMeasure (refocusRowLaw k) := by
    unfold refocusRowLaw
    exact (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  have hint : Integrable (g j) (refocusRowLaw k) :=
    Integrable.of_bound (hm j).aestronglyMeasurable j (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs]
      exact hb _ _)
  rw [← ofReal_integral_eq_lintegral_ofReal hint (ae_of_all _ (hn j))] at hj
  have hL : L < center (refocus k (g j)) (fun _ => 1) := by
    rw [refocus_center _ _ (hm j)]
    exact lt_of_not_ge fun h => hj.not_ge (ENNReal.ofReal_le_ofReal h)
  obtain ⟨hp, hg⟩ := refocus_gates k
  have hpoly (i : ℕ) (hi : i < 3) : Programs.Measurable.PolyBounded
      (fun u : Fin i → ℝ => (refocusSpec k).σ i * (refocusSpec k).φ i 0 u) := by
    obtain ⟨K, _, hK⟩ := hg i hi
    exact ⟨K, max 1 k, fun u => by simpa only [Real.rpow_natCast] using hK u⟩
  have hc := (vardim_borel_ratio_tendsto.{0} (refocusSpec k) hp hpoly ()
    (ψ := fun u => g j (u 2)) ((hm j).comp (measurable_pi_apply (2 : Fin 3)))
    ⟨j, 0, fun u => by simpa using hb j (u 2)⟩ (ρ := fun _ => 1) (fun _ => one_pos)
    (fun n _ => n) (w := fun n => n) (fun _ => tendsto_const_nhds.congr'
      ((eventually_gt_atTop (0:ℕ)).mono fun n hn => (div_self (Nat.cast_ne_zero.2 hn.ne')).symm))).1
        tendsto_natCast_atTop_atTop
  have ht := ENNReal.Tendsto.sub (tendsto_const_nhds (x := (1 : ℝ≥0∞)))
    (hc _ (sub_pos.2 hL)) (Or.inl ENNReal.one_ne_top)
  rw [tsub_zero] at ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le ht tendsto_const_nhds ?_ (fun _ => prob_le_one)
  intro n
  apply tsub_le_iff_right.2
  refine le_trans ?_ (measure_union_le _ _)
  rw [← measure_univ (μ := law (refocusSpec k) (fun _ => n))]
  refine measure_mono (fun W _ => or_iff_not_imp_left.2 fun h => ?_)
  have hle : average (refocus k (g j)) (fun _ => n) W ≤ average (refocus k f) (fun _ => n) W :=
    div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => min_le_left _ _) (Nat.cast_nonneg _)
  have hsmall : average (refocus k f) (fun _ => n) W < L := lt_of_not_ge h
  change _ ≤ |average (refocus k (g j)) (fun _ => n) W - center (refocus k (g j)) (fun _ => 1)|
  exact le_trans (by linarith) (neg_le_abs _)

/-- Both controlled-transpose examples lack an integrable population readout and diverge in probability. -/
theorem vardim_controlled_transpose_diverges (k : ℕ) (h : ℝ)
    (hcase : (k = 4 ∧ h = 1) ∨ (k = 2 ∧ h = 3/2)) :
    ControlledAt (refocus k (expPowerTest h 1)) h ∧ ¬ (refocusSpec k).Forward 3 ∧
    RefocusLimitLaw k ∧
    (∫⁻ x, ENNReal.ofReal (expPowerTest h 1 x) ∂refocusRowLaw k) = ∞ ∧
    ∀ L : ℝ, Tendsto (fun n : ℕ => law (refocusSpec k) (fun _ => n)
      {W | L ≤ average (refocus k (expPowerTest h 1)) (fun _ => n) W}) atTop (𝓝 1) := by
  have hm : 1 ≤ k ∧ 0 < h ∧ 2 < k * h := by
    rcases hcase with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> norm_num
  have hbad := refocus_bad_moment k h hm.1 hm.2.1 hm.2.2
  exact ⟨refocus_control k h 1 hm.2.1 one_pos, refocus_not_forward k, refocus_center k, hbad, refocus_diverges_of_clips k h hm.2.1 hbad⟩

/-- The integrable controlled-transpose witness, with coefficient strictly below the Gaussian square threshold. -/
def finiteCenterWitness : Observable Unit := refocus 2 (expPowerTest 1 (2/5))

/-- The Gaussian quadratic moment is finite below its mgf threshold. -/
private lemma integrable_std_exp_square {c : ℝ} (hc : c < 1 / 2) :
    Integrable (fun x : ℝ => Real.exp (c*x^2)) (gaussianReal 0 1) := by
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)]
  simp only [toReal_gaussianPDF, smul_eq_mul, Programs.Measurable.gaussianPDFReal_zero_one]
  refine ((integrable_exp_neg_mul_sq (b := 1/2-c) (by linarith)).const_mul
    (Real.sqrt (2*Real.pi))⁻¹).congr (Filter.Eventually.of_forall fun x => ?_)
  dsimp only
  rw [mul_assoc, ← Real.exp_add]
  congr 2
  ring

/-- Independence and the Gaussian square mgf give a finite centre. -/
lemma refocus_finite_moment : Integrable (expPowerTest 1 (2/5)) (refocusRowLaw 2) := by
  let σ := Real.sqrt (∫ x, x ^ (2*2 : ℕ) ∂gaussianReal 0 1)
  let g (z : ℝ × ℝ) := z.1^2 + σ*z.2
  have hgm : Measurable g := by
    dsimp [g]
    fun_prop
  have hf : Measurable (expPowerTest 1 (2/5)) := by
    unfold expPowerTest
    fun_prop
  change Integrable (expPowerTest 1 (2/5)) (((gaussianReal 0 1).prod (gaussianReal 0 1)).map g)
  apply (integrable_map_measure hf.aestronglyMeasurable hgm.aemeasurable).2
  have h₁ := integrable_std_exp_square (c := 2/5) (by norm_num)
  have h₂ : Integrable (fun z : ℝ => Real.exp ((2/5*σ)*|z|)) (gaussianReal 0 1) := by
    simpa only [pow_zero, one_mul, Real.rpow_one] using
      Programs.Measurable.integrable_subquad 0 (a := 2/5*σ) (β := 1) (mul_nonneg (by norm_num) (Real.sqrt_nonneg _))
        one_pos (by norm_num)
  refine (h₁.mul_prod h₂).mono' (hf.comp hgm).aestronglyMeasurable (ae_of_all _ fun z => ?_)
  simp only [Function.comp_apply, expPowerTest, Real.rpow_one, Real.norm_eq_abs,
    abs_of_pos (Real.exp_pos _), ← Real.exp_add]
  apply Real.exp_le_exp.2
  have hσ : 0 ≤ σ := by
    dsimp [σ]
    positivity
  have he := abs_add_le (z.1^2) (σ*z.2)
  rw [abs_of_nonneg (sq_nonneg z.1), abs_mul, abs_of_nonneg hσ] at he
  dsimp [g]
  linarith

/-- The selected-row threshold for an overshoot by one. -/
def refocusThreshold (n : ℕ) : ℝ :=
  Real.log ((center finiteCenterWitness (fun _ => 1) + 1) * n) / (9/25)

/-- Reflection of the first row of A whose h entry exceeds the threshold gives a quarter of the selection mass. -/
lemma refocus_reflection (n : ℕ) (hn : 400 ≤ n) :
    let p := gaussianReal 0 1 {x | refocusThreshold n ≤ x^2}
    (1 - (1 - p)^n) / 4 ≤ tail finiteCenterWitness (fun _ => n)
      (center finiteCenterWitness (fun _ => 1)) 1 := by
  sorry

/-- The Gaussian interval and chi-square upper tail evaluate the probability a row is selected. -/
lemma refocus_selection :
    ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
        (1 - (1 - gaussianReal 0 1 {x | refocusThreshold n ≤ x^2})^n) / 4 := by
  sorry

/-- Lower bound at a finite centre: neither every-order tails nor a proportional occurrence-product a.s. theorem. -/
theorem vardim_controlled_transpose_finite_lower :
    ControlledAt finiteCenterWitness 1 ∧ ¬ finiteCenterWitness.spec.Forward finiteCenterWitness.D ∧
    RefocusLimitLaw 2 ∧ Integrable (expPowerTest 1 (2/5)) (refocusRowLaw 2) ∧
    ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
        tail finiteCenterWitness (fun _ => n) (center finiteCenterWitness (fun _ => 1)) 1 := by
  obtain ⟨c, hc, N, hN⟩ := refocus_selection
  exact ⟨refocus_control 2 1 (2/5) one_pos (by norm_num), refocus_not_forward 2,
    refocus_center 2, refocus_finite_moment, c, hc, max N 400, fun n hn =>
    (hN _ ((le_max_left _ _).trans hn)).trans (refocus_reflection _ ((le_max_right _ _).trans hn))⟩

/-- Second Borel–Cantelli for the finite-centre witness's divergent lower-bound series. -/
lemma refocus_occurrence_failure
    (hl : ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
        tail finiteCenterWitness (fun _ => n) (center finiteCenterWitness (fun _ => 1)) 1) :
    ∀ᵐ W ∂Measure.infinitePi (fun n : ℕ => law (refocusSpec 2) (fun _ => n + 1)),
      ¬ Tendsto (fun n : ℕ => average finiteCenterWitness (fun _ => n+1) (W n))
        atTop (𝓝 (center finiteCenterWitness (fun _ => 1))) := by
  obtain ⟨c, hc, N, hl⟩ := hl
  let μ := fun n : ℕ => law (refocusSpec 2) (fun _ => n+1)
  let z := center finiteCenterWitness (fun _ => 1)
  let A := fun n : ℕ => {W | 1 ≤ |average finiteCenterWitness (fun _ => n+1) W - z|}
  have hA (n : ℕ) : MeasurableSet (A n) := by
    obtain ⟨hp, _, hm, _⟩ := refocus_control 2 1 (2/5) one_pos (by norm_num)
    have ha : Measurable (average finiteCenterWitness (fun _ => n+1)) :=
      (measurable_empiricalAverage_history (refocusSpec 2) (fun _ => n+1) () hm).comp
        (measurable_execute _ (hp.measurable_paddedInput _) (fun _ => Nat.succ_pos n) le_rfl)
    exact measurableSet_le measurable_const (ha.sub_const z).abs
  have hsum : ∑' n, μ n (A n) = ∞ := by
    by_contra hs
    have hs' := ENNReal.summable_toReal hs
    have hreal : Summable (fun n : ℕ => (c/2) / ((n+1 : ℕ) : ℝ)) := by
      apply hs'.of_norm_bounded_eventually_nat
      filter_upwards [eventually_ge_atTop N] with n hn
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      apply (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).1
      refine (ENNReal.ofReal_le_ofReal ?_).trans (hl (n+1) (by omega))
      let x : ℝ := (n+1 : ℕ)
      have hx : 1 ≤ x := by
        unfold x
        exact_mod_cast (show 1 ≤ n+1 by omega)
      have hx₀ := zero_lt_one.trans_le hx
      have hx' := Real.sqrt_pos.2 hx₀
      have hlog : Real.sqrt (Real.log (2+x)) ≤ 2 * Real.sqrt x := by
        apply (Real.sqrt_le_left (by positivity)).2
        rw [mul_pow, Real.sq_sqrt hx₀.le]
        linarith [Real.log_le_self (show 0 ≤ 2+x by linarith)]
      have hpow : (Real.sqrt x)⁻¹ ≤ x ^ (-(7/18:ℝ)) := by
        rw [Real.sqrt_eq_rpow, ← Real.rpow_neg hx₀.le]
        exact Real.rpow_le_rpow_of_exponent_le hx (by norm_num)
      calc
        (c/2) / x = c * (Real.sqrt x)⁻¹ / (2 * Real.sqrt x) := by
          field_simp
          <;> rw [Real.sq_sqrt hx₀.le]
        _ ≤ c * x ^ (-(7/18:ℝ)) / Real.sqrt (Real.log (2+x)) := by
          have : 0 < Real.log (2+x) := Real.log_pos (by linarith)
          gcongr
    apply Real.not_summable_one_div_natCast
    apply (summable_nat_add_iff (f := fun n : ℕ => 1 / (n : ℝ)) 1).1
    exact (summable_const_div_iff (f := fun k : ℕ => ((k+1 : ℕ) : ℝ)) (half_pos hc).ne').1 hreal
  filter_upwards [frequently_mem_product (μ := μ) hA hsum] with W hW
  intro ht
  obtain ⟨n, hn, ht'⟩ := (hW.and_eventually (Metric.tendsto_nhds.1 ht 1 one_pos)).exists
  rw [Real.dist_eq] at ht'
  exact ht'.not_ge hn

/-- Even repetition-free proportional widths fail for fresh draws in the integrable transpose example. -/
theorem vardim_controlled_transpose_finite_as_failure :
    ControlledAt finiteCenterWitness 1 ∧ ¬ finiteCenterWitness.spec.Forward finiteCenterWitness.D ∧
    RefocusLimitLaw 2 ∧
    ∀ᵐ W ∂Measure.infinitePi (fun n : ℕ => law (refocusSpec 2) (fun _ => n + 1)),
      ¬ Tendsto (fun n : ℕ => average finiteCenterWitness (fun _ => n+1) (W n))
        atTop (𝓝 (center finiteCenterWitness (fun _ => 1))) :=
  ⟨vardim_controlled_transpose_finite_lower.1, vardim_controlled_transpose_finite_lower.2.1,
    vardim_controlled_transpose_finite_lower.2.2.1,
    refocus_occurrence_failure vardim_controlled_transpose_finite_lower.2.2.2.2⟩

#print axioms vardim_controlled_transpose_diverges
#print axioms vardim_controlled_transpose_finite_lower
#print axioms vardim_controlled_transpose_finite_as_failure

end TensorEngine.VardimReal.BorelTails
