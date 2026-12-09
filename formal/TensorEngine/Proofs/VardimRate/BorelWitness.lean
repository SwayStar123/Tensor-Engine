/- A step-nonlinearity witness of the Borel VarDim theorem at widths (m, m²) (gaps G5a, G9; target (a)).

   x⁰ = 1 on the width-m class, g⁰ = A x⁰ on the width-m² class, x¹ = 1{g⁰ > 0}, g¹ = B x¹ back on the width-m
   class. The step is Borel and bounded, not pseudo-Lipschitz (`stepGate_not_pl`), so only the Borel theorem
   applies: the class average of 1{g¹ > 1} converges at rate (min n)⁻ˢ, every s, to P(N(0, 1/2) > 1) = 1 − Φ(√2)
   (`step_forward_rate`), and almost surely on every coupling of the widths (m + 1, (m + 1)²) since
   Σ_m (m + 1)⁻² < ∞ (`step_as`). `transposeSpec` uses one matrix as W, then Wᵀ: its box rate tracks the centre
   (n_true / n_false)/√(2π), a Ż term at non-unit ratios (`transpose_balanced_rate`). -/
import TensorEngine.Proofs.VardimRate.BorelBox

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimRate

open Programs VardimReal Programs.Measurable

/-- The gates: constant 1, then the step 1{u₀ > 0}. -/
def stepGate : (k : ℕ) → (Fin k → ℝ) → ℝ
  | 0, _ => 1
  | _ + 1, u => if 0 < u 0 then 1 else 0

/-- Two fresh forward matrices: ones to the hidden class, its step back to the tested class. -/
def stepSpec : Spec Bool where
  M := 2
  source := ![false, true]
  target := ![true, false]
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun k _ => stepGate k
  ψ := fun _ _ _ => 0
  momentClass := fun _ => false

/-- The test 1{g¹ > 1}. -/
def stepTest (u : Fin 2 → ℝ) : ℝ := if 1 < u 1 then 1 else 0

/-- The widths (m + 1, (m + 1)²) of the tested and hidden classes. -/
def stepProfile (m : ℕ) (c : Bool) : ℕ := if c then (m + 1) ^ 2 else m + 1

lemma measurable_step (a : ℝ) : Measurable fun x : ℝ => if a < x then (1 : ℝ) else 0 :=
  Measurable.ite (measurableSet_lt measurable_const measurable_id) measurable_const measurable_const

lemma polyBounded_step (a : ℝ) {k : ℕ} (i : Fin k) : PolyBounded fun u : Fin k → ℝ => if a < u i then (1 : ℝ) else 0 :=
  ⟨1, 0, fun u => by
    dsimp only
    split_ifs <;> simp⟩

lemma step_sq (a x : ℝ) : ((if a < x then (1 : ℝ) else 0) * if a < x then 1 else 0) = if a < x then 1 else 0 := by
  split_ifs <;> norm_num

/-- The step t ↦ 1{a < t} is not continuous. -/
lemma not_continuous_step (a : ℝ) : ¬ Continuous fun t : ℝ => if a < t then (1 : ℝ) else 0 := by
  intro h
  have hc : IsClosed {t : ℝ | 1 / 2 ≤ if a < t then (1 : ℝ) else 0} := isClosed_le continuous_const h
  have e : {t : ℝ | 1 / 2 ≤ if a < t then (1 : ℝ) else 0} = Set.Ioi a := by
    ext t
    simp only [Set.mem_ofPred_eq, Set.mem_Ioi]
    split_ifs with ht <;> norm_num [ht]
  rw [e] at hc
  have h0 : a ∈ closure (Set.Ioi a) := by
    rw [closure_Ioi]
    exact Set.mem_Ici.2 le_rfl
  rw [hc.closure_eq] at h0
  exact lt_irrefl a (Set.mem_Ioi.1 h0)

/-- The step gate is not pseudo-Lipschitz (not even continuous), so the PL theorems do not apply. -/
theorem stepGate_not_pl : ¬ ∃ L p, Limits.PseudoLipschitz (stepGate 1) L p := fun ⟨_, _, h⟩ =>
  not_continuous_step 0 (h.continuous.comp (continuous_pi fun _ => continuous_id))

/-- A program with unit scales and the gates `stepGate` is moment-free with Borel polynomially bounded gates. -/
theorem stepGate_program {S : Spec Bool} (hσ : ∀ k, S.σ k = 1) (hφ : S.φ = fun k _ => stepGate k) :
    Forward.MeasProgram S 2 ∧ ∀ k < 2, PolyBounded fun u : Fin k → ℝ => S.σ k * S.φ k 0 u := by
  refine ⟨⟨fun _ _ _ _ _ => by rw [hφ], fun k hk => ?_⟩, fun k hk => ?_⟩
  all_goals
    simp only [hσ, hφ, one_mul]
    interval_cases k
  · exact measurable_const
  · exact (measurable_step 0).comp (measurable_pi_apply 0)
  · exact PolyBounded.const 1
  · exact polyBounded_step 0 0

/-- E 1{Z > a} = 1 − Φ(a) for Z ~ N(0, 1). -/
lemma integral_step_gaussian (a : ℝ) : ∫ x, (if a < x then (1 : ℝ) else 0) ∂gaussianReal 0 1 = 1 - Ops.normCdf a := by
  have e : (fun x : ℝ => if a < x then (1 : ℝ) else 0) = (Set.Ioi a).indicator 1 := by
    funext x
    simp [Set.indicator]
  rw [e, integral_indicator_one measurableSet_Ioi, ← Set.compl_Iic, probReal_compl_eq_one_sub measurableSet_Iic,
    Ops.normCdf, cdf_eq_real]

/-- N(0, 1/2) is the image of N(0, 1) under x ↦ x/√2. -/
lemma gaussianReal_half : gaussianReal 0 (1 / 2 : ℝ).toNNReal = (gaussianReal 0 1).map ((Real.sqrt 2)⁻¹ * ·) := by
  rw [gaussianReal_map_const_mul, mul_zero, mul_one]
  congr 1
  ext
  simp [inv_pow, Real.sq_sqrt (zero_le_two : (0 : ℝ) ≤ 2)]

/-- The limit: the recursion has hats N(0, diag(1, 1/2)) and the tested row is the second hat. -/
theorem step_realLimit : stepSpec.realLimit (T := 2) (fun _ => 1) false stepTest = 1 - Ops.normCdf (Real.sqrt 2) := by
  let S := stepSpec
  let ρ : Bool → ℝ := fun _ => 1
  have hv₀ : (S.stage ρ 1).cov 0 0 = 1 := by
    rw [S.stage_succ_cov_new ρ 0 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, S, stepSpec, ρ, Stage.expect, Stage.input,
      Spec.rowInput, stepGate]
  have hS₁ : (S.stage ρ 1).hatCov 1 = Matrix.diagonal fun _ => 1 := by
    ext i j
    fin_cases i
    fin_cases j
    exact hv₀
  have hm₀ := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (0 : Fin 1))
    (hS₁ ▸ Matrix.PosSemidef.diagonal fun _ => zero_le_one)
  have h₀ : (S.stage ρ 1).hatCov 1 0 0 = 1 := hv₀
  simp only [PiLp.zero_apply, h₀, Real.toNNReal_one] at hm₀
  have hinput (h : ℕ → ℝ) : (S.stage ρ 1).input S 1 1 h = if 0 < h 0 then 1 else 0 := by
    change 1 * (if 0 < S.row (S.stage ρ 1).coef h 1 (Fin.last 0) then 1 else 0) = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_zero, add_zero, one_mul]
  have hv₁ : (S.stage ρ 2).cov 1 1 = 1 / 2 := by
    rw [S.stage_succ_cov_new ρ 1 (Or.inl ⟨rfl, le_rfl⟩)]
    simp only [show S.sameClass 1 1 from ⟨rfl, rfl⟩, ↓reduceIte]
    have hscale : S.hatScale ρ 1 = 1 := div_self one_ne_zero
    simp only [hscale, one_mul, Stage.expect, hinput, step_sq]
    change (∫ h : EuclideanSpace ℝ (Fin 1), (fun x : ℝ => if 0 < x then (1 : ℝ) else 0) (h 0)
      ∂multivariateGaussian 0 ((S.stage ρ 1).hatCov 1)) = _
    rw [← integral_map hm₀.measurable.aemeasurable (measurable_step 0).aestronglyMeasurable, hm₀.map_eq,
      integral_step_gaussian, Gelu.normCdf_zero]
    norm_num
  have hoff : ∀ i j : ℕ, (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) → (S.stage ρ 2).cov i j = 0 := by
    rintro i j (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
    · rw [S.stage_succ_cov_new ρ 1 (Or.inr ⟨rfl, zero_le_one⟩)]
      simp [Spec.sameClass, S, stepSpec]
    · rw [S.stage_succ_cov_new ρ 1 (Or.inl ⟨rfl, zero_le_one⟩)]
      simp [Spec.sameClass, S, stepSpec]
  have hS₂ : (S.stage ρ 2).hatCov 2 = Matrix.diagonal ![1, 1 / 2] := by
    ext i j
    fin_cases i <;> fin_cases j
    · exact (S.stage_cov_of_le ρ one_le_two zero_lt_one zero_lt_one).trans hv₀
    · exact hoff 0 1 (Or.inl ⟨rfl, rfl⟩)
    · exact hoff 1 0 (Or.inr ⟨rfl, rfl⟩)
    · exact hv₁
  have hcross : (S.stage ρ 1).cross S 1 = 0 := by
    funext j
    simp [Stage.cross, Spec.reverse, S, stepSpec]
  have hcoef : (S.stage ρ 2).coef 1 0 = 0 := by
    rw [Spec.stage_succ_coef]
    simp [Stage.coefVec, hcross]
  have hrow (h : EuclideanSpace ℝ (Fin 2)) : S.realRow ρ 2 false h 1 = h 1 := by
    change S.row (S.stage ρ 2).coef (padHats h) 2 (Fin.last 1) = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_one, Fin.val_zero 1, hcoef, zero_mul, add_zero]
    rfl
  have hm₁ := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (1 : Fin 2))
    (hS₂ ▸ Matrix.PosSemidef.diagonal fun i => by fin_cases i <;> norm_num)
  have h₁ : (S.stage ρ 2).hatCov 2 1 1 = 1 / 2 := hv₁
  simp only [PiLp.zero_apply, h₁] at hm₁
  change ∫ h, stepTest (S.realRow ρ 2 false h) ∂multivariateGaussian 0 ((S.stage ρ 2).hatCov 2) = _
  simp only [stepTest, hrow]
  change (∫ h : EuclideanSpace ℝ (Fin 2), (fun x : ℝ => if 1 < x then (1 : ℝ) else 0) (h 1)
    ∂multivariateGaussian 0 ((S.stage ρ 2).hatCov 2)) = _
  rw [← integral_map hm₁.measurable.aemeasurable (measurable_step 1).aestronglyMeasurable, hm₁.map_eq,
    gaussianReal_half, integral_map (by fun_prop) (measurable_step 1).aestronglyMeasurable, ← integral_step_gaussian]
  congr 1
  funext x
  simp only [lt_inv_mul_iff₀ (Real.sqrt_pos.2 zero_lt_two), mul_one]

lemma minDim_stepProfile (m : ℕ) : minDim (stepProfile m) = m + 1 :=
  le_antisymm (Forward.minDim_le _ false) ((Finset.le_inf'_iff _ _).2 fun c _ => by
    cases c
    · exact le_rfl
    · exact Nat.le_self_pow two_ne_zero _)

lemma stepProfile_pos (m : ℕ) (c : Bool) : 0 < stepProfile m c := by
  cases c <;> simp [stepProfile]

/-- **The step witness**: the class average of 1{g¹ > 1} is within ε of 1 − Φ(√2) except with probability
    ≤ K (min n)⁻ˢ, every s, on every positive profile, in particular at widths (m, m²). -/
theorem step_forward_rate {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law stepSpec n {W | ε ≤ |empiricalAverage stepSpec n (execute stepSpec n W 2) false
      stepTest - (1 - Ops.normCdf (Real.sqrt 2))|} := by
  rw [← step_realLimit]
  obtain ⟨hP, hφ⟩ := stepGate_program (S := stepSpec) (fun _ => rfl) rfl
  exact Forward.vardim_borel_forward_rate stepSpec hP (fun _ _ => rfl) hφ false
    ((measurable_step 1).comp (measurable_pi_apply 1)) (polyBounded_step 1 1) hε s

/-- **The step witness, a.s.**: on every coupling of the widths (m + 1, (m + 1)²) the class average of 1{g¹ > 1}
    converges almost surely to 1 − Φ(√2). -/
theorem step_as {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx stepSpec (stepProfile m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law stepSpec (stepProfile m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage stepSpec (stepProfile m) (execute stepSpec (stepProfile m) (W m ω) 2)
      false stepTest) atTop (𝓝 (1 - Ops.normCdf (Real.sqrt 2))) := by
  have hs : (∑' m, ((minDim (stepProfile m) : ℝ≥0∞)⁻¹) ^ 2) ≠ ∞ := by
    convert Rate.tsum_inv_sq_ne_top (C := 1) ENNReal.one_ne_top using 2
    funext m
    rw [minDim_stepProfile, ← ENNReal.inv_pow, one_div, Nat.cast_add_one]
  exact Forward.ae_tendsto_of_profileBound stepSpec (fun _ hε => step_forward_rate hε 2) stepProfile stepProfile_pos hs
    μ W hW hlaw

/-! ### A transposed use at non-unit ratios -/

/-- One matrix W from the tested class (false) to the hidden class (true), used as W, then as Wᵀ. -/
def transposeSpec : Spec Bool where
  M := 1
  source := ![false]
  target := ![true]
  mat := fun _ => 0
  tr := fun k => decide (k = 1)
  σ := fun _ => 1
  φ := fun k _ => stepGate k
  ψ := fun _ _ _ => 0
  momentClass := fun _ => false

/-- E[Z 1{Z > 0}] = 1/√(2π) for Z ~ N(0, 1). -/
lemma integral_mul_step_gaussian :
    ∫ x, x * (if 0 < x then (1 : ℝ) else 0) ∂gaussianReal 0 1 = (√(2 * Real.pi))⁻¹ := by
  have hd (x : ℝ) : HasDerivAt (fun x => -Real.exp (-(x ^ 2 / 2))) (x * Real.exp (-(x ^ 2 / 2))) x := by
    have h2 : HasDerivAt (fun x : ℝ => -(x ^ 2 / 2)) (-x) x := by
      convert ((hasDerivAt_pow 2 x).div_const 2).neg using 1
      norm_num
    convert h2.exp.neg using 1
    ring
  have hint : Integrable fun x : ℝ => x * Real.exp (-(x ^ 2 / 2)) := by
    refine (integrable_mul_exp_neg_mul_sq (b := (1 : ℝ) / 2) (by norm_num)).congr (ae_of_all _ fun x => ?_)
    ring_nf
  have hlim : Tendsto (fun x : ℝ => -Real.exp (-(x ^ 2 / 2))) atTop (𝓝 (-0)) :=
    (Real.tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp
      ((tendsto_pow_atTop two_ne_zero).atTop_div_const two_pos))).neg
  have h1 := integral_Ioi_of_hasDerivAt_of_tendsto' (a := 0) (fun x _ => hd x) hint.integrableOn hlim
  have e : (fun x : ℝ => gaussianPDFReal 0 1 x • (x * if 0 < x then (1 : ℝ) else 0)) =
      (Set.Ioi 0).indicator fun x => (√(2 * Real.pi))⁻¹ * (x * Real.exp (-(x ^ 2 / 2))) := by
    funext x
    simp only [Set.indicator, Set.mem_Ioi, smul_eq_mul, gaussianPDFReal_zero_one]
    split_ifs <;> ring
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero, e, integral_indicator measurableSet_Ioi,
    integral_const_mul, h1]
  simp

/-- The limit at ratios ρ: g¹ = Wᵀ1{g⁰ > 0} has the correction (ρ_true/ρ_false) E[Z 1{Z > 0}] and a centred hat. -/
theorem transpose_realLimit {ρ : Bool → ℝ} (hρ : ∀ b, 0 < ρ b) :
    transposeSpec.realLimit ρ false (fun u : Fin 2 → ℝ => u 1) = ρ true / ρ false / √(2 * Real.pi) := by
  let S := transposeSpec
  have hrev : S.reverse 1 0 := ⟨rfl, by decide⟩
  have hv₀ : (S.stage ρ 1).cov 0 0 = 1 := by
    rw [S.stage_succ_cov_new ρ 0 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, S, transposeSpec, Stage.expect, Stage.input,
      Spec.rowInput, stepGate, (hρ false).ne']
  have hS₁ : (S.stage ρ 1).hatCov 1 = Matrix.diagonal fun _ => 1 := by
    ext i j
    fin_cases i
    fin_cases j
    exact hv₀
  have hm₀ := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (0 : Fin 1))
    (hS₁ ▸ Matrix.PosSemidef.diagonal fun _ => zero_le_one)
  have h₀ : (S.stage ρ 1).hatCov 1 0 0 = 1 := hv₀
  simp only [PiLp.zero_apply, h₀, Real.toNNReal_one] at hm₀
  have hinput (h : ℕ → ℝ) : (S.stage ρ 1).input S 1 1 h = if 0 < h 0 then 1 else 0 := by
    change 1 * (if 0 < S.row (S.stage ρ 1).coef h 1 (Fin.last 0) then 1 else 0) = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_zero, add_zero, one_mul]
  have hb : (S.stage ρ 1).cross S 1 = fun _ => (√(2 * Real.pi))⁻¹ := by
    funext j
    rw [Fin.fin_one_eq_zero j, Stage.cross, ite_eq_left (show S.reverse 1 ((0 : Fin 1) : ℕ) from hrev)]
    simp only [Stage.expect, hinput]
    change (∫ h : EuclideanSpace ℝ (Fin 1), (fun x : ℝ => x * if 0 < x then (1 : ℝ) else 0) (h 0)
      ∂multivariateGaussian 0 ((S.stage ρ 1).hatCov 1)) = _
    have hf : Measurable fun x : ℝ => x * if 0 < x then (1 : ℝ) else 0 := measurable_id.mul (measurable_step 0)
    rw [← integral_map hm₀.measurable.aemeasurable hf.aestronglyMeasurable,
      hm₀.map_eq, integral_mul_step_gaussian]
  have hG : (S.stage ρ 1).gram S 1 = 1 := by
    ext i j
    rw [Fin.fin_one_eq_zero i, Fin.fin_one_eq_zero j]
    simp [Stage.gram, Spec.reverse, Stage.expect, Stage.input, Spec.rowInput, S, transposeSpec, stepGate]
  have hcoef : (S.stage ρ 2).coef 1 0 = ρ true / ρ false / √(2 * Real.pi) := by
    have hn := mulVec_cfc_inv_normal ((S.stage ρ 1).gram_isSelfAdjoint S 1) (w := (S.stage ρ 1).cross S 1)
      (by rw [hG, Matrix.one_mulVec]) (S.aspect ρ 1)⁻¹
    rw [hG, Matrix.one_mulVec, hb] at hn
    rw [Spec.stage_succ_coef, ite_eq_left rfl, dite_eq_left one_pos, Stage.coefVec, hG, hb, congrFun hn ⟨0, one_pos⟩]
    simp [Spec.aspect, Spec.inputClass, Spec.outputClass, S, transposeSpec, div_eq_mul_inv]
  have hrow (h : EuclideanSpace ℝ (Fin 2)) : S.realRow ρ 2 false h 1 = h 1 + ρ true / ρ false / √(2 * Real.pi) := by
    change S.row (S.stage ρ 2).coef (padHats h) 2 (Fin.last 1) = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_one, Fin.val_zero 1, hcoef,
      show S.rowInput (S.row (S.stage ρ 2).coef (padHats h) 1) 0 = 1 from mul_one 1, mul_one]
    rfl
  have hi : Integrable (fun h : EuclideanSpace ℝ (Fin 2) => h 1) (multivariateGaussian 0 ((S.stage ρ 2).hatCov 2)) :=
    (EuclideanSpace.proj (𝕜 := ℝ) (1 : Fin 2)).integrable_comp IsGaussian.integrable_id
  have h0 : ∫ h : EuclideanSpace ℝ (Fin 2), h 1 ∂multivariateGaussian 0 ((S.stage ρ 2).hatCov 2) = 0 := by
    have h := ContinuousLinearMap.integral_comp_comm (EuclideanSpace.proj (𝕜 := ℝ) (1 : Fin 2))
      (IsGaussian.integrable_id (μ := multivariateGaussian 0 ((S.stage ρ 2).hatCov 2)))
    simp only [EuclideanSpace.coe_proj, id, integral_id_multivariateGaussian] at h
    exact h
  change ∫ h, S.realRow ρ 2 false h 1 ∂multivariateGaussian 0 ((S.stage ρ 2).hatCov 2) = _
  simp only [hrow]
  rw [integral_add hi (integrable_const _), h0, integral_const]
  simp

/-- `transposeSpec` and the test u ↦ u 1 meet the hypotheses of the Borel box theorem. -/
theorem transpose_hyps : Forward.MeasProgram transposeSpec 2 ∧
    (∀ k < 2, PolyBounded fun u : Fin k → ℝ => transposeSpec.σ k * transposeSpec.φ k 0 u) ∧
    Measurable (fun u : Fin 2 → ℝ => u 1) ∧ PolyBounded fun u : Fin 2 → ℝ => u 1 :=
  ⟨(stepGate_program (fun _ => rfl) rfl).1, (stepGate_program (fun _ => rfl) rfl).2, measurable_pi_apply 1,
    1, 1, fun u => by simpa using (norm_le_pi_norm u 1).trans (le_add_of_nonneg_left zero_le_one)⟩

/-- The profiles (n_false, n_true) = (m + 1, 2(m + 1)) lie in the box R = 2 with minimum m + 1. -/
theorem transpose_profile_balanced (m : ℕ) :
    Balanced (fun b : Bool => if b then 2 * (m + 1) else m + 1) 2
      (minDim fun b : Bool => if b then 2 * (m + 1) else m + 1) ∧
    minDim (fun b : Bool => if b then 2 * (m + 1) else m + 1) = m + 1 := by
  have hmin : minDim (fun b : Bool => if b then 2 * (m + 1) else m + 1) = m + 1 :=
    le_antisymm (Forward.minDim_le _ false) ((Finset.le_inf'_iff _ _).2 fun c _ => by
      cases c <;> simp only [Bool.false_eq_true, ite_true, ite_false] <;> omega)
  refine ⟨⟨?_, by norm_num, fun c => ?_, fun c => ?_⟩, hmin⟩ <;> rw [hmin]
  · exact_mod_cast Nat.le_add_left 1 m
  all_goals
    cases c
    all_goals
      push_cast
      norm_num
      try linarith

/-- **The transposed step witness**: g⁰ = W1, g¹ = Wᵀ1{g⁰ > 0} with the non-pseudo-Lipschitz step gate. On every
    balanced box the class-false average of g¹ is within ε of (n_true / n_false)/√(2π) except with probability
    ≤ K (min n)⁻ˢ. -/
theorem transpose_balanced_rate {R ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : Bool → ℕ, Balanced n R (minDim n) →
      law transposeSpec n {W | ε ≤ |executedAverage transposeSpec n false (fun u : Fin 2 → ℝ => u 1) W -
        (n true : ℝ) / n false / √(2 * Real.pi)|} ≤ ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨hP, hφ, hψm, hψ⟩ := transpose_hyps
  obtain ⟨K, hK, h⟩ := Forward.vardim_borel_balanced_rate transposeSpec hP hφ false hψm hψ hε s
  refine ⟨K, hK, fun n hn => ?_⟩
  have hd : (0 : ℝ) < minDim n := zero_lt_one.trans_le hn.one_le
  have e : transposeSpec.realLimit (minimumRatios n) false (fun u : Fin 2 → ℝ => u 1) =
      (n true : ℝ) / n false / √(2 * Real.pi) := by
    rw [transpose_realLimit (ρ := minimumRatios n) fun b => div_pos (Nat.cast_pos.2 (hn.pos b)) hd, minimumRatios, minimumRatios,
      div_div_div_cancel_right₀ hd.ne']
  rw [← e]
  exact h n hn

end TensorEngine.VardimRate
