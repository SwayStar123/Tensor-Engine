import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.VardimRate.BorelWitness
import TensorEngine.Proofs.VardimRate.Shared

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs.Measurable VardimRate

/-- Astra's clipped absolute value gate. -/
def clippedGate (x : ℝ) : ℝ := min |x| 1

/-- Sol's strictly increasing gate. -/
def tanhGate (x : ℝ) : ℝ := 1 + Real.tanh x / 2

/-- Two fresh forward matrices, with the first output in the hidden class. -/
def sharedSpec (f : ℝ → ℝ) : Spec Bool :=
  { stepSpec with φ := fun k _ u => if h : 0 < k then f (u ⟨0, h⟩) else 1 }

/-- Hidden width first, tested width second. -/
def pairProfile (n m : ℕ) (b : Bool) : ℕ := if b then n else m

/-- Standard deviation of the fresh column given the hidden rows. -/
def sharedScale (f : ℝ → ℝ) (n : ℕ) (E : ℕ → Fin 2 → ℝ) : ℝ :=
  Real.sqrt ((∑ j : Fin n, f (E j 0) ^ 2) / n)

/-- Population variance of the fresh column. -/
def sharedVariance (f : ℝ → ℝ) : NNReal :=
  (∫ x, f x ^ 2 ∂gaussianReal 0 1).toNNReal

/-- Borel test of only the final coordinate. -/
def indicatorTest (A : Set ℝ) (u : Fin 2 → ℝ) : ℝ :=
  A.indicator (fun _ => 1) (u 1)

/-- Marking probability at block m (the first two blocks are omitted). -/
def markProb (m : ℕ) : ℝ := 1 / (100 * (m : ℝ) ^ 2)

/-- Number of candidate profiles at tested width m. -/
def blockSize (m : ℕ) : ℕ := ⌈(m : ℝ)^2 / markProb m ^ m⌉₊

/-- Evaluation points of the candidate profiles in block m. -/
def blockPoints (f : ℝ → ℝ) (m : ℕ) (E : ℕ → Fin 2 → ℝ)
    (a : Fin (blockSize m) × Fin m) : ℝ :=
  sharedScale f (blockSize m + a.1.val) E * E a.2 1

/-- Each example is a genuine two-MatMul forward program with bounded Lipschitz gates. -/
lemma shared_instance (f : ℝ → ℝ) (hf : f = clippedGate ∨ f = tanhGate) :
    Forward.MeasProgram (sharedSpec f) 2 ∧ (sharedSpec f).Forward 2 ∧
    LipschitzWith 1 f ∧ (∀ x, |f x| ≤ 2) ∧ 0 < sharedVariance f := by
  have hl : LipschitzWith 1 f := by
    refine LipschitzWith.of_dist_le_mul fun x y => ?_
    rw [NNReal.coe_one, one_mul, Real.dist_eq, Real.dist_eq]
    rcases hf with rfl | rfl
    · exact (abs_min_sub_min_le_max _ _ _ _).trans
        (max_le (abs_abs_sub_abs_le _ _) (by simp))
    · unfold tanhGate
      rw [add_sub_add_left_eq_sub, ← sub_div, abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2)]
      linarith [abs_tanh_sub_le x y, abs_nonneg (x-y)]
  have hb (x : ℝ) : |f x| ≤ 2 := by
    rcases hf with rfl | rfl
    · unfold clippedGate
      rw [abs_of_nonneg (le_min (abs_nonneg _) zero_le_one)]
      exact (min_le_right _ _).trans one_le_two
    · have := abs_lt.1 (Real.abs_tanh_lt_one x)
      unfold tanhGate
      exact abs_le.2 ⟨by linarith, by linarith⟩
  refine ⟨⟨fun _ _ _ _ _ => rfl, fun j hj => ?_⟩, fun _ _ => rfl, hl, hb, ?_⟩
  · interval_cases j
    · exact (show Measurable fun _ : Fin 0 → ℝ => (1:ℝ) * 1 from measurable_const)
    · exact measurable_const.mul (hl.continuous.measurable.comp (measurable_pi_apply 0))
  · have : (gaussianReal 0 1).IsOpenPosMeasure :=
      ⟨fun U hU hne h0 => (hU.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
    have hi : Integrable (fun x => f x ^ 2) (gaussianReal 0 1) :=
      (integrable_const ((2:ℝ)^2)).mono' (hl.continuous.pow 2).measurable.aestronglyMeasurable
        (ae_of_all _ fun x => by
          rw [Real.norm_eq_abs, abs_pow]
          exact pow_le_pow_left₀ (abs_nonneg _) (hb x) _)
    apply Real.toNNReal_pos.2
    apply integral_pos_of_integrable_nonneg_nonzero (x := 1) (hl.continuous.pow 2) hi (fun _ => sq_nonneg _)
    rcases hf with rfl | rfl
    · norm_num [clippedGate]
    · have := abs_lt.1 (Real.abs_tanh_lt_one 1)
      exact pow_ne_zero _ (by
        unfold tanhGate
        linarith)

/-- Specialize the fresh-matrix resampling recursion on the actual active windows. -/
lemma shared_fresh_rows (f : ℝ → ℝ) (n m : ℕ) (hn : 0 < n) (hm : 0 < m)
    (E : ℕ → Fin 2 → ℝ) (i : Fin m) :
    Forward.sharedHistory (sharedSpec f) (pairProfile n m) E 1 i = sharedScale f n E * E i 1 := by
  let S := sharedSpec f
  let p := pairProfile n m
  let U := Forward.restrictSeeds p E
  have hp : ∀ c, 0 < p c := by
    intro c
    cases c
    exacts [hm, hn]
  have hfw : S.Forward 2 := fun _ _ => rfl
  have hfree : ∀ k < 2, ∀ x y u, S.φ k x u = S.φ k y u := fun _ _ _ _ _ => rfl
  have hmat : S.mat 0 ≠ S.mat 1 := fun h => Nat.zero_ne_one (congrArg Fin.val h)
  have h0 (u : Fin 0 → ℝ) : Programs.inp (fun _ => 1) (Forward.rowGate S 2) 0 0 u = 1 := by
    simp [Programs.inp, Forward.rowGate, Spec.rowInput, S, sharedSpec, stepSpec]
  have h1 (u : Fin 1 → ℝ) : Programs.inp (fun _ => 1) (Forward.rowGate S 2) 1 1 u = f (u 0) := by
    simp [Programs.inp, Forward.rowGate, Spec.rowInput, Spec.outputClass, Spec.inputClass,
      S, sharedSpec, stepSpec]
  have hfirst : Forward.sampleFactor S p 2 1 U 0 0 = 1 := by
    change Programs.cholRec S.mat (Forward.sampleGram S p 2 1 U) 0 0 = 1
    rw [Programs.cholRec_diag, Fin.sum_univ_zero, sub_zero,
      Forward.sampleGram_succ S p U (k := 0) le_rfl le_rfl,
      Forward.sampleGram_eq_linearAverage S hfw (k := 0) (by decide) le_rfl le_rfl rfl p hp U,
      Forward.gramTest_freeze S hfree]
    simp only [Forward.linearAverage, Forward.gramTest, h0, mul_one, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [div_self (Nat.cast_ne_zero.2 (hp (S.inputClass 0)).ne'), Real.sqrt_one]
  have hcross : Forward.sampleFactor S p 2 2 U 1 0 = 0 :=
    Programs.cholRec_lt_ne S.mat (Forward.sampleGram S p 2 2 U) Nat.zero_lt_one hmat
  have hsecond : Forward.sampleFactor S p 2 2 U 1 1 = sharedScale f n E := by
    change Programs.cholRec S.mat (Forward.sampleGram S p 2 2 U) 1 1 = _
    rw [Programs.cholRec_diag, Fin.sum_univ_one]
    change Real.sqrt (Forward.sampleGram S p 2 2 U 1 1 -
      if S.mat 0 = S.mat 1 then Programs.cholRec S.mat (Forward.sampleGram S p 2 2 U) 1 0 ^ 2 else 0) = _
    rw [ite_eq_right hmat, sub_zero, Forward.sampleGram_succ S p U (k := 1) le_rfl le_rfl,
      Forward.sampleGram_eq_linearAverage S hfw (k := 1) (by decide) le_rfl le_rfl rfl p hp U,
      Forward.gramTest_freeze S hfree]
    unfold sharedScale Forward.linearAverage
    refine congrArg Real.sqrt (congrArg (fun x : ℝ => x / n) ?_)
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Forward.gramTest, h1, Programs.mv, Fin.sum_univ_one, hfirst, one_mul, sq]
    rfl
  change Forward.cropHistory S p (Forward.resampled S (fun _ => false) p 2 2 U) 1 i = _
  rw [Forward.cropHistory, dite_eq_left (show i.val < p (S.outputClass (1 : Fin 2)) from i.isLt),
    Forward.resampled_row S p le_rfl U]
  simp only [Programs.mv, Fin.sum_univ_two, hcross, hsecond, zero_mul, zero_add]
  rfl

/-- The pair of independent stage coordinates has the scalar Gaussian variance limit. -/
lemma shared_indicator_center (f : ℝ → ℝ) (hf : Measurable f) (_hb : ∀ x, |f x| ≤ 2)
    (A : Set ℝ) (hA : MeasurableSet A) :
    (sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A) =
      (gaussianReal 0 (sharedVariance f)).real A := by
  let S := sharedSpec f
  let ρ : Bool → ℝ := fun _ => 1
  have hv₀ : (S.stage ρ 1).cov 0 0 = 1 := by
    rw [S.stage_succ_cov_new ρ 0 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, S, sharedSpec, stepSpec, ρ, Stage.expect, Stage.input,
      Spec.rowInput]
  have hS₁ : (S.stage ρ 1).hatCov 1 = Matrix.diagonal fun _ => 1 := by
    ext i j
    fin_cases i
    fin_cases j
    exact hv₀
  have hm₀ := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (0 : Fin 1))
    (hS₁ ▸ Matrix.PosSemidef.diagonal fun _ => zero_le_one)
  have h₀ : (S.stage ρ 1).hatCov 1 0 0 = 1 := hv₀
  simp only [PiLp.zero_apply, h₀, Real.toNNReal_one] at hm₀
  have hinput (h : ℕ → ℝ) : (S.stage ρ 1).input S 1 1 h = f (h 0) := by
    change 1 * f (S.row (S.stage ρ 1).coef h 1 (Fin.last 0)) = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_zero, add_zero, one_mul]
  let v := ∫ x, f x ^ 2 ∂gaussianReal 0 1
  have hv : 0 ≤ v := integral_nonneg fun _ => sq_nonneg _
  have hv₁ : (S.stage ρ 2).cov 1 1 = v := by
    rw [S.stage_succ_cov_new ρ 1 (Or.inl ⟨rfl, le_rfl⟩)]
    simp only [show S.sameClass 1 1 from ⟨rfl, rfl⟩, ↓reduceIte]
    have hscale : S.hatScale ρ 1 = 1 := div_self one_ne_zero
    simp only [hscale, one_mul, Stage.expect, hinput, ← sq]
    change (∫ h : EuclideanSpace ℝ (Fin 1), (fun x : ℝ => f x ^ 2) (h 0)
      ∂multivariateGaussian 0 ((S.stage ρ 1).hatCov 1)) = _
    rw [← integral_map hm₀.measurable.aemeasurable (hf.pow_const 2).aestronglyMeasurable, hm₀.map_eq]
  have hoff : ∀ i j : ℕ, (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) → (S.stage ρ 2).cov i j = 0 := by
    rintro i j (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
    · rw [S.stage_succ_cov_new ρ 1 (Or.inr ⟨rfl, zero_le_one⟩)]
      simp [Spec.sameClass, S, sharedSpec, stepSpec]
    · rw [S.stage_succ_cov_new ρ 1 (Or.inl ⟨rfl, zero_le_one⟩)]
      simp [Spec.sameClass, S, sharedSpec, stepSpec]
  have hS₂ : (S.stage ρ 2).hatCov 2 = Matrix.diagonal ![1, v] := by
    ext i j
    fin_cases i <;> fin_cases j
    · exact (S.stage_cov_of_le ρ one_le_two zero_lt_one zero_lt_one).trans hv₀
    · exact hoff 0 1 (Or.inl ⟨rfl, rfl⟩)
    · exact hoff 1 0 (Or.inr ⟨rfl, rfl⟩)
    · exact hv₁
  have hcross : (S.stage ρ 1).cross S 1 = 0 := by
    funext j
    simp [Stage.cross, Spec.reverse, S, sharedSpec, stepSpec]
  have hcoef : (S.stage ρ 2).coef 1 0 = 0 := by
    rw [Spec.stage_succ_coef]
    simp [Stage.coefVec, hcross]
  have hrow (h : EuclideanSpace ℝ (Fin 2)) : S.realRow ρ 2 false h 1 = h 1 := by
    change S.row (S.stage ρ 2).coef (padHats h) 2 (Fin.last 1) = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_one, Fin.val_zero 1, hcoef, zero_mul, add_zero]
    rfl
  have hm₁ := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (1 : Fin 2))
    (hS₂ ▸ Matrix.PosSemidef.diagonal fun i => by fin_cases i <;> simp [hv])
  have h₁ : (S.stage ρ 2).hatCov 2 1 1 = v := hv₁
  simp only [PiLp.zero_apply, h₁] at hm₁
  have hm : Measurable (A.indicator fun _ => (1:ℝ)) := measurable_const.indicator hA
  change (∫ h, indicatorTest A (S.realRow ρ 2 false h) ∂multivariateGaussian 0 ((S.stage ρ 2).hatCov 2)) = _
  simp only [indicatorTest, hrow]
  rw [← integral_map hm₁.measurable.aemeasurable hm.aestronglyMeasurable, hm₁.map_eq]
  exact integral_indicator_one hA

/-- Tanh has atomless squared gate values, hence no collisions even within one row. -/
lemma tanh_block_distinct (m : ℕ) (hm : 2 ≤ m) :
    ∀ᵐ E ∂Forward.sharedLaw 2, Function.Injective (blockPoints tanhGate m E) := by
  sorry

/-- Clipping allows an atom at one; exclude the all-saturated common prefix. -/
lemma clipped_block_distinct (m : ℕ) (hm : 2 ≤ m) :
    Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints clippedGate m E)} ≤
      gaussianReal 0 1 {x | 1 ≤ |x|} ^ blockSize m := by
  sorry

/-- Finite distinct evaluation lists admit a deterministic dyadic mesh with small extra collision probability. -/
lemma dyadic_separation (f : ℝ → ℝ) (hf : Measurable f) (m : ℕ) :
    ∃ d : ℕ, Forward.sharedLaw 2
      {E | ¬ Function.Injective (fun a => ⌊(2 : ℝ)^d * blockPoints f m E a⌋)} ≤
      Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints f m E)} +
        ENNReal.ofReal ((1 / 2 : ℝ)^m) := by
  sorry

/-- A mark field is indexed by block level and integer half-open cell. -/
def markLaw : Measure (ℕ × ℤ → Bool) :=
  Measure.infinitePi fun a => ENNReal.ofReal (markProb a.1) • Measure.dirac true +
    ENNReal.ofReal (1 - markProb a.1) • Measure.dirac false

/-- The test set is the union of the marked dyadic cells from levels m ≥ 2. -/
def markedSet (d : ℕ → ℕ) (B : ℕ × ℤ → Bool) : Set ℝ :=
  {x | ∃ m ≥ 2, B (m, ⌊(2 : ℝ)^d m * x⌋) = true}

/-- On distinct cells the candidate successes are independent, each of probability p_m^m. -/
lemma block_mark_miss (f : ℝ → ℝ) (d : ℕ → ℕ) (m : ℕ) (hm : 2 ≤ m)
    (E : ℕ → Fin 2 → ℝ)
    (hd : Function.Injective (fun a => ⌊(2 : ℝ)^d m * blockPoints f m E a⌋)) :
    markLaw {B | ¬ ∃ a : Fin (blockSize m), ∀ i : Fin m,
      B (m, ⌊(2 : ℝ)^d m * blockPoints f m E (a, i)⌋) = true} ≤
      ENNReal.ofReal (Real.exp (-(m : ℝ)^2)) := by
  sorry

/-- Tonelli bounds expected population mass by the sum of the marking probabilities. -/
lemma marked_mass (d : ℕ → ℕ) (μ : Measure ℝ) [IsProbabilityMeasure μ] :
    (∫⁻ B, μ (markedSet d B) ∂markLaw) ≤ ∑' m, ENNReal.ofReal (markProb (m + 2)) := by
  sorry

/-- Borel–Cantelli on the joint space, then Fubini and Markov, fix one deterministic marking. -/
lemma extract_marking (f : ℝ → ℝ) (hf : Measurable f) (q : ℝ≥0∞) (hq : q < 1)
    (hsep : ∀ m ≥ 2, Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints f m E)} ≤ q ^ blockSize m) :
    ∃ A : Set ℝ, MeasurableSet A ∧ gaussianReal 0 (sharedVariance f) A ≤ 1 / 4 ∧
      ∀ᵐ E ∂Forward.sharedLaw 2, ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
        ∀ i : Fin m, blockPoints f m E (a, i) ∈ A := by
  sorry

/-- Convert perfect candidate blocks to failures within the actual shared program. -/
lemma perfect_blocks_deviate (f : ℝ → ℝ) (hf : Measurable f) (hb : ∀ x, |f x| ≤ 2)
    (A : Set ℝ) (hA : MeasurableSet A) (hmass : gaussianReal 0 (sharedVariance f) A ≤ 1 / 4)
    (E : ℕ → Fin 2 → ℝ) (hs : ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
      ∀ i : Fin m, blockPoints f m E (a, i) ∈ A) :
    ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
      3 / 4 ≤ |empiricalAverage (sharedSpec f) (pairProfile (blockSize m + a.val) m)
        (Forward.sharedHistory (sharedSpec f) (pairProfile (blockSize m + a.val) m) E) false (indicatorTest A) -
        (sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A)| := by
  filter_upwards [hs, eventually_ge_atTop (2 : ℕ)] with m hm hm₂
  obtain ⟨a, ha⟩ := hm
  let N := blockSize m + a.val
  let p := pairProfile N m
  have hm₀ : 0 < m := by omega
  have hN : 0 < N := by
    have h := a.isLt
    dsimp [N]
    omega
  have hfrow (i : Fin m) :
      indicatorTest A (history (sharedSpec f) false (Forward.sharedHistory (sharedSpec f) p E) i) = 1 := by
    have hout : (sharedSpec f).outputClass ((1 : Fin 2) : ℕ) = false := rfl
    unfold indicatorTest history
    rw [ite_eq_left hout]
    change A.indicator (fun _ => (1 : ℝ)) (Forward.sharedHistory (sharedSpec f)
      (pairProfile N m) E 1 i) = 1
    rw [shared_fresh_rows f N m hN hm₀ E i]
    exact Set.indicator_of_mem (ha i) _
  have hmean : empiricalAverage (sharedSpec f) p (Forward.sharedHistory (sharedSpec f) p E) false
      (indicatorTest A) = 1 := by
    unfold empiricalAverage
    change (∑ i : Fin m, indicatorTest A (history (sharedSpec f) false
      (Forward.sharedHistory (sharedSpec f) p E) i)) / (m : ℝ) = 1
    simp only [hfrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact div_self (Nat.cast_ne_zero.2 hm₀.ne')
  have hm' : (gaussianReal 0 (sharedVariance f)).real A ≤ 1/4 := by
    simpa [Measure.real] using ENNReal.toReal_mono (by norm_num : (1/4 : ℝ≥0∞) ≠ ∞) hmass
  refine ⟨a, ?_⟩
  change 3/4 ≤ |empiricalAverage (sharedSpec f) p (Forward.sharedHistory (sharedSpec f) p E)
    false (indicatorTest A) - _|
  rw [hmean, shared_indicator_center f hf hb A hA]
  linarith [le_abs_self (1 - (gaussianReal 0 (sharedVariance f)).real A)]

/-- Candidate blocks have min width m and log max width of order m log m. -/
lemma block_aspect :
    ∃ c > (0 : ℝ), ∃ C > (0 : ℝ), ∀ᶠ m in atTop, ∀ a : Fin (blockSize m),
      minDim (pairProfile (blockSize m + a.val) m) = m ∧
      c * m * Real.log m ≤ Real.log (blockSize m + a.val) ∧
      Real.log (blockSize m + a.val) ≤ C * m * Real.log m := by
  refine ⟨1, one_pos, 6, by norm_num, ?_⟩
  filter_upwards [eventually_ge_atTop (100 : ℕ)] with m hm a
  have hm' : (100:ℝ) ≤ m := by exact_mod_cast hm
  have hp : 0 < (m : ℝ) := by linarith
  let r := (m : ℝ)^2 / markProb m ^ m
  have he : r = (m : ℝ)^2 * (100 * (m : ℝ)^2)^m := by
    unfold r markProb
    rw [one_div, inv_pow, div_eq_mul_inv, inv_inv]
  have hr : (m : ℝ) ≤ r := by
    rw [he]
    exact (show (m : ℝ) ≤ (m : ℝ)^2 by nlinarith).trans
      (le_mul_of_one_le_right (by positivity) (one_le_pow₀ (by nlinarith)))
  have hr₀ := hp.trans_le hr
  have hsize : r ≤ blockSize m := Nat.le_ceil r
  have hsize' : (blockSize m : ℝ) < r + 1 := Nat.ceil_lt_add_one hr₀.le
  have hmB : m ≤ blockSize m := Nat.cast_le.1 (hr.trans hsize)
  have hu : (a.val : ℝ) < blockSize m := Nat.cast_lt.2 a.isLt
  have hlo := Real.log_le_log hr₀ (show r ≤ (blockSize m : ℝ) + a.val by linarith)
  have hhi := Real.log_le_log (show 0 < (blockSize m : ℝ) + a.val by linarith)
    (show (blockSize m : ℝ) + a.val ≤ 4*r by linarith)
  have hlog : Real.log r = 2 * Real.log m + m * (Real.log 100 + 2 * Real.log m) := by
    rw [he, Real.log_mul (by positivity) (by positivity), Real.log_pow, Real.log_pow,
      Real.log_mul (by norm_num) (by positivity), Real.log_pow]
    norm_num
  rw [Real.log_mul (by norm_num) hr₀.ne'] at hhi
  have hlm : 0 ≤ Real.log m := Real.log_nonneg (by linarith)
  have h100 : 0 ≤ Real.log 100 := Real.log_nonneg (by norm_num)
  have hl := Real.log_le_log (by norm_num : (0:ℝ) < 100) hm'
  have h4 := Real.log_le_log (by norm_num : (0:ℝ) < 4) (show (4:ℝ) ≤ m by linarith)
  refine ⟨le_antisymm (Forward.minDim_le _ false) ((Finset.le_inf'_iff _ _).2 ?_), ?_, ?_⟩
  · intro b _
    cases b
    · exact le_rfl
    · exact hmB.trans (Nat.le_add_right _ _)
  · nlinarith
  · nlinarith [mul_le_mul_of_nonneg_left hl hp.le, mul_le_mul_of_nonneg_right hm' hlm]

/-- Block failures force failure of the whole-lattice convergence filter (not a balanced-box claim). -/
lemma block_failures_not_tendsto (f : ℝ → ℝ) (A : Set ℝ) (E : ℕ → Fin 2 → ℝ)
    (h : ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
      3 / 4 ≤ |empiricalAverage (sharedSpec f) (pairProfile (blockSize m + a.val) m)
        (Forward.sharedHistory (sharedSpec f) (pairProfile (blockSize m + a.val) m) E) false (indicatorTest A) -
        (sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A)|) :
    ¬ Tendsto (fun n => empiricalAverage (sharedSpec f) n (Forward.sharedHistory (sharedSpec f) n E)
      false (indicatorTest A)) (profileAtTop Bool)
      (𝓝 ((sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A))) := by
  intro hc
  obtain ⟨M, hM⟩ := tendsto_profileAtTop_iff.1 hc (3/4) (by norm_num)
  obtain ⟨_, _, _, _, hA⟩ := block_aspect
  obtain ⟨m, hm, ha, hwidth⟩ := ((eventually_ge_atTop M).and (h.and hA)).exists
  obtain ⟨a, ha⟩ := ha
  exact not_lt_of_ge ha (hM _ ((hwidth a).1.symm ▸ hm))

/-- The all-saturated Gaussian probability is strictly less than one. -/
lemma clipped_saturation_lt_one : gaussianReal 0 1 {x | 1 ≤ |x|} < 1 := by
  have he : {x : ℝ | 1 ≤ |x|} = (Set.Ioo (-1 : ℝ) 1)ᶜ := by
    ext x
    simp [← not_lt, abs_lt]
  rw [he]
  have hp : 0 < gaussianReal 0 1 (Set.Ioo (-1 : ℝ) 1) := by
    refine pos_iff_ne_zero.2 fun h => ?_
    exact (isOpen_Ioo.measure_ne_zero volume ⟨0, by norm_num, by norm_num⟩)
      (gaussianReal_absolutelyContinuous' 0 one_ne_zero h)
  exact lt_of_le_of_ne prob_le_one (fun h => hp.ne' ((prob_compl_eq_one_iff measurableSet_Ioo).1 h))

/-- P453 G6, both constructions, with failure on the entire unbalanced profile lattice. -/
theorem vardim_borel_g6 (f : ℝ → ℝ) (hf : f = clippedGate ∨ f = tanhGate) :
    ∃ A : Set ℝ, MeasurableSet A ∧ gaussianReal 0 (sharedVariance f) A ≤ 1 / 4 ∧
      ∀ᵐ E ∂Forward.sharedLaw 2,
        ¬ Tendsto (fun n => empiricalAverage (sharedSpec f) n (Forward.sharedHistory (sharedSpec f) n E)
          false (indicatorTest A)) (profileAtTop Bool)
          (𝓝 ((sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A))) := by
  obtain ⟨_, _, hLip, hb, _⟩ := shared_instance f hf
  have hm := hLip.continuous.measurable
  have he : ∃ q : ℝ≥0∞, q < 1 ∧ ∀ m ≥ 2,
      Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints f m E)} ≤ q ^ blockSize m := by
    rcases hf with rfl | rfl
    · exact ⟨_, clipped_saturation_lt_one, clipped_block_distinct⟩
    · exact ⟨1 / 2, by norm_num, fun m hm => by
        exact ((ae_iff.1 (tanh_block_distinct m hm)).le).trans zero_le⟩
  obtain ⟨q, hq, hsep⟩ := he
  obtain ⟨A, hA, hmass, hgood⟩ := extract_marking f hm q hq hsep
  refine ⟨A, hA, hmass, ?_⟩
  filter_upwards [hgood] with E hE
  exact block_failures_not_tendsto f A E (perfect_blocks_deviate f hm hb A hA hmass E hE)

#print axioms vardim_borel_g6

end TensorEngine.VardimReal.BorelTails
