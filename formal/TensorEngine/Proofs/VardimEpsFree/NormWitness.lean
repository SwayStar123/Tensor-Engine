import TensorEngine.Proofs.TransposeBounds.Limit
import TensorEngine.Proofs.VardimEpsFree.Normalization
import TensorEngine.Proofs.VardimEpsFree.RatioBox

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

/-- B acts on h = Aᵀ1, centered h, LayerNorm(h) and RMSNorm(h). At class-false width one LayerNorm uses 0/0 = 0. -/
def normalizationSpec : Spec Bool where
  M := 2
  source := fun _ => false
  target := fun _ => true
  mat := fun k => if k = 0 then 0 else 1
  tr := fun k => decide (k = 0)
  σ := fun _ => 1
  φ := fun
    | 0, _, _ => 1
    | 1, _, u => u 0
    | 2, μ, u => u 0 - μ 1
    | 3, μ, u => (u 0 - μ 1) / Real.sqrt (μ 2)
    | 4, μ, u => u 0 / Real.sqrt (μ 3)
    | _, _, _ => 0
  ψ := fun
    | 1, _, u => u 0
    | 2, μ, u => (u 0 - μ 1) ^ 2
    | 3, _, u => u 0 ^ 2
    | _, _, _ => 0
  momentClass := fun _ => false

theorem normalizationSpec_prefix_pl : FeedbackPLProgram normalizationSpec 3 4 1 := by
  have hcoord : Limits.PseudoLipschitz (fun v : Fin 2 → ℝ => v 1) 4 1 :=
    (Programs.pseudoLipschitz_coord (1 : Fin 2)).mono (by norm_num) (Nat.zero_le 1)
  -- At stage two the packed row coordinate is 2 and its empirical mean is coordinate 1.
  let center (v : Fin 4 → ℝ) := v 2 - v 1
  have hsize (v : Fin 4 → ℝ) : |center v| ≤ 2 * ‖v‖ := by
    calc |center v| ≤ |v 2| + |v 1| := abs_sub _ _
      _ ≤ ‖v‖ + ‖v‖ := add_le_add (norm_le_pi_norm v 2) (norm_le_pi_norm v 1)
      _ = _ := (two_mul _).symm
  -- Centering is linear, so the same bound applies to the difference of two packed arguments.
  have hgap (u v : Fin 4 → ℝ) : |center u - center v| ≤ 2 * ‖u - v‖ := by
    calc |center u - center v| = |center (u - v)| :=
           congrArg abs (sub_sub_sub_comm (u 2) (u 1) (v 2) (v 1))
      _ ≤ _ := hsize (u - v)
  refine ⟨by norm_num, fun k hk => ?_, fun b hb => ?_⟩
  · interval_cases k
    · intro u v
      simp only [normalizationSpec, sub_self, abs_zero]
      positivity
    · -- The first history entry follows the single scalar coordinate.
      change Limits.PseudoLipschitz (fun v : Fin 2 → ℝ => 1 * v 1) 4 1
      simpa only [one_mul] using hcoord
    · change Limits.PseudoLipschitz (fun v : Fin 4 → ℝ => 1 * center v) 4 1
      have hlin : Limits.PseudoLipschitz center 2 0 := by
        intro u v
        simpa only [pow_zero, mul_one] using hgap u v
      simpa only [one_mul] using hlin.mono (L' := 4) (by norm_num) (Nat.zero_le 1)
  · interval_cases b
    · intro u v
      simp only [normalizationSpec, sub_self, abs_zero]
      positivity
    · exact hcoord
    · intro u v
      change |center u ^ 2 - center v ^ 2| ≤ 4 * (1 + ‖u‖ + ‖v‖) ^ 1 * ‖u - v‖
      -- Factor the variance difference and bound the two factors separately.
      rw [sq_sub_sq, abs_mul, pow_one]
      have hsum : |center u + center v| ≤ 2 * (1 + ‖u‖ + ‖v‖) :=
        (abs_add_le _ _).trans (by linarith only [hsize u, hsize v])
      calc _ ≤ (2 * (1 + ‖u‖ + ‖v‖)) * (2 * ‖u - v‖) :=
             mul_le_mul hsum (hgap u v) (abs_nonneg _) (by positivity)
        _ = _ := by ring

/-- The first row coordinate retains its transposed Gaussian marginal in each denominator's prefix. -/
theorem normalizationSpec_first_marginal (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) (β : ℕ → ℝ)
    {t : ℕ} (ht : 0 < t) (ht' : t ≤ 3) (g : ℝ → ℝ) (hg : Continuous g) :
    (normalizationSpec.freeze β).realLimit ρ false (fun u : Fin t → ℝ => g (u ⟨0, ht⟩)) =
      ∫ x, g x ∂gaussianReal 0 (ρ true / ρ false).toNNReal := by
  let S := normalizationSpec.freeze β
  let i : Fin t := ⟨0, ht⟩
  -- Restrict to the first instruction, where the correction sum is empty.
  have hrow (h : EuclideanSpace ℝ (Fin t)) : S.realRow ρ t false h i = h i := by
    have ho : S.outputClass i = false := rfl
    rw [Spec.realRow, if_pos ho]
    calc
      S.row (S.stage ρ t).coef (padHats h) t i =
          S.row (S.stage ρ t).coef (padHats h) 1 (Fin.last 0) :=
        S.row_castLE _ _ ht (Fin.last 0)
      _ = h i := by
        rw [Spec.row, Fin.snoc_last]
        simp [padHats, ht, i]
  -- The first variance is fixed at stage one by the transposed use on the constant input.
  have hcov : (S.stage ρ t).hatCov t i i = ρ true / ρ false := by
    change (S.stage ρ t).cov 0 0 = _
    rw [S.stage_cov_of_le ρ (k := 1) ht Nat.zero_lt_one Nat.zero_lt_one,
      S.stage_succ_cov_new ρ 0 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, Stage.expect, Stage.input,
      Spec.rowInput, S, Spec.freeze, normalizationSpec]
  -- Coordinate evaluation pushes the stage Gaussian forward to this scalar Gaussian.
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0) (i := i)
    (S.stage_posSemidef ρ (normalizationSpec_prefix_pl.freeze_pl β) hρ ht')
  simp only [PiLp.zero_apply, hcov] at hmp
  change S.realLimit ρ false (fun u : Fin t → ℝ => g (u i)) = _
  simp only [Spec.realLimit, hrow]
  rw [← hmp.map_eq, integral_map hmp.measurable.aemeasurable hg.aestronglyMeasurable]

theorem normalizationSpec_centres (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    normalizationSpec.alpha ρ 1 = 0 ∧ normalizationSpec.alpha ρ 2 = ρ true / ρ false ∧
      normalizationSpec.alpha ρ 3 = ρ true / ρ false := by
  -- The first scalar reads the mean of the first coordinate.
  have hmean : normalizationSpec.alpha ρ 1 = 0 := by
    rw [Spec.alpha.eq_1]
    exact (normalizationSpec_first_marginal ρ hρ _ (t := 1) (by norm_num) (by norm_num)
      (fun x => x) continuous_id).trans integral_id_gaussianReal
  -- Both square tests have the same second moment, at any frozen scalar values.
  have hsq {t : ℕ} (ht : 0 < t) (ht' : t ≤ 3) (β : ℕ → ℝ) :
      (normalizationSpec.freeze β).realLimit ρ false (fun u : Fin t → ℝ => u ⟨0, ht⟩ ^ 2) =
        ρ true / ρ false := by
    rw [normalizationSpec_first_marginal ρ hρ β ht ht' (fun x => x ^ 2) (continuous_pow 2),
      integral_sq_gaussianReal_zero, Real.coe_toNNReal _ (div_pos (hρ true) (hρ false)).le]
  refine ⟨hmean, ?_, ?_⟩
  · rw [Spec.alpha.eq_1]
    change (normalizationSpec.freeze _).realLimit ρ false
      (fun u : Fin 2 → ℝ => (u 0 - normalizationSpec.alpha ρ 1) ^ 2) = _
    simp only [hmean, sub_zero]
    exact hsq (t := 2) (by norm_num) (by norm_num) _
  · rw [Spec.alpha.eq_1]
    exact hsq (t := 3) (by norm_num) le_rfl _

private theorem jointPLOnMomentBox_of_packed {k p : ℕ} {α : ℕ → ℝ} {r L : ℝ}
    {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hf : Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
      f (fun i => v (Fin.castAdd k i)) (fun j => v (Fin.natAdd k j))) L p) :
    JointPLOnMomentBox f α r L p := by
  constructor
  · change Measurable (fun x : (Fin k → ℝ) × (Fin k → ℝ) => f x.1 x.2)
    exact ((hf.continuous.comp (Fin.continuous_append k k)).congr fun x => by
      simp only [Function.comp_apply, Fin.append_left, Fin.append_right]).measurable
  · intro μ μ' u u' _ _
    simpa only [Fin.append_left, Fin.append_right] using hf (Fin.append μ u) (Fin.append μ' u')

theorem normalizationSpec_local {α : ℕ → ℝ} (hv : 0 < α 2) (hs : 0 < α 3) :
    ∃ L : ℝ, LocalFeedbackPLProgram normalizationSpec 5 α (min (α 2) (α 3) / 2) L 1 := by
  let r := min (α 2) (α 3) / 2
  have hr : 0 < r := half_pos (lt_min hv hs)
  -- Both denominator coordinates stay above half their respective centres.
  have hb₂ : α 2 / 2 ≤ α 2 - r := by
    dsimp only [r]
    linarith [min_le_left (α 2) (α 3)]
  have hb₃ : α 3 / 2 ≤ α 3 - r := by
    dsimp only [r]
    linarith [min_le_right (α 2) (α 3)]
  have hLN := layerNorm_on_momentBox (α := α) (0 : Fin 3) 1 2 hr (half_pos hv) hb₂
  have hRMS := rmsNorm_on_momentBox (α := α) (0 : Fin 4) 3 hr (half_pos hs) hb₃
  let Kln := 2 / Real.sqrt (α 2 / 2) + (1 + (|α 1| + r)) / (2 * (α 2 / 2) * Real.sqrt (α 2 / 2))
  let Krms := 1 / Real.sqrt (α 3 / 2) + 1 / (2 * (α 3 / 2) * Real.sqrt (α 3 / 2))
  let L := max 4 (max Kln Krms)
  have h4 : (4 : ℝ) ≤ L := le_max_left _ _
  have hL : 0 ≤ L := (by norm_num : (0 : ℝ) ≤ 4).trans h4
  -- Enlarge each instruction's constant to the common bound.
  have enlarge {k : ℕ} {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K : ℝ}
      (hf : JointPLOnMomentBox f α r K 1) (hK : K ≤ L) : JointPLOnMomentBox f α r L 1 := by
    refine ⟨hf.measurable, fun μ μ' u u' hμ hμ' => (hf.bound μ μ' u u' hμ hμ').trans ?_⟩
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hK (by positivity)) (norm_nonneg _)
  refine ⟨L, hr, hL, ?_, ?_⟩
  · intro k hk
    by_cases hp : k < 3
    · refine enlarge (K := 4) ?_ h4
      exact jointPLOnMomentBox_of_packed (normalizationSpec_prefix_pl.input_pl k hp)
    rcases (show k = 3 ∨ k = 4 by omega) with rfl | rfl
    · simpa only [normalizationSpec, one_mul] using
        enlarge hLN ((le_max_left Kln Krms).trans (le_max_right 4 _))
    · simpa only [normalizationSpec, one_mul] using
        enlarge hRMS ((le_max_right Kln Krms).trans (le_max_right 4 _))
  · intro k hk
    by_cases hp : k < 3
    · refine enlarge (K := 4) ?_ h4
      exact jointPLOnMomentBox_of_packed (normalizationSpec_prefix_pl.moment_pl k hp)
    rcases (show k = 3 ∨ k = 4 by omega) with rfl | rfl
    · -- Moment three squares the first history coordinate in the right half of the packed row.
      refine enlarge (K := 1) ?_ ((by norm_num : (1 : ℝ) ≤ 4).trans h4)
      apply jointPLOnMomentBox_of_packed
      let j := Fin.natAdd 3 (0 : Fin 3)
      change Limits.PseudoLipschitz (fun v : Fin (3 + 3) → ℝ => v j ^ 2) 1 1
      simpa only [sq] using pseudoLipschitz_mul_coord j j
    · refine ⟨measurable_const, fun μ μ' u u' _ _ => ?_⟩
      change |(0 : ℝ) - 0| ≤ _
      rw [sub_self, abs_zero]
      exact mul_nonneg (mul_nonneg hL (by positivity)) (norm_nonneg _)

private theorem normalizationSpec_frozen_row (β : ℕ → ℝ) (ρ : Bool → ℝ) {T : ℕ}
    (h : ℕ → ℝ) (k : Fin T) :
    (normalizationSpec.freeze β).row ((normalizationSpec.freeze β).stage ρ T).coef h T k = h k := by
  let S := normalizationSpec.freeze β
  -- A is used only transposed, and B only forward, so every reverse-history cross moment is zero.
  have hn (j i : ℕ) : ¬ S.reverse j i := by
    by_cases hj : j = 0 <;> by_cases hi : i = 0 <;>
      simp [Spec.reverse, S, Spec.freeze, normalizationSpec, hj, hi]
  have hcross : (S.stage ρ k).cross S k = 0 := by
    funext i
    simp only [Stage.cross, if_neg (hn k i), Pi.zero_apply]
  have ha (i : Fin (k : ℕ)) : (S.stage ρ T).coef k i = 0 := by
    rw [S.stage_coef_of_le ρ (Nat.succ_le_of_lt k.isLt) (Nat.lt_succ_self _) i, S.stage_succ_coef]
    simp [i.isLt, Stage.coefVec, hcross]
  change S.row (S.stage ρ T).coef h T k = h k
  rw [TransposeBounds.row_entry S _ h k.isLt]
  simp only [ha, zero_mul, Finset.sum_const_zero, add_zero]

private theorem normalizationSpec_frozen_meanSq (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c)
    (k : Fin 5) (hk : (k : ℕ) = 3 ∨ (k : ℕ) = 4) :
    (normalizationSpec.freeze (normalizationSpec.alpha ρ)).realLimit ρ (normalizationSpec.outputClass k)
      (fun u : Fin 5 → ℝ => u k * u k) = 1 := by
  let α := normalizationSpec.alpha ρ
  let v := ρ true / ρ false
  let S := normalizationSpec.freeze α
  have hv : 0 < v := div_pos (hρ true) (hρ false)
  obtain ⟨hm, h₂, h₃⟩ : α 1 = 0 ∧ α 2 = v ∧ α 3 = v := normalizationSpec_centres ρ hρ
  obtain ⟨L, P⟩ := normalizationSpec_local (α := α) (h₂.symm ▸ hv) (h₃.symm ▸ hv)
  let r := min (α 2) (α 3) / 2
  -- Projection fixes the centres, so the frozen inputs inherit the projected program's PL bound.
  have hfix (b : ℕ) : projectMoment (α b) r (α b) = α b := by
    apply projectMoment_of_mem
    simpa only [sub_self, abs_zero] using P.radius_pos.le
  let K := freezeConst (projectedPLConst α 5 r L 1) 1 5 α
  have hP : PLProgram S 5 K 1 := by
    have hQ := P.project.freeze_pl α
    refine ⟨hQ.L_nonneg, fun _ _ _ _ _ => rfl, fun j hj => ?_⟩
    have h := hQ.pl j hj
    change Limits.PseudoLipschitz (fun u => normalizationSpec.σ j *
      normalizationSpec.φ j (fun b => projectMoment (α b) r (α b)) u) K 1 at h
    -- The original freeze reads the unprojected centre at each scalar coordinate.
    change Limits.PseudoLipschitz (fun u => normalizationSpec.σ j *
      normalizationSpec.φ j (fun b => α b) u) K 1
    simpa only [hfix] using h
  let μ := TransposeBounds.hatLaw S ρ 5
  let X (j : ℕ) (ω : EuclideanSpace ℝ (Fin 5)) := S.rowInput (S.row (S.stage ρ 5).coef (padHats ω) 5) j
  -- The diagonal hat covariance reads the input second moment at this same horizon.
  have hhat (j : Fin 5) : (∫ ω, padHats ω j * padHats ω j ∂μ) =
      S.hatScale ρ j * ∫ ω, X j ω * X j ω ∂μ := by
    have hc : S.sameClass j j := ⟨rfl, rfl⟩
    simpa only [if_pos hc] using TransposeBounds.hat_inner S ρ hP hρ j.isLt j.isLt
  have hX₀ (ω : EuclideanSpace ℝ (Fin 5)) : X 0 ω = 1 := by
    change (1 : ℝ) * 1 = 1
    exact one_mul _
  have h₀ : (∫ ω, padHats ω 0 * padHats ω 0 ∂μ) = v := by
    have h := hhat (0 : Fin 5)
    change (∫ ω, padHats ω 0 * padHats ω 0 ∂μ) = v * ∫ ω, X 0 ω * X 0 ω ∂μ at h
    simpa only [hX₀, one_mul, integral_const, probReal_univ, one_smul, mul_one] using h
  -- The zero centre and equal variance centres give both normalized inputs the same frozen value.
  have hrow₀ (ω : EuclideanSpace ℝ (Fin 5)) :
      S.row (S.stage ρ 5).coef (padHats ω) 5 0 = padHats ω 0 :=
    normalizationSpec_frozen_row α ρ (padHats ω) 0
  have hX (ω : EuclideanSpace ℝ (Fin 5)) : X k ω = padHats ω 0 / Real.sqrt v := by
    rcases hk with h | h
    · rw [h]
      change 1 * ((S.row _ _ 5 0 - α 1) / Real.sqrt (α 2)) = _
      rw [one_mul, hrow₀, hm, sub_zero, h₂]
    · rw [h]
      change 1 * (S.row _ _ 5 0 / Real.sqrt (α 3)) = _
      rw [one_mul, hrow₀, h₃]
  have hscale : S.hatScale ρ k = 1 := by
    rcases hk with h | h <;> rw [h] <;> exact div_self (hρ false).ne'
  have hrow (ω : EuclideanSpace ℝ (Fin 5)) :
      S.realRow ρ 5 (normalizationSpec.outputClass k) ω k = padHats ω k := by
    change (if S.outputClass k = S.outputClass k then S.row _ _ 5 k else 0) = _
    rw [if_pos rfl]
    exact normalizationSpec_frozen_row α ρ (padHats ω) k
  have hprod (ω : EuclideanSpace ℝ (Fin 5)) :
      X k ω * X k ω = (padHats ω 0 * padHats ω 0) / v := by
    rw [hX, div_mul_div_comm, Real.mul_self_sqrt hv.le]
  change (∫ ω, S.realRow ρ 5 (normalizationSpec.outputClass k) ω k *
    S.realRow ρ 5 (normalizationSpec.outputClass k) ω k ∂μ) = 1
  simp only [hrow]
  rw [hhat k, hscale, one_mul]
  simp_rw [hprod]
  rw [integral_div, h₀, div_self hv.ne']

/-- P71 Cor 14 yields unit output mean squares after both ε-free normalisations in this rectangular program. -/
theorem rmsNorm_layerNorm_real_ratios (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c)
    {n : ℕ → Bool → ℕ} {ν : ℕ → ℕ} (hν : Tendsto ν atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) :
    normalizationSpec.alpha ρ 2 = ρ true / ρ false ∧ normalizationSpec.alpha ρ 3 = ρ true / ρ false ∧
      Programs.CvP (fun m => law normalizationSpec (n m))
        (fun m W => empMoment normalizationSpec (n m) W 3 2) 1 ∧
      Programs.CvP (fun m => law normalizationSpec (n m))
        (fun m W => empMoment normalizationSpec (n m) W 4 2) 1 ∧
      FixedRatioFeedbackLimit normalizationSpec 5 ρ n := by
  obtain ⟨_, hv, hs⟩ := normalizationSpec_centres ρ hρ
  have hpos := div_pos (hρ true) (hρ false)
  obtain ⟨L, hL⟩ := normalizationSpec_local (α := normalizationSpec.alpha ρ)
    (by simpa only [hv] using hpos) (by simpa only [hs] using hpos)
  have hmaster := local_feedback_master_real_ratios hL hρ hν hn
  have hsq (k : Fin 5) (hk : (k : ℕ) = 3 ∨ (k : ℕ) = 4) :
      Programs.CvP (fun m => law normalizationSpec (n m))
        (fun m W => empMoment normalizationSpec (n m) W k 2) 1 := by
    let j := Fin.castAdd 5 k
    let test (u : Fin (5 + 5) → ℝ) : ℝ := u j * u j
    have havg := hmaster.average (normalizationSpec.outputClass k) test (pseudoLipschitz_mul_coord j j)
    refine (havg.congr (fun m W => stackedAverage_output_meanSq normalizationSpec (n m) W k)).congr_lim ?_
    -- The left half of the stacked row contains the original output coordinate.
    have htest :
        (fun u : Fin 5 → ℝ => test (stackedRow normalizationSpec (normalizationSpec.outputClass k)
          (normalizationSpec.alpha ρ) u)) = (fun u : Fin 5 → ℝ => u k * u k) := by
      funext u
      simp only [test, j, stackedRow, Fin.append_left]
    rw [htest]
    exact normalizationSpec_frozen_meanSq ρ hρ k hk
  exact ⟨hv, hs, hsq 3 (Or.inl rfl), hsq 4 (Or.inr rfl), hmaster⟩

#print axioms rmsNorm_layerNorm_real_ratios

/-- Both normalized inputs and their outputs have uniformly tight empirical powers on each balanced box. -/
theorem normalizationSpec_uniform_tight {R : ℝ} (hR : 1 ≤ R) {k : ℕ} (hk : k < 5)
    {q : ℝ} (hq : 0 < q) {δ : ENNReal} (hδ : 0 < δ) :
    ∃ B : ℝ, ∀ N : Bool → ℕ, Balanced N R (minDim N) →
      law normalizationSpec N {W | B < empiricalAbsPower normalizationSpec N W k q} ≤ δ ∧
      law normalizationSpec N {W | B < empiricalInputAbsPower normalizationSpec N W k q} ≤ δ := by
  refine uniform_tight_empiricalAbsPower normalizationSpec hR ?_ hk hq hδ
  intro ρ hbox _
  have hρ (c : Bool) : 0 < ρ c := zero_lt_one.trans_le (hbox c).1
  obtain ⟨_, hv, hs⟩ := normalizationSpec_centres ρ hρ
  have hpos := div_pos (hρ true) (hρ false)
  obtain ⟨L, hL⟩ := normalizationSpec_local (α := normalizationSpec.alpha ρ)
    (hv.symm ▸ hpos) (hs.symm ▸ hpos)
  exact ⟨_, L, 1, hL⟩

#print axioms normalizationSpec_uniform_tight

end TensorEngine.VardimReal
