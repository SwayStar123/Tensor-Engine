/- `sandwich_limit` is not vacuous: its Z-dot term is nonzero, E Z² strictly above the CLT size r E X², whenever a
   forward hat of the matrix meets the transposed use's input (`sandwich_limit_lt`). Two witnesses: `tanhSpec`
   (A tanh 1 forward, then Aᵀ tanh(1 + Z_0)) at the irrational ratios `tanhRatio` (r = 1 / √2), and `reuseSpec`
   (square A forward on tanh 1 and on tanh(1 + Z_0), then Aᵀ tanh(1 + Z_0)): k = 2 with a non-constant forward input;
   both earlier uses are forward, so the ordering hypothesis holds vacuously. -/
import TensorEngine.Proofs.TransposeBounds.Limit
import TensorEngine.Proofs.VardimReal.RealWitness

open MeasureTheory ProbabilityTheory Finset Submodule
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.TransposeBounds

open VardimReal

lemma inner_of_ae {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {F G : Lp ℝ 2 μ} {f g : Ω → ℝ}
    (hF : F =ᵐ[μ] f) (hG : G =ᵐ[μ] g) : ⟪F, G⟫ = ∫ ω, f ω * g ω ∂μ := by
  rw [L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [hF, hG] with ω h1 h2
  simp [h1, h2, mul_comm]

section Strict

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

/-- A forward hat H_i of the matrix with E[H_i X] ≠ 0 makes the Z-dot term live: r E X² < E Z². -/
theorem sandwich_limit_lt {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k : ℕ} (hk : k < T)
    (htr : S.tr k = true)
    (hord : ∀ i j, i < j → j < k → S.mat i = S.mat k → S.mat j = S.mat k → S.tr i = true → S.tr j = true)
    {i : ℕ} (hi : i < k) (hm : S.mat i = S.mat k) (hf : S.tr i = false)
    (hc : ∫ ω, padHats ω i * S.rowInput (S.realRow ρ T (S.inputClass k) ω) k ∂hatLaw S ρ T ≠ 0) :
    S.hatScale ρ k * S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) <
      S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) := by
  obtain ⟨d, ξ, dir, Z, H, X, -, -, hX, hspan, -, -, -, -, -, -, hE, -, -⟩ := sandwich_limit S ρ P hρ hk htr hord
  rw [hE, lt_add_iff_pos_right]
  refine mul_pos (pow_pos (div_pos (hρ _) (hρ _) : 0 < S.hatScale ρ k) 2) ?_
  have hH := memLp_hat S ρ (T := T) (hi.trans hk)
  have hmem : hH.toLp _ ∈ span ℝ (Set.range ξ) := by
    rw [hspan]
    exact subset_span ⟨i, hi, hm, hf, hH.coeFn_toLp⟩
  rcases (sum_nonneg fun t _ => sq_nonneg ⟪ξ t, X⟫).lt_or_eq with h | h
  · exact h
  have h0 : ∀ t, ⟪ξ t, X⟫ = 0 := fun t =>
    pow_eq_zero_iff (n := 2) (by norm_num) |>.1 ((sum_eq_zero_iff_of_nonneg fun t _ => sq_nonneg _).1 h.symm t
      (mem_univ t))
  obtain ⟨β, hβ⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hmem
  refine absurd ?_ hc
  rw [← inner_of_ae hH.coeFn_toLp hX, ← hβ, sum_inner]
  exact sum_eq_zero fun t _ => by rw [real_inner_smul_left, h0, mul_zero]

end Strict

/-- The witness at k = 1: the hypotheses of `sandwich_limit` hold, r = 1 / √2, and r E X² < E Z². -/
theorem sandwich_limit_witness :
    tanhSpec.tr 1 = true ∧
    (∀ i j, i < j → j < 1 → tanhSpec.mat i = tanhSpec.mat 1 → tanhSpec.mat j = tanhSpec.mat 1 →
      tanhSpec.tr i = true → tanhSpec.tr j = true) ∧
    tanhSpec.hatScale tanhRatio 1 = 1 / Real.sqrt 2 ∧
    tanhSpec.hatScale tanhRatio 1 *
        tanhSpec.realLimit (T := 2) tanhRatio (tanhSpec.inputClass 1) (fun u => tanhSpec.rowInput u 1 ^ 2) <
      tanhSpec.realLimit (T := 2) tanhRatio (tanhSpec.outputClass 1) (fun u => u 1 ^ 2) := by
  have htr : tanhSpec.tr 1 = true := by simp [tanhSpec]
  have hord : ∀ i j, i < j → j < 1 → tanhSpec.mat i = tanhSpec.mat 1 → tanhSpec.mat j = tanhSpec.mat 1 →
      tanhSpec.tr i = true → tanhSpec.tr j = true := fun i j hij hj => by omega
  have hr : tanhSpec.hatScale tanhRatio 1 = 1 / Real.sqrt 2 := by
    simp [Spec.hatScale, Spec.inputClass, tanhSpec, tanhRatio]
  refine ⟨htr, hord, hr, ?_⟩
  -- E[H_0 X_1] = E[H tanh(1 + H)] > 0
  have hcross : ∫ ω, padHats ω 0 * tanhSpec.rowInput (tanhSpec.realRow tanhRatio 2 (tanhSpec.inputClass 1) ω) 1
      ∂hatLaw tanhSpec tanhRatio 2 = tanhCross := by
    simp_rw [rowInput_realRow]
    have := cross_eq tanhSpec tanhRatio tanh_lipschitzProgram.toPL tanhRatio_pos (k := 1) (by norm_num) 0
    simp only [Fin.val_zero, tanh_reverse_one_zero, ite_true] at this
    rw [← this]
    simp only [Stage.cross, Fin.val_zero, tanh_reverse_one_zero, ite_true, tanh_stageInput_one]
    exact tanh_expect_one tanhRatio tanhRatio_pos (fun x => x * Real.tanh (1 + x))
      (continuous_id.mul (ActLower.continuous_tanh.comp (continuous_const.add continuous_id)))
  exact sandwich_limit_lt tanhSpec tanhRatio tanh_lipschitzProgram.toPL tanhRatio_pos (k := 1) (by norm_num) htr
    hord (i := 0) (by norm_num) rfl rfl (hcross.trans_ne tanhCross_pos.ne')

/-! ### A reused square matrix -/

/-- Square A (one class): A tanh 1, A tanh(1 + Z_0), then Aᵀ tanh(1 + Z_0). -/
def reuseSpec : Spec Unit where
  M := 1
  source := fun _ => ()
  target := fun _ => ()
  mat := fun _ => 0
  tr := fun k => decide (2 ≤ k)
  σ := fun _ => 1
  φ := fun k _ u => Real.tanh (1 + if h : 0 < k then u ⟨0, h⟩ else 0)
  ψ := fun _ _ _ => 0
  momentClass := fun _ => ()

/-- The unit class ratio. -/
def reuseRatio : Unit → ℝ := fun _ => 1

theorem reuse_lipschitzProgram : LipschitzProgram reuseSpec 3 1 := by
  refine ⟨zero_le_one, fun _ _ _ _ _ => rfl, fun k _ u v => ?_⟩
  simp only [reuseSpec, one_mul]
  split_ifs with h
  · exact (abs_tanh_sub_le _ _).trans (by
      simpa using single_le_sum (f := fun j => |u j - v j|) (fun _ _ => abs_nonneg _) (mem_univ ⟨0, h⟩))
  · simp only [sub_self, abs_zero]
    positivity

/-- The witness at k = 2: both earlier uses are forward (the ordering hypothesis holds vacuously), use 1's
input tanh(1 + Z_0) is not constant, r = 1, and r E X² < E Z². -/
theorem sandwich_limit_reuse_witness :
    reuseSpec.tr 0 = false ∧ reuseSpec.tr 1 = false ∧ reuseSpec.tr 2 = true ∧
    (∀ i j, i < j → j < 2 → reuseSpec.mat i = reuseSpec.mat 2 → reuseSpec.mat j = reuseSpec.mat 2 →
      reuseSpec.tr i = true → reuseSpec.tr j = true) ∧
    (∀ z : Fin 1 → ℝ, reuseSpec.rowInput z 1 = Real.tanh (1 + z 0)) ∧
    reuseSpec.hatScale reuseRatio 2 = 1 ∧
    reuseSpec.hatScale reuseRatio 2 *
        reuseSpec.realLimit (T := 3) reuseRatio (reuseSpec.inputClass 2) (fun u => reuseSpec.rowInput u 2 ^ 2) <
      reuseSpec.realLimit (T := 3) reuseRatio (reuseSpec.outputClass 2) (fun u => u 2 ^ 2) := by
  have hpos : ∀ c, 0 < reuseRatio c := fun _ => one_pos
  have hord : ∀ i j, i < j → j < 2 → reuseSpec.mat i = reuseSpec.mat 2 → reuseSpec.mat j = reuseSpec.mat 2 →
      reuseSpec.tr i = true → reuseSpec.tr j = true := fun i j hij hj _ _ hi => by
    simp only [reuseSpec, decide_eq_true_eq] at hi
    omega
  refine ⟨rfl, rfl, rfl, hord, fun z => by simp [Spec.rowInput, reuseSpec], by simp [Spec.hatScale, reuseRatio], ?_⟩
  set P := reuse_lipschitzProgram.toPL
  set μ := hatLaw reuseSpec reuseRatio 3
  have hS := reuseSpec.stage_posSemidef reuseRatio P hpos (k := 3) le_rfl
  -- the integrand is ω_0 tanh(1 + ω_0), and H_0 ~ N(0, tanh² 1)
  have hin : ∀ ω : EuclideanSpace ℝ (Fin 3),
      reuseSpec.rowInput (reuseSpec.realRow reuseRatio 3 (reuseSpec.inputClass 2) ω) 2 = Real.tanh (1 + ω 0) :=
    fun ω => by
      have hrow : reuseSpec.row (reuseSpec.stage reuseRatio 3).coef (padHats ω) 3 0 = ω 0 := by
        rw [show (0 : Fin 3) = ⟨0, by norm_num⟩ from rfl, row_entry reuseSpec _ _ (by norm_num : 0 < 3)]
        simp [padHats]
      rw [rowInput_realRow]
      simp [Spec.rowInput, reuseSpec, Spec.outputClass, Spec.inputClass]
      exact congrArg (fun t => Real.tanh (1 + t)) hrow
  have hvar : (reuseSpec.stage reuseRatio 3).hatCov 3 0 0 = Real.tanh 1 ^ 2 := by
    have h := hat_inner reuseSpec reuseRatio P hpos (i := 0) (j := 0) (by norm_num) (by norm_num)
    simp only [padHats, show (0 : ℕ) < 3 by norm_num, dite_true, Fin.zero_eta] at h
    rw [integral_coord_mul hS] at h
    · simp only [show reuseSpec.sameClass 0 0 from ⟨rfl, rfl⟩, ite_true] at h
      refine h.trans ?_
      simp [Spec.hatScale, reuseRatio, Spec.rowInput, reuseSpec, sq]
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0) hS (i := 0)
  have hcross : ∫ ω, padHats ω 0 * reuseSpec.rowInput (reuseSpec.realRow reuseRatio 3 (reuseSpec.inputClass 2) ω) 2
      ∂μ = tanhCross := by
    simp_rw [hin]
    simp only [padHats, show (0 : ℕ) < 3 by norm_num, dite_true, Fin.zero_eta]
    have hg : Continuous fun x : ℝ => x * Real.tanh (1 + x) :=
      continuous_id.mul (ActLower.continuous_tanh.comp (continuous_const.add continuous_id))
    rw [← integral_map hmp.measurable.aemeasurable hg.aestronglyMeasurable, hmp.map_eq, hvar]
    rfl
  exact sandwich_limit_lt reuseSpec reuseRatio P hpos (k := 2) (by norm_num) rfl hord (i := 0) (by norm_num) rfl rfl
    (hcross.trans_ne tanhCross_pos.ne')

end TensorEngine.TransposeBounds
