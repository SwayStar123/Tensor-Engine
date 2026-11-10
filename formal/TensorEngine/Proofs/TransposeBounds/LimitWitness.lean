/- `sandwich_limit` is not vacuous: `tanhSpec` (A tanh 1 forward, then Aᵀ tanh(1 + Z_0)) at the irrational ratios
   `tanhRatio` (r = fan_out / fan_in = 1 / √2) meets its hypotheses with a non-constant backward input, and its Z-dot
   term is nonzero: E Z² lies strictly above the CLT size r E X². -/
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

/-- The witness: the hypotheses of `sandwich_limit` hold at k = 1, r = 1 / √2, and r E X² < E Z². -/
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
  set P := tanh_lipschitzProgram.toPL
  obtain ⟨d, ξ, dir, Z, H, X, -, -, hX, hspan, -, -, -, -, -, -, hE, -, -⟩ :=
    sandwich_limit tanhSpec tanhRatio P tanhRatio_pos (k := 1) (by norm_num) htr hord
  change _ < tanhSpec.realLimit tanhRatio (tanhSpec.outputClass 1) (fun u => u ⟨1, by norm_num⟩ ^ 2)
  rw [hE, lt_add_iff_pos_right]
  refine mul_pos (by rw [hr]; positivity) ?_
  -- the forward hat meets the backward input: E[H_0 X_1] = E[H tanh(1 + H)] > 0
  have hH0 := memLp_hat tanhSpec tanhRatio (T := 2) (i := 0) (by norm_num)
  have hmem : hH0.toLp _ ∈ span ℝ (Set.range ξ) := by
    rw [hspan]
    exact subset_span ⟨0, by norm_num, rfl, rfl, hH0.coeFn_toLp⟩
  have hcross : ⟪hH0.toLp _, X⟫ = tanhCross := by
    rw [inner_of_ae hH0.coeFn_toLp hX]
    simp_rw [rowInput_realRow]
    have := cross_eq tanhSpec tanhRatio P tanhRatio_pos (k := 1) (by norm_num) 0
    simp only [Fin.val_zero, tanh_reverse_one_zero, ite_true] at this
    rw [← this]
    simp only [Stage.cross, Fin.val_zero, tanh_reverse_one_zero, ite_true, tanh_stageInput_one]
    exact tanh_expect_one tanhRatio tanhRatio_pos (fun x => x * Real.tanh (1 + x))
      (continuous_id.mul (ActLower.continuous_tanh.comp (continuous_const.add continuous_id)))
  by_contra hle
  have h0 : ∀ t, ⟪ξ t, X⟫ = 0 := fun t => by
    have := (sum_eq_zero_iff_of_nonneg fun t _ => sq_nonneg ⟪ξ t, X⟫).1
      (le_antisymm (not_lt.1 hle) (sum_nonneg fun t _ => sq_nonneg _)) t (mem_univ t)
    exact pow_eq_zero_iff (n := 2) (by norm_num) |>.1 this
  obtain ⟨β, hβ⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hmem
  have : ⟪hH0.toLp _, X⟫ = 0 := by
    rw [← hβ, sum_inner]
    exact sum_eq_zero fun t _ => by rw [real_inner_smul_left, h0, mul_zero]
  exact tanhCross_pos.ne' (hcross.symm.trans this)

end TensorEngine.TransposeBounds
