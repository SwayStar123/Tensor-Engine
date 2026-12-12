import TensorEngine.Proofs.RankFree.ThresholdWitness
import TensorEngine.Proofs.Programs.NonSmooth.Defs

open MeasureTheory
open TensorEngine.Programs.GenX.NonSmooth

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

private def rampOnTwo (x : Row 2) : ℝ := 1 + max (|x 0| - |x 1|) 0
private def kinkOnTwo (x : Row 2) : ℝ := x 1 - x 0 + (x 0)^7

/-- A scalar and the first shared-matrix output are the two ramp arguments. -/
def thresholdRampExpr : PExpr 3 := .comp rampOnTwo ![.var 0, .var 2]

private def thresholdKinkExpr : PExpr 4 := .comp kinkOnTwo ![.var 2, .var 3]

/-- The bounded transpose gate is a step of the seventh-degree polynomial. -/
def thresholdTransposeExpr : PExpr 4 := .step thresholdKinkExpr

private lemma ramp_difference (a b x y : ℝ) :
    |(1 + max (|a| - |x|) 0) - (1 + max (|b| - |y|) 0)| ≤ |a - b| + |x - y| := by
  rw [add_sub_add_left_eq_sub]
  refine (abs_max_sub_max_le_abs _ _ _).trans ?_
  have h : (|a| - |x|) - (|b| - |y|) = (|a| - |b|) - (|x| - |y|) := by ring
  rw [h]
  exact (abs_sub _ _).trans (add_le_add (abs_abs_sub_abs_le_abs_sub _ _)
    (abs_abs_sub_abs_le_abs_sub _ _))

/-- The pivot gate is globally 2-Lipschitz on the row-and-scalar product. -/
lemma threshold_pivot_lipschitz : LipschitzWith 2 (thresholdWitness.φ 2) := by
  apply LipschitzWith.of_dist_le_mul
  intro ⟨u, a⟩ ⟨v, b⟩
  rw [Real.dist_eq, Prod.dist_eq]
  change |(1 + max (|eg a 0| - |eg u 1|) 0) - (1 + max (|eg b 0| - |eg v 1|) 0)| ≤
    2 * max (dist u v) (dist a b)
  have ha : |eg a 0 - eg b 0| ≤ max (dist u v) (dist a b) :=
    (abs_eg_sub_le_norm a b 0).trans ((dist_eq_norm a b).symm.le.trans (le_max_right _ _))
  have hu : |eg u 1 - eg v 1| ≤ max (dist u v) (dist a b) :=
    (abs_eg_sub_le_norm u v 1).trans ((dist_eq_norm u v).symm.le.trans (le_max_left _ _))
  exact (ramp_difference _ _ _ _).trans (by linarith only [ha, hu])

private lemma abs_coord_sub_le {d : ℕ} (u v : Row d) (j : Fin d) : |u j - v j| ≤ ‖u - v‖ := by
  simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (u-v) j

private lemma kink_pl : Limits.PseudoLipschitz kinkOnTwo 9 6 := by
  intro u v
  let R := 1 + ‖u‖ + ‖v‖
  have hR : 1 ≤ R := by
    dsimp [R]
    linarith [norm_nonneg u, norm_nonneg v]
  have hRm : max |u 0| |v 0| ≤ R := by
    have hu : |u 0| ≤ ‖u‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u 0
    have hv : |v 0| ≤ ‖v‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm v 0
    dsimp [R]
    exact max_le (by linarith [norm_nonneg v]) (by linarith [norm_nonneg u])
  have h7 : |(u 0)^7 - (v 0)^7| ≤ ‖u - v‖ * 7 * R^6 := by
    refine (abs_pow_sub_pow_le (a := u 0) (b := v 0) (n := 7)).trans ?_
    exact mul_le_mul (mul_le_mul (abs_coord_sub_le u v 0) (by norm_num) (by positivity)
      (norm_nonneg _)) (pow_le_pow_left₀ (by positivity) hRm _) (by positivity) (by positivity)
  have he : kinkOnTwo u - kinkOnTwo v =
      ((u 1 - v 1) - (u 0 - v 0)) + ((u 0)^7 - (v 0)^7) := by unfold kinkOnTwo; ring
  change _ ≤ 9 * R^6 * ‖u - v‖
  rw [he]
  calc
    _ ≤ (|u 1 - v 1| + |u 0 - v 0|) + |(u 0)^7 - (v 0)^7| :=
      (abs_add_le _ _).trans (add_le_add (abs_sub _ _) le_rfl)
    _ ≤ _ := by
      have h1 : 1 ≤ R^6 := one_le_pow₀ hR
      nlinarith only [abs_coord_sub_le u v 1, abs_coord_sub_le u v 0, h7,
        mul_nonneg (norm_nonneg (u-v)) (sub_nonneg.mpr h1)]

lemma thresholdRampExpr_wf : thresholdRampExpr.WF := by
  refine ⟨⟨2, 0, ?_⟩, ?_⟩
  · intro u v
    simp only [pow_zero, mul_one]
    exact (ramp_difference (u 0) (v 0) (u 1) (v 1)).trans (by
      linarith only [abs_coord_sub_le u v 0, abs_coord_sub_le u v 1])
  · intro j
    fin_cases j <;> trivial

lemma thresholdTransposeExpr_wf : thresholdTransposeExpr.WF := by
  refine ⟨⟨9, 6, kink_pl⟩, ?_⟩
  intro j
  fin_cases j <;> trivial

lemma thresholdRampExpr_eval (u : Row 2) (θ : Row 1) :
    thresholdRampExpr.eval (Fin.append θ u) = thresholdWitness.φ 2 (u, θ) := rfl

lemma thresholdTransposeExpr_eval (u : Row 3) (θ : Row 1) :
    thresholdTransposeExpr.eval (Fin.append θ u) = thresholdWitness.φ 3 (u, θ) := rfl

/-- No step node of the transpose gate has a kink atom at the frozen scalar. -/
lemma thresholdTransposeExpr_noKinkAtom :
    thresholdTransposeExpr.NoKinkAtom (thresholdWitness.law 3)
      (fun u => Fin.append (fun l : Fin 1 => thresholdWitness.star 3 l) u) := by
  refine ⟨?_, ?_⟩
  · intro j
    fin_cases j <;> trivial
  · have he : {u : Row 3 | thresholdKinkExpr.eval
          (Fin.append (fun l : Fin 1 => thresholdWitness.star 3 l) u) = 0} =
        {u | ¬ (eg u 2 - eg u 1 + (eg u 1)^7 ≠ 0)} := by
      ext u
      change (eg u 2 - eg u 1 + (eg u 1)^7 = 0) ↔ _
      simp
    change thresholdWitness.law 3 {u | thresholdKinkExpr.eval
      (Fin.append (fun l : Fin 1 => thresholdWitness.star 3 l) u) = 0} = 0
    rw [he]
    exact ae_iff.1 threshold_regular.2.2.2.2

/-- A globally Lipschitz zero pivot and a bounded atom-free piecewise gate can still give divergent moments. -/
lemma threshold_source_witness :
    thresholdWitness.gateCont (fun _ => 0) ∧ thresholdWitness.scalarCont (fun _ => 1) ∧
    thresholdWitness.pivot 2 = 0 ∧ LipschitzWith 2 (thresholdWitness.φ 2) ∧
    thresholdRampExpr.WF ∧
      (∀ (u : Row 2) (θ : Row 1), thresholdRampExpr.eval (Fin.append θ u) = thresholdWitness.φ 2 (u, θ)) ∧
    thresholdTransposeExpr.WF ∧
      (∀ (u : Row 3) (θ : Row 1), thresholdTransposeExpr.eval (Fin.append θ u) = thresholdWitness.φ 3 (u, θ)) ∧
    thresholdTransposeExpr.NoKinkAtom (thresholdWitness.law 3)
      (fun u => Fin.append (fun l : Fin 1 => thresholdWitness.star 3 l) u) ∧
    (∀ (u : Row 3) (θ : Row 1), |thresholdWitness.φ 3 (u, θ)| ≤ 1) ∧
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
      mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} := by
  let h := threshold_regular
  refine ⟨h.1, h.2.1, h.2.2.1, threshold_pivot_lipschitz, thresholdRampExpr_wf, thresholdRampExpr_eval,
    thresholdTransposeExpr_wf, thresholdTransposeExpr_eval, thresholdTransposeExpr_noKinkAtom, ?_,
    threshold_divergence threshold_growth⟩
  intro u θ
  change |if 0 < eg u 2 - eg u 1 + (eg u 1)^7 then (1 : ℝ) else 0| ≤ 1
  split_ifs <;> norm_num

end TensorEngine.Programs.RankFree
