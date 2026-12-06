import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep.Factor
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

/-! Perturbative tanh instance: s = ηy ≤ 1/256, F(s) = s·A(s), and A stays close to K ∈ [2/3, 1]. -/

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The endpoint, unique-root and quadratic-growth consequences of coefficient control. -/
private lemma small_target_of_coefficient_control (B : ℝ → ℝ)
    (h0 : 2 / 3 ≤ B 0 ∧ B 0 ≤ 1)
    (hLip : ∀ s ∈ Set.Icc (0 : ℝ) (1 / 256), ∀ t ∈ Set.Icc (0 : ℝ) (1 / 256),
      |B s - B t| ≤ 20 * |s - t|) :
    ∃ ηStar ∈ Set.Ioo (1 / 2 : ℝ) 2,
      (ηStar / 512) * B (ηStar / 512) = 1 / 512 ∧
      ∀ η ∈ Set.Icc (1 / 2 : ℝ) 2,
        (1 / 1024 : ℝ) * |η - ηStar| ≤ |(η / 512) * B (η / 512) - 1 / 512| ∧
        (1 / 2097152 : ℝ) * (η - ηStar) ^ 2 ≤ ((η / 512) * B (η / 512) - 1 / 512) ^ 2 / 2 ∧
        (((η / 512) * B (η / 512) - 1 / 512) ^ 2 / 2 = 0 ↔ η = ηStar) := by
  have hmap : ∀ η ∈ Set.Icc (1 / 2 : ℝ) 2, η / 512 ∈ Set.Icc (0 : ℝ) (1 / 256) := by
    intro η hη
    constructor <;> linarith [hη.1, hη.2]
  have hinc : ∀ s ∈ Set.Icc (0 : ℝ) (1 / 256), ∀ t ∈ Set.Icc (0 : ℝ) (1 / 256), s ≤ t →
      (49 / 96 : ℝ) * (t - s) ≤ t * B t - s * B s := by
    intro s hs t ht hst
    have hi := (abs_le.mp (coefficient_increment (by norm_num) hLip hs ht hst)).1
    nlinarith [mul_nonneg (sub_nonneg.mpr hst) (sub_nonneg.mpr h0.1)]
  have hb : LipschitzOnWith 20 B (Set.Icc (0 : ℝ) (1 / 256)) := by
    rw [lipschitzOnWith_iff_dist_le_mul]
    simpa only [Real.dist_eq, NNReal.coe_ofNat] using hLip
  have hc : ContinuousOn (fun η : ℝ => (η / 512) * B (η / 512)) (Set.Icc (1 / 2 : ℝ) 2) :=
    (continuousOn_id.div_const 512).mul (hb.continuousOn.comp (continuousOn_id.div_const 512) hmap)
  have hend0 := abs_le.mp (hLip (1 / 1024) (by constructor <;> norm_num) 0 (by constructor <;> norm_num))
  have hend1 := abs_le.mp (hLip (1 / 256) (by constructor <;> norm_num) 0 (by constructor <;> norm_num))
  norm_num at hend0 hend1
  have hlo : ((1 / 2 : ℝ) / 512) * B ((1 / 2 : ℝ) / 512) < 1 / 512 := by
    norm_num
    linarith [h0.2]
  have hhi : (1 / 512 : ℝ) < (2 / 512 : ℝ) * B (2 / 512) := by
    norm_num
    linarith [h0.1]
  obtain ⟨ηStar, hStar, hroot⟩ := intermediate_value_Icc (by norm_num : (1 / 2 : ℝ) ≤ 2) hc
    ⟨hlo.le, hhi.le⟩
  change (ηStar / 512) * B (ηStar / 512) = 1 / 512 at hroot
  have hinterior : ηStar ∈ Set.Ioo (1 / 2 : ℝ) 2 := by
    constructor
    · exact lt_of_le_of_ne hStar.1 (fun h => by
        subst ηStar
        linarith)
    · exact lt_of_le_of_ne hStar.2 (fun h => by
        subst ηStar
        linarith)
  refine ⟨ηStar, hinterior, hroot, ?_⟩
  intro η hη
  have hsep : (1 / 1024 : ℝ) * |η - ηStar| ≤ |(η / 512) * B (η / 512) - 1 / 512| := by
    rcases le_total ηStar η with h | h
    · have hi := hinc _ (hmap _ hStar) _ (hmap _ hη) (by linarith)
      rw [hroot] at hi
      rw [abs_of_nonneg (sub_nonneg.mpr h)]
      calc
        _ ≤ (η / 512) * B (η / 512) - 1 / 512 := by linarith
        _ ≤ _ := le_abs_self _
    · have hi := hinc _ (hmap _ hη) _ (hmap _ hStar) (by linarith)
      rw [hroot] at hi
      rw [abs_of_nonpos (sub_nonpos.mpr h)]
      calc
        _ ≤ -((η / 512) * B (η / 512) - 1 / 512) := by linarith
        _ ≤ _ := neg_le_abs _
  refine ⟨hsep, ?_, ?_⟩
  · have hsq := (sq_le_sq₀ (by positivity) (abs_nonneg _)).mpr hsep
    rw [mul_pow, sq_abs, sq_abs] at hsq
    nlinarith
  · constructor
    · intro hz
      have he : (η / 512) * B (η / 512) - 1 / 512 = 0 := by
        nlinarith [sq_nonneg ((η / 512) * B (η / 512) - 1 / 512)]
      rw [he, abs_zero] at hsep
      have : |η - ηStar| = 0 := by linarith [abs_nonneg (η - ηStar)]
      exact sub_eq_zero.mp (abs_eq_zero.mp this)
    · rintro rfl
      rw [hroot]
      norm_num

/-- The Gaussian one-step law has an interior unique loss minimizer with explicit quadratic growth. -/
theorem one_step_unique_minimizer :
    ∃ ηStar ∈ Set.Ioo (1 / 2 : ℝ) 2, F (ηStar / 512) = 1 / 512 ∧
      ∀ η ∈ Set.Icc (1 / 2 : ℝ) 2,
        (1 / 1024 : ℝ) * |η - ηStar| ≤ |F (η / 512) - 1 / 512| ∧
        (1 / 2097152 : ℝ) * (η - ηStar) ^ 2 ≤ (F (η / 512) - 1 / 512) ^ 2 / 2 ∧
        (F (ηStar / 512) - 1 / 512) ^ 2 / 2 ≤ (F (η / 512) - 1 / 512) ^ 2 / 2 ∧
        ((F (η / 512) - 1 / 512) ^ 2 / 2 = (F (ηStar / 512) - 1 / 512) ^ 2 / 2 → η = ηStar) := by
  have h0 : 2 / 3 ≤ A 0 ∧ A 0 ≤ 1 := by
    rw [A_zero]
    exact K_bounds
  have hLip : ∀ s ∈ Set.Icc (0 : ℝ) (1 / 256), ∀ t ∈ Set.Icc (0 : ℝ) (1 / 256),
      |A s - A t| ≤ 20 * |s - t| := by
    intro s _ t ht
    apply A_lipschitz
    rw [abs_of_nonneg ht.1]
    linarith [ht.2]
  obtain ⟨ηStar, hStar, hroot, hrest⟩ := small_target_of_coefficient_control A h0 hLip
  have hF : F (ηStar / 512) = 1 / 512 := by
    rw [F_factor]
    exact hroot
  have hloss : (F (ηStar / 512) - 1 / 512) ^ 2 / 2 = 0 := by
    rw [hF]
    norm_num
  refine ⟨ηStar, hStar, hF, ?_⟩
  intro η hη
  obtain ⟨hsep, hgrowth, hzero⟩ := hrest η hη
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa only [F_factor] using hsep
  · simpa only [F_factor] using hgrowth
  · rw [hloss]
    positivity
  · rw [hloss, F_factor]
    exact hzero.mp

/-- The literal one-step limitingOutput integral of the training program. -/
def programOutput (y η : ℝ) : ℝ :=
  ∫ ξ, tPsi Real.tanh d (fun f => f - y) η 1 (outIdx 1 1)
      (fun c : Fin (outIdx 1 1) => pg (thetaStarG (tMat 1) (tTr 1) (fun _ => 1)
        (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
        (tK 1) (outIdx 1 1)) 4 c c)
      (zG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1) (outIdx 1 1)
        (thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
          (tPsi Real.tanh d (fun f => f - y) η 1) (tK 1) (outIdx 1 1)) ξ) ∂(stdPi (outIdx 1 1))

/-- The transpose input contains the initial squared-loss residual. -/
theorem transpose_input (y η : ℝ) (m u : Fin 6 → ℝ) :
    tPhi Real.tanh d (fun f => f - y) η 1 6 m u =
      (m 4 - y) * u 1 * d (u 3) := by
  change d2F Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 0 = _
  simp only [d2F_eq]
  rw [vF_eq]
  simp only [Fin.sum_univ_zero, mul_zero, sub_zero]
  rw [h2F_unroll]
  simp only [Fin.sum_univ_zero, mul_zero, sub_zero]
  rfl

/-- The next forward query uses the actual first-layer gradient update. -/
theorem updated_forward_input (y η : ℝ) (m u : Fin 8 → ℝ) :
    tPhi Real.tanh d (fun f => f - y) η 1 8 m u =
      Real.tanh (u 0 - η * u 6 * d (u 0)) := by
  simp [tPhi, filterPhi, posOf, stepOf, bsz, h1F_zero, h1F_succ, bIdx, eg]

/-- The output moment exposes the explicit matrix update before the Z-law correction. -/
theorem updated_output_moment (y η : ℝ) (m u : Fin 9 → ℝ) :
    tPsi Real.tanh d (fun f => f - y) η 1 9 m u =
      (u 1 - η * (m 4 - y) * Real.tanh (u 3)) *
        Real.tanh (u 8 - η * m 7 * ((m 4 - y) * u 1 * d (u 3))) := by
  change vF Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 1 *
    Real.tanh (h2F Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 1) = _
  have hz : ∀ v m : ℕ → ℝ, h2F Real.tanh d (fun f => f - y) η 1 v m 0 = v 3 := by
    intro v m
    rw [h2F_unroll]
    simp only [Fin.sum_univ_zero, mul_zero, sub_zero]
    rfl
  have hv : vF Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 1 =
      u 1 - η * ((m 4 - y) * Real.tanh (u 3)) := by
    rw [vF_eq]
    simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, Fin.val_zero]
    rw [hz]
    rfl
  have ho : h2F Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 1 =
      u 8 - η * (m 7 * ((m 4 - y) * u 1 * d (u 3))) := by
    rw [h2F_unroll]
    simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, Fin.val_zero]
    rw [hz]
    simp only [mul_zero, sub_zero]
    rfl
  rw [hv, ho]
  congr 2 <;> ring

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_unique_minimizer
