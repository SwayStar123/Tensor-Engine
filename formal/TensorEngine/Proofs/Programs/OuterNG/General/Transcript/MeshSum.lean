import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshBounds

/-! Finite-moment bounds for sums of centered mesh increments. -/

open MeasureTheory
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {Ω H : Type*} [MeasurableSpace Ω] [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- The Lᵖ cost of the centred mesh increments uses their L² orthogonality before interpolation. -/
lemma centred_sum_bound (μ : Measure Ω) [IsProbabilityMeasure μ] {m : ℕ}
    (D : Fin m → Lp H 2 μ) {p b : ℝ} (hp : 2 ≤ p) (hb : 0 ≤ b) (C : ℝ≥0∞)
    (horth : Pairwise fun i j => ⟪D i, D j⟫ = 0)
    (h₂ : ∀ i, ‖D i‖ ≤ b) (h₂p : ∀ i, eLpNorm (D i) (ENNReal.ofReal (2 * p)) μ ≤ C) :
    eLpNorm (fun x => ∑ i, D i x) (ENNReal.ofReal p) μ ^ p ≤
      ENNReal.ofReal (Real.sqrt m * b) * ((m : ℝ≥0∞) * C) ^ (p - 1) := by
  let s := ∑ i, D i
  have hs : (s : Ω → H) =ᵐ[μ] fun x => ∑ i, D i x :=
    (Lp.coeFn_finsetSum Finset.univ D).trans (ae_of_all _ fun _ => Finset.sum_apply _ _ _)
  have hsq : ‖s‖^2 ≤ (Real.sqrt m * b)^2 := by
    change ‖∑ i, D i‖^2 ≤ _
    rw [squared_norm_sum_of_orthogonal D horth, mul_pow, Real.sq_sqrt (Nat.cast_nonneg m)]
    calc
      _ ≤ ∑ _ : Fin m, b^2 := Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) (h₂ i) _
      _ = _ := by simp
  have hnorm : ‖s‖ ≤ Real.sqrt m * b :=
    (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) hb)).1 hsq
  have hl₂ : eLpNorm s 2 μ ≤ ENNReal.ofReal (Real.sqrt m * b) := by
    rw [← Lp.enorm_def, ← ofReal_norm]
    exact ENNReal.ofReal_le_ofReal hnorm
  have hl₂p : eLpNorm s (ENNReal.ofReal (2 * p)) μ ≤ (m : ℝ≥0∞) * C := by
    rw [eLpNorm_congr_ae hs]
    have hp₁ : 1 ≤ ENNReal.ofReal (2 * p) := ENNReal.one_le_ofReal.2 (by linarith)
    have he : (fun x => ∑ i, D i x) = ∑ i : Fin m, (D i : Ω → H) :=
      funext fun x => (Finset.sum_apply x Finset.univ fun i => (D i : Ω → H)).symm
    rw [he]
    calc
      _ ≤ ∑ i : Fin m, eLpNorm (D i) (ENNReal.ofReal (2 * p)) μ := eLpNorm_sum_le hp₁
      _ ≤ ∑ _ : Fin m, C := Finset.sum_le_sum fun i _ => h₂p i
      _ = _ := by simp
  rw [← eLpNorm_congr_ae hs]
  refine (mesh_interpolation μ (Lp.aestronglyMeasurable s) hp).trans ?_
  exact mul_le_mul' hl₂ (ENNReal.rpow_le_rpow hl₂p (by linarith))

end TensorEngine.Programs.OuterNG.Transcript
