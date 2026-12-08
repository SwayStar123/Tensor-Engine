/- Gaussian completion of the swap chain: for G ~ N(0, S), S = lam·I + AᵀA, and an independent g ~ N(0, I_n), the
   vector ξ = A S⁻¹ G + √(I − A S⁻¹ Aᵀ) g is exactly N(0, I_n), and Aᵀξ − G ~ N(0, lam·I). -/
import TensorEngine.Proofs.Programs.OuterNG.Swap.Step

open MeasureTheory ProbabilityTheory Matrix
open TensorEngine.TP4bLimits
open scoped MatrixOrder Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.Programs.OuterNG.Swap

variable {n k : ℕ}

theorem measurable_matrix_inv {ι : Type*} [Fintype ι] [DecidableEq ι] :
    Measurable fun M : Matrix ι ι ℝ => M⁻¹ := by
  simp_rw [inv_def, Ring.inverse_eq_inv']
  exact (continuous_id.matrix_det.measurable.inv).smul continuous_id.matrix_adjugate.measurable

/-- ξ = A S⁻¹ G + √(I − A S⁻¹ Aᵀ) g with S = lam·I + AᵀA, as a function of p = (G, g). -/
def complete (lam : ℝ) (A : Matrix (Fin n) (Fin k) ℝ) (p : (Fin k → ℝ) × (Fin n → ℝ)) : Fin n → ℝ :=
  (A * (lam • 1 + Aᵀ * A)⁻¹) *ᵥ p.1 + CFC.sqrt (1 - A * (lam • 1 + Aᵀ * A)⁻¹ * Aᵀ) *ᵥ p.2

theorem measurable_complete :
    Measurable fun q : (ℝ × Matrix (Fin n) (Fin k) ℝ) × ((Fin k → ℝ) × (Fin n → ℝ)) => complete q.1.1 q.1.2 q.2 := by
  have hA : Continuous fun q : ℝ × Matrix (Fin n) (Fin k) ℝ => q.2 := continuous_snd
  have hS : Measurable fun q : ℝ × Matrix (Fin n) (Fin k) ℝ => (q.1 • (1 : Matrix (Fin k) (Fin k) ℝ) + q.2ᵀ * q.2)⁻¹ :=
    measurable_matrix_inv.comp ((continuous_fst.smul continuous_const).add
      (hA.matrix_transpose.matrix_mul hA)).measurable
  have hP : Measurable fun q : ℝ × Matrix (Fin n) (Fin k) ℝ => q.2 * (q.1 • 1 + q.2ᵀ * q.2)⁻¹ :=
    (continuous_fst.matrix_mul continuous_snd).measurable.comp (hA.measurable.prodMk hS)
  have hC : Measurable fun q : ℝ × Matrix (Fin n) (Fin k) ℝ =>
      CFC.sqrt (1 - q.2 * (q.1 • 1 + q.2ᵀ * q.2)⁻¹ * q.2ᵀ) :=
    CFC.measurable_sqrt.comp (measurable_const.sub ((continuous_fst.matrix_mul continuous_snd).measurable.comp
      (hP.prodMk hA.matrix_transpose.measurable)))
  have hmv (a b : ℕ) : Measurable fun x : Matrix (Fin a) (Fin b) ℝ × (Fin b → ℝ) => x.1 *ᵥ x.2 :=
    (continuous_fst.matrix_mulVec continuous_snd).measurable
  exact ((hmv _ _).comp ((hP.comp measurable_fst).prodMk measurable_snd.fst)).add
    ((hmv _ _).comp ((hC.comp measurable_fst).prodMk measurable_snd.snd))

section Algebra

variable {lam : ℝ} (hlam : 0 < lam) (A : Matrix (Fin n) (Fin k) ℝ)
include hlam

theorem gramA_posDef : (lam • 1 + Aᵀ * A).PosDef :=
  (PosDef.one.smul hlam).add_posSemidef (by simpa using posSemidef_conjTranspose_mul_self A)

/-- Push-through: I − A S⁻¹ Aᵀ = lam·(lam·I + AAᵀ)⁻¹, so it is positive semidefinite. -/
private theorem one_sub_eq : 1 - A * (lam • 1 + Aᵀ * A)⁻¹ * Aᵀ = lam • (lam • 1 + A * Aᵀ)⁻¹ := by
  have hT : (lam • 1 + A * Aᵀ).PosDef :=
    (PosDef.one.smul hlam).add_posSemidef (by simpa using posSemidef_self_mul_conjTranspose A)
  have hSu := (isUnit_iff_ne_zero.2 (gramA_posDef hlam A).det_pos.ne')
  have hTu := (isUnit_iff_ne_zero.2 hT.det_pos.ne')
  have hpush : A * (lam • 1 + Aᵀ * A)⁻¹ = (lam • 1 + A * Aᵀ)⁻¹ * A := by
    have h : A * (lam • 1 + Aᵀ * A) = (lam • 1 + A * Aᵀ) * A := by
      simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul,
        Matrix.mul_assoc]
    calc A * (lam • 1 + Aᵀ * A)⁻¹
        = (lam • 1 + A * Aᵀ)⁻¹ * ((lam • 1 + A * Aᵀ) * A) * (lam • 1 + Aᵀ * A)⁻¹ := by
          rw [← Matrix.mul_assoc, nonsing_inv_mul _ hTu, Matrix.one_mul]
      _ = (lam • 1 + A * Aᵀ)⁻¹ * A := by
          rw [← h, Matrix.mul_assoc, Matrix.mul_assoc, mul_nonsing_inv _ hSu, Matrix.mul_one]
  rw [hpush, Matrix.mul_assoc]
  calc 1 - (lam • 1 + A * Aᵀ)⁻¹ * (A * Aᵀ)
      = (lam • 1 + A * Aᵀ)⁻¹ * ((lam • 1 + A * Aᵀ) - A * Aᵀ) := by
        rw [Matrix.mul_sub, nonsing_inv_mul _ hTu]
    _ = lam • (lam • 1 + A * Aᵀ)⁻¹ := by
        rw [add_sub_cancel_right, Matrix.mul_smul, Matrix.mul_one]

private theorem one_sub_posSemidef : (1 - A * (lam • 1 + Aᵀ * A)⁻¹ * Aᵀ).PosSemidef := by
  rw [one_sub_eq hlam]
  have hT : (lam • 1 + A * Aᵀ).PosDef :=
    (PosDef.one.smul hlam).add_posSemidef (by simpa using posSemidef_self_mul_conjTranspose A)
  exact (hT.inv.smul hlam).posSemidef

private theorem sqrt_mul_transpose :
    CFC.sqrt (1 - A * (lam • 1 + Aᵀ * A)⁻¹ * Aᵀ) * 1 * (CFC.sqrt (1 - A * (lam • 1 + Aᵀ * A)⁻¹ * Aᵀ))ᵀ =
      1 - A * (lam • 1 + Aᵀ * A)⁻¹ * Aᵀ := by
  have hs := (CFC.sqrt_nonneg (1 - A * (lam • 1 + Aᵀ * A)⁻¹ * Aᵀ)).posSemidef.isHermitian
  rw [Matrix.mul_one, (conjTranspose_eq_transpose_of_trivial _).symm.trans hs.eq,
    CFC.sqrt_mul_sqrt_self _ (one_sub_posSemidef hlam A).nonneg]

private theorem inv_transpose : ((lam • 1 + Aᵀ * A)⁻¹)ᵀ = (lam • 1 + Aᵀ * A)⁻¹ := by
  rw [transpose_nonsing_inv, (conjTranspose_eq_transpose_of_trivial _).symm.trans (gramA_posDef hlam A).isHermitian.eq]

end Algebra

/-- **Completion law**: ξ ~ N(0, I_n) exactly. -/
theorem complete_law {lam : ℝ} (hlam : 0 < lam) (A : Matrix (Fin n) (Fin k) ℝ) :
    ((NT.normal (lam • 1 + Aᵀ * A)).prod (stdPi n)).map (complete lam A) = stdPi n := by
  have hu := isUnit_iff_ne_zero.2 (gramA_posDef hlam A).det_pos.ne'
  rw [stdPi, ← normal_one, show complete lam A = fun p => (A * (lam • 1 + Aᵀ * A)⁻¹) *ᵥ p.1 +
      CFC.sqrt (1 - A * (lam • 1 + Aᵀ * A)⁻¹ * Aᵀ) *ᵥ p.2 from rfl,
    normal_prod_map_mulVec (gramA_posDef hlam A).posSemidef PosSemidef.one, sqrt_mul_transpose hlam,
    transpose_mul, inv_transpose hlam, Matrix.mul_assoc, Matrix.mul_assoc, nonsing_inv_mul_cancel_left _ _ hu,
    ← Matrix.mul_assoc, add_sub_cancel]

/-- **Completion error**: Aᵀξ − G ~ N(0, lam·I), whatever A. -/
theorem complete_err {lam : ℝ} (hlam : 0 < lam) (A : Matrix (Fin n) (Fin k) ℝ) :
    ((NT.normal (lam • 1 + Aᵀ * A)).prod (stdPi n)).map (fun p => Aᵀ *ᵥ complete lam A p - p.1) =
      NT.normal (lam • 1) := by
  set S := lam • 1 + Aᵀ * A
  set C := CFC.sqrt (1 - A * S⁻¹ * Aᵀ)
  have hu : IsUnit S.det := isUnit_iff_ne_zero.2 (gramA_posDef hlam A).det_pos.ne'
  have hB : Aᵀ * A = S - lam • 1 := by simp [S]
  have hB' (X : Matrix (Fin k) (Fin k) ℝ) : Aᵀ * (A * X) = (S - lam • 1) * X := by rw [← Matrix.mul_assoc, hB]
  have hfun : (fun p : (Fin k → ℝ) × (Fin n → ℝ) => Aᵀ *ᵥ complete lam A p - p.1) =
      fun p => (Aᵀ * A * S⁻¹ - 1) *ᵥ p.1 + (Aᵀ * C) *ᵥ p.2 := by
    ext p : 1
    simp only [complete, mulVec_add, mulVec_mulVec, sub_mulVec, one_mulVec, Matrix.mul_assoc, S, C]
    abel
  rw [hfun, stdPi, ← normal_one, normal_prod_map_mulVec (gramA_posDef hlam A).posSemidef PosSemidef.one]
  congr 1
  rw [show Aᵀ * C * (1 : Matrix (Fin n) (Fin n) ℝ) * (Aᵀ * C)ᵀ = Aᵀ * (C * 1 * Cᵀ) * A by
      simp only [transpose_mul, transpose_transpose, Matrix.mul_assoc],
    sqrt_mul_transpose hlam, show lam • 1 + Aᵀ * A = S from rfl, transpose_sub, transpose_one, transpose_mul,
    inv_transpose hlam, transpose_mul, transpose_transpose, show (lam • 1 + Aᵀ * A)⁻¹ = S⁻¹ from rfl]
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, Matrix.mul_assoc, hB', hB]
  simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul, nonsing_inv_mul _ hu,
    mul_nonsing_inv _ hu]
  module

end TensorEngine.Programs.OuterNG.Swap
