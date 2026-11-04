/- Left invariance of the orthogonal init (task 41): `(haarLaw n).map (U * ·) = haarLaw n` for every orthogonal U.
   The Gaussian matrix is left invariant because each of its independent N(0, I) columns is rotation invariant
   (`stdGaussian_map`), and `gsCols` is equivariant (`gsCols_mul`). -/
import TensorEngine.Proofs.Programs.Univ.Haar.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

variable {n : ℕ} {U : Matrix (Fin n) (Fin n) ℝ}

theorem gaussMat_map_mul (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) :
    (gaussMat n).map (U * ·) = gaussMat n := by
  let R := (rot hU).toLinearIsometryEquiv rfl
  have hR : (stdGaussian (E n)).map R = stdGaussian (E n) := stdGaussian_map R
  rw [gaussMat_eq_cols, Measure.map_map (measurable_const_mul U) measurable_ofCols]
  have : ((U * ·) ∘ ofCols) = ofCols ∘ fun (C : Fin n → E n) j => R (C j) := by
    funext C
    exact mul_ofCols hU C
  have hmeas : Measurable fun (C : Fin n → E n) j => R (C j) :=
    measurable_pi_iff.2 fun j => R.continuous.measurable.comp (measurable_pi_apply j)
  rw [this, ← Measure.map_map measurable_ofCols hmeas,
    Measure.pi_map_pi (f := fun _ => R) fun _ => R.continuous.measurable.aemeasurable]
  simp [hR]

/-- Left invariance of the law of the orthogonal init. -/
theorem haarLaw_map_mul (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) :
    (haarLaw n).map (U * ·) = haarLaw n := by
  rw [haarLaw, Measure.map_map (measurable_const_mul U) measurable_gsCols]
  have : ((U * ·) ∘ gsCols) = gsCols ∘ (U * ·) := funext fun G => (gsCols_mul hU G).symm
  rw [this, ← Measure.map_map measurable_gsCols (measurable_const_mul U), gaussMat_map_mul hU]

end TensorEngine.Programs.Univ.Haar
