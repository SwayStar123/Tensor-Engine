import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.AdamPositions.Linear

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained
open AdamPositions

/-- Each column projection is centered Gaussian with the same variance. Jensen bounds
the square of the column-average energy by the average of their fourth moments. -/
theorem canonical_b_kurtosis {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (m p : ℕ) (hm : 0 < m) (k : ℝ) (Z : Fin p → Fin m → Ω → ℝ) (v : Fin p → ℝ)
    (_hZ : ∀ i j, Measurable (Z i j)) (hind : iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2))
    (hlaw : ∀ i j, HasLaw (Z i j) (gaussianReal 0 1)) :
    let B := fun ω => Ops.meanSquare m (fun j => k * ∑ i, Z i j ω * v i)
    (∫ ω, (B ω) ^ 2) ≤ 3 * (∫ ω, B ω) ^ 2 := by
  let a := fun i => k * v i
  let col := fun (j : Fin m) (i : Fin p) => Z i j
  let X := fun j => lin a (col j)
  let s := ∑ i, a i * a i
  have hc (j) : StdNoise (col j) :=
    ⟨hind.precomp (g := fun i => (i, j)) (fun _ _ h => congrArg Prod.fst h), fun i => hlaw i j⟩
  have hX (j ω) : k * ∑ i, Z i j ω * v i = X j ω := by
    simp only [X, col, lin, a, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hs (j) : (∫ ω, X j ω ^ 2) = s := (hc j).integral_sq_lin a
  have h4 (j) : (∫ ω, (X j ω ^ 2) ^ 2) = 3 * s ^ 2 := by
    have h := (hc j).integral_sq_lin_mul_lin a a
    change (∫ ω, (X j ω * X j ω) ^ 2) = s * s + 2 * s ^ 2 at h
    simp only [← sq] at h
    linarith
  have h2 (j) : MemLp (fun ω => X j ω ^ 2) 2 := by
    simpa only [X, sq] using (hc j).memLp_lin_mul_lin a a
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  let B := fun ω => (∑ j, X j ω ^ 2) / m
  have hmean : (∫ ω, B ω) = s := by
    dsimp only [B]
    rw [integral_div, integral_finsetSum _ fun j _ => (h2 j).integrable one_le_two]
    simp [hs, hm'.ne']
  have hB : MemLp B 2 := by
    simpa only [B, div_eq_mul_inv] using (memLp_finsetSum Finset.univ fun j _ => h2 j).mul_const (m : ℝ)⁻¹
  simp only [Ops.meanSquare_eq, hX]
  change (∫ ω, B ω ^ 2) ≤ 3 * (∫ ω, B ω) ^ 2
  rw [hmean]
  calc
    _ ≤ ∫ ω, (∑ j, (X j ω ^ 2) ^ 2) / m := by
      apply integral_mono hB.integrable_sq ((integrable_finsetSum _ fun j _ => (h2 j).integrable_sq).div_const _)
      intro ω
      dsimp only [B]
      rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos hm') hm']
      have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun j => X j ω ^ 2)
      simp only [Finset.card_univ, Fintype.card_fin] at h
      nlinarith [mul_le_mul_of_nonneg_right h hm'.le]
    _ = _ := by
      rw [integral_div, integral_finsetSum _ fun j _ => (h2 j).integrable_sq]
      simp [h4, hm'.ne']

end TensorEngine.Rules.Trained
