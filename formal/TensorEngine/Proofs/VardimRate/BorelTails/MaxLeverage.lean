import TensorEngine.Proofs.Programs.Measurable.Invariant
import TensorEngine.Proofs.Programs.Measurable.SeedGood

open Matrix MeasureTheory Finset
open scoped Ring

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- Row leverage from the normalized Gram inverse, without a fourth-moment loss. -/
lemma leverage_of_row {n : ℕ} (x : ℕ → Fin n → ℝ) (S : Finset ℕ) {L a : ℝ}
    (hL : 0 < L) (hinv : invNormF S (fun i j => ip (x i) (x j)) ≤ 2*L)
    (i : Fin n) (hrow : ∀ j ∈ S, x j i ^ 2 ≤ a*n) :
    projU x S i i ≤ 2 * L * S.card * a := by
  let U := colMat x S
  let D := (n : ℝ)⁻¹ • (Uᵀ * U)
  let u : EuclideanSpace ℝ S := WithLp.toLp 2 (U i)
  have hn : (0:ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
  have hD : ‖toEuclideanCLM (𝕜 := ℝ) D⁻¹‖ ≤ 2 * L := by
    have he : (toEuclideanCLM (𝕜 := ℝ) D)⁻¹ʳ = toEuclideanCLM (𝕜 := ℝ) D⁻¹ := by
      rw [show D⁻¹ = D⁻¹ʳ from nonsing_inv_eq_ringInverse _]
      exact (RingEquiv.map_ringInverse (toEuclideanCLM (𝕜 := ℝ) (n := S)).toRingEquiv D).symm
    rw [← he]
    exact invNorm_colMat_le x S hinv
  have hu : ‖u‖^2 ≤ S.card * (a*n) := by
    calc
      _ = ∑ j : S, x j i ^ 2 := by simp [u,U,colMat,EuclideanSpace.norm_sq_eq]
      _ ≤ ∑ _j : S, a*n := sum_le_sum fun j _ => hrow _ j.2
      _ = _ := by simp
  rw [projU,projDiag_eq,inv_mul_le_iff₀ hn]
  have he := inner_toEuclideanCLM D⁻¹ u u
  change U i ⬝ᵥ D⁻¹ *ᵥ U i ≤ _
  rw [← he]
  calc
    _ ≤ ‖u‖ * ‖toEuclideanCLM (𝕜 := ℝ) D⁻¹ u‖ := real_inner_le_norm _ _
    _ ≤ ‖u‖ * (2 * L * ‖u‖) :=
      mul_le_mul_of_nonneg_left ((ContinuousLinearMap.le_opNorm _ _).trans
        (mul_le_mul_of_nonneg_right hD (norm_nonneg _))) (norm_nonneg _)
    _ = 2*L*‖u‖^2 := by ring
    _ ≤ 2*L*(S.card * (a*n)) := mul_le_mul_of_nonneg_left hu (by positivity)
    _ = _ := by ring

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ}
    {A : Design mat tr σ φ θ} {k : ℕ} {z : A.ι}

/-- The output-window weight cancels the padding ratio in the rowwise seed cutoff. -/
lemma weighted_row_square (G : Fin (A.N z) → Fin k → ℝ) {j : ℕ}
    (hj : cls mat tr j = oppClass mat tr k) (hκ : A.κ z j ≤ 2)
    {B c : ℝ} (_hB : 0 < B) (hc : 0 < c) (i : Fin (A.N z)) {v : ℝ}
    (hrow : |inp σ φ k j (G i)| ≤ B * v)
    (hv : v^2 ≤ c * A.r z (A.oOut k)) :
    GenX.xin (A.X z) G j i ^ 2 ≤ (2 * B^2 * c) * A.N z := by
  rw [xin_opp z G hj]
  split_ifs
  · have hn : (0:ℝ) < A.N z := Nat.cast_pos.2 (A.N_pos z)
    rw [Design.κ, A.oIn_opp hj, hj, div_le_iff₀ hn] at hκ
    rw [mul_pow]
    have hi := pow_le_pow_left₀ (abs_nonneg _) hrow 2
    rw [sq_abs,mul_pow] at hi
    calc
      _ ≤ A.ω z (oppClass mat tr k)^2 * (B^2 * (c*A.r z (A.oOut k))) :=
        mul_le_mul_of_nonneg_left (hi.trans (mul_le_mul_of_nonneg_left hv (sq_nonneg _))) (sq_nonneg _)
      _ = (A.ω z (oppClass mat tr k)^2 * A.r z (A.oOut k)) * (B^2*c) := by ring
      _ ≤ 2*A.N z * (B^2*c) := mul_le_mul_of_nonneg_right hκ (by positivity)
      _ = _ := by ring
  · rw [zero_mul,zero_pow (by decide : 2 ≠ 0)]
    positivity

end TensorEngine.Programs.Measurable
