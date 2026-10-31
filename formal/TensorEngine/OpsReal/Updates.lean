/- Area Updates's executable ops (`TensorEngine/Ops/Updates.lean`) over ℝ: bridge lemmas from their fold forms to
   Mathlib's, used by `TensorEngine/Proofs/Updates.lean`. The Newton-Schulz pieces become Mathlib matrix
   algebra; the ops take and return functions `Fin p → Fin q → ℝ`, converted to and from
   `Matrix (Fin p) (Fin q) ℝ` with `Matrix.of` / `Matrix.of.symm` (identities, so that every term is
   type-correct without unfolding `Matrix`). Adam's update is a ratio of EMA-weighted sums of the gradients and
   their squares (`adamUpdate_eq`, weights `emaWeight`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import TensorEngine.Ops.Updates
import TensorEngine.OpsReal

open Finset

namespace TensorEngine.Ops

/-- The Newton-Schulz step as a matrix expression: a X + (b X Xᵀ + (c X Xᵀ)(X Xᵀ)) X. -/
def nsStepMatrix {p q : ℕ} (a b c : ℝ) (X : Matrix (Fin p) (Fin q) ℝ) : Matrix (Fin p) (Fin q) ℝ :=
  a • X + (b • (X * X.transpose) + (c • (X * X.transpose)) * (X * X.transpose)) * X

theorem nsFrob_eq {p q : ℕ} (g : Fin p → Fin q → ℝ) :
    nsFrob g = Real.sqrt (∑ i, ∑ j, g i j ^ 2) := by
  simp [nsFrob, sumFin_eq_sum, sq]

theorem of_nsTranspose {p q : ℕ} (x : Fin p → Fin q → ℝ) :
    Matrix.of (nsTranspose x) = (Matrix.of x).transpose := rfl

theorem nsStep_get {p q : ℕ} (a b c : ℝ) (x : Fin p → Fin q → ℝ) :
    Matrix.of (nsStep a b c x).get = nsStepMatrix a b c (Matrix.of x) := by
  ext i j
  simp only [nsStep, Stored.get_ofFn, nsMatmul, nsTranspose, nsStepMatrix, Matrix.of_apply, Matrix.add_apply,
    Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply, Matrix.transpose_apply, sumFin_eq_sum]

theorem nsIter_get {p q : ℕ} (a b c : ℝ) (k : ℕ) (x : Stored ℝ p q) :
    Matrix.of (nsIter a b c k x).get = (nsStepMatrix a b c)^[k] (Matrix.of x.get) := by
  induction k generalizing x with
  | zero => rfl
  | succ k ih => rw [nsIter, ih, nsStep_get, Function.iterate_succ_apply]

/-- `orthogonalise` over ℝ: normalise by the Frobenius norm plus eps, then iterate the matrix step (on the
    transpose if rows > cols). -/
theorem orthogonalise_eq {m n : ℕ} (steps : ℕ) (eps : ℝ) (g : Fin m → Fin n → ℝ) :
    Matrix.of (orthogonalise steps eps g) =
      if n < m then ((nsStepMatrix nsA nsB nsC)^[steps]
          ((Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g).transpose).transpose
      else (nsStepMatrix nsA nsB nsC)^[steps] ((Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g) := by
  have hx : Matrix.of (fun i j => g i j / (nsFrob g + eps))
      = (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g := by
    rw [nsFrob_eq]
    ext i j
    simp [div_eq_inv_mul]
  unfold orthogonalise orthogonaliseStored
  dsimp only
  split_ifs with h
  · simp only [Stored.get_ofFn]
    rw [of_nsTranspose, nsIter_get, Stored.get_ofFn, of_nsTranspose, hx]
  · simp only [Stored.get_ofFn]
    rw [nsIter_get, Stored.get_ofFn, hx]

/-- The weight of the gradient at step k ≤ t in a bias-corrected EMA with decay b at step t:
    (1 - b) b^(t-k) / (1 - b^t). -/
noncomputable def emaWeight (b : ℝ) (t k : ℕ) : ℝ := (1 - b) * b ^ (t - k) / (1 - b ^ t)

theorem adamEma_eq_sum (b : ℝ) (inc : ℕ → ℝ) (t : ℕ) :
    adamEma b inc t = ∑ k ∈ Icc 1 t, b ^ (t - k) * inc k := by
  induction t with
  | zero => simp [adamEma]
  | succ t ih =>
    rw [adamEma, ih, sum_Icc_succ_top (by omega), Nat.sub_self, pow_zero, one_mul, mul_sum]
    congr 1
    refine sum_congr rfl fun k hk => ?_
    rw [← mul_assoc, ← pow_succ', show t + 1 - k = t - k + 1 by have := (mem_Icc.1 hk).2; omega]

theorem biasCorrection_eq {b : ℝ} (t : ℕ) : biasCorrection b t = 1 - b ^ t := by
  simp [biasCorrection, Real.rpow_natCast]

/-- The weights sum to one: Σ_{k=1}^t emaWeight b t k = 1 (t ≥ 1, 0 ≤ b < 1). -/
theorem sum_emaWeight {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) :
    ∑ k ∈ Icc 1 t, emaWeight b t k = 1 := by
  have hpow : 1 - b ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ hb0 hb1 (by omega))).ne'
  have geom : ∀ n : ℕ, ∑ k ∈ Icc 1 n, (1 - b) * b ^ (n - k) = 1 - b ^ n := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_Icc_succ_top (by omega), Nat.sub_self, pow_zero, mul_one, pow_succ]
      have : ∑ k ∈ Icc 1 n, (1 - b) * b ^ (n + 1 - k) = b * ∑ k ∈ Icc 1 n, (1 - b) * b ^ (n - k) := by
        rw [mul_sum]
        refine sum_congr rfl fun k hk => ?_
        rw [show n + 1 - k = n - k + 1 by have := (mem_Icc.1 hk).2; omega, pow_succ]
        ring
      rw [this, ih]
      ring
  simp only [emaWeight, ← sum_div]
  rw [geom, div_self hpow]

/-- Row t of the bias-corrected EMA weights as a vector over the steps 1..t (index k ↦ step k + 1):
    `emaWeights b t k = (1 - b) b^(t-1-k) / (1 - b^t)`, the `a` / `c` of `AdamSde.upd`. -/
noncomputable def emaWeights (b : ℝ) (t : ℕ) (k : Fin t) : ℝ := emaWeight b t (k + 1)

theorem sum_emaWeights {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) :
    ∑ k, emaWeights b t k = 1 := by
  rw [← sum_emaWeight hb0 hb1 ht, ← Ico_add_one_right_eq_Icc, Finset.sum_Ico_eq_sum_range, Nat.add_sub_cancel,
    ← Fin.sum_univ_eq_sum_range (fun k => emaWeight b t (1 + k)) t]
  simp only [emaWeights, add_comm 1]

/-- Adam's update over ℝ: the t-th update is (Σ_k a_k g_{k+1}) / (sqrt(Σ_k c_k g_{k+1}²) + eps) over k < t
    with a = emaWeights b1 t and c = emaWeights b2 t, which sum to one (`sum_emaWeights`): the shape of
    `AdamSde.upd a c eps (fun k => g (k + 1))` (pure algebra). -/
theorem adamUpdate_eq (b1 b2 eps : ℝ) (g : ℕ → ℝ) (t : ℕ) :
    adamUpdate b1 b2 eps g t =
      (∑ k : Fin t, emaWeights b1 t k * g (k + 1)) /
        (Real.sqrt (∑ k : Fin t, emaWeights b2 t k * g (k + 1) ^ 2) + eps) := by
  have wsum : ∀ b : ℝ, ∀ x : ℕ → ℝ,
      adamEma b (fun k => (1 - b) * x k) t / biasCorrection b t = ∑ k : Fin t, emaWeights b t k * x (k + 1) := by
    intro b x
    rw [adamEma_eq_sum, biasCorrection_eq, sum_div, ← Ico_add_one_right_eq_Icc, Finset.sum_Ico_eq_sum_range,
      Nat.add_sub_cancel,
      ← Fin.sum_univ_eq_sum_range (fun k => b ^ (t - (1 + k)) * ((1 - b) * x (1 + k)) / (1 - b ^ t)) t]
    refine sum_congr rfl fun k _ => ?_
    simp only [emaWeights, emaWeight, add_comm 1]
    ring
  rw [adamUpdate, wsum b1 g]
  congr 3
  rw [← wsum b2 fun k => g k ^ 2]
  simp only [sq, mul_assoc]

end TensorEngine.Ops
