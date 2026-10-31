/- The shipped Adam step as an `AdamSde` step (`claims/adam_sde.py`): the bias-corrected EMA rows of
   `Ops.adamUpdate` on a window of K steps are nonnegative with unit sums, and `ρ_t²` of such a row has a closed
   form. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.OpsReal.Updates

open Finset

namespace TensorEngine.AdamSde

/-- The bias-corrected EMA rows of the shipped step on a window of K steps: row t (0-based, the update at step
    t + 1) puts emaWeight b (t + 1) (k + 1) on innovation k ≤ t and 0 on k > t. -/
noncomputable def emaRow (b : ℝ) {K : ℕ} (t k : Fin K) : ℝ :=
  if k ≤ t then Ops.emaWeight b ((t : ℕ) + 1) ((k : ℕ) + 1) else 0

lemma sum_fin_window {K : ℕ} (t : Fin K) (F : ℕ → ℝ) :
    ∑ k : Fin K, (if k ≤ t then F k else 0) = ∑ k : Fin ((t : ℕ) + 1), F k := by
  have h1 : ∑ k : Fin K, (if k ≤ t then F k else 0) = ∑ k ∈ range K, (if k ≤ (t : ℕ) then F k else 0) := by
    simp_rw [Fin.le_iff_val_le_val]
    exact Fin.sum_univ_eq_sum_range (fun k => if k ≤ (t : ℕ) then F k else 0) K
  have h2 : (range K).filter (fun k => k ≤ (t : ℕ)) = range (t + 1) := by
    ext k
    simp only [mem_filter, mem_range]
    omega
  rw [h1, ← sum_filter, h2, Fin.sum_univ_eq_sum_range F]

lemma emaWeight_nonneg {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) (t k : ℕ) (ht : 1 ≤ t) :
    0 ≤ Ops.emaWeight b t k := by
  unfold Ops.emaWeight
  have : b ^ t < 1 := pow_lt_one₀ hb0 hb1 (by omega)
  exact div_nonneg (mul_nonneg (by linarith) (pow_nonneg hb0 _)) (by linarith)

lemma emaRow_nonneg {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {K : ℕ} (t k : Fin K) : 0 ≤ emaRow b t k := by
  unfold emaRow
  split_ifs
  · exact emaWeight_nonneg hb0 hb1 _ _ (by omega)
  · exact le_rfl

lemma sum_emaRow {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {K : ℕ} (t : Fin K) : ∑ k, emaRow b t k = 1 := by
  simp only [emaRow]
  rw [sum_fin_window t (fun j => Ops.emaWeight b ((t : ℕ) + 1) (j + 1))]
  exact Ops.sum_emaWeights hb0 hb1 (by omega)

/-- Row t of the window against a sequence G is the shipped weighted sum over the first t + 1 gradients. -/
lemma sum_emaRow_mul (b : ℝ) {K : ℕ} (t : Fin K) (G : ℕ → ℝ) :
    ∑ k, emaRow b t k * G ((k : ℕ) + 1) =
      ∑ k : Fin ((t : ℕ) + 1), Ops.emaWeights b ((t : ℕ) + 1) k * G ((k : ℕ) + 1) := by
  simp only [Ops.emaWeights]
  rw [← sum_fin_window t (fun j => Ops.emaWeight b ((t : ℕ) + 1) (j + 1) * G (j + 1))]
  refine sum_congr rfl fun k _ => ?_
  simp only [emaRow]
  split_ifs <;> simp

/-- ρ_t² = Σ_k c_{t,k}² = ((1 − b)/(1 + b)) ((1 + b^t)/(1 − b^t)) for the bias-corrected EMA. -/
lemma sum_emaWeight_sq {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) :
    ∑ k ∈ Icc 1 t, Ops.emaWeight b t k ^ 2 = (1 - b) / (1 + b) * ((1 + b ^ t) / (1 - b ^ t)) := by
  have hbt : b ^ t < 1 := pow_lt_one₀ hb0 hb1 (by omega)
  have geom : ∀ n : ℕ, ∑ k ∈ Icc 1 n, (b ^ 2) ^ (n - k) * (1 - b ^ 2) = 1 - (b ^ 2) ^ n := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_Icc_succ_top (by omega), Nat.sub_self, pow_zero, one_mul, pow_succ (b ^ 2) n]
      have : ∑ k ∈ Icc 1 n, (b ^ 2) ^ (n + 1 - k) * (1 - b ^ 2) =
          b ^ 2 * ∑ k ∈ Icc 1 n, (b ^ 2) ^ (n - k) * (1 - b ^ 2) := by
        rw [mul_sum]
        refine sum_congr rfl fun k hk => ?_
        rw [show n + 1 - k = n - k + 1 by have := (mem_Icc.1 hk).2; omega, pow_succ]
        ring
      rw [this, ih]
      ring
  have hterm : ∀ k ∈ Icc 1 t, Ops.emaWeight b t k ^ 2 =
      (b ^ 2) ^ (t - k) * (1 - b ^ 2) * ((1 - b) ^ 2 / ((1 - b ^ 2) * (1 - b ^ t) ^ 2)) := fun k _ => by
    have h1 : (1 - b ^ 2) ≠ 0 := by nlinarith
    have h2 : (1 - b ^ t) ≠ 0 := by linarith
    unfold Ops.emaWeight
    field_simp
    ring
  rw [sum_congr rfl hterm, ← sum_mul, geom, ← pow_mul, mul_comm 2 t, pow_mul]
  have h1 : (1 + b) ≠ 0 := by linarith
  have h2 : (1 - b ^ t) ≠ 0 := by linarith
  have h3 : (1 - b) ≠ 0 := by linarith
  have h4 : (1 - b ^ 2) = (1 - b) * (1 + b) := by ring
  rw [h4, show 1 - (b ^ t) ^ 2 = (1 - b ^ t) * (1 + b ^ t) by ring]
  field_simp

end TensorEngine.AdamSde
