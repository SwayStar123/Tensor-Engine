/- Uniform-in-t constants of the shipped EMA rows (`claims/adam_sde.py`): for the bias-corrected rows a = emaWeight b1 n,
   c = emaWeight b2 n on a window of n steps, Σ a²/c = P_n Σ_j (b1²/b2)^j and Σ a/√c = Q_n Σ_j (b1/√b2)^j with
   bias-correction factors P_n ∈ [(1 − b1)², 1/(1 − b2)] and Q_n ∈ [1 − b1, 1/√(1 − b2)], so each is bounded in n
   exactly when its geometric ratio is below 1 and grows at least linearly otherwise. -/
import TensorEngine.Proofs.AdamSde.Tie

open Finset

namespace TensorEngine.AdamSde

/-- Σ_{k=1}^n ρ^(n-k) ≤ 1/(1 − ρ) for 0 ≤ ρ < 1. -/
lemma geom_Icc_le {ρ : ℝ} (hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (n : ℕ) : ∑ k ∈ Icc 1 n, ρ ^ (n - k) ≤ 1 / (1 - ρ) := by
  have h := geom_Icc ρ n
  rw [← sum_mul] at h
  rw [le_div_iff₀ (by linarith)]
  linarith [pow_nonneg hρ n]

/-- n ≤ Σ_{k=1}^n ρ^(n-k) for ρ ≥ 1. -/
lemma le_geom_Icc {ρ : ℝ} (hρ : 1 ≤ ρ) (n : ℕ) : (n : ℝ) ≤ ∑ k ∈ Icc 1 n, ρ ^ (n - k) := by
  calc (n : ℝ) = ∑ k ∈ Icc 1 n, (1 : ℝ) := by simp
    _ ≤ _ := sum_le_sum fun k _ => one_le_pow₀ hρ

/-- A shipped window sum over `Fin n` (index k ↦ step k + 1) as a sum over the steps 1..n. -/
lemma sum_fin_Icc (n : ℕ) (G : ℕ → ℝ) : ∑ k : Fin n, G ((k : ℕ) + 1) = ∑ k ∈ Icc 1 n, G k := by
  rw [← Ico_add_one_right_eq_Icc, Finset.sum_Ico_eq_sum_range, Nat.add_sub_cancel,
    ← Fin.sum_univ_eq_sum_range (fun k => G (1 + k)) n]
  simp only [add_comm 1]

/-- A window row of `emaRow` shape against G is the sum over the steps 1..t + 1. -/
lemma sum_window {K : ℕ} (t : Fin K) (G : ℕ → ℝ) :
    ∑ k : Fin K, (if k ≤ t then G ((k : ℕ) + 1) else 0) = ∑ k ∈ Icc 1 ((t : ℕ) + 1), G k :=
  (sum_fin_window t (fun j => G (j + 1))).trans (sum_fin_Icc _ G)

/-- Bias-correction factor of Σ a²/c. -/
noncomputable def lamP (b1 b2 : ℝ) (n : ℕ) : ℝ :=
  (1 - b1) ^ 2 * (1 - b2 ^ n) / ((1 - b1 ^ n) ^ 2 * (1 - b2))

/-- Bias-correction factor of Σ a/√c. -/
noncomputable def lamQ (b1 b2 : ℝ) (n : ℕ) : ℝ :=
  (1 - b1) * Real.sqrt (1 - b2 ^ n) / ((1 - b1 ^ n) * Real.sqrt (1 - b2))

variable {b1 b2 : ℝ} {n : ℕ}

/-- 1 − b^n ∈ [1 − b, 1] for 0 ≤ b < 1, n ≥ 1. -/
lemma one_sub_pow_mem {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) (hn : 1 ≤ n) : 1 - b ≤ 1 - b ^ n ∧ 1 - b ^ n ≤ 1 :=
  ⟨by linarith [pow_le_of_le_one hb0 hb1.le (by omega : n ≠ 0)], by linarith [pow_nonneg hb0 n]⟩

lemma ema_sq_term (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) (hn : 1 ≤ n) (k : ℕ) :
    Ops.emaWeight b1 n k ^ 2 / Ops.emaWeight b2 n k = lamP b1 b2 n * (b1 ^ 2 / b2) ^ (n - k) := by
  have h1 : 1 - b1 ^ n ≠ 0 := by linarith [(one_sub_pow_mem hb10 hb11 hn).1]
  have h2 : 1 - b2 ^ n ≠ 0 := by linarith [(one_sub_pow_mem hb20.le hb21 hn).1]
  have h3 : 1 - b2 ≠ 0 := by linarith
  have h4 : b2 ≠ 0 := hb20.ne'
  unfold Ops.emaWeight lamP
  simp only [div_pow]
  field_simp
  ring

lemma ema_sqrt_term (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) (hn : 1 ≤ n) (k : ℕ) :
    Ops.emaWeight b1 n k / Real.sqrt (Ops.emaWeight b2 n k) =
      lamQ b1 b2 n * (b1 / Real.sqrt b2) ^ (n - k) := by
  have h1 : 1 - b1 ^ n ≠ 0 := by linarith [(one_sub_pow_mem hb10 hb11 hn).1]
  have h2 : 0 < 1 - b2 ^ n := by linarith [(one_sub_pow_mem hb20.le hb21 hn).1]
  have hs : 0 < Real.sqrt (1 - b2) := Real.sqrt_pos.2 (by linarith)
  have hs2 : 0 < Real.sqrt b2 := Real.sqrt_pos.2 hb20
  have hu : 0 < Real.sqrt (1 - b2 ^ n) := Real.sqrt_pos.2 h2
  have hc : Ops.emaWeight b2 n k = (Real.sqrt (1 - b2) * Real.sqrt b2 ^ (n - k) / Real.sqrt (1 - b2 ^ n)) ^ 2 := by
    rw [div_pow, mul_pow, ← pow_mul, mul_comm (n - k) 2, pow_mul, Real.sq_sqrt (by linarith),
      Real.sq_sqrt hb20.le, Real.sq_sqrt h2.le]
    rfl
  rw [hc, Real.sqrt_sq (by positivity)]
  unfold Ops.emaWeight lamQ
  rw [div_pow]
  field_simp

lemma lamP_mem (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) (hn : 1 ≤ n) :
    (1 - b1) ^ 2 ≤ lamP b1 b2 n ∧ lamP b1 b2 n ≤ 1 / (1 - b2) := by
  obtain ⟨h1, h1'⟩ := one_sub_pow_mem hb10 hb11 hn
  obtain ⟨h2, h2'⟩ := one_sub_pow_mem hb20.le hb21 hn
  have h0 : 0 < 1 - b1 := by linarith
  have hb : 0 < 1 - b2 := by linarith
  have hd : 0 < (1 - b1 ^ n) ^ 2 * (1 - b2) := mul_pos (pow_pos (by linarith) 2) hb
  have hsq : (1 - b1) ^ 2 ≤ (1 - b1 ^ n) ^ 2 := pow_le_pow_left₀ h0.le h1 2
  have hsq' : (1 - b1 ^ n) ^ 2 ≤ 1 := pow_le_one₀ (by linarith) h1'
  unfold lamP
  constructor
  · rw [le_div_iff₀ hd]
    have : (1 - b1 ^ n) ^ 2 * (1 - b2) ≤ 1 - b2 ^ n := by nlinarith
    nlinarith [sq_nonneg (1 - b1)]
  · rw [div_le_div_iff₀ hd hb]
    nlinarith [mul_le_mul hsq h2' (by linarith) (by positivity)]

lemma lamQ_mem (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) (hn : 1 ≤ n) :
    1 - b1 ≤ lamQ b1 b2 n ∧ lamQ b1 b2 n ≤ 1 / Real.sqrt (1 - b2) := by
  obtain ⟨h1, h1'⟩ := one_sub_pow_mem hb10 hb11 hn
  obtain ⟨h2, h2'⟩ := one_sub_pow_mem hb20.le hb21 hn
  have h0 : 0 < 1 - b1 := by linarith
  have hs : 0 < Real.sqrt (1 - b2) := Real.sqrt_pos.2 (by linarith)
  have hsu : Real.sqrt (1 - b2) ≤ Real.sqrt (1 - b2 ^ n) := Real.sqrt_le_sqrt h2
  have hu1 : Real.sqrt (1 - b2 ^ n) ≤ 1 := Real.sqrt_le_one.2 h2'
  have hd : 0 < (1 - b1 ^ n) * Real.sqrt (1 - b2) := by
    have : 0 < 1 - b1 ^ n := by linarith
    positivity
  unfold lamQ
  constructor
  · rw [le_div_iff₀ hd]
    exact mul_le_mul_of_nonneg_left (by nlinarith [mul_le_mul_of_nonneg_right h1' hs.le]) h0.le
  · rw [div_le_div_iff₀ hd hs]
    have h : (1 - b1) * Real.sqrt (1 - b2 ^ n) ≤ 1 - b1 ^ n := by nlinarith [mul_le_mul_of_nonneg_left hu1 h0.le]
    nlinarith [mul_le_mul_of_nonneg_right h hs.le]

/-- Σ a²/c over the steps 1..n of the shipped rows: ≤ b2 / ((1 − b2)(b2 − b1²)) when b1² < b2, ≥ (1 − b1)² n when
    b2 ≤ b1² (the pair of geometric sums with ratio b1²/b2). -/
theorem ema_lambda_sq (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) (hn : 1 ≤ n) :
    (b1 ^ 2 < b2 → ∑ k ∈ Icc 1 n, Ops.emaWeight b1 n k ^ 2 / Ops.emaWeight b2 n k ≤
      b2 / ((1 - b2) * (b2 - b1 ^ 2))) ∧
    (b2 ≤ b1 ^ 2 → (1 - b1) ^ 2 * n ≤ ∑ k ∈ Icc 1 n, Ops.emaWeight b1 n k ^ 2 / Ops.emaWeight b2 n k) := by
  obtain ⟨hP1, hP2⟩ := lamP_mem hb10 hb11 hb20 hb21 hn
  have hρ0 : 0 ≤ b1 ^ 2 / b2 := by positivity
  simp_rw [ema_sq_term hb10 hb11 hb20 hb21 hn, ← mul_sum]
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have hρ : b1 ^ 2 / b2 < 1 := (div_lt_one hb20).2 h
    have hb : 0 < 1 - b2 := by linarith
    calc lamP b1 b2 n * ∑ k ∈ Icc 1 n, (b1 ^ 2 / b2) ^ (n - k) ≤ 1 / (1 - b2) * (1 / (1 - b1 ^ 2 / b2)) :=
          mul_le_mul hP2 (geom_Icc_le hρ0 hρ n) (sum_nonneg fun k _ => pow_nonneg hρ0 _) (one_div_pos.2 hb).le
      _ = b2 / ((1 - b2) * (b2 - b1 ^ 2)) := by
          have h1 : b2 - b1 ^ 2 ≠ 0 := by linarith
          have h2 : 1 - b1 ^ 2 / b2 = (b2 - b1 ^ 2) / b2 := by field_simp
          rw [h2]
          field_simp
  · have hρ : 1 ≤ b1 ^ 2 / b2 := (one_le_div hb20).2 h
    exact mul_le_mul hP1 (le_geom_Icc hρ n) (Nat.cast_nonneg n) ((sq_nonneg _).trans hP1)

/-- Σ a/√c over the steps 1..n of the shipped rows: ≤ √b2 / (√(1 − b2) (√b2 − b1)) when b1 < √b2, ≥ (1 − b1) n when
    √b2 ≤ b1 (the pair of geometric sums with ratio b1/√b2). -/
theorem ema_lambda_sqrt (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) (hn : 1 ≤ n) :
    (b1 < Real.sqrt b2 → ∑ k ∈ Icc 1 n, Ops.emaWeight b1 n k / Real.sqrt (Ops.emaWeight b2 n k) ≤
      Real.sqrt b2 / (Real.sqrt (1 - b2) * (Real.sqrt b2 - b1))) ∧
    (Real.sqrt b2 ≤ b1 →
      (1 - b1) * n ≤ ∑ k ∈ Icc 1 n, Ops.emaWeight b1 n k / Real.sqrt (Ops.emaWeight b2 n k)) := by
  obtain ⟨hQ1, hQ2⟩ := lamQ_mem hb10 hb11 hb20 hb21 hn
  have hs2 : 0 < Real.sqrt b2 := Real.sqrt_pos.2 hb20
  have hs : 0 < Real.sqrt (1 - b2) := Real.sqrt_pos.2 (by linarith)
  have hρ0 : 0 ≤ b1 / Real.sqrt b2 := by positivity
  simp_rw [ema_sqrt_term hb10 hb11 hb20 hb21 hn, ← mul_sum]
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have hρ : b1 / Real.sqrt b2 < 1 := (div_lt_one hs2).2 h
    calc lamQ b1 b2 n * ∑ k ∈ Icc 1 n, (b1 / Real.sqrt b2) ^ (n - k)
        ≤ 1 / Real.sqrt (1 - b2) * (1 / (1 - b1 / Real.sqrt b2)) :=
          mul_le_mul hQ2 (geom_Icc_le hρ0 hρ n) (sum_nonneg fun k _ => pow_nonneg hρ0 _) (one_div_pos.2 hs).le
      _ = Real.sqrt b2 / (Real.sqrt (1 - b2) * (Real.sqrt b2 - b1)) := by
          have h1 : Real.sqrt b2 - b1 ≠ 0 := by linarith
          have h2 : 1 - b1 / Real.sqrt b2 = (Real.sqrt b2 - b1) / Real.sqrt b2 := by field_simp
          rw [h2]
          field_simp
  · have hρ : 1 ≤ b1 / Real.sqrt b2 := (one_le_div hs2).2 h
    exact mul_le_mul hQ1 (le_geom_Icc hρ n) (Nat.cast_nonneg n) (by linarith [one_sub_pow_mem hb10 hb11 hn])

end TensorEngine.AdamSde
