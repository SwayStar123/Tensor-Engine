/- Proofs for `tensor_engine/claims/filter_states.py`: the stationary state of a fixed-memory EMA of the shipped
   `Ops.adamEma` recursion, and the executed Adam step's entrance and bias corrections at finite step. -/
import TensorEngine.Generated.FilterStates
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

open Finset

namespace TensorEngine

section Stationary

variable {b S : ℝ} {x : ℤ → ℝ}

lemma stationary_summable (hb : 0 ≤ b) (hb1 : b < 1) (hx : ∀ j, |x j| ≤ S) (t : ℤ) :
    Summable (fun j : ℕ => b ^ j * x (t - j)) :=
  Summable.of_norm_bounded ((summable_geometric_of_lt_one hb hb1).mul_left S) fun j => by
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg hb j), mul_comm S]
    exact mul_le_mul_of_nonneg_left (hx _) (pow_nonneg hb j)

lemma stationary_abs (hb : 0 ≤ b) (hb1 : b < 1) (hx : ∀ j, |x j| ≤ S) (t : ℤ) :
    |(1 - b) * ∑' j : ℕ, b ^ j * x (t - j)| ≤ S := by
  have hS : 0 ≤ S := (abs_nonneg _).trans (hx 0)
  have h := tsum_of_norm_bounded (f := fun j : ℕ => b ^ j * x (t - j))
    ((hasSum_geometric_of_lt_one hb hb1).mul_left S) fun j => by
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg hb j), mul_comm S]
    exact mul_le_mul_of_nonneg_left (hx (t - j)) (pow_nonneg hb j)
  rw [abs_mul, abs_of_nonneg (by linarith)]
  rw [Real.norm_eq_abs] at h
  calc (1 - b) * |∑' j : ℕ, b ^ j * x (t - j)| ≤ (1 - b) * (S * (1 - b)⁻¹) :=
        mul_le_mul_of_nonneg_left h (by linarith)
    _ = S := by
      have : (1 - b) ≠ 0 := by linarith
      field_simp

lemma stationary_step (hb : 0 ≤ b) (hb1 : b < 1) (hx : ∀ j, |x j| ≤ S) (t : ℤ) :
    (1 - b) * ∑' j : ℕ, b ^ j * x (t + 1 - j) =
      b * ((1 - b) * ∑' j : ℕ, b ^ j * x (t - j)) + (1 - b) * x (t + 1) := by
  rw [(stationary_summable hb hb1 hx (t + 1)).tsum_eq_zero_add]
  have : ∀ j : ℕ, b ^ (j + 1) * x (t + 1 - ((j + 1 : ℕ) : ℤ)) = b * (b ^ j * x (t - j)) := fun j => by
    rw [pow_succ]
    push_cast
    rw [show t + 1 - ((j : ℤ) + 1) = t - j by ring]
    ring
  simp only [this, tsum_mul_left]
  simp
  ring

lemma contraction {y y' : ℤ → ℝ} (hy : ∀ t, y (t + 1) = b * y t + (1 - b) * x (t + 1))
    (hy' : ∀ t, y' (t + 1) = b * y' t + (1 - b) * x (t + 1)) (hb : 0 ≤ b) (t : ℤ) (n : ℕ) :
    |y (t + n) - y' (t + n)| = b ^ n * |y t - y' t| := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 := hy (t + n)
    have h2 := hy' (t + n)
    rw [show t + ((n + 1 : ℕ) : ℤ) = t + n + 1 by push_cast; ring, h1, h2,
      show b * y (t + n) + (1 - b) * x (t + n + 1) - (b * y' (t + n) + (1 - b) * x (t + n + 1)) =
        b * (y (t + n) - y' (t + n)) by ring, abs_mul, abs_of_nonneg hb, ih, pow_succ]
    ring

lemma zero_init (hb : 0 ≤ b) (hb1 : b < 1) (hx : ∀ j, |x j| ≤ S) (n : ℕ) :
    Ops.adamEma b (fun k => (1 - b) * x k) n =
      (1 - b) * ∑' j : ℕ, b ^ j * x (n - j) - b ^ n * ((1 - b) * ∑' j : ℕ, b ^ j * x (0 - j)) := by
  have key : ∑ k ∈ range n, b ^ (n - (1 + k)) * ((1 - b) * x ((1 + k : ℕ) : ℤ)) =
      (1 - b) * ∑ j ∈ range n, b ^ j * x (n - j) := by
    rw [Finset.mul_sum, ← sum_range_reflect (fun j => (1 - b) * (b ^ j * x (n - j))) n]
    refine sum_congr rfl fun k hk => ?_
    have hk' := mem_range.1 hk
    have h1 : (n : ℤ) - ((n - 1 - k : ℕ) : ℤ) = ((1 + k : ℕ) : ℤ) := by omega
    have h2 : n - (1 + k) = n - 1 - k := by omega
    rw [h1, h2]
    ring
  rw [Ops.adamEma_eq_sum, ← Ico_add_one_right_eq_Icc, Finset.sum_Ico_eq_sum_range, Nat.add_sub_cancel, key]
  have hs := stationary_summable hb hb1 hx (n : ℤ)
  have htail : ∑' j : ℕ, b ^ (j + n) * x (n - ((j + n : ℕ) : ℤ)) =
      b ^ n * ∑' j : ℕ, b ^ j * x (0 - j) := by
    rw [← tsum_mul_left]
    refine tsum_congr fun j => ?_
    rw [pow_add]
    push_cast
    rw [show (n : ℤ) - (j + n) = 0 - j by ring]
    ring
  rw [← hs.sum_add_tsum_nat_add n, htail]
  ring

end Stationary

theorem sde_fixed_stationary_state_identity_holds : sde_fixed_stationary_state_identity := by
  intro b S x hb hb1 hx
  have hS : ∀ x' : ℤ → ℝ, (∀ j, |x' j| ≤ S) → ∀ t,
      |(1 - b) * ∑' j : ℕ, b ^ j * x' (t - j)| ≤ S := fun x' hx' t => stationary_abs hb hb1 hx' t
  have hrec : ∀ t, (1 - b) * ∑' j : ℕ, b ^ j * x (t + 1 - j) =
      b * ((1 - b) * ∑' j : ℕ, b ^ j * x (t - j)) + (1 - b) * x (t + 1) :=
    fun t => stationary_step hb hb1 hx t
  refine ⟨hS x hx, hrec, fun n => ?_, fun y y' hy hy' t n => contraction hy hy' hb t n, ?_, ?_⟩
  · simpa using zero_init hb hb1 hx n
  · intro y hy ⟨Y, hY⟩
    funext s
    have hM := hS x hx
    have hc := contraction (x := x) (y := y) (y' := fun t => (1 - b) * ∑' j : ℕ, b ^ j * x (t - j)) hy hrec hb
    have hbound : ∀ n : ℕ, |y s - (1 - b) * ∑' j : ℕ, b ^ j * x (s - j)| ≤ b ^ n * (Y + S) := fun n => by
      have := hc (s - n) n
      rw [show s - n + n = s by ring] at this
      rw [this]
      refine mul_le_mul_of_nonneg_left ?_ (pow_nonneg hb n)
      exact (abs_sub _ _).trans (add_le_add (hY _) (hM _))
    have hlim : Filter.Tendsto (fun n : ℕ => b ^ n * (Y + S)) Filter.atTop (nhds 0) := by
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hb hb1).mul_const (Y + S)
    have h0 := ge_of_tendsto' hlim hbound
    exact sub_eq_zero.1 (abs_nonpos_iff.1 h0)
  · intro x' δ hx' hd t
    have hs1 := stationary_summable hb hb1 hx t
    have hs2 := stationary_summable hb hb1 hx' t
    have hz := stationary_abs hb hb1 (x := fun j => x j - x' j) hd t
    have : (1 - b) * ∑' j : ℕ, b ^ j * x (t - j) - (1 - b) * ∑' j : ℕ, b ^ j * x' (t - j) =
        (1 - b) * ∑' j : ℕ, b ^ j * (x (t - j) - x' (t - j)) := by
      rw [← mul_sub, ← hs1.tsum_sub hs2]
      congr 1
      exact tsum_congr fun j => by ring
    rw [this]
    exact hz

section Entrance

lemma emaWeights_nonneg {b : ℝ} (hb : 0 ≤ b) (hb1 : b < 1) {t : ℕ} (k : Fin t) : 0 ≤ Ops.emaWeights b t k := by
  have : 0 < 1 - b ^ t := by linarith [pow_lt_one₀ hb hb1 (Fin.pos k).ne']
  unfold Ops.emaWeights Ops.emaWeight
  exact div_nonneg (mul_nonneg (by linarith) (pow_nonneg hb _)) this.le

/-- The bias-corrected EMA of x is the weighted average of x over the steps (as in `Ops.adamUpdate_eq`). -/
lemma ema_div_eq {b : ℝ} (hb : 0 ≤ b) (hb1 : b < 1) (x : ℕ → ℝ) (t : ℕ) :
    Ops.adamEma b (fun k => (1 - b) * x k) t / Ops.biasCorrection b t =
      ∑ k : Fin t, Ops.emaWeights b t k * x (k + 1) := by
  rw [Ops.adamEma_eq_sum, Ops.biasCorrection_eq, sum_div, ← Ico_add_one_right_eq_Icc,
    Finset.sum_Ico_eq_sum_range, Nat.add_sub_cancel,
    ← Fin.sum_univ_eq_sum_range (fun k => b ^ (t - (1 + k)) * ((1 - b) * x (1 + k)) / (1 - b ^ t)) t]
  refine sum_congr rfl fun k _ => ?_
  simp only [Ops.emaWeights, Ops.emaWeight, add_comm 1]
  ring

lemma adam_step_le {b1 b2 e G : ℝ} {g : ℕ → ℝ} {t : ℕ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 ≤ b2)
    (hb2' : b2 < 1) (he : 0 < e) (ht : 1 ≤ t) (hg : ∀ k, 1 ≤ k → k ≤ t → |g k| ≤ G) :
    |Ops.adamUpdate b1 b2 e g t| ≤ G / e := by
  have hG : 0 ≤ G := (abs_nonneg _).trans (hg 1 le_rfl ht)
  rw [Ops.adamUpdate_eq]
  have hnum : |∑ k : Fin t, Ops.emaWeights b1 t k * g (k + 1)| ≤ G := by
    calc _ ≤ ∑ k : Fin t, |Ops.emaWeights b1 t k * g (k + 1)| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ k : Fin t, Ops.emaWeights b1 t k * G := sum_le_sum fun k _ => by
        rw [abs_mul, abs_of_nonneg (emaWeights_nonneg hb1 hb1' k)]
        exact mul_le_mul_of_nonneg_left (hg _ (by omega) (by omega)) (emaWeights_nonneg hb1 hb1' k)
      _ = G := by rw [← sum_mul, Ops.sum_emaWeights hb1 hb1' ht, one_mul]
  have hden : e ≤ Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2) + e := by
    linarith [Real.sqrt_nonneg (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2)]
  rw [abs_div, abs_of_pos (he.trans_le hden)]
  calc _ ≤ G / (Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2) + e) :=
        div_le_div_of_nonneg_right hnum (he.trans_le hden).le
    _ ≤ G / e := div_le_div_of_nonneg_left hG he hden

lemma second_moment_ge {b2 lam : ℝ} {g : ℕ → ℝ} {t : ℕ} (hb : 0 ≤ b2) (hb1 : b2 < 1) (ht : 1 ≤ t)
    (hg : ∀ k, 1 ≤ k → k ≤ t → lam ≤ g k ^ 2) :
    lam ≤ Ops.adamEma b2 (fun k => (1 - b2) * g k * g k) t / Ops.biasCorrection b2 t := by
  have h : (fun k => (1 - b2) * g k * g k) = fun k => (1 - b2) * (g k * g k) := funext fun k => by ring
  rw [h, ema_div_eq hb hb1 (fun k => g k * g k) t]
  calc lam = ∑ k : Fin t, Ops.emaWeights b2 t k * lam := by
        rw [← sum_mul, Ops.sum_emaWeights hb hb1 ht, one_mul]
    _ ≤ _ := sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (by
        have := hg (k + 1) (by omega) (by omega)
        simpa [sq] using this) (emaWeights_nonneg hb hb1 k)

lemma pow_one_sub_bounds {y : ℝ} (k : ℕ) (hy : 0 ≤ y) (hy2 : y ≤ 1 / 2) :
    Real.exp (-(y * k)) * (1 - 2 * y ^ 2 * k) ≤ (1 - y) ^ k ∧ (1 - y) ^ k ≤ Real.exp (-(y * k)) := by
  have h1 : 0 < 1 - y := by linarith
  constructor
  · have hy1 : |y| < 1 := by rw [abs_of_nonneg hy]; linarith
    have hlog := Real.abs_log_sub_add_sum_range_le hy1 1
    simp only [Finset.sum_range_one, zero_add, pow_one, Nat.cast_zero, div_one, abs_of_nonneg hy] at hlog
    rw [show y ^ (1 + 1) = y ^ 2 by ring] at hlog
    have hb : y ^ 2 / (1 - y) ≤ 2 * y ^ 2 := by
      rw [div_le_iff₀ h1]
      nlinarith [sq_nonneg y]
    have hl : -y - 2 * y ^ 2 ≤ Real.log (1 - y) := by
      have := (abs_le.1 (hlog.trans hb)).1
      linarith
    have hexp : Real.exp (-y - 2 * y ^ 2) ≤ 1 - y := by
      calc Real.exp (-y - 2 * y ^ 2) ≤ Real.exp (Real.log (1 - y)) := Real.exp_le_exp.2 hl
        _ = 1 - y := Real.exp_log h1
    have hpow : Real.exp (-y - 2 * y ^ 2) ^ k ≤ (1 - y) ^ k := pow_le_pow_left₀ (Real.exp_nonneg _) hexp k
    rw [← Real.exp_nat_mul] at hpow
    have e2 : Real.exp (-(y * k)) * Real.exp (-(2 * y ^ 2 * k)) = Real.exp (k * (-y - 2 * y ^ 2)) := by
      rw [← Real.exp_add]; congr 1; ring
    have h3 : 1 - 2 * y ^ 2 * k ≤ Real.exp (-(2 * y ^ 2 * k)) := Real.one_sub_le_exp_neg _
    calc Real.exp (-(y * k)) * (1 - 2 * y ^ 2 * k) ≤ Real.exp (-(y * k)) * Real.exp (-(2 * y ^ 2 * k)) :=
          mul_le_mul_of_nonneg_left h3 (Real.exp_nonneg _)
      _ ≤ _ := by rw [e2]; exact hpow
  · calc (1 - y) ^ k ≤ Real.exp (-y) ^ k := pow_le_pow_left₀ h1.le (Real.one_sub_le_exp_neg y) k
      _ = Real.exp (-(y * k)) := by rw [← Real.exp_nat_mul]; congr 1; ring

end Entrance

theorem sde_adam_entrance_identity_holds : sde_adam_entrance_identity := by
  refine ⟨fun b1 b2 e G g t hb1 hb1' hb2 hb2' he ht hg => adam_step_le hb1 hb1' hb2 hb2' he ht hg,
    fun b2 lam g t hb hb1 ht hg => second_moment_ge hb hb1 ht hg,
    fun y k hy hy2 => pow_one_sub_bounds k hy hy2, 0, 0, 1, fun _ => 1, 1, by norm_num, by norm_num,
    by norm_num, by norm_num, by norm_num, le_rfl, ?_⟩
  rw [Ops.adamUpdate_eq]
  norm_num [Ops.emaWeights, Ops.emaWeight]

end TensorEngine
