/- Bounded Adam drift of the row with batch 1 and one repeated input, used by `adam_moving_event_iff`: the
   bias-corrected step is at most `adamC` whatever the gradients, so the pre-activation and readout drift by at most
   `η Σ adamC` (0 ≤ β₂ < 1, and β₁ = 0 if β₂ = 0: with β₂ = 0 < β₁ the step m̂/(|g| + ε) has no gradient-free bound).
   With |φ|, |φ'| bounded and ε > 0 every step is at most |m|/((1 − β₁) ε) for any β₂ (`rsA_one_drift_bdd`, used by
   `adam_moving_event_iff_slow`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Programs.Training.Adam
import TensorEngine.Proofs.Programs.Training.AdamT

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- The gradient-free bound on the bias-corrected Adam step size at step `s`, read off the `rsA` moment bound `momK`
    (cruder than `UpdateActions.adamCS`, whose use would need the `rsA` state matched to an `adamDir` history). -/
def adamC (β₁ β₂ : ℝ) (s : ℕ) : ℝ := momK β₁ β₂ s * Real.sqrt (1 - β₂ ^ s) / (1 - β₁ ^ s)

/-- The bias-corrected Adam step is bounded by `adamC` whenever `|m| ≤ momK · N`. -/
theorem adam_step_le_adamC {β₁ β₂ ε : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1)
    (hε : 0 ≤ ε) {s : ℕ} {m N : ℝ} (hN : 0 ≤ N) (hm : |m| ≤ momK β₁ β₂ s * N) (hs : 1 ≤ s) :
    |(m / (1 - β₁ ^ s)) / (N / Real.sqrt (1 - β₂ ^ s) + ε)| ≤ adamC β₁ β₂ s := by
  have ha : 0 < 1 - β₁ ^ s := sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' (by omega))
  have hb : 0 < Real.sqrt (1 - β₂ ^ s) :=
    Real.sqrt_pos.2 (sub_pos.2 (pow_lt_one₀ hβ₂ hβ₂' (by omega)))
  have hK := momK_nonneg (β₂ := β₂) hβ₁ hβ₁'.le s
  have hD : 0 ≤ N / Real.sqrt (1 - β₂ ^ s) + ε := by positivity
  have hC : 0 ≤ adamC β₁ β₂ s := by unfold adamC; positivity
  rw [abs_div, abs_div, abs_of_pos ha, abs_of_nonneg hD]
  rcases hD.eq_or_lt with h0 | hpos
  · rw [← h0, div_zero]
    exact hC
  · rw [div_div, div_le_iff₀ (mul_pos ha hpos)]
    have hND : N ≤ Real.sqrt (1 - β₂ ^ s) * (N / Real.sqrt (1 - β₂ ^ s) + ε) := by
      rw [mul_add, mul_div_cancel₀ _ hb.ne']
      nlinarith [mul_nonneg hb.le hε]
    unfold adamC
    calc |m| ≤ momK β₁ β₂ s * N := hm
      _ ≤ momK β₁ β₂ s * (Real.sqrt (1 - β₂ ^ s) * (N / Real.sqrt (1 - β₂ ^ s) + ε)) :=
          mul_le_mul_of_nonneg_left hND hK
      _ = _ := by field_simp

/-- With batch 1 and one repeated input `x`, the pre-activation and readout of the row drift by at most
    `η Σ adamC` (the pre-activation times `Σ_j |x_j|/√d`). -/
theorem rsA_one_drift (φ φ' : ℝ → ℝ) {η ε β₁ β₂ : ℝ} (x : Fin d → ℝ) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (hε : 0 ≤ ε) (hη : 0 ≤ η) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin (d + 1) → ℝ) :
    let S := fun q => rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r
    |hu (S t).u x - hu (S 0).u x| ≤
        η * (∑ j, |x j * (1 / Real.sqrt d)|) * ∑ q ∈ range t, adamC β₁ β₂ (q + 1) ∧
      |(S t).v - (S 0).v| ≤ η * ∑ q ∈ range t, adamC β₁ β₂ (q + 1) := by
  dsimp only
  have hb := rsA_moment_bound φ φ' (η := η) (ε := ε) hβ₁ hβ₁'.le hβ₂ hβ₂' hβ₁₂ 1 (fun _ => x)
  have hη' : |-η| = η := by rw [abs_neg, abs_of_nonneg hη]
  constructor
  · rw [← Finset.sum_range_sub (fun q => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r).u x), Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun q _ => ?_)
    rw [(rsA_one_step φ φ' η ε β₁ β₂ x q θ r).2, abs_mul, hη', mul_assoc, Finset.sum_mul]
    refine mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)) hη
    rw [abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_left (adam_step_le_adamC hβ₁ hβ₁' hβ₂ hβ₂' hε ((hb (q + 1) θ r).1 j).1
      ((hb (q + 1) θ r).1 j).2 (Nat.le_add_left 1 q)) (abs_nonneg _)
  · rw [← Finset.sum_range_sub (fun q => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r).v), Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun q _ => ?_)
    rw [(rsA_one_readout_step φ φ' η ε β₁ β₂ x q θ r).2.2, abs_mul, hη']
    exact mul_le_mul_of_nonneg_left (adam_step_le_adamC hβ₁ hβ₁' hβ₂ hβ₂' hε (s := q + 1) (hb (q + 1) θ r).2.1
      (hb (q + 1) θ r).2.2 (Nat.le_add_left 1 q)) hη

/-- The readout moves by the telescoping sum of its bias-corrected Adam steps. -/
theorem rsA_one_readout_telescope (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (x : Fin d → ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin (d + 1) → ℝ) :
    let S := fun q => rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r
    (S t).v - (S 0).v = ∑ q ∈ range t, -η * (((S (q + 1)).mv / (1 - β₁ ^ (q + 1))) /
      ((S (q + 1)).Nv / Real.sqrt (1 - β₂ ^ (q + 1)) + ε)) := by
  dsimp only
  rw [← Finset.sum_range_sub (fun q => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r).v)]
  exact Finset.sum_congr rfl fun q _ => (rsA_one_readout_step φ φ' η ε β₁ β₂ x q θ r).2.2

/-- An EMA with weights `(1 − β₁) β₁^k ≤ 1` over the first `q + 1 ≤ t` terms is at most `Σ_(s<t) |a_s|`. -/
private lemma ema_abs_le {β₁ : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (a : ℕ → ℝ) {q t : ℕ} (hq : q < t) :
    |∑ s ∈ range (q + 1), (1 - β₁) * β₁ ^ (q + 1 - 1 - s) * a s| ≤ ∑ s ∈ range t, |a s| := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun s _ => ?_).trans
    (sum_le_sum_of_subset_of_nonneg (range_subset_range.2 hq) fun s _ _ => abs_nonneg _))
  rw [abs_mul, abs_of_nonneg (mul_nonneg (sub_nonneg.2 hβ₁'.le) (pow_nonneg hβ₁ _))]
  exact mul_le_of_le_one_left (abs_nonneg _)
    ((mul_le_of_le_one_right (sub_nonneg.2 hβ₁'.le) (pow_le_one₀ hβ₁ hβ₁'.le)).trans (by linarith))

/-- With `ε > 0` the bias-corrected Adam step is at most `|m|/((1 − β₁) ε)` whatever `N ≥ 0`. -/
lemma adam_step_le_div {β₁ β₂ ε : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hε : 0 < ε) {s : ℕ} (hs : s ≠ 0)
    {m N : ℝ} (hN : 0 ≤ N) :
    |(m / (1 - β₁ ^ s)) / (N / Real.sqrt (1 - β₂ ^ s) + ε)| ≤ |m| / ((1 - β₁) * ε) := by
  have hc : 1 - β₁ ≤ 1 - β₁ ^ s := by linarith [pow_le_of_le_one hβ₁ hβ₁'.le hs]
  have hD : ε ≤ N / Real.sqrt (1 - β₂ ^ s) + ε := le_add_of_nonneg_left (by positivity)
  rw [abs_div, abs_div, abs_of_pos (by linarith : 0 < 1 - β₁ ^ s), abs_of_pos (hε.trans_le hD), div_div]
  exact div_le_div_of_nonneg_left (abs_nonneg _) (mul_pos (sub_pos.2 hβ₁') hε)
    (mul_le_mul hc hD hε.le (by linarith))

/-- Bounded activations (`|φ|, |φ'| ≤ B`, `ε > 0`, any β₂): over `t` steps the readout drifts by at most
    `K = t η (Σ_(q<t) |θ_q|) B/((1 − β₁) ε)` and the pre-activation by at most `K (|v_0| + K) (Σ_j |c_j|)²`. -/
theorem rsA_one_drift_bdd (φ φ' : ℝ → ℝ) {η ε β₁ β₂ B : ℝ} (x : Fin d → ℝ) (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hε : 0 < ε) (hη : 0 ≤ η) (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) :
    let S := fun q => rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r
    let K := t * (η * ((∑ q ∈ range t, |θ q|) * B / ((1 - β₁) * ε)))
    (∀ s ≤ t, |(S s).v - (S 0).v| ≤ K) ∧
      |hu (S t).u x - hu (S 0).u x| ≤ K * (|(S 0).v| + K) * (∑ j, |x j * (1 / Real.sqrt d)|) ^ 2 := by
  intro S K
  set Θ := ∑ q ∈ range t, |θ q| with hΘd
  set Cx := ∑ j, |x j * (1 / Real.sqrt d)| with hCxd
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0).1
  have hΘ : 0 ≤ Θ := sum_nonneg fun _ _ => abs_nonneg _
  have hc : 0 < (1 - β₁) * ε := mul_pos (sub_pos.2 hβ₁') hε
  have hη' : |-η| = η := by rw [abs_neg, abs_of_nonneg hη]
  have hK : 0 ≤ K := by positivity
  have hv : ∀ s ≤ t, |(S s).v - (S 0).v| ≤ K := fun s hs => by
    have ht := rsA_one_readout_telescope φ φ' η ε β₁ β₂ x s θ r
    dsimp only at ht
    simp only [S, ht]
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun q hq => ?_).trans (le_of_eq_of_le (by
      rw [sum_const, card_range, nsmul_eq_mul]) (mul_le_mul_of_nonneg_right (by exact_mod_cast hs) (by positivity))))
    rw [abs_mul, hη']
    refine mul_le_mul_of_nonneg_left
      ((adam_step_le_div hβ₁ hβ₁' hε q.succ_ne_zero (by simp [rsA, Real.sqrt_nonneg])).trans
      (div_le_div_of_nonneg_right ?_ hc.le)) hη
    rw [rsA_one_readout_first_moment, sum_mul]
    refine (ema_abs_le hβ₁ hβ₁' _ (by have := mem_range.1 hq; omega)).trans (sum_le_sum fun s _ => ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hB _).1 (abs_nonneg _)
  have hm : ∀ q < t, ∀ j, |(S (q + 1)).m j| ≤ Θ * ((|(S 0).v| + K) * (B * Cx)) := fun q hq j => by
    simp only [S]
    rw [rsA_one_first_moment, sum_mul]
    refine (ema_abs_le hβ₁ hβ₁' _ hq).trans (sum_le_sum fun s hs => ?_)
    have h1 : |(S s).v| ≤ |(S 0).v| + K := by
      linarith [hv s (mem_range.1 hs).le, abs_sub_abs_le_abs_sub (S s).v (S 0).v]
    have h3 : |x j * (1 / Real.sqrt d)| ≤ Cx :=
      single_le_sum (f := fun k => |x k * (1 / Real.sqrt d)|) (fun k _ => abs_nonneg _) (mem_univ j)
    rw [abs_mul, abs_mul, abs_mul, mul_assoc, mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_mul h1 (mul_le_mul (hB _).2 h3 (abs_nonneg _) hB0)
      (by positivity) (by positivity)) (abs_nonneg _)
  refine ⟨hv, ?_⟩
  simp only [S]
  rw [← Finset.sum_range_sub (fun q => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r).u x)]
  calc _ ≤ ∑ q ∈ range t, η * ∑ j, Θ * ((|(S 0).v| + K) * (B * Cx)) / ((1 - β₁) * ε) * |x j * (1 / Real.sqrt d)| :=
        (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun q hq => ?_)
    _ = K * (|(S 0).v| + K) * Cx ^ 2 := by
        rw [sum_const, card_range, nsmul_eq_mul, ← Finset.mul_sum]
        simp only [K, ← hΘd, ← hCxd]
        ring
  rw [(rsA_one_step φ φ' η ε β₁ β₂ x q θ r).2, abs_mul, hη']
  refine mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)) hη
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right ((adam_step_le_div hβ₁ hβ₁' hε q.succ_ne_zero
    (rsA_one_second_moment_nonneg φ φ' η ε β₁ β₂ x _ θ r j)).trans
      (div_le_div_of_nonneg_right (hm q (mem_range.1 hq) j) hc.le)) (abs_nonneg _)

end TensorEngine.Programs.Training
