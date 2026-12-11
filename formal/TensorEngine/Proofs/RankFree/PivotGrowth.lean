import TensorEngine.Proofs.RankFree.DirectionArithmetic
import TensorEngine.Proofs.RankFree.PivotTransport

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

def Program.actualAnswer {k n t : ℕ} (ht : t < k) (W : Draw M n) : Row n :=
  GenX.colOf (GenX.ansR P.mat P.tr P.input k W) t

def Program.actualPivot {k n t : ℕ} (ht : t < k) (W : Draw M n) : ℝ :=
  gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.rows k n W)) t

/-- Actual-matrix rows with the innovation part of column t subtracted. -/
def Program.actualCheckRows {k n t : ℕ} (ht : t < k) (W : Draw M n) (i : Fin n) : Row k :=
  Function.update (P.rows k n W i) ⟨t, ht⟩
    (P.rows k n W i ⟨t, ht⟩ - P.actualPivot ht W * P.actualAnswer ht W i)

lemma checkRows_unselected {k t n : ℕ} (ht : t < k) {S : Set ℕ} (hs : t ∈ S) (W : Draw M n) (i : Fin n) :
    mask Sᶜ (P.actualCheckRows ht W i) = mask Sᶜ (P.rows k n W i) := by
  ext j
  by_cases h : j = ⟨t, ht⟩
  · subst j
    simp [mask, hs]
  · simp [mask, Program.actualCheckRows, Function.update_of_ne h]

lemma actual_answer_moment_bdd {k t p : ℕ} (hk : k ≤ K) (ht : t < k) (hp : 0 < p)
    (hX : GenX.Meas P.input) :
    Mode.fast.bdd fun n W => mom (2 * p) (P.actualAnswer ht W) := by
  simpa only [Program.actualAnswer, GenX.colOf_ansR_stage P.mat P.tr P.input _ ht hk] using
    bdd_ans P .fast hX (ht.trans_le hk) hp

lemma actual_pivot_bdd {S : Set ℕ} {k t : ℕ} (hk : k < K) (ht : t < k)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hg : P.pureGrowth S t) :
    Mode.fast.bdd fun n W => |P.actualPivot ht W| := by
  refine mode_bdd_mono .fast (fun n W => ?_) (Mode.bdd_add .fast (Mode.bdd_const .fast 1)
    (pure_growth_moments P S hk ht h hp hg 1 Nat.one_pos))
  let c := cls P.mat P.tr
  let x := GenX.xin P.input (P.rows k n W)
  have hP : P.actualPivot ht W ^ 2 ≤ ip (x t) (x t) := by
    change (gsNrm c x t) ^ 2 ≤ ip (x t) (x t)
    rw [(gs_chol c x t).2]
    exact StableDeg.cholRec_sq_le c x le_rfl
  simp only [show (2 * 1 : ℕ) = 2 by decide, ← StableDeg.ip_self_eq_mom]
  calc
    _ ≤ 1 + P.actualPivot ht W ^ 2 := by
      have he := sq_nonneg (|P.actualPivot ht W| - 1)
      rw [← sq_abs (P.actualPivot ht W)]
      nlinarith only [he]
    _ ≤ _ := add_le_add le_rfl hP

/-- Replacing the pivot column preserves the selected polynomial moment bounds. -/
lemma checked_masked_pow_bdd {S : Set ℕ} {k t : ℕ} (hk : k < K) (ht : t < k)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hg : P.pureGrowth S t) (p : ℕ) :
    Mode.fast.bdd fun n W => avg fun i => (1 + ‖mask S (P.actualCheckRows ht W i)‖) ^ p := by
  let V (n : ℕ) (W : Draw M n) := P.actualAnswer ht W
  let D (n : ℕ) (W : Draw M n) := |P.actualPivot ht W| ^ p
  have hX := input_measurable P S h
  have hB : Mode.fast.bdd (fun n W => avg fun i => |V n W i| ^ p) :=
    abs_pow_avg_bdd .fast p (actual_answer_moment_bdd P hk.le ht (Nat.succ_pos p) hX)
  have hD : Mode.fast.bdd D :=
    Mode.bdd_pow .fast (actual_pivot_bdd P hk ht h hp hg) (fun _ _ => abs_nonneg _) p
  have hA := masked_pow_avg_bdd P .fast S hp.2.2 p
  refine mode_bdd_mono .fast (fun n W => ?_)
    (Mode.bdd_mul .fast (Mode.bdd_const .fast ((2 : ℝ) ^ (p - 1)))
      (Mode.bdd_add .fast hA (Mode.bdd_mul .fast hD hB
        (fun _ _ => avg_nonneg fun _ => pow_nonneg (abs_nonneg _) _)))
      (fun _ _ => add_nonneg (avg_nonneg fun _ => by positivity)
        (mul_nonneg (by dsimp [D]; positivity) (avg_nonneg fun _ => by positivity))))
  have he (i : Fin n) :
      ‖mask S (P.actualCheckRows ht W i)‖ ≤ ‖mask S (P.rows k n W i)‖ +
        |P.actualPivot ht W * V n W i| := by
    have hh : 0 ≤ ‖mask S (P.rows k n W i)‖ + |P.actualPivot ht W * V n W i| := by positivity
    apply (pi_norm_le_iff_of_nonneg hh).2
    intro j
    by_cases hs : j.val ∈ S
    · rw [mask, if_pos hs, Real.norm_eq_abs]
      by_cases hj : j = ⟨t, ht⟩
      · subst j
        simp only [Program.actualCheckRows, Function.update_self]
        calc
          _ ≤ |P.rows k n W i ⟨t, ht⟩| + |P.actualPivot ht W * V n W i| := abs_sub _ _
          _ ≤ _ := add_le_add (by
            simpa only [mask, if_pos hs, Real.norm_eq_abs] using
              norm_le_pi_norm (mask S (P.rows k n W i)) (⟨t, ht⟩ : Fin k)) le_rfl
      · simp only [Program.actualCheckRows, Function.update_of_ne hj]
        have hrow : |P.rows k n W i j| ≤ ‖mask S (P.rows k n W i)‖ := by
          simpa only [mask, if_pos hs, Real.norm_eq_abs] using
            norm_le_pi_norm (mask S (P.rows k n W i)) j
        exact hrow.trans (le_add_of_nonneg_right (abs_nonneg _))
    · simpa only [mask, if_neg hs, norm_zero] using hh
  calc
    _ ≤ avg (fun i => (2 : ℝ) ^ (p - 1) *
        ((1 + ‖mask S (P.rows k n W i)‖) ^ p + D n W * |V n W i| ^ p)) := by
      apply avg_le_avg
      intro i
      have hle := add_le_add (show (1 : ℝ) ≤ 1 from le_rfl) (he i)
      rw [← add_assoc] at hle
      refine (pow_le_pow_left₀ (by positivity) hle _).trans ?_
      simpa only [D, abs_mul, mul_pow] using
        add_pow_le (by positivity : 0 ≤ 1 + ‖mask S (P.rows k n W i)‖)
          (abs_nonneg (P.actualPivot ht W * V n W i)) p
    _ ≤ _ := by rw [avg_mul_const, avg_add, avg_mul_const]

/-- Unlike the direction of the distinguished pivot, its unnormalized residual has all moments. -/
lemma pivot_residual_moment_bdd {S : Set ℕ} {k t r : ℕ} (hk : k < K) (hr : 0 < r)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k) :
    Mode.fast.bdd fun n W => mom (2 * r)
      (gsRes (cls P.mat P.tr) (GenX.xin P.input (P.rows k n W)) t) := by
  have ht := hs.opposite.1
  have hb := direction_rhs_bdd P hk hs.opposite hr
    (pure_growth_moments P S hk ht h hp hs.pure r hr) hs.earlierFlat
  refine mode_bdd_mono .fast (fun n W => ?_) hb
  let c := cls P.mat P.tr
  let x := GenX.xin P.input (P.rows K n W)
  have he : gsRes c (GenX.xin P.input (P.rows k n W)) t = gsRes c x t :=
    ((gs_congr c _ t (fun a ha => GenX.xin_gvarsT_stage P.mat P.tr P.input (ha.trans ht.le) hk.le W)).2.1).symm
  rw [he, gsRes]
  refine (StableDeg.mom_sub_sum_le (x t) (range t) _ hr).trans ?_
  rw [card_range]
  refine mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun j hj => ?_)) (by positivity)
  by_cases hc : c j = c t
  · rw [if_pos hc, StableDeg.mom_smul, pow_mul, sq_abs, gsCoef_of_lt c x (mem_range.mp hj) hc]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (sq_nonneg _) (StableDeg.ip_gsDir_sq_le c x t j) _)
      (StableDeg.mom_nonneg _ _)
  · rw [if_neg hc, gsCoef_of_ne c x hc, zero_smul, StableDeg.mom_zero_of_ne (by omega)]

end TensorEngine.Programs.RankFree
