import TensorEngine.Proofs.RankFree.ExecMoments
import TensorEngine.Proofs.RankFree.FrozenStats

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma avg_le_avg {n : ℕ} {u v : Row n} (h : ∀ i, u i ≤ v i) : avg u ≤ avg v :=
  div_le_div_of_nonneg_right (sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)

lemma avg_nonneg {n : ℕ} {u : Row n} (h : ∀ i, 0 ≤ u i) : 0 ≤ avg u :=
  div_nonneg (sum_nonneg fun i _ => h i) (Nat.cast_nonneg n)

lemma avg_add {n : ℕ} (u v : Row n) : avg (fun i => u i + v i) = avg u + avg v := by
  simp only [avg, sum_add_distrib, add_div]

lemma avg_mul_const {n : ℕ} (a : ℝ) (u : Row n) : avg (fun i => a * u i) = a * avg u := by
  simp only [avg, ← mul_sum, mul_div_assoc]

lemma avg_one_le_one {n : ℕ} : avg (fun _ : Fin n => (1 : ℝ)) ≤ 1 := by
  simp only [avg, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  exact div_self_le_one _

/-- One plus the selected sup norm has all empirical moments whenever the selected columns do. -/
lemma masked_pow_avg_bdd (mode : Mode) (S : Set ℕ) {k : ℕ} (h : P.momBdd mode S k) (p : ℕ) :
    mode.bdd fun n W => avg fun i => (1 + ‖mask S (P.rows k n W i)‖) ^ p := by
  let v (n : ℕ) (W : Draw M n) (i : Fin n) := mask S (P.rows k n W i)
  have hc (j : Fin k) : mode.bdd (fun n W => mom (2 * (p + 1)) (fun i => v n W i j)) := by
    by_cases hj : j.val ∈ S
    · have he (n : ℕ) (W : Draw M n) :
          (fun i => v n W i j) = GenX.colOf (P.rows k n W) j := by
        funext i
        simp [v, mask, hj, GenX.colOf, j.isLt]
      simpa only [he] using selected_column_bdd P mode S j.isLt hj
        (show 0 < p + 1 from Nat.succ_pos p) h
    · have he (n : ℕ) (W : Draw M n) : (fun i => v n W i j) = (0 : Row n) := by
        funext i
        simp [v, mask, hj]
      simpa only [he, StableDeg.mom_zero_of_ne (by omega : 2 * (p + 1) ≠ 0)] using
        Mode.bdd_const (M := M) mode 0
  have hpow : mode.bdd (fun n W => avg fun i => ‖v n W i‖ ^ p) :=
    mode_bdd_mono mode (fun n W => NoRank.avg_norm_pow_le (v n W) p)
      (Mode.bdd_add mode (Mode.bdd_const mode 1) (Mode.bdd_sum mode univ (fun j _ => hc j)))
  apply mode_bdd_mono mode (b := fun n W => (2 : ℝ) ^ (p - 1) * (1 + avg fun i => ‖v n W i‖ ^ p)) _
    (Mode.bdd_mul mode (Mode.bdd_const mode ((2 : ℝ) ^ (p - 1))) (Mode.bdd_add mode (Mode.bdd_const mode 1) hpow)
      (fun _ _ => add_nonneg zero_le_one (div_nonneg (sum_nonneg fun _ _ => by positivity) (Nat.cast_nonneg _))))
  intro n W
  change avg (fun i => (1 + ‖v n W i‖) ^ p) ≤ _
  calc
    _ ≤ avg (fun i => (2 : ℝ) ^ (p - 1) * (1 + ‖v n W i‖ ^ p)) := by
      unfold avg
      refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
      simpa only [one_pow] using add_pow_le (zero_le_one : (0 : ℝ) ≤ 1) (norm_nonneg (v n W i)) p
    _ ≤ _ := by
      rw [avg_mul_const, avg_add]
      exact mul_le_mul_of_nonneg_left (add_le_add avg_one_le_one le_rfl) (by positivity)

/-- A coordinate mask is a contraction for the sup norm. -/
lemma mask_norm_le {k : ℕ} (S : Set ℕ) (u : Row k) : ‖mask S u‖ ≤ ‖u‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2
  intro j
  unfold mask
  split_ifs
  · exact norm_le_pi_norm _ _
  · simp

/-- The square of a sum of nonnegative terms is bounded by the sum of their squares. -/
lemma quad_triangle {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    (x + y) ^ 2 ≤ 2 * (x ^ 2 + y ^ 2) := by
  simpa using add_pow_le hx hy 2

lemma norm_sq_bdd_of_frozen {k : ℕ} (mode : Mode) (hstats : P.FrozenStats k) (hrow : P.frozenCv mode.rate k) :
    mode.bdd (fun n W => avg fun i => (1 + ‖P.rows k n W i‖) ^ 2) := by
  let f (v : Row k) := ‖v‖ ^ 2
  have hm : Measurable f := (continuous_norm.measurable).pow_const 2
  have hp : Measurable.PolyBounded f := ⟨1, 2, fun u => by
    rw [one_mul, abs_of_nonneg (sq_nonneg _)]
    exact pow_le_pow_left₀ (norm_nonneg _) (le_add_of_nonneg_left zero_le_one) _⟩
  have hb := hstats.average f hm hp
  have hb' : mode.bdd (fun n W => avg fun i => f (P.frozenRows k n W i)) := by
    apply bdd_of_mode_cv mode
    cases mode with
    | fast => exact hb
    | probability => exact hb.of_subset fun h => Rate.rateIdeal_invSqRate.null h.invSqRate
  refine mode_bdd_mono mode (fun n W => ?_) (Mode.bdd_mul mode (Mode.bdd_const mode 4)
    (Mode.bdd_add mode (Mode.bdd_const mode 1) (Mode.bdd_add mode hb' (bdd_of_mode_cv mode hrow)))
    (fun n W => add_nonneg zero_le_one (add_nonneg (avg_nonneg fun _ => sq_nonneg _)
      (avg_nonneg fun _ => sum_nonneg fun _ _ => sq_nonneg _))))
  calc
    _ ≤ avg (fun i => 4 * (1 + (f (P.frozenRows k n W i) +
        ∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2))) := by
      apply avg_le_avg
      intro i
      let x := P.rows k n W i
      let y := P.frozenRows k n W i
      have hy : 0 ≤ 1 + ‖y‖ := by positivity
      have hδ := Stab.norm_pow_le_sum (x - y) (m := 2) (by decide)
      simp only [sq_abs, Pi.sub_apply] at hδ
      calc
        _ ≤ (1 + ‖y‖ + ‖x - y‖) ^ 2 :=
          pow_le_pow_left₀ (by positivity) (by linarith only [norm_le_insert' x y]) _
        _ ≤ 2 * ((1 + ‖y‖) ^ 2 + ‖x - y‖ ^ 2) :=
          quad_triangle hy (norm_nonneg _)
        _ ≤ _ := by dsimp [f]; nlinarith only [hδ, quad_triangle zero_le_one (norm_nonneg y), sq_nonneg ‖x - y‖]
    _ ≤ _ := by
      rw [avg_mul_const, avg_add, avg_add]
      exact mul_le_mul_of_nonneg_left (add_le_add avg_one_le_one le_rfl) (by norm_num)

lemma abs_pow_avg_bdd {v : ∀ n, Draw M n → Row n} (mode : Mode) (p : ℕ)
    (hv : mode.bdd (fun n W => mom (2 * (p + 1)) (v n W))) :
    mode.bdd (fun n W => avg fun i => |v n W i| ^ p) := by
  refine mode_bdd_mono mode (fun n W => ?_) (Mode.bdd_add mode (Mode.bdd_const mode 1) hv)
  have hi (i : Fin n) : |v n W i| ^ p ≤ 1 + |v n W i| ^ (2 * (p + 1)) := by
    by_cases h : |v n W i| ≤ 1
    · exact (pow_le_one₀ (abs_nonneg _) h).trans (le_add_of_nonneg_right (by positivity))
    · exact (pow_le_pow_right₀ (le_of_not_ge h) (by omega)).trans (le_add_of_nonneg_left zero_le_one)
  exact (avg_le_avg hi).trans (by
    rw [avg_add]
    exact add_le_add avg_one_le_one le_rfl)

lemma scalar_cube_fast {k : ℕ} (h : P.scalarCv Rate.FastRate k) {ρ : ℝ} (hρ : 0 < ρ) :
    Rate.FastRate fun n => matsLaw M n {W |
      ρ < ‖(fun l : Fin (count L P.stage k) => P.emp (P.rows k n W) l) -
        (fun l : Fin (count L P.stage k) => P.star k l)‖} := by
  let c : Row (count L P.stage k) := fun l => P.star k l
  let θ (n : ℕ) (W : Draw M n) : Row (count L P.stage k) := fun l => P.emp (P.rows k n W) l
  have hc := Mode.fast.cv_map_tuple θ c (fun j => h j j.isLt) (fun a => ‖a - c‖)
    ((continuous_id.sub continuous_const).norm.continuousAt)
  apply Rate.FastRate.mono _ (hc ρ hρ)
  intro n _
  apply measure_mono
  intro W hW
  change ρ < ‖θ n W - c‖ at hW
  change ρ ≤ |‖θ n W - c‖ - ‖c - c‖|
  simpa only [sub_self, norm_zero, sub_zero, abs_of_nonneg (norm_nonneg _)] using hW.le

end TensorEngine.Programs.RankFree
