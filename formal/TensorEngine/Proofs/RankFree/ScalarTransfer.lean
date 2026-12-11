-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.OscTransfer
import TensorEngine.Proofs.RankFree.ModeRate

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

private lemma emp_zero_eq_star {n : ℕ} (hn : 0 < n) (G : Fin n → Row 0) (l : ℕ) :
    P.emp G l = P.star 0 l := by
  induction l using Nat.strong_induction_on with
  | h l ih =>
    by_cases hl : l < count L P.stage 0
    · have hθ : (fun j : Fin l => P.emp G j) = fun j : Fin l => P.star 0 j :=
        funext fun j => ih j j.isLt
      rw [emp_eq_of_lt P G hl, star_eq_of_lt P hl, hθ]
      cases P.scalar l with
      | inr f => rfl
      | inl f =>
        have hG (i : Fin n) : G i = Fin.elim0 := Subsingleton.elim _ _
        simp only [hG, Program.law, Measurable.limLaw, integral_dirac, avg,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
    · simp [Program.emp, Program.star, Program.scalars, hl]

lemma prefix_zero (mode : Mode) (S : Set ℕ) : P.prefix mode S 0 := by
  refine ⟨?_, ?_, ?_⟩
  · intro ε hε
    apply mode.rate_mono _ mode.rate_zero
    intro n
    simp [avg, not_le_of_gt hε]
  · intro l hl ε hε
    have hzero : mode.rate fun n => if n < 1 then 1 else 0 := by
      cases mode with
      | fast => exact Rate.FastRate.below 1
      | probability => exact Rate.rateIdeal_invSqRate.null (Rate.FastRate.below 1).invSqRate
    apply mode.rate_mono _ hzero
    intro n
    by_cases hn : n = 0
    · subst n
      change _ ≤ (1 : ℝ≥0∞)
      exact prob_le_one
    · simp [emp_zero_eq_star P (Nat.pos_of_ne_zero hn), hn, not_le_of_gt hε]
  · cases mode with
    | fast => exact fun t ht => (Nat.not_lt_zero t ht).elim
    | probability =>
      intro q
      apply mode_bdd_mono Mode.probability _ (Mode.bdd_const (M := M) Mode.probability 1)
      intro n W
      have hmask (i : Fin n) : mask S (P.rows 0 n W i) = 0 := Subsingleton.elim _ _
      by_cases hq : q = 0
      · simp only [hmask, hq, pow_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
        by_cases hn : n = 0
        · simp [hn]
        · exact (div_self (by exact_mod_cast hn)).le
      · change (∑ i, ‖mask S (P.rows 0 n W i)‖ ^ q) / (n : ℝ) ≤ 1
        simp only [hmask, norm_zero, zero_pow hq, Finset.sum_const_zero, zero_div, zero_le_one]

private lemma abs_avg_sub_le {n : ℕ} (x y : Fin n → ℝ) :
    |avg x - avg y| ≤ avg (fun i => |x i - y i|) := by
  unfold avg
  rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, Nat.abs_cast]
  exact div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) (Nat.cast_nonneg n)

private lemma scalar_at_stage (mode : Mode) (S : Set ℕ) (h : P.Mixed S) {l : ℕ} (hl : l < L)
    (hs : P.FrozenStats (P.stage l))
    (hθ : ∀ j : Fin l, Conv mode.rate (fun n W => P.emp (P.rows (P.stage l) n W) j) (P.star (P.stage l) j))
    (htransfer : ∀ f : Kernel (P.stage l) l, Admissible S 1 f (P.law (P.stage l)) (fun j => P.star (P.stage l) j) →
      Conv mode.rate (fun n W => avg fun i =>
        |f (P.rows (P.stage l) n W i, fun j => P.emp (P.rows (P.stage l) n W) j) -
         f (P.frozenRows (P.stage l) n W i, fun j => P.star (P.stage l) j)|) 0) :
    Conv mode.rate (fun n W => P.emp (P.rows (P.stage l) n W) l) (P.star (P.stage l) l) := by
  have hcount := P.lt_count_iff.2 ⟨hl, le_rfl⟩
  have hadm := h.scalar l hl
  rw [star_eq_of_lt P hcount]
  cases hf : P.scalar l with
  | inr f =>
    rw [hf] at hadm
    exact Rate.CvI.congr (fun n W => by rw [emp_eq_of_lt P _ hcount, hf])
      (mode.cv_map_tuple _ _ hθ f hadm.2)
  | inl f =>
    rw [hf] at hadm
    let θ₀ : Row l := fun j => P.star (P.stage l) j
    let f₀ (u : Row (P.stage l)) := f (u, θ₀)
    have hr (u : Row (P.stage l)) : read u (P.stage l) = u := by
      funext j
      simp only [read, eg, dite_eq_left j.isLt]
    have hm := hadm.1.comp (measurable_id.prodMk (measurable_const (a := θ₀)))
    have hsimp : (fun u => f (read u (P.stage l), θ₀)) = f₀ := funext fun u => congrArg f (by rw [hr])
    let μ := P.law (P.stage l)
    let c := ∫ u, f₀ u ∂μ
    let A (n : ℕ) (W : Draw M n) (i : Fin n) :=
      f (P.rows (P.stage l) n W i, fun j => P.emp (P.rows (P.stage l) n W) j)
    let B (n : ℕ) (W : Draw M n) (i : Fin n) := f₀ (P.frozenRows (P.stage l) n W i)
    have hB := hs.average f₀ hm (frozen_readout_poly S hadm.2.1)
    have hBm : Conv mode.rate (fun n W => avg (B n W)) c := by
      cases mode with
      | fast => exact hB
      | probability => exact hB.of_subset fun h => Rate.rateIdeal_invSqRate.null h.invSqRate
    have hsum := mode.cv_add (htransfer f hadm) hBm.abs_sub
    change Conv mode.rate (fun n W => P.emp (P.rows (P.stage l) n W) l) (∫ u, f (read u _, θ₀) ∂μ)
    rw [hsimp]
    intro ε hε
    refine mode.rate_mono (fun n => measure_mono fun W hW => ?_) (hsum ε hε)
    change ε ≤ |P.emp (P.rows (P.stage l) n W) l - c| at hW
    rw [emp_eq_of_lt P _ hcount, hf] at hW
    simp only [hr] at hW
    change ε ≤ |avg (A n W) - c| at hW
    change ε ≤ |avg (fun i => |A n W i - B n W i|) + |avg (B n W) - c| - (0 + 0)|
    have ht : avg (A n W) - c = (avg (A n W) - avg (B n W)) + (avg (B n W) - c) := by ring
    rw [ht] at hW
    exact (hW.trans ((abs_add_le _ _).trans (add_le_add (abs_avg_sub_le _ _) le_rfl))).trans
      (by simpa only [add_zero, sub_zero] using le_abs_self _)

lemma propagate_scalars (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (h : P.Mixed S) (hp : P.prefix mode S k) (hg : P.frozenCv mode.rate (k + 1))
    (hm : P.momBdd mode S (k + 1))
    (htransfer : ∀ d (θ : ∀ n, Draw M n → Row d) θ₀,
      (∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j)) →
      ∀ f, Admissible S 1 f (P.law (k + 1)) θ₀ →
        Conv mode.rate (fun n W => avg fun i =>
          |f (P.rows (k + 1) n W i, θ n W) - f (P.frozenRows (k + 1) n W i, θ₀)|) 0) :
    P.scalarCv mode.rate (k + 1) := by
  have hstats := frozen_stats P (Nat.succ_le_of_lt hk) (frozen_poly P S h)
  intro l hl
  induction l using Nat.strong_induction_on with
  | h l ih =>
    obtain ⟨hlL, hstage⟩ := P.lt_count_iff.1 hl
    by_cases hprev : P.stage l ≤ k
    · have hcount := P.lt_count_iff.2 ⟨hlL, hprev⟩
      have hc := hp.2.1 l hcount
      have hstar := P.star_prefix_mixed h (Nat.le_succ k) (Nat.succ_le_of_lt hk) hcount
      exact (Rate.CvI.congr (fun n W => (emp_rows_prefix P (Nat.le_succ k) W hcount).symm) hc).congr_lim hstar.symm
    · have he : P.stage l = k + 1 := by omega
      have hc (j : Fin l) := ih j j.isLt (j.isLt.trans hl)
      have newScalar (stage : ℕ) (hst : P.stage l = stage) (hstat : P.FrozenStats stage)
          (hθ : ∀ j : Fin l, Conv mode.rate (fun n W => P.emp (P.rows stage n W) j) (P.star stage j))
          (htrans : ∀ f : Kernel stage l, Admissible S 1 f (P.law stage) (fun j => P.star stage j) →
            Conv mode.rate (fun n W => avg fun i =>
              |f (P.rows stage n W i, fun j => P.emp (P.rows stage n W) j) -
                f (P.frozenRows stage n W i, fun j => P.star stage j)|) 0) :
          Conv mode.rate (fun n W => P.emp (P.rows stage n W) l) (P.star stage l) := by
        subst stage
        exact scalar_at_stage P mode S h hlL hstat hθ htrans
      exact newScalar (k + 1) he hstats hc
        (htransfer l (fun n W j => P.emp (P.rows (k + 1) n W) j) (fun j => P.star (k + 1) j) hc)

end TensorEngine.Programs.RankFree
