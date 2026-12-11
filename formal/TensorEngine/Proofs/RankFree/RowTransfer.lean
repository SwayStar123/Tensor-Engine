-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.OpNorm
import TensorEngine.Proofs.RankFree.FrozenStats
import TensorEngine.Proofs.RankFree.ModeRate
import TensorEngine.Proofs.Programs.Rate.Stab

open MeasureTheory Finset Filter Topology
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

private lemma bdd_of_scalar_cv (mode : Mode) {a : ∀ n, Draw M n → ℝ} {x : ℝ}
    (ha : Conv mode.rate a x) : mode.bdd a := by
  have hle (n : ℕ) :
      matsLaw M n {W | x + 1 < a n W} ≤ matsLaw M n {W | 1 ≤ |a n W - x|} :=
    measure_mono fun W (hW : x + 1 < a n W) =>
      (show (1 : ℝ) ≤ a n W - x by linarith).trans (le_abs_self _)
  cases mode with
  | fast => exact ⟨x + 1, Rate.FastRate.mono (fun n _ => hle n) (ha 1 one_pos)⟩
  | probability =>
    intro δ hδ
    have hprob : Rate.ProbRate fun n => matsLaw M n {W | 1 ≤ |a n W - x|} := ha 1 one_pos
    exact ⟨x + 1, (hprob.eventually (Iio_mem_nhds hδ)).mono fun n hn =>
      (hle n).trans (Set.mem_Iio.mp hn).le⟩

lemma propagate_row (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (hnorm : Rate.FastRate fun n => matsLaw M n {W | ∃ m : Fin M,
      ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8})
    (h : P.Mixed S) (hp : P.prefix mode S k)
    (hclose : Conv mode.rate (fun n W => avg fun i =>
      |P.φ k (P.rows k n W i, fun l => P.emp (P.rows k n W) l) -
        P.φ k (P.frozenRows k n W i, fun l => P.star k l)| ^ 2) 0) :
    P.frozenCv mode.rate (k + 1) ∧ mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) := by
  let X' : GenX.InMap := Measurable.rowX 1 (P.frozen K)
  let x (n : ℕ) (W : Draw M n) := GenX.xin P.input (P.rows k n W) k
  let y (n : ℕ) (W : Draw M n) := GenX.xin X' (P.frozenRows k n W) k
  have hx (n : ℕ) (W : Draw M n) : x n W = fun i =>
      P.φ k (P.rows k n W i, fun l => P.emp (P.rows k n W) l) := by
    funext i
    simp only [x, GenX.xin, dite_eq_left le_rfl]
    change P.input k (P.rows k n W) i = _
    simp only [Program.input, ite_eq_left hk]
  have hy (n : ℕ) (W : Draw M n) : y n W = fun i => P.frozen K k (P.frozenRows k n W i) := by
    funext i
    simp only [y, GenX.xin, dite_eq_left le_rfl]
    change X' k (P.frozenRows k n W) i = _
    simp only [X', Measurable.rowX, Pi.one_apply, one_mul]
  have hd : Conv mode.rate (fun n W => Stab.ms (x n W - y n W)) 0 := by
    simpa only [Stab.ms, hx, hy, avg, Pi.sub_apply, P.frozen_gate_eq K k hk, sq_abs] using hclose
  let B (n : ℕ) := {W : Draw M n | ∃ m : Fin M, ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8}
  have hb : mode.rate fun n => matsLaw M n (B n) := by
    cases mode with
    | fast => exact hnorm
    | probability => exact Rate.rateIdeal_invSqRate.null hnorm.invSqRate
  let d (n : ℕ) (W : Draw M n) := Stab.ms fun i =>
    P.rows (k + 1) n W i (Fin.last k) - P.frozenRows (k + 1) n W i (Fin.last k)
  have hd' : Conv mode.rate d 0 := by
    intro ε hε
    refine mode.rate_mono (fun n => ?_) (mode.rate_add hb (hd (ε / 64) (by positivity)))
    refine (measure_mono (t := B n ∪ {W | ε / 64 ≤ |Stab.ms (x n W - y n W) - 0|}) ?_).trans
      (measure_union_le _ _)
    intro W hW
    by_cases hW' : W ∈ B n
    · exact Or.inl hW'
    · refine Or.inr ?_
      have hmat : Stab.OpNormLe (fun i j => blk W (P.mat k) i j / √(n : ℝ)) 8 := by
        by_contra hn
        exact hW' ⟨P.mat k, hn⟩
      have hcalc : d n W ≤ (8 : ℝ)^2 * Stab.ms (x n W - y n W) := by
        change Stab.ms (fun i =>
          GenX.gvarsT P.mat P.tr P.input n (k + 1) W i ⟨k, Nat.lt_succ_self k⟩ -
          GenX.gvarsT P.mat P.tr X' n (k + 1) W i ⟨k, Nat.lt_succ_self k⟩) ≤ _
        simp only [Stab.gvars_col P.mat P.tr P.input W (Nat.lt_succ_self k),
          Stab.gvars_col P.mat P.tr X' W (Nat.lt_succ_self k)]
        exact Stab.ms_op_sub_le (P.tr k) _ _ _ hmat
      change ε ≤ |d n W - 0| at hW
      rw [sub_zero, abs_of_nonneg (Stab.ms_nonneg _)] at hW
      change ε / 64 ≤ |Stab.ms (x n W - y n W) - 0|
      rw [sub_zero, abs_of_nonneg (Stab.ms_nonneg _), div_le_iff₀ (by positivity)]
      linarith
  have hpoly := frozen_poly P S h
  have hz := (frozen_stats P hk.le hpoly).average
    (fun u => (P.frozen K k u) ^ 2) ((hpoly k).1.pow_const 2)
    (by simpa only [pow_two] using (hpoly k).2.mul (hpoly k).2)
  have hycv : Conv mode.rate (fun n W => Stab.ms (y n W)) (∫ u, (P.frozen K k u) ^ 2 ∂P.law k) := by
    simp only [Stab.ms, hy]
    cases mode with
    | fast => exact hz
    | probability => exact hz.of_subset (fun h => Rate.rateIdeal_invSqRate.null h.invSqRate)
  refine ⟨?_, ?_⟩
  · have hc := mode.cv_add hp.1 hd'
    apply Rate.CvI.congr _ (hc.congr_lim (by norm_num))
    intro n W
    have hrow (i : Fin n) (j : Fin k) : P.rows (k + 1) n W i j.castSucc = P.rows k n W i j :=
      congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr P.input (Nat.le_succ k) W) i) j
    have hfrozen (i : Fin n) (j : Fin k) : P.frozenRows (k + 1) n W i j.castSucc =
        P.frozenRows k n W i j :=
      congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr X' (Nat.le_succ k) W) i) j
    simp only [d, avg, Stab.ms, Fin.sum_univ_castSucc, hrow, hfrozen, Finset.sum_add_distrib, add_div]
  · have h1 := bdd_of_scalar_cv mode hd
    have h2 := bdd_of_scalar_cv mode hycv
    have hscale {a : ∀ n, Draw M n → ℝ} (hA : mode.bdd a) :
        mode.bdd (fun n W => 2 * a n W) := by
      simpa only [mul_comm (2 : ℝ)] using
        Mode.bdd_mul mode hA (mode.bdd_const (M := M) 2) (fun _ _ => by norm_num)
    apply mode_bdd_mono mode _ (mode.bdd_add (hscale h1) (hscale h2))
    intro n W
    have he : x n W - y n W + y n W = x n W := sub_add_cancel _ _
    simpa only [he] using Stab.ms_add_le (x n W - y n W) (y n W)

end TensorEngine.Programs.RankFree
