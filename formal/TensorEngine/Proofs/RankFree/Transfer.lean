import TensorEngine.Proofs.RankFree.ScalarTransfer
import TensorEngine.Proofs.RankFree.RowTransfer

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

private lemma initial_moments (mode : Mode) (S : Set ℕ) : P.momBdd mode S 0 := by
  cases mode with
  | fast => exact fun t ht => (Nat.not_lt_zero t ht).elim
  | probability =>
    intro q
    apply mode_bdd_mono .probability _ (Mode.bdd_const (M := M) .probability 1)
    intro n W
    simpa using NoRank.avg_norm_pow_le (fun i => mask S (P.rows 0 n W i)) q

/-- Applications supply just the new column's moment argument. -/
theorem transfer_prefix (mode : Mode) (S : Set ℕ) (h : P.Mixed S)
    (hstep : ∀ k < K, P.prefix mode S k → P.frozenCv mode.rate (k + 1) →
      mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) →
        P.momBdd mode S (k + 1)) :
    P.prefix mode S K := by
  let D (k n : ℕ) (W : Draw M n) :=
    avg fun i => ∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2
  suffices (∀ q, Rate.CvI mode.ideal (mode.laws M q) (D K) 0) ∧
      P.scalarCv mode.rate K ∧ P.momBdd mode S K from ⟨mode.cv_iff.mpr this.1, this.2⟩
  refine Rate.frozen_feedback_prefix mode.rateIdeal (mode.laws M) D
    (scalars := P.scalarCv mode.rate) (extra := P.momBdd mode S)
    (input := fun k => mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)))
    (fun n W => by simp [D, avg]) (initial_moments P mode S) ?_ ?_ ?_
  · intro k hk hr hs hm
    obtain ⟨hd, hx⟩ := propagate_row P mode S hk h ⟨mode.cv_iff.mpr hr, hs, hm⟩
    refine ⟨fun q => (mode.cv_iff.mp hd q).congr ?_, hx⟩
    intro n W
    have hrow (i : Fin n) (j : Fin k) : P.rows (k + 1) n W i j.castSucc = P.rows k n W i j :=
      congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr P.input (Nat.le_succ k) W) i) j
    have hfrozen (i : Fin n) (j : Fin k) : P.frozenRows (k + 1) n W i j.castSucc =
        P.frozenRows k n W i j :=
      congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr (Measurable.rowX 1 (P.frozen K))
        (Nat.le_succ k) W) i) j
    simp only [D, avg, Stab.ms, Fin.sum_univ_castSucc, hrow, hfrozen, sum_add_distrib, add_div,
      add_sub_cancel_left]
  · intro k hk hr hs hm hg hx
    exact hstep k hk ⟨mode.cv_iff.mpr hr, hs, hm⟩ (mode.cv_iff.mpr hg) hx
  · intro k hk hs hg hm
    exact propagate_scalars P mode S hk h hs (mode.cv_iff.mpr hg) hm

theorem transfer_test (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K) (h : P.Mixed S)
    (hp : P.prefix mode S k) (f : Kernel k (count L P.stage k))
    (hf : Admissible S 1 f (P.law k) (fun l => P.star k l)) : P.testCv mode.rate k f :=
  transfer_readout P mode S hk (frozen_stats P hk (frozen_poly P S h)) hp.1 hp.2.2
    (fun l => hp.2.1 l l.isLt) f hf

end TensorEngine.Programs.RankFree
