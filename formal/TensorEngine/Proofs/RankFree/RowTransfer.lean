-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.OpNorm

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma propagate_row (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (hnorm : Rate.FastRate fun n => matsLaw M n {W | ∃ m : Fin M,
      ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8})
    (h : P.Mixed S) (hp : P.prefix mode S k)
    (hclose : Conv mode.rate (fun n W => avg fun i =>
      |P.φ k (P.rows k n W i, fun l => P.emp (P.rows k n W) l) -
        P.φ k (P.frozenRows k n W i, fun l => P.star k l)| ^ 2) 0) :
    P.frozenCv mode.rate (k + 1) ∧ mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) := by
  sorry

end TensorEngine.Programs.RankFree
