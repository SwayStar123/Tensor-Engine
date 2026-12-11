-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PivotDependency

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- The perturbation part uses the full scalar cube only through its fast complement bound. -/
lemma perturb_part_bdd {S : Set ℕ} {k t r : ℕ} (hk : k < K) (hr : 0 < r)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k)
    (hsub : ∀ n (E : Fin n → Row k), P.checkInput hs.opposite.1 E = fun i =>
      P.φ k (Function.update (P.resRows k n E i) ⟨t, hs.opposite.1⟩ (P.checkColumn t E i),
        fun l => P.emp (P.resRows k n E) l)) :
    ResBdd fun n (E : Fin n → Row k) => mom (2 * r)
      (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k - P.checkInput hs.opposite.1 E) •
        P.resDir E t) := by
  sorry

lemma zdot_of_resampled_parts {k t r : ℕ} (hk : k < K) (ht : t < k) (hr : 0 < r)
    (hX : GenX.Meas P.input)
    (ha : ResBdd fun n E =>
      mom (2 * r) (ip (P.resAnswer E t) (P.checkInput (n := n) ht E) • P.resDir E t))
    (hb : ResBdd fun n (E : Fin n → Row k) => mom (2 * r)
      (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k - P.checkInput ht E) • P.resDir E t)) :
    Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t) := by
  sorry

end TensorEngine.Programs.RankFree
