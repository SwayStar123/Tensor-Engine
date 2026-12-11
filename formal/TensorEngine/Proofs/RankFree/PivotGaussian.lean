-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PivotDependency

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma substituted_input_ms {S : Set ℕ} {k t : ℕ} (hk : k < K)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k) :
    ResBdd (fun n E => Stab.ms (P.checkInput (n := n) hs.opposite.1 E)) := by
  sorry

/-- The Gaussian estimate uses only omitted-column data, with no scalar-cube conditioning. -/
lemma independent_part_tail {k t r n : ℕ} (ht : t < k) (hr : 0 < r) (hn : 0 < n)
    (hcheck : OmitsColumn t (P.checkInput (n := n) ht))
    (hpivot : OmitsColumn t (fun E : Fin n → Row k => P.resPivot E t))
    (hdir : OmitsColumn t (fun E : Fin n → Row k => P.resDir E t))
    (hproj : OmitsColumn t (fun E : Fin n → Row k => GenX.projOut P.mat P.tr P.input
      (P.resRows k n E) (oppClass P.mat P.tr t) t)) :
    Limits.weightLaw n k {E |
      (Stab.ms (P.checkInput ht E)) ^ r <
        mom (2 * r) (ip (P.resAnswer E t) (P.checkInput ht E) • P.resDir E t)} ≤
      ENNReal.ofReal (2 * Real.exp (-(n : ℝ) ^ (1 / (r : ℝ)) / 2)) := by
  sorry

lemma independent_part_bdd {k t : ℕ} (ht : t < k) {r : ℕ} (hr : 0 < r)
    (hms : ResBdd (fun n E => Stab.ms (P.checkInput (n := n) ht E)))
    (htail : ∀ n > 0, Limits.weightLaw n k {E |
      (Stab.ms (P.checkInput (n := n) ht E)) ^ r <
        mom (2 * r) (ip (P.resAnswer E t) (P.checkInput ht E) • P.resDir E t)} ≤
      ENNReal.ofReal (2 * Real.exp (-(n : ℝ) ^ (1 / (r : ℝ)) / 2))) :
    ResBdd fun n E => mom (2 * r) (ip (P.resAnswer E t) (P.checkInput (n := n) ht E) • P.resDir E t) := by
  sorry

end TensorEngine.Programs.RankFree
