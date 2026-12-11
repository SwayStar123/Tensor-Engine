-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PLClamp
import TensorEngine.Proofs.Programs.Measurable.PLLimit

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Interface to Yang's scalar/row recursion for arbitrary scalar scheduling. -/
structure YangOutput (K L : ℕ) where
  row : Row K → Row K
  scalar : Row L
  gate : (a : ℕ) → Row a → ℝ

/-- The Yang population algorithm is built by causal scalar integration with the existing frozen zG. -/
def Program.yangStage : (k : ℕ) → YangOutput k L
  | 0 => ⟨fun _ => Fin.elim0, fun l => P.scalars 0 (fun b f => f (read (Fin.elim0 : Row 0) (P.stage b))) l, fun _ _ => 0⟩
  | k + 1 =>
    let gate := fun a (u : Row a) =>
      if a = k then P.φ a (u, read (yangStage k).scalar (count L P.stage a))
      else (yangStage k).gate a u
    let row := Programs.zG P.mat P.tr 1 gate (k + 1)
      (Programs.thetaStarG P.mat P.tr 1 gate (k + 1) (k + 1))
    ⟨row, fun l => P.scalars (k + 1)
      (fun b f => ∫ z, f (read (row z) (P.stage b)) ∂stdPi (k + 1)) l, gate⟩

/-- The referee's limit identification, using the existing frozen PL law identification. -/
lemma yang_regression_limit (p : ℕ) (hg : P.globalPL p) :
    ∀ k ≤ K, (stdPi k).map (P.yangStage k).row = P.law k ∧
      ∀ l : Fin L, (P.yangStage k).scalar l = P.star k l := by
  sorry

/-- P445b G9 Theorem T2 restricted to square scalar and coordinate-moment readouts. -/
def SquareG9 (p : ℕ) : Prop :=
    (∀ l : Fin L, ∀ ε > 0, Stretched (beta K p p) fun n =>
      matsLaw M n {W | ε ≤ |P.emp (P.rows K n W) l - (P.yangStage K).scalar l|}) ∧
    ∀ k < K, ∀ r > 0, Stretched (beta K p (2 * r - 1)) fun n =>
      matsLaw M n {W | (∫ z, |eg ((P.yangStage K).row z) k| ^ (2 * r) ∂stdPi K) + 1 <
        mom (2 * r) (GenX.colOf (P.rows K n W) k)}

lemma moment_yang_to_law (p : ℕ) (hp : P.globalPL p)
    (hy : (stdPi K).map (P.yangStage K).row = P.law K) (k r : ℕ) :
    (∫ z, |eg ((P.yangStage K).row z) k| ^ (2 * r) ∂stdPi K) =
      ∫ u, |eg u k| ^ (2 * r) ∂P.law K := by
  sorry

end TensorEngine.Programs.RankFree
