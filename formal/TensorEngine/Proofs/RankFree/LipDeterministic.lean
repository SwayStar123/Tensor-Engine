-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.LocalPL

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Operator-norm event for the common normalized matrix draw. -/
def opEvent (M n : ℕ) : Set (Draw M n) :=
  {W | ∀ m : Fin M, Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8}

/-- Euclidean norm of the finite array, as distinct from the row sup norm. -/
def euclid {ι : Type*} [Fintype ι] (v : ι → ℝ) : ℝ := √(∑ i, (v i) ^ 2)

/-- All gates are jointly Lipschitz on a common parameter cube. -/
def Program.lipCube (ρ C : ℝ) : Prop :=
  ∀ k < K, ∀ u v (a b : Row (count L P.stage k)), ‖a - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ → ‖b - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ →
    |P.φ k (u, a) - P.φ k (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖)

/-- A moment-free execution with externally supplied deterministic scalars. -/
abbrev Program.fixedRows (a : Row L) (k n : ℕ) (W : Draw M n) :=
  GenX.gvarsT P.mat P.tr (P.atParams a) n k W

lemma lip_common_cube (h : P.gatePL 0) : ∃ ρ > 0, ∃ C > 0, P.lipCube ρ C := by
  sorry

lemma lip_hcont (hφ : P.gatePL 0) : P.gateCont (fun _ => 1) := by
  sorry

lemma fixed_lipschitz_on_op {ρ C : ℝ} (hρ : 0 < ρ) (hC : 0 < C) (h : P.lipCube ρ C) :
    ∃ B > 0, ∀ n > 0, ∀ k ≤ K, ∀ a b : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ → ‖b - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ∀ W ∈ opEvent M n, ∀ V ∈ opEvent M n, ∀ t < k,
        euclid (GenX.colOf (P.fixedRows a k n W) t) ≤ B * √(n : ℝ) ∧
        euclid (GenX.colOf (P.fixedRows a k n W) t - GenX.colOf (P.fixedRows a k n V) t) ≤
          B * euclid (W - V) ∧
        euclid (GenX.colOf (P.fixedRows a k n W) t - GenX.colOf (P.fixedRows b k n W) t) ≤
          B * √(n : ℝ) * ‖a - b‖ := by
  sorry

end TensorEngine.Programs.RankFree
