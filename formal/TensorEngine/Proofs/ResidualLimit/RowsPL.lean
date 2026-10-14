/- Joint pseudo-Lipschitz regularity of the training program's moment nonlinearity (hypothesis `JointPL ψ` of the master
   theorem), by induction over (step, slot) of `val` in the `Plx` calculus. act, act', ℓ' Lipschitz. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.ResidualLimit.Prog

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Programs.GenX

section PL

variable {act dact dl : ℝ → ℝ} (c ηu ηW ηv : ℝ) (L T : ℕ)
variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl)

lemma plx_sum' {m s : ℕ} (f : Fin s → (Fin m → ℝ) → ℝ) (h : ∀ r, Plx (f r)) : Plx fun v => ∑ r, f r v :=
  LocPL.finset_sum (F := fun r _ v => f r v) _ fun r _ => h r

include ha hd hl in
theorem plx_val {a : ℕ} : ∀ t s, Plx fun v : Fin (a + a) → ℝ =>
    val act dact dl c ηu ηW ηv L T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t s := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ihT =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihS =>
  by_cases h0 : s = 0
  · subst h0
    simp only [val_X0]
    exact (plx_eg_right 0).sub ((plx_const ηu).mul (plx_sum' _ fun (r : Fin t) => ihT r r.isLt _))
  by_cases h1 : s ≤ L
  · have hs1 : 1 ≤ s := by omega
    simp only [val_X _ hs1 h1]
    exact (ihS (s - 1) (by omega)).add ((plx_const c).mul ((plx_eg_right _).sub ((plx_const (ηW * c)).mul
      (plx_sum' _ fun (r : Fin t) => (plx_eg_left _).mul (ihT r r.isLt _)))))
  by_cases h2 : s = L + 1
  · subst h2
    simp only [val_V]
    exact (plx_eg_right 1).sub ((plx_const ηv).mul (plx_sum' _ fun (r : Fin t) =>
      ((plx_eg_left _).comp hl).mul (ihT r r.isLt _)))
  by_cases h3 : s = L + 2
  · subst h3
    simp only [val_DL]
    exact ((plx_eg_left _).comp hl).mul (ihS (L + 1) (by omega))
  · have hs3 : L + 3 ≤ s := by omega
    simp only [val_D _ hs3]
    exact (ihS (s - 1) (by omega)).add (((plx_const c).mul ((ihS (2 * L + 2 - s) (by omega)).comp hd)).mul
      ((plx_eg_right _).sub ((plx_const (ηW * c)).mul (plx_sum' _ fun (r : Fin t) =>
        (plx_eg_left _).mul ((ihT r r.isLt _).comp ha)))))

include ha hd hl in
theorem jointPL_rPsi : JointPL (rPsi act dact dl c ηu ηW ηv L T) := by
  intro a
  apply Plx.pl
  unfold rPsi
  split
  · rename_i t l r _
    by_cases hr : r < t
    · simp only [if_pos hr]
      exact ((plx_val c ηu ηW ηv L T ha hd hl _ _).comp ha).mul ((plx_val c ηu ηW ηv L T ha hd hl _ _).comp ha)
    · simp only [if_neg hr]
      exact plx_const 0
  · exact (plx_val c ηu ηW ηv L T ha hd hl _ _).mul (plx_val c ηu ηW ηv L T ha hd hl _ _)
  · rename_i t l r _
    by_cases hr : r < t
    · simp only [if_pos hr]
      exact (plx_val c ηu ηW ηv L T ha hd hl _ _).mul (plx_val c ηu ηW ηv L T ha hd hl _ _)
    · simp only [if_neg hr]
      exact plx_const 0
  · exact plx_const 0

end PL

end TensorEngine.Programs.ResNet
