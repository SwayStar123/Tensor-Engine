/- Joint pseudo-Lipschitz regularity of the pre-norm training program's moment nonlinearity (hypothesis `JointPL ψ` of the
   master theorem), by induction over (step, slot) of `val` in the `Plx` calculus. act, act', ℓ' and the norm's scale
   function sc Lipschitz (sc enters as a Lipschitz function of a moment coordinate; products have arbitrary degree,
   which `Plx` allows). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.PreNormLimit.Prog
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.General.X.MlpT

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs TensorEngine.Programs.GenX

section PL

variable {act dact dl sc : ℝ → ℝ} (c ηu ηW ηv γ : ℝ) (L T : ℕ)
variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hsc : Lip sc)

include hsc in
/-- The norm's output γ sc(M) h is `Plx` when h is. -/
lemma plx_arg {a : ℕ} {h : (Fin (a + a) → ℝ) → ℝ} (hh : Plx h) (i : ℕ) :
    Plx fun v : Fin (a + a) → ℝ => γ * sc (eg (fun b : Fin a => v (Fin.castAdd a b)) i) * h v :=
  ((plx_const γ).mul ((plx_eg_left i).comp hsc)).mul hh

include ha hd hsc in
/-- The gradient w_l^t at the norm's output is `Plx` when the stream at (t, l) and at the earlier steps is. -/
lemma plx_wRow_of {a : ℕ} (t l : ℕ)
    (hv : Plx fun v : Fin (a + a) → ℝ => val act dact dl sc c ηu ηW ηv γ L T
      (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t l)
    (ihr : ∀ r < t, Plx fun v : Fin (a + a) → ℝ => val act dact dl sc c ηu ηW ηv γ L T
      (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) r l) :
    Plx fun v : Fin (a + a) → ℝ => wRow act dact dl sc c ηu ηW ηv γ L T
      (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t l := by
  unfold wRow
  exact ((plx_const c).mul ((plx_arg γ hsc hv _).comp hd)).mul ((plx_eg_right _).sub
    ((plx_const (ηW * c)).mul (plx_sum _ fun (r : Fin t) =>
      (plx_eg_left _).mul ((plx_arg γ hsc (ihr r r.isLt) _).comp ha))))

include ha hd hl hsc in
/-- Every slot of every step is `Plx` in (moments, G-var row). -/
theorem plx_val {a : ℕ} : ∀ t s, Plx fun v : Fin (a + a) → ℝ =>
    val act dact dl sc c ηu ηW ηv γ L T (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) t s := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ihT =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihS =>
  by_cases h0 : s = 0
  · subst h0
    simp only [val_X0]
    exact (plx_eg_right 0).sub ((plx_const ηu).mul (plx_sum _ fun (r : Fin t) => ihT r r.isLt _))
  by_cases h1 : s ≤ L
  · have hs1 : 1 ≤ s := by omega
    simp only [val_X _ hs1 h1]
    exact (ihS (s - 1) (by omega)).add ((plx_const c).mul ((plx_eg_right _).sub ((plx_const (ηW * c)).mul
      (plx_sum _ fun (r : Fin t) => (plx_eg_left _).mul (ihT r r.isLt _)))))
  by_cases h2 : s = L + 1
  · subst h2
    simp only [val_V]
    exact (plx_eg_right 1).sub ((plx_const ηv).mul (plx_sum _ fun (r : Fin t) =>
      ((plx_eg_left _).comp hl).mul (ihT r r.isLt _)))
  by_cases h3 : s = L + 2
  · subst h3
    simp only [val_DL]
    exact ((plx_eg_left _).comp hl).mul (ihS (L + 1) (by omega))
  · have hs3 : L + 3 ≤ s := by omega
    simp only [val_D _ hs3]
    have hw := plx_wRow_of c ηu ηW ηv γ L T ha hd hsc t (2 * L + 2 - s) (ihS (2 * L + 2 - s) (by omega))
      fun r hr => ihT r hr _
    exact (ihS (s - 1) (by omega)).add (((plx_const γ).mul ((plx_eg_left _).comp hsc)).mul
      (hw.sub (((ihS (2 * L + 2 - s) (by omega)).mul (plx_sq ((plx_eg_left _).comp hsc))).mul (plx_eg_left _))))

include ha hd hl hsc in
/-- The gradient at the norm's output is `Plx` at every step and block. -/
theorem plx_wRow {a : ℕ} (t l : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    wRow act dact dl sc c ηu ηW ηv γ L T (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) t l :=
  plx_wRow_of c ηu ηW ηv γ L T ha hd hsc t l (plx_val c ηu ηW ηv γ L T ha hd hl hsc t l)
    fun r _ => plx_val c ηu ηW ηv γ L T ha hd hl hsc r l

include ha hd hl hsc in
/-- The moment nonlinearity of the program is jointly pseudo-Lipschitz. -/
theorem jointPL_rPsi : JointPL (rPsi act dact dl sc c ηu ηW ηv γ L T) := by
  intro a
  apply Plx.pl
  unfold rPsi
  split
  · exact (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _).mul (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _)
  · rename_i t l r _
    by_cases hr : r < t
    · simp only [if_pos hr]
      exact ((plx_arg γ hsc (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _) _).comp ha).mul
        ((plx_arg γ hsc (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _) _).comp ha)
    · simp only [if_neg hr]
      exact plx_const 0
  · exact (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _).mul (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _)
  · rename_i t l r _
    by_cases hr : r < t
    · simp only [if_pos hr]
      exact (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _).mul (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _)
    · simp only [if_neg hr]
      exact plx_const 0
  · exact (plx_wRow c ηu ηW ηv γ L T ha hd hl hsc _ _).mul (plx_val c ηu ηW ηv γ L T ha hd hl hsc _ _)
  · exact plx_const 0

end PL

end TensorEngine.Programs.PreNorm
