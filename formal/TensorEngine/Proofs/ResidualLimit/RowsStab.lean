/- The training program's inputs are mean-square stable at every moment vector and its moments have stable averages
   (`MsStab`, `AvgStab`), and its moment nonlinearity is jointly pseudo-Lipschitz (`JointPL`): the hypotheses of the
   NETSOR⊤+ master theorem for stable nonlinearities (`netsorGenM_master_frozen`). By induction over (step, slot) of
   `val`; act, act' Lipschitz, act' bounded, ℓ' continuous (stability) / Lipschitz (joint regularity). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.ResidualLimit.Prog

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Programs.GenX

section Blocks

variable {a k : ℕ} {m0 : Fin a → ℝ}

lemma eg_lip' (j : ℕ) (u v : Fin k → ℝ) : |eg u j - eg v j| ≤ 1 * ‖u - v‖ := by
  unfold eg
  split_ifs with h
  · rw [one_mul, ← Pi.sub_apply, ← Real.norm_eq_abs]
    exact norm_le_pi_norm (u - v) ⟨j, h⟩
  · simp

lemma msStab_eg' (j : ℕ) : MsStab (fun (_ : Fin a → ℝ) (u : Fin k → ℝ) => eg u j) m0 :=
  msStab_lip (eg_lip' j)

lemma continuous_eg' (j : ℕ) : Continuous fun m : Fin a → ℝ => eg m j := by
  unfold eg
  by_cases h : j < a
  · simp only [dif_pos h]
    exact continuous_apply _
  · simp only [dif_neg h]
    exact continuous_const

lemma msStab_comp_bdd' {g : ℝ → ℝ} (hg : Lip g) {B : ℝ} (hB : ∀ x, |g x| ≤ B)
    {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : MsStab h m0) {h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (s2 : MsStab h2 m0) : MsStab (fun m u => g (h m u) * h2 m u) m0 :=
  msStab_mul_bdd (msStab_comp hg s) (fun _ _ => hB _) s2

end Blocks

section Stab

variable {act dact dl : ℝ → ℝ} {B : ℝ} (c ηu ηW ηv : ℝ) (L T : ℕ)
variable (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl)

include ha hd hB hl in
/-- Every slot of every step is mean-square stable. -/
theorem msStab_val {k : ℕ} (m0 : Fin k → ℝ) : ∀ t s,
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => val act dact dl c ηu ηW ηv L T (eg u) (eg m) t s) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ihT =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihS =>
  by_cases h0 : s = 0
  · subst h0
    exact msStab_congr (msStab_sub (msStab_eg' (k := k) 0) (msStab_smulc ηu (msStab_finset_sum _ fun (r : Fin t) _ =>
      ihT r r.isLt _))) fun m u => (val_X0 t).symm
  by_cases h1 : s ≤ L
  · have hs1 : 1 ≤ s := by omega
    have hA : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (iF L T (s - 1) t) - ηW * c * ∑ r : Fin t,
        eg m (iP L T (s - 1) r t) * val act dact dl c ηu ηW ηv L T (eg u) (eg m) r (2 * L + 2 - s)) m0 :=
      msStab_sub (msStab_eg' _) (msStab_smulc (ηW * c) (msStab_finset_sum _ fun (r : Fin t) _ =>
        msStab_smul (c := fun m : Fin k → ℝ => eg m (iP L T (s - 1) r t)) (continuous_eg' _).continuousAt
          (ihT r r.isLt _)))
    exact msStab_congr (msStab_add (ihS (s - 1) (by omega)) (msStab_smulc c hA)) fun m u =>
      (val_X t hs1 h1).symm
  by_cases h2 : s = L + 1
  · subst h2
    exact msStab_congr (msStab_sub (msStab_eg' (k := k) 1) (msStab_smulc ηv (msStab_finset_sum _ fun (r : Fin t) _ =>
      msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (iO L T r))) (hl.comp (continuous_eg' _)).continuousAt
        (ihT r r.isLt _)))) fun m u => (val_V t).symm
  by_cases h3 : s = L + 2
  · subst h3
    exact msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (iO L T t)))
      (hl.comp (continuous_eg' _)).continuousAt (ihS (L + 1) (by omega))) fun m u => (val_DL t).symm
  · have hs3 : L + 3 ≤ s := by omega
    have hA : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (iB L T (2 * L + 2 - s) t)
        - ηW * c * ∑ r : Fin t, eg m (iQ L T (2 * L + 2 - s) r t)
          * act (val act dact dl c ηu ηW ηv L T (eg u) (eg m) r (2 * L + 2 - s))) m0 :=
      msStab_sub (msStab_eg' _) (msStab_smulc (ηW * c) (msStab_finset_sum _ fun (r : Fin t) _ =>
        msStab_smul (c := fun m : Fin k → ℝ => eg m (iQ L T (2 * L + 2 - s) r t)) (continuous_eg' _).continuousAt
          (msStab_comp ha (ihT r r.isLt _))))
    have hP := msStab_comp_bdd' hd hB (ihS (2 * L + 2 - s) (by omega)) hA
    exact msStab_congr (msStab_add (ihS (s - 1) (by omega)) (msStab_smulc c hP)) fun m u => by
      rw [val_D t hs3]; ring

include ha hd hB hl in
theorem msStab_rPhi {k : ℕ} (m0 : Fin k → ℝ) :
    MsStab (rPhi act dact dl c ηu ηW ηv L T k) m0 := by
  unfold rPhi
  split
  · exact msStab_comp ha (msStab_val c ηu ηW ηv L T ha hd hB hl m0 _ _)
  · exact msStab_val c ηu ηW ηv L T ha hd hB hl m0 _ _
  · exact msStab_const 1

include ha hd hB hl in
theorem avgStab_rPsi {k : ℕ} (m0 : Fin k → ℝ) :
    AvgStab (rPsi act dact dl c ηu ηW ηv L T k) m0 := by
  unfold rPsi
  split
  · rename_i t l r _
    by_cases hr : r < t
    · simp only [if_pos hr]
      exact avgStab_mul (msStab_comp ha (msStab_val c ηu ηW ηv L T ha hd hB hl m0 _ _))
        (msStab_comp ha (msStab_val c ηu ηW ηv L T ha hd hB hl m0 _ _))
    · simp only [if_neg hr]
      exact avgStab_const_zero
  · exact avgStab_mul (msStab_val c ηu ηW ηv L T ha hd hB hl m0 _ _) (msStab_val c ηu ηW ηv L T ha hd hB hl m0 _ _)
  · rename_i t l r _
    by_cases hr : r < t
    · simp only [if_pos hr]
      exact avgStab_mul (msStab_val c ηu ηW ηv L T ha hd hB hl m0 _ _)
        (msStab_val c ηu ηW ηv L T ha hd hB hl m0 _ _)
    · simp only [if_neg hr]
      exact avgStab_const_zero
  · exact avgStab_const_zero

end Stab

end TensorEngine.Programs.ResNet
