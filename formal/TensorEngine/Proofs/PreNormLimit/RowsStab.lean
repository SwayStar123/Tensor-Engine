/- The pre-norm training program's inputs are mean-square stable at every moment vector and its moments have stable
   averages (`MsStab`, `AvgStab`): the hypotheses of the NETSOR⊤+ master theorem for stable nonlinearities
   (`netsorGenM_master_frozen`). By induction over (step, slot) of `val`; act, act' Lipschitz, act' bounded, ℓ' and the
   norm's scale function sc continuous. The norm enters through scalar coefficients that are continuous in the moment
   vector: γ sc(M(l,t)) (the branch argument) and sc(M)² τ (the radial term of the norm's backward). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.Prog
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs TensorEngine.Programs.GenX

section Stab

variable {act dact dl sc : ℝ → ℝ} {B : ℝ} (c ηu ηW ηv γ : ℝ) (L T : ℕ)
variable (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl) (hsc : Continuous sc)

include hsc in
/-- The norm's output γ sc(M) h is stable when h is (the coefficient γ sc(M) is continuous in the moments). -/
lemma msStab_arg {k : ℕ} {m0 : Fin k → ℝ} {h : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (s : MsStab h m0) (i : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => γ * sc (eg m i) * h m u) m0 :=
  msStab_smul (c := fun m : Fin k → ℝ => γ * sc (eg m i))
    (continuous_const.mul (hsc.comp (continuous_eg i))).continuousAt s

include ha hd hB hsc in
/-- The gradient w_l^t at the norm's output is stable when the stream at (t, l) and at the earlier steps is. -/
lemma msStab_wRow_of {k : ℕ} {m0 : Fin k → ℝ} (t l : ℕ)
    (hv : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l) m0)
    (ihr : ∀ r < t, MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) =>
      val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) r l) m0) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => wRow act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l) m0 := by
  have hA : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (iB L T l t) - ηW * c * ∑ r : Fin t,
      eg m (iQ L T l r t) * act (γ * sc (eg m (iM L T l r))
        * val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) r l)) m0 :=
    msStab_sub (msStab_eg _) (msStab_smulc (ηW * c) (msStab_finset_sum _ fun (r : Fin t) _ =>
      msStab_smul (c := fun m : Fin k → ℝ => eg m (iQ L T l r t)) (continuous_eg _).continuousAt
        (msStab_comp ha (msStab_arg γ hsc (ihr r r.isLt) _))))
  have hP := msStab_comp_bdd hd hB (msStab_arg γ hsc hv (iM L T l t)) hA
  refine msStab_congr (msStab_smulc c hP) fun m u => ?_
  unfold wRow
  ring

include ha hd hB hl hsc in
/-- Every slot of every step is mean-square stable. -/
theorem msStab_val {k : ℕ} (m0 : Fin k → ℝ) : ∀ t s,
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t s) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ihT =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihS =>
  by_cases h0 : s = 0
  · subst h0
    exact msStab_congr (msStab_sub (msStab_eg (k := k) 0) (msStab_smulc ηu (msStab_finset_sum _ fun (r : Fin t) _ =>
      ihT r r.isLt _))) fun m u => (val_X0 t).symm
  by_cases h1 : s ≤ L
  · have hs1 : 1 ≤ s := by omega
    have hA : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (iF L T (s - 1) t) - ηW * c * ∑ r : Fin t,
        eg m (iP L T (s - 1) r t) * val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) r (2 * L + 2 - s)) m0 :=
      msStab_sub (msStab_eg _) (msStab_smulc (ηW * c) (msStab_finset_sum _ fun (r : Fin t) _ =>
        msStab_smul (c := fun m : Fin k → ℝ => eg m (iP L T (s - 1) r t)) (continuous_eg _).continuousAt
          (ihT r r.isLt _)))
    exact msStab_congr (msStab_add (ihS (s - 1) (by omega)) (msStab_smulc c hA)) fun m u =>
      (val_X t hs1 h1).symm
  by_cases h2 : s = L + 1
  · subst h2
    exact msStab_congr (msStab_sub (msStab_eg (k := k) 1) (msStab_smulc ηv (msStab_finset_sum _ fun (r : Fin t) _ =>
      msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (iO L T r))) (hl.comp (continuous_eg _)).continuousAt
        (ihT r r.isLt _)))) fun m u => (val_V t).symm
  by_cases h3 : s = L + 2
  · subst h3
    exact msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (iO L T t)))
      (hl.comp (continuous_eg _)).continuousAt (ihS (L + 1) (by omega))) fun m u => (val_DL t).symm
  · have hs3 : L + 3 ≤ s := by omega
    have hw := msStab_wRow_of c ηu ηW ηv γ L T ha hd hB hsc t (2 * L + 2 - s) (ihS (2 * L + 2 - s) (by omega))
      fun r hr => ihT r hr _
    have hx : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => wRow act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t
        (2 * L + 2 - s) - (sc (eg m (iM L T (2 * L + 2 - s) t)) ^ 2 * eg m (iA L T (2 * L + 2 - s) t))
          * val act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t (2 * L + 2 - s)) m0 :=
      msStab_sub hw (msStab_smul (c := fun m : Fin k → ℝ => sc (eg m (iM L T (2 * L + 2 - s) t)) ^ 2
          * eg m (iA L T (2 * L + 2 - s) t))
        (((hsc.comp (continuous_eg _)).pow 2).mul (continuous_eg _)).continuousAt (ihS (2 * L + 2 - s) (by omega)))
    have hy := msStab_smul (c := fun m : Fin k → ℝ => γ * sc (eg m (iM L T (2 * L + 2 - s) t)))
      (continuous_const.mul (hsc.comp (continuous_eg _))).continuousAt hx
    exact msStab_congr (msStab_add (ihS (s - 1) (by omega)) hy) fun m u => by
      rw [val_D t hs3]
      ring

include ha hd hB hl hsc in
/-- The gradient at the norm's output is stable at every step and block. -/
theorem msStab_wRow {k : ℕ} (m0 : Fin k → ℝ) (t l : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => wRow act dact dl sc c ηu ηW ηv γ L T (eg u) (eg m) t l) m0 :=
  msStab_wRow_of c ηu ηW ηv γ L T ha hd hB hsc t l (msStab_val c ηu ηW ηv γ L T ha hd hB hl hsc m0 t l)
    fun r _ => msStab_val c ηu ηW ηv γ L T ha hd hB hl hsc m0 r l

include ha hd hB hl hsc in
/-- The branch inputs of the program (z at the forward uses, δ at the transposed uses, 1 otherwise) are stable. -/
theorem msStab_rPhi {k : ℕ} (m0 : Fin k → ℝ) :
    MsStab (rPhi act dact dl sc c ηu ηW ηv γ L T k) m0 := by
  unfold rPhi
  split
  · exact msStab_comp ha (msStab_arg γ hsc (msStab_val c ηu ηW ηv γ L T ha hd hB hl hsc m0 _ _) _)
  · exact msStab_val c ηu ηW ηv γ L T ha hd hB hl hsc m0 _ _
  · exact msStab_const 1

include ha hd hB hl hsc in
/-- The moments of the program (M, P, f, Q, τ) have stable averages. -/
theorem avgStab_rPsi {k : ℕ} (m0 : Fin k → ℝ) :
    AvgStab (rPsi act dact dl sc c ηu ηW ηv γ L T k) m0 := by
  have hv := msStab_val (act := act) (dact := dact) (dl := dl) (sc := sc) c ηu ηW ηv γ L T ha hd hB hl hsc m0
  unfold rPsi
  split
  · exact avgStab_mul (hv _ _) (hv _ _)
  · rename_i t l r _
    by_cases hr : r < t
    · simp only [if_pos hr]
      exact avgStab_mul (msStab_comp ha (msStab_arg γ hsc (hv _ _) _))
        (msStab_comp ha (msStab_arg γ hsc (hv _ _) _))
    · simp only [if_neg hr]
      exact avgStab_const_zero
  · exact avgStab_mul (hv _ _) (hv _ _)
  · rename_i t l r _
    by_cases hr : r < t
    · simp only [if_pos hr]
      exact avgStab_mul (hv _ _) (hv _ _)
    · simp only [if_neg hr]
      exact avgStab_const_zero
  · exact avgStab_mul (msStab_wRow c ηu ηW ηv γ L T ha hd hB hl hsc m0 _ _) (hv _ _)
  · exact avgStab_const_zero

end Stab

end TensorEngine.Programs.PreNorm
