/- The round-2 MLP training programs (one μP SGD step, `mlpPhi` / `mlpPsi`; T steps, `tPhi` / `tPsi`) have mean-square
   stable inputs and stable moment averages at EVERY moment vector, when act is Lipschitz, act' is bounded and
   Lipschitz, and ℓ' is continuous (`msStab_mlpPhi`, `avgStab_mlpPsi`, `msStab_tPhi`, `avgStab_tPsi`). So their
   master theorem holds with no nondegeneracy or rank hypothesis (`mlp_step_limit_free`, `mlpT_limit_free`), for
   test functions of degree 1 and every moment (the outputs along training). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

/-! ### Building blocks -/

section Blocks

variable {a k : ℕ} {m0 : Fin a → ℝ}

lemma eg_lip (j : ℕ) (u v : Fin k → ℝ) : |eg u j - eg v j| ≤ 1 * ‖u - v‖ := by
  unfold eg
  split_ifs with h
  · rw [one_mul, ← Pi.sub_apply, ← Real.norm_eq_abs]
    exact norm_le_pi_norm (u - v) ⟨j, h⟩
  · simp

lemma msStab_eg (j : ℕ) : MsStab (fun (_ : Fin a → ℝ) (u : Fin k → ℝ) => eg u j) m0 :=
  msStab_lip (eg_lip j)

lemma continuous_eg (j : ℕ) : Continuous fun m : Fin a → ℝ => eg m j := by
  unfold eg
  by_cases h : j < a
  · simp only [dif_pos h]
    exact continuous_apply _
  · simp only [dif_neg h]
    exact continuous_const

lemma msStab_comp_bdd {g : ℝ → ℝ} (hg : Lip g) {B : ℝ} (hB : ∀ x, |g x| ≤ B)
    {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : MsStab h m0) {h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (s2 : MsStab h2 m0) : MsStab (fun m u => g (h m u) * h2 m u) m0 :=
  msStab_mul_bdd (msStab_comp hg s) (fun _ _ => hB _) s2

end Blocks

variable {act dact dl : ℝ → ℝ} {B : ℝ}
variable (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl)

/-! ### One SGD step -/

section OneStep

variable (ρ s η : ℝ)

include ha hd hB hl in
theorem msStab_mlpPhi {k : ℕ} (m0 : Fin k → ℝ) : MsStab (mlpPhi act dact dl ρ s η k) m0 := by
  by_cases h3 : k = 3
  · refine msStab_congr (msStab_comp ha (msStab_eg (k := k) 0)) fun m u => ?_
    simp only [mlpPhi, if_pos h3]
  by_cases h5 : k = 5
  · have hs : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dl (eg m 4) * (dact (eg u 3) * eg u 2)) m0 :=
      msStab_smul (c := fun m : Fin k → ℝ => dl (eg m 4)) (hl.comp (continuous_eg 4)).continuousAt
      (msStab_comp_bdd hd hB (msStab_eg (k := k) (m0 := m0) 3) (msStab_eg (k := k) 2))
    refine msStab_congr hs fun m u => ?_
    simp only [mlpPhi, if_neg h3, if_pos h5]
    ring
  by_cases h6 : k = 6
  · have hin : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => hbarNew dact ρ s η (eg u 0) (eg u 1) (eg u 5)) m0 := by
      refine msStab_congr (msStab_sub (msStab_add (msStab_smulc ρ (msStab_eg (k := k) 0)) (msStab_smulc s (msStab_eg (k := k) 1)))
        (msStab_smulc (η * ρ) (msStab_comp_bdd hd hB (msStab_eg (k := k) 0) (msStab_eg (k := k) 5)))) fun m u => ?_
      simp only [hbarNew]
      ring
    refine msStab_congr (msStab_comp ha hin) fun m u => ?_
    simp only [mlpPhi, if_neg h3, if_neg h5, if_pos h6]
  · refine msStab_congr (msStab_const 1) fun m u => ?_
    simp only [mlpPhi, if_neg h3, if_neg h5, if_neg h6]

include ha hd hB hl in
theorem avgStab_mlpPsi {k : ℕ} (m0 : Fin k → ℝ) : AvgStab (mlpPsi act dact dl ρ s η k) m0 := by
  have d2 : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dl (eg m 4) * eg u 2 * dact (eg u 3)) m0 :=
    msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (eg m 4)) (hl.comp (continuous_eg 4)).continuousAt
      (msStab_comp_bdd hd hB (msStab_eg (k := k) (m0 := m0) 3) (msStab_eg (k := k) 2))) fun m u => by ring
  by_cases h4 : k = 4
  · refine avgStab_congr (avgStab_mul (msStab_eg (k := k) 2) (msStab_comp ha (msStab_eg (k := k) 3))) fun m u => ?_
    simp only [mlpPsi, if_pos h4]
  by_cases h5 : k = 5
  · refine avgStab_congr (avgStab_mul d2 d2) fun m u => ?_
    simp only [mlpPsi, if_neg h4, if_pos h5]
  by_cases h6 : k = 6
  · have hin : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => hbarNew dact ρ s η (eg u 0) (eg u 1) (eg u 5)) m0 := by
      refine msStab_congr (msStab_sub (msStab_add (msStab_smulc ρ (msStab_eg (k := k) 0)) (msStab_smulc s (msStab_eg (k := k) 1)))
        (msStab_smulc (η * ρ) (msStab_comp_bdd hd hB (msStab_eg (k := k) 0) (msStab_eg (k := k) 5)))) fun m u => ?_
      simp only [hbarNew]
      ring
    refine avgStab_congr (avgStab_mul (msStab_comp ha (msStab_eg (k := k) 0)) (msStab_comp ha hin)) fun m u => ?_
    simp only [mlpPsi, if_neg h4, if_neg h5, if_pos h6]
  by_cases h7 : k = 7
  · have hF : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u 2 - η * dl (eg m 4) * act (eg u 3)) m0 :=
      msStab_congr (msStab_sub (msStab_eg (k := k) 2) (msStab_smul (c := fun m : Fin k → ℝ => η * dl (eg m 4))
        (continuous_const.mul (hl.comp (continuous_eg 4))).continuousAt (msStab_comp ha (msStab_eg (k := k) 3))))
        fun m u => by ring
    have hH : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) =>
        act (eg u 6 - η * eg m 6 * dl (eg m 4) * eg u 2 * dact (eg u 3))) m0 := by
      refine msStab_comp ha (msStab_congr (msStab_sub (msStab_eg (k := k) 6)
        (msStab_smul (c := fun m : Fin k → ℝ => η * eg m 6 * dl (eg m 4))
          ((continuous_const.mul (continuous_eg 6)).mul (hl.comp (continuous_eg 4))).continuousAt
          (msStab_comp_bdd hd hB (msStab_eg (k := k) 3) (msStab_eg (k := k) 2)))) fun m u => by ring)
    refine avgStab_congr (avgStab_mul hF hH) fun m u => ?_
    simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_pos h7]
  · refine avgStab_congr avgStab_const_zero fun m u => ?_
    simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_neg h7]

end OneStep

/-! ### T SGD steps -/

section TSteps

variable (η : ℝ) (T : ℕ)

include ha hd hB in
lemma msStab_h1F {k : ℕ} (m0 : Fin k → ℝ) : ∀ t,
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h1F act dact η T (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => exact msStab_congr (msStab_eg (k := k) 0) fun m u => by conv_rhs => rw [h1F]
  | succ t =>
      have hA : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (bIdx T t)
          - η * ∑ r : Fin t, eg m (qIdx T r t) * act (h1F act dact η T (eg u) (eg m) r)) m0 :=
        msStab_sub (msStab_eg (k := k) _) (msStab_smulc η (msStab_finset_sum _ fun r _ =>
          msStab_smul (c := fun m : Fin k → ℝ => eg m (qIdx T r t)) (continuous_eg _).continuousAt
            (msStab_comp ha (ih r (r.isLt.trans (Nat.lt_succ_self t))))))
      have hP := msStab_comp_bdd hd hB (ih t (Nat.lt_succ_self t)) hA
      refine msStab_congr (msStab_sub (ih t (Nat.lt_succ_self t)) (msStab_smulc η hP)) fun m u => ?_
      conv_rhs => rw [h1F]
      ring

include ha hd hB hl in
lemma msStab_h2F {k : ℕ} (m0 : Fin k → ℝ) : ∀ t,
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h2F act dact dl η T (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hterm : ∀ r : Fin t, MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg m (pIdx T r t)
      * (dl (eg m (outIdx T r)) * (eg u 1 - η * ∑ s : Fin r, dl (eg m (outIdx T s))
          * act (h2F act dact dl η T (eg u) (eg m) s)) * dact (h2F act dact dl η T (eg u) (eg m) r))) m0 := by
    intro r
    have hv : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u 1 - η * ∑ s : Fin r, dl (eg m (outIdx T s))
        * act (h2F act dact dl η T (eg u) (eg m) s)) m0 :=
      msStab_sub (msStab_eg (k := k) 1) (msStab_smulc η (msStab_finset_sum _ fun s _ =>
        msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (outIdx T s))) (hl.comp (continuous_eg _)).continuousAt
          (msStab_comp ha (ih s (s.isLt.trans r.isLt)))))
    refine msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => eg m (pIdx T r t) * dl (eg m (outIdx T r)))
      ((continuous_eg _).mul (hl.comp (continuous_eg _))).continuousAt
      (msStab_comp_bdd hd hB (ih r r.isLt) hv)) fun m u => by ring
  have hsum : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (fIdx T t) - η * ∑ r : Fin t, eg m (pIdx T r t)
      * (dl (eg m (outIdx T r)) * (eg u 1 - η * ∑ s : Fin r, dl (eg m (outIdx T s))
          * act (h2F act dact dl η T (eg u) (eg m) s)) * dact (h2F act dact dl η T (eg u) (eg m) r))) m0 :=
    msStab_sub (msStab_eg (k := k) _) (msStab_smulc η (msStab_finset_sum univ fun r _ => hterm r))
  refine msStab_congr hsum fun m u => ?_
  conv_rhs => rw [h2F]

include ha hd hB hl in
lemma msStab_vF {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => vF act dact dl η T (eg u) (eg m) t) m0 :=
  msStab_congr (msStab_sub (msStab_eg (k := k) 1) (msStab_smulc η (msStab_finset_sum univ fun (s : Fin t) _ =>
    msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (outIdx T s))) (hl.comp (continuous_eg _)).continuousAt
      (msStab_comp ha (msStab_h2F ha hd hB hl η T m0 s))))) fun m u => by conv_rhs => rw [vF]

include ha hd hB hl in
lemma msStab_d2F {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => d2F act dact dl η T (eg u) (eg m) t) m0 :=
  msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (outIdx T t))) (hl.comp (continuous_eg _)).continuousAt
    (msStab_comp_bdd hd hB (msStab_h2F ha hd hB hl η T m0 t) (msStab_vF ha hd hB hl η T m0 t)))
    fun m u => by conv_rhs => rw [d2F]
                  ring

include ha hd hB hl in
theorem msStab_tPhi {k : ℕ} (m0 : Fin k → ℝ) : MsStab (tPhi act dact dl η T k) m0 := by
  by_cases h1 : 2 ≤ k ∧ posOf T k = T
  · exact msStab_congr (msStab_comp ha (msStab_h1F ha hd hB η T m0 (stepOf T k))) fun m u => by
      simp only [tPhi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T
  · exact msStab_congr (msStab_d2F ha hd hB hl η T m0 (stepOf T k)) fun m u => by
      simp only [tPhi, if_neg h1, if_pos h2]
  · exact msStab_congr (msStab_const 1) fun m u => by simp only [tPhi, if_neg h1, if_neg h2]

include ha hd hB hl in
theorem avgStab_tPsi {k : ℕ} (m0 : Fin k → ℝ) : AvgStab (tPsi act dact dl η T k) m0 := by
  by_cases h1 : 2 ≤ k ∧ posOf T k < T ∧ posOf T k < stepOf T k
  · exact avgStab_congr (avgStab_mul (msStab_comp ha (msStab_h1F ha hd hB η T m0 (posOf T k)))
      (msStab_comp ha (msStab_h1F ha hd hB η T m0 (stepOf T k)))) fun m u => by simp only [tPsi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = T + 1
  · exact avgStab_congr (avgStab_mul (msStab_vF ha hd hB hl η T m0 (stepOf T k))
      (msStab_comp ha (msStab_h2F ha hd hB hl η T m0 (stepOf T k)))) fun m u => by
        simp only [tPsi, if_neg h1, if_pos h2]
  by_cases h3 : 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) < stepOf T k
  · exact avgStab_congr (avgStab_mul (msStab_d2F ha hd hB hl η T m0 (posOf T k - (T + 2)))
      (msStab_d2F ha hd hB hl η T m0 (stepOf T k)))
      fun m u => by simp only [tPsi, if_neg h1, if_neg h2, if_pos h3]
  · exact avgStab_congr avgStab_const_zero fun m u => by simp only [tPsi, if_neg h1, if_neg h2, if_neg h3]

end TSteps

end TensorEngine.Programs.GenX
