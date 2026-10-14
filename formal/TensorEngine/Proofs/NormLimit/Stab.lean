/- The normalised MLP program's inputs are mean-square stable and its moment averages stable at every moment vector
   (`msStab_phiN`, `avgStab_psiN`), when act is Lipschitz, act' is bounded and Lipschitz, ℓ' and the norm's scale s are
   continuous (s Lipschitz). The norm adds the moment-dependent coefficients s(μ_t) (continuous in the moment μ_t) and
   τ_t s(μ_t)³ to the inputs; products with a bounded stable factor act'(h1_t) are as in the plain MLP. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLimit.Defs
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Stab

variable {act dact dl : ℝ → ℝ} {s : ℝ → ℝ} {η γ : ℝ} {T : ℕ} {B : ℝ}
variable (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl) (hs : Continuous s)

include ha hs in
lemma msStab_x1N_of {k : ℕ} {m0 : Fin k → ℝ} {r : ℕ}
    (hr : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h1N act dact s η γ T (eg u) (eg m) r) m0) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => x1N act dact s η γ T (eg u) (eg m) r) m0 := by
  refine msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => s (eg m (muI T r)))
    (hs.comp (continuous_eg _)).continuousAt (msStab_smulc γ (msStab_comp ha hr))) fun m u => ?_
  unfold x1N
  ring

include ha hs in
lemma msStab_dxN_of {k : ℕ} {m0 : Fin k → ℝ} {t : ℕ}
    (ih : ∀ r < t, MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h1N act dact s η γ T (eg u) (eg m) r) m0) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dxN act dact s η γ T (eg u) (eg m) t) m0 := by
  unfold dxN
  exact msStab_sub (msStab_eg (k := k) _) (msStab_smulc η (msStab_finset_sum univ fun (r : Fin t) _ =>
    msStab_smul (c := fun m : Fin k → ℝ => eg m (qI T r t)) (continuous_eg _).continuousAt
      (msStab_x1N_of ha hs (ih r r.isLt))))

include ha hs in
lemma msStab_dAN_of {k : ℕ} {m0 : Fin k → ℝ} {t : ℕ}
    (ih : ∀ r ≤ t, MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h1N act dact s η γ T (eg u) (eg m) r) m0) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dAN act dact s η γ T (eg u) (eg m) t) m0 := by
  have h1 : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => (γ * s (eg m (muI T t))) *
      dxN act dact s η γ T (eg u) (eg m) t) m0 :=
    msStab_smul (c := fun m : Fin k → ℝ => γ * s (eg m (muI T t)))
      (continuous_const.mul (hs.comp (continuous_eg _))).continuousAt
      (msStab_dxN_of ha hs fun r hr => ih r hr.le)
  have h2 : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => (eg m (tauI T t) * s (eg m (muI T t)) ^ 3) *
      act (h1N act dact s η γ T (eg u) (eg m) t)) m0 :=
    msStab_smul (c := fun m : Fin k → ℝ => eg m (tauI T t) * s (eg m (muI T t)) ^ 3)
      ((continuous_eg _).mul ((hs.comp (continuous_eg _)).pow 3)).continuousAt (msStab_comp ha (ih t le_rfl))
  refine msStab_congr (msStab_sub h1 h2) fun m u => ?_
  unfold dAN
  ring

include ha hd hB hs in
lemma msStab_h1N {k : ℕ} (m0 : Fin k → ℝ) : ∀ t,
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h1N act dact s η γ T (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => exact msStab_congr (msStab_eg (k := k) 0) fun m u => by conv_rhs => rw [h1N]
  | succ t =>
      have hA := msStab_dAN_of (t := t) ha hs (fun r hr => ih r (Nat.lt_succ_of_le hr))
      have hP := msStab_comp_bdd hd hB (ih t (Nat.lt_succ_self t)) hA
      refine msStab_congr (msStab_sub (ih t (Nat.lt_succ_self t)) (msStab_smulc η hP)) fun m u => ?_
      rw [h1N_succ]
      ring

include ha hd hB hs in
lemma msStab_x1N {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => x1N act dact s η γ T (eg u) (eg m) t) m0 :=
  msStab_x1N_of ha hs (msStab_h1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 t)

include ha hd hB hs in
lemma msStab_dxN {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dxN act dact s η γ T (eg u) (eg m) t) m0 :=
  msStab_dxN_of ha hs fun r _ => msStab_h1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 r

include ha hd hB hs in
lemma msStab_dAN {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dAN act dact s η γ T (eg u) (eg m) t) m0 :=
  msStab_dAN_of ha hs fun r _ => msStab_h1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 r

/-! ### The second layer, the readout and the backward signal at h2 (as in the plain MLP) -/

include ha hd hB hl in
lemma msStab_h2N {k : ℕ} (m0 : Fin k → ℝ) : ∀ t,
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h2N act dact dl η T (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hterm : ∀ r : Fin t, MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg m (pI T r t)
      * (dl (eg m (oI T r)) * (eg u 1 - η * ∑ s : Fin r, dl (eg m (oI T s))
          * act (h2N act dact dl η T (eg u) (eg m) s)) * dact (h2N act dact dl η T (eg u) (eg m) r))) m0 := by
    intro r
    have hv : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u 1 - η * ∑ s : Fin r, dl (eg m (oI T s))
        * act (h2N act dact dl η T (eg u) (eg m) s)) m0 :=
      msStab_sub (msStab_eg (k := k) 1) (msStab_smulc η (msStab_finset_sum _ fun s _ =>
        msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (oI T s))) (hl.comp (continuous_eg _)).continuousAt
          (msStab_comp ha (ih s (s.isLt.trans r.isLt)))))
    refine msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => eg m (pI T r t) * dl (eg m (oI T r)))
      ((continuous_eg _).mul (hl.comp (continuous_eg _))).continuousAt
      (msStab_comp_bdd hd hB (ih r r.isLt) hv)) fun m u => by ring
  have hsum : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (fI T t) - η * ∑ r : Fin t, eg m (pI T r t)
      * (dl (eg m (oI T r)) * (eg u 1 - η * ∑ s : Fin r, dl (eg m (oI T s))
          * act (h2N act dact dl η T (eg u) (eg m) s)) * dact (h2N act dact dl η T (eg u) (eg m) r))) m0 :=
    msStab_sub (msStab_eg (k := k) _) (msStab_smulc η (msStab_finset_sum univ fun r _ => hterm r))
  refine msStab_congr hsum fun m u => ?_
  conv_rhs => rw [h2N]

include ha hd hB hl in
lemma msStab_vN {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => vN act dact dl η T (eg u) (eg m) t) m0 :=
  msStab_congr (msStab_sub (msStab_eg (k := k) 1) (msStab_smulc η (msStab_finset_sum univ fun (s : Fin t) _ =>
    msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (oI T s))) (hl.comp (continuous_eg _)).continuousAt
      (msStab_comp ha (msStab_h2N (η := η) (T := T) ha hd hB hl m0 s))))) fun m u => by conv_rhs => rw [vN]

include ha hd hB hl in
lemma msStab_d2N {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => d2N act dact dl η T (eg u) (eg m) t) m0 :=
  msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (oI T t))) (hl.comp (continuous_eg _)).continuousAt
    (msStab_comp_bdd hd hB (msStab_h2N (η := η) (T := T) ha hd hB hl m0 t) (msStab_vN (η := η) (T := T) ha hd hB hl m0 t)))
    fun m u => by conv_rhs => rw [d2N]
                  ring

/-! ### The program -/

include ha hd hB hl hs in
theorem msStab_phiN {k : ℕ} (m0 : Fin k → ℝ) : MsStab (phiN act dact dl s η γ T k) m0 := by
  by_cases h1 : 2 ≤ k ∧ poN T k = T + 1
  · exact msStab_congr (msStab_x1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k)) fun m u => by simp only [phiN, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ poN T k = 2 * T + 3
  · exact msStab_congr (msStab_d2N (η := η) (T := T) ha hd hB hl m0 (stN T k)) fun m u => by
      simp only [phiN, if_neg h1, if_pos h2]
  · exact msStab_congr (msStab_const 1) fun m u => by simp only [phiN, if_neg h1, if_neg h2]

include ha hd hB hl hs in
theorem avgStab_psiN {k : ℕ} (m0 : Fin k → ℝ) : AvgStab (psiN act dact dl s η γ T k) m0 := by
  by_cases h0 : 2 ≤ k ∧ poN T k = 0
  · exact avgStab_congr (avgStab_mul (msStab_comp ha (msStab_h1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k)))
      (msStab_comp ha (msStab_h1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k)))) fun m u => by simp only [psiN, if_pos h0]
  by_cases h1 : 2 ≤ k ∧ 1 ≤ poN T k ∧ poN T k ≤ T ∧ poN T k - 1 < stN T k
  · exact avgStab_congr (avgStab_mul (msStab_x1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 (poN T k - 1))
      (msStab_x1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k))) fun m u => by simp only [psiN, if_neg h0, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ poN T k = T + 2
  · exact avgStab_congr (avgStab_mul (msStab_vN (η := η) (T := T) ha hd hB hl m0 (stN T k))
      (msStab_comp ha (msStab_h2N (η := η) (T := T) ha hd hB hl m0 (stN T k)))) fun m u => by
        simp only [psiN, if_neg h0, if_neg h1, if_pos h2]
  by_cases h3 : 2 ≤ k ∧ T + 3 ≤ poN T k ∧ poN T k ≤ 2 * T + 2 ∧ poN T k - (T + 3) < stN T k
  · exact avgStab_congr (avgStab_mul (msStab_d2N (η := η) (T := T) ha hd hB hl m0 (poN T k - (T + 3)))
      (msStab_d2N (η := η) (T := T) ha hd hB hl m0 (stN T k))) fun m u => by
        simp only [psiN, if_neg h0, if_neg h1, if_neg h2, if_pos h3]
  by_cases h4 : 2 ≤ k ∧ poN T k = 2 * T + 4
  · exact avgStab_congr (avgStab_mul (msStab_smulc γ (msStab_dxN (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k)))
      (msStab_comp ha (msStab_h1N (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k)))) fun m u => by
        simp only [psiN, if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_pos h4]
  by_cases h5 : 2 ≤ k ∧ poN T k = 2 * T + 5
  · exact avgStab_congr (avgStab_mul (msStab_smulc γ (msStab_dxN (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k)))
      (msStab_smulc γ (msStab_dxN (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k)))) fun m u => by
        simp only [psiN, if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_pos h5]
  by_cases h6 : 2 ≤ k ∧ poN T k = 2 * T + 6
  · exact avgStab_congr (avgStab_mul (msStab_dAN (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k))
      (msStab_dAN (η := η) (γ := γ) (T := T) ha hd hB hs m0 (stN T k))) fun m u => by
        simp only [psiN, if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_neg h5, if_pos h6]
  · exact avgStab_congr avgStab_const_zero fun m u => by
      simp only [psiN, if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_neg h5, if_neg h6]

end Stab

end TensorEngine.Programs.NormNet
