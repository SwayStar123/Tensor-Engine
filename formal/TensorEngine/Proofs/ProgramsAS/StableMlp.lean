/- The nonlinearities of the MLP training programs are Lipschitz-stable (`StableLipAt`) at EVERY moment vector, when act,
   act' and ℓ' are Lipschitz and act' is bounded: one μP SGD step (`stableLipAt_mlpPhi`, `stableLipAt_mlpPsi`) and T
   steps (`stableLipAt_tPhi`, `stableLipAt_tPsi`). The inputs are degree 0 and the moments degree 1. -/
import TensorEngine.Proofs.Programs.General.X.MlpTDefs
import TensorEngine.Proofs.ProgramsAS.StableCalc

noncomputable section

namespace TensorEngine.ProgramsAS

open TensorEngine.Programs (eg)
open TensorEngine.Programs.GenX (Lip mlpPhi mlpPsi hbarNew h1F h2F vF d2F tPhi tPsi stepOf posOf bIdx qIdx pIdx
  outIdx fIdx h1F_zero h1F_succ h2F_unroll vF_eq d2F_eq filterPhi filterPsi)

variable {act dact dl : ℝ → ℝ} {B : ℝ}
variable (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)

/-! ### One SGD step -/

section OneStep

variable (ρ s η : ℝ) {k : ℕ} (m0 : Fin k → ℝ)

include hd hB in
/-- The first-layer pre-activation on ξ̄ after the step. -/
lemma stableLipAt_hbarNew : StableLipAt 0
    (fun (_ : Fin k → ℝ) (u : Fin k → ℝ) => hbarNew dact ρ s η (eg u 0) (eg u 1) (eg u 5)) m0 := by
  refine stableLipAt_congr (stableLipAt_sub (stableLipAt_add (stableLipAt_const_mul ρ (stableLipAt_egn 0))
    (stableLipAt_const_mul s (stableLipAt_egn 1)))
    (stableLipAt_const_mul (η * ρ) (stableLipAt_comp_bdd_mul hd hB (stableLipAt_egn 0) (stableLipAt_egn 5))))
    fun m u => ?_
  simp only [hbarNew]
  ring

include hd hB hl in
/-- δh2 = ℓ'(m4) v act'(h2). -/
lemma stableLipAt_delta : StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dl (eg m 4) * eg u 2 * dact (eg u 3)) m0 :=
  stableLipAt_congr (stableLipAt_coef_mul (momLipAt_lip_eg hl 4)
    (stableLipAt_comp_bdd_mul hd hB (stableLipAt_egn 3) (stableLipAt_egn 2))) fun m u => by ring

include ha hd hB hl in
theorem stableLipAt_mlpPhi (k : ℕ) (m0 : Fin k → ℝ) : StableLipAt 0 (mlpPhi act dact dl ρ s η k) m0 := by
  by_cases h3 : k = 3
  · exact stableLipAt_congr (stableLipAt_comp_lip ha (stableLipAt_egn 0)) fun m u => by simp only [mlpPhi, if_pos h3]
  by_cases h5 : k = 5
  · exact stableLipAt_congr (stableLipAt_delta hd hB hl m0) fun m u => by simp only [mlpPhi, if_neg h3, if_pos h5]
  by_cases h6 : k = 6
  · exact stableLipAt_congr (stableLipAt_comp_lip ha (stableLipAt_hbarNew hd hB ρ s η m0)) fun m u => by
      simp only [mlpPhi, if_neg h3, if_neg h5, if_pos h6]
  · exact stableLipAt_congr (stableLipAt_const 1) fun m u => by
      simp only [mlpPhi, if_neg h3, if_neg h5, if_neg h6]

include ha hd hB hl in
theorem stableLipAt_mlpPsi (k : ℕ) (m0 : Fin k → ℝ) : StableLipAt 1 (mlpPsi act dact dl ρ s η k) m0 := by
  by_cases h4 : k = 4
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_egn 2) (stableLipAt_comp_lip ha (stableLipAt_egn 3)))
      fun m u => by simp only [mlpPsi, if_pos h4]
  by_cases h5 : k = 5
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_delta hd hB hl m0) (stableLipAt_delta hd hB hl m0))
      fun m u => by simp only [mlpPsi, if_neg h4, if_pos h5]
  by_cases h6 : k = 6
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_comp_lip ha (stableLipAt_egn 0))
      (stableLipAt_comp_lip ha (stableLipAt_hbarNew hd hB ρ s η m0))) fun m u => by
        simp only [mlpPsi, if_neg h4, if_neg h5, if_pos h6]
  by_cases h7 : k = 7
  · have hF : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u 2 - η * dl (eg m 4) * act (eg u 3)) m0 :=
      stableLipAt_congr (stableLipAt_sub (stableLipAt_egn 2) (stableLipAt_coef_mul
        (momLipAt_const_mul η (momLipAt_lip_eg hl 4)) (stableLipAt_comp_lip ha (stableLipAt_egn 3))))
        fun m u => by ring
    have hH : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) =>
        act (eg u 6 - η * eg m 6 * dl (eg m 4) * eg u 2 * dact (eg u 3))) m0 :=
      stableLipAt_comp_lip ha (stableLipAt_congr (stableLipAt_sub (stableLipAt_egn 6) (stableLipAt_coef_mul
        (momLipAt_mul (momLipAt_const_mul η (momLipAt_eg 6)) (momLipAt_lip_eg hl 4))
        (stableLipAt_comp_bdd_mul hd hB (stableLipAt_egn 3) (stableLipAt_egn 2)))) fun m u => by ring)
    exact stableLipAt_congr (stableLipAt_mul₀ hF hH) fun m u => by
      simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_pos h7]
  · exact stableLipAt_congr (stableLipAt_const 0) fun m u => by
      simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_neg h7]

end OneStep

/-! ### T SGD steps -/

section TSteps

variable (η : ℝ) (T : ℕ) {k : ℕ} (m0 : Fin k → ℝ)

include ha hd hB in
lemma stableLipAt_h1F : ∀ t, StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h1F act dact η T (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => exact stableLipAt_congr (stableLipAt_egn 0) fun m u => by conv_rhs => rw [h1F_zero]
  | succ t =>
      have hA : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (bIdx T t)
          - η * ∑ r : Fin t, eg m (qIdx T r t) * act (h1F act dact η T (eg u) (eg m) r)) m0 :=
        stableLipAt_sub (stableLipAt_egn _) (stableLipAt_const_mul η (stableLipAt_finset_sum _ fun r _ =>
          stableLipAt_coef_mul (momLipAt_eg _) (stableLipAt_comp_lip ha (ih r (r.isLt.trans (Nat.lt_succ_self t))))))
      have hP := stableLipAt_comp_bdd_mul hd hB (ih t (Nat.lt_succ_self t)) hA
      refine stableLipAt_congr (stableLipAt_sub (ih t (Nat.lt_succ_self t)) (stableLipAt_const_mul η hP))
        fun m u => ?_
      conv_rhs => rw [h1F_succ]
      ring

include ha hd hB hl in
lemma stableLipAt_h2F : ∀ t, StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h2F act dact dl η T (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hterm : ∀ r : Fin t, StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg m (pIdx T r t)
      * (dl (eg m (outIdx T r)) * (eg u 1 - η * ∑ s : Fin r, dl (eg m (outIdx T s))
          * act (h2F act dact dl η T (eg u) (eg m) s)) * dact (h2F act dact dl η T (eg u) (eg m) r))) m0 := by
    intro r
    have hv : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u 1 - η * ∑ s : Fin r,
        dl (eg m (outIdx T s)) * act (h2F act dact dl η T (eg u) (eg m) s)) m0 :=
      stableLipAt_sub (stableLipAt_egn 1) (stableLipAt_const_mul η (stableLipAt_finset_sum _ fun s _ =>
        stableLipAt_coef_mul (momLipAt_lip_eg hl _) (stableLipAt_comp_lip ha (ih s (s.isLt.trans r.isLt)))))
    refine stableLipAt_congr (stableLipAt_coef_mul (momLipAt_mul (momLipAt_eg _) (momLipAt_lip_eg hl _))
      (stableLipAt_comp_bdd_mul hd hB (ih r r.isLt) hv)) fun m u => by ring
  have hsum : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (fIdx T t) - η * ∑ r : Fin t,
      eg m (pIdx T r t) * (dl (eg m (outIdx T r)) * (eg u 1 - η * ∑ s : Fin r, dl (eg m (outIdx T s))
          * act (h2F act dact dl η T (eg u) (eg m) s)) * dact (h2F act dact dl η T (eg u) (eg m) r))) m0 :=
    stableLipAt_sub (stableLipAt_egn _) (stableLipAt_const_mul η (stableLipAt_finset_sum Finset.univ fun r _ => hterm r))
  refine stableLipAt_congr hsum fun m u => ?_
  conv_rhs => rw [h2F_unroll]

include ha hd hB hl in
lemma stableLipAt_vF (t : ℕ) : StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => vF act dact dl η T (eg u) (eg m) t) m0 :=
  stableLipAt_congr (stableLipAt_sub (stableLipAt_egn 1) (stableLipAt_const_mul η
    (stableLipAt_finset_sum Finset.univ fun (s : Fin t) _ => stableLipAt_coef_mul (momLipAt_lip_eg hl _)
      (stableLipAt_comp_lip ha (stableLipAt_h2F ha hd hB hl η T m0 s))))) fun m u => by conv_rhs => rw [vF_eq]

include ha hd hB hl in
lemma stableLipAt_d2F (t : ℕ) : StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => d2F act dact dl η T (eg u) (eg m) t) m0 :=
  stableLipAt_congr (stableLipAt_coef_mul (momLipAt_lip_eg hl _)
    (stableLipAt_comp_bdd_mul hd hB (stableLipAt_h2F ha hd hB hl η T m0 t) (stableLipAt_vF ha hd hB hl η T m0 t)))
    fun m u => by conv_rhs => rw [d2F_eq]
                  ring

include ha hd hB hl in
theorem stableLipAt_tPhi (k : ℕ) (m0 : Fin k → ℝ) : StableLipAt 0 (tPhi act dact dl η T k) m0 := by
  by_cases h1 : 2 ≤ k ∧ posOf T k = T
  · exact stableLipAt_congr (stableLipAt_comp_lip ha (stableLipAt_h1F ha hd hB η T m0 (stepOf T k))) fun m u => by
      simp only [tPhi, filterPhi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T
  · exact stableLipAt_congr (stableLipAt_d2F ha hd hB hl η T m0 (stepOf T k)) fun m u => by
      simp only [tPhi, filterPhi, if_neg h1, if_pos h2]
  · exact stableLipAt_congr (stableLipAt_const 1) fun m u => by simp only [tPhi, filterPhi, if_neg h1, if_neg h2]

include ha hd hB hl in
theorem stableLipAt_tPsi (k : ℕ) (m0 : Fin k → ℝ) : StableLipAt 1 (tPsi act dact dl η T k) m0 := by
  by_cases h1 : 2 ≤ k ∧ posOf T k < T ∧ posOf T k < stepOf T k
  · exact stableLipAt_congr (stableLipAt_mul₀
      (stableLipAt_comp_lip ha (stableLipAt_h1F ha hd hB η T m0 (posOf T k)))
      (stableLipAt_comp_lip ha (stableLipAt_h1F ha hd hB η T m0 (stepOf T k)))) fun m u => by
        simp only [tPsi, filterPsi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = T + 1
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_vF ha hd hB hl η T m0 (stepOf T k))
      (stableLipAt_comp_lip ha (stableLipAt_h2F ha hd hB hl η T m0 (stepOf T k)))) fun m u => by
        simp only [tPsi, filterPsi, if_neg h1, if_pos h2]
  by_cases h3 : 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) < stepOf T k
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_d2F ha hd hB hl η T m0 (posOf T k - (T + 2)))
      (stableLipAt_d2F ha hd hB hl η T m0 (stepOf T k)))
      fun m u => by simp only [tPsi, filterPsi, if_neg h1, if_neg h2, if_pos h3]
  · exact stableLipAt_congr (stableLipAt_const 0) fun m u => by
      simp only [tPsi, filterPsi, if_neg h1, if_neg h2, if_neg h3]

end TSteps

end TensorEngine.ProgramsAS
