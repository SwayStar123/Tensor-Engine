/- The Muon program's inputs are mean-square stable and its moment averages are stable (the hypotheses of the frozen
   master theorem `netsorGenM_master_frozen`) at a moment vector m0 at which nz is continuous at the Frobenius moments
   τ_w(m0) of the cores the instruction reads: act, act' Lipschitz, act' bounded, ℓ' continuous. The cores are
   continuous in the moments there (`continuousAt_coreIter`), so they enter as coefficients continuous in the moments
   (`msStab_smul`). The batch analogue is `MuonBatch/Stab.lean`. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp
import TensorEngine.Proofs.Programs.Muon.Cont
import TensorEngine.Proofs.Programs.Muon.Rows

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

section Stab

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl : ℝ → ℝ} {η lam : ℝ} {k : ℕ} {m0 : Fin k → ℝ}

lemma continuousAt_core {w : ℕ} (hnz : ContinuousAt nz (tauM T μ (eg m0) w)) (s r : Fin (w + 1)) :
    ContinuousAt (fun m : Fin k → ℝ => core T μ ks nz (eg m) w s r) m0 := by
  have hP : Continuous fun m : Fin k → ℝ => gd T (eg m) w :=
    continuous_pi fun r => continuous_pi fun s => continuous_eg _
  have hQ : Continuous fun m : Fin k → ℝ => gx T (eg m) w :=
    continuous_pi fun r => continuous_pi fun s => continuous_eg _
  have h := continuousAt_coreIter ks hP hQ (nest μ w) hnz
  exact (continuous_apply r).continuousAt.comp ((continuous_apply s).continuousAt.comp h)

/-- A sum of core entries times moments: a coefficient continuous at m0. -/
lemma continuousAt_coreSum {w : ℕ} (hnz : ContinuousAt nz (tauM T μ (eg m0) w)) (i j : Fin (w + 1) → Fin (w + 1))
    (idx : Fin (w + 1) → ℕ) :
    ContinuousAt (fun m : Fin k → ℝ => ∑ s : Fin (w + 1), core T μ ks nz (eg m) w (i s) (j s) * eg m (idx s)) m0 :=
  tendsto_finset_sum _ fun s _ => (continuousAt_core hnz (i s) (j s)).mul (continuous_eg _).continuousAt

variable {B : ℝ} (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) {W : ℕ}
  (hnz : ∀ w < W, ContinuousAt nz (tauM T μ (eg m0) w))
include ha hd hB hnz

lemma msStab_h1M : ∀ t, t ≤ W →
    MsStab (fun (m u : Fin k → ℝ) => h1M T μ ks nz act dact η lam (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht
  cases t with
  | zero => exact msStab_congr (msStab_eg (k := k) (m0 := m0) 0) fun m u => (h1M_zero _ _).symm
  | succ t =>
      have ht' : t < W := ht
      refine msStab_congr (msStab_sub (ih t (Nat.lt_succ_self t) ht'.le) (msStab_smulc η
        (msStab_comp_bdd hd hB (ih t (Nat.lt_succ_self t) ht'.le) (msStab_sub
          (msStab_eg (k := k) (m0 := m0) (bIdx T t)) (msStab_smulc lam
            (msStab_finset_sum (univ : Finset (Fin t)) fun w _ =>
              msStab_finset_sum (univ : Finset (Fin (w + 1))) fun r _ =>
                msStab_smul (continuousAt_coreSum (ks := ks) (hnz w (w.isLt.trans ht')) (fun s => s) (fun _ => r)
                  fun s => qIdx T s t) (msStab_comp ha (ih r (by omega) (by omega))))))))) fun m u => ?_
      rw [h1M_succ]
      ring

lemma msStab_h2M (hl : Continuous dl) : ∀ t, t ≤ W →
    MsStab (fun (m u : Fin k → ℝ) => h2M T μ ks nz act dact dl η lam (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht
  refine msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) (fIdx T t)) (msStab_smulc lam
    (msStab_finset_sum (univ : Finset (Fin t)) fun w _ =>
      msStab_finset_sum (univ : Finset (Fin (w + 1))) fun s _ => ?_))) fun m u => by rw [h2M_eq]
  have hs : (s : ℕ) < t := by omega
  have hv : MsStab (fun (m u : Fin k → ℝ) => vM T μ ks nz act dact dl η lam (eg u) (eg m) s) m0 :=
    msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) 1) (msStab_smulc η
      (msStab_finset_sum (univ : Finset (Fin s)) fun q _ => msStab_smul
        (c := fun m : Fin k → ℝ => dl (eg m (outIdx T q))) (hl.comp (continuous_eg _)).continuousAt
        (msStab_comp ha (ih q (by omega) (by omega)))))) fun m u => by rw [vM]
  refine msStab_congr (msStab_smul (continuousAt_coreSum (ks := ks) (hnz w (by omega)) (fun _ => s) (fun r => r)
      fun r => pIdx T r t)
    (msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (outIdx T s))) (hl.comp (continuous_eg _)).continuousAt
      (msStab_comp_bdd hd hB (ih s hs (by omega)) hv))) fun m u => ?_
  rw [d2M]
  ring

variable (hl : Continuous dl)
include hl

lemma msStab_vM (t : ℕ) (ht : t ≤ W) :
    MsStab (fun (m u : Fin k → ℝ) => vM T μ ks nz act dact dl η lam (eg u) (eg m) t) m0 :=
  msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) 1) (msStab_smulc η
    (msStab_finset_sum (univ : Finset (Fin t)) fun q _ => msStab_smul
      (c := fun m : Fin k → ℝ => dl (eg m (outIdx T q))) (hl.comp (continuous_eg _)).continuousAt
      (msStab_comp ha (msStab_h2M ha hd hB hnz hl q (by omega)))))) fun m u => by rw [vM]

lemma msStab_d2M (t : ℕ) (ht : t ≤ W) :
    MsStab (fun (m u : Fin k → ℝ) => d2M T μ ks nz act dact dl η lam (eg u) (eg m) t) m0 :=
  msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (eg m (outIdx T t))) (hl.comp (continuous_eg _)).continuousAt
    (msStab_comp_bdd hd hB (msStab_h2M ha hd hB hnz hl t ht) (msStab_vM ha hd hB hnz hl t ht))) fun m u => by
      rw [d2M]
      ring

end Stab

section Prog

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl : ℝ → ℝ} {η lam : ℝ} {k : ℕ} {m0 : Fin k → ℝ} {B : ℝ}
  (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl)
  (hnz : ∀ w < stepOf T k, ContinuousAt nz (tauM T μ (eg m0) w))
include ha hd hB hl hnz

theorem msStab_muPhi : MsStab (muPhi T μ ks nz act dact dl η lam k) m0 := by
  by_cases h1 : 2 ≤ k ∧ posOf T k = T
  · exact msStab_congr (msStab_comp ha (msStab_h1M (ks := ks) (η := η) (lam := lam) ha hd hB hnz _ le_rfl))
      fun m u => by simp only [muPhi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T
  · exact msStab_congr (msStab_d2M (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl _ le_rfl) fun m u => by
      simp only [muPhi, if_neg h1, if_pos h2]
  · exact msStab_congr (msStab_const 1) fun m u => by simp only [muPhi, if_neg h1, if_neg h2]

theorem avgStab_muPsi : AvgStab (muPsi T μ ks nz act dact dl η lam k) m0 := by
  by_cases h1 : 2 ≤ k ∧ posOf T k < T ∧ posOf T k ≤ stepOf T k
  · exact avgStab_congr (avgStab_mul
      (msStab_comp ha (msStab_h1M (ks := ks) (η := η) (lam := lam) ha hd hB hnz _ h1.2.2))
      (msStab_comp ha (msStab_h1M (ks := ks) (η := η) (lam := lam) ha hd hB hnz _ le_rfl))) fun m u => by
        simp only [muPsi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = T + 1
  · exact avgStab_congr (avgStab_mul (msStab_vM (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl _ le_rfl)
      (msStab_comp ha (msStab_h2M (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl _ le_rfl))) fun m u => by
        simp only [muPsi, if_neg h1, if_pos h2]
  by_cases h3 : 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) ≤ stepOf T k
  · exact avgStab_congr (avgStab_mul (msStab_d2M (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl _ h3.2.2.2)
      (msStab_d2M (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl _ le_rfl)) fun m u => by
        simp only [muPsi, if_neg h1, if_neg h2, if_pos h3]
  · exact avgStab_congr avgStab_const_zero fun m u => by simp only [muPsi, if_neg h1, if_neg h2, if_neg h3]

end Prog

end TensorEngine.Programs.GenX.Muon
