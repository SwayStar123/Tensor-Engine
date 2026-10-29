/- The batch Muon program's inputs are mean-square stable and its moment averages are stable (the hypotheses of the
   frozen master theorem `netsorGenM_master_frozen`) at a moment vector m0 at which nz is continuous at the Frobenius
   moments τ_w(m0) of the cores the instruction reads: act, act' Lipschitz, act' bounded, every ℓ'_b continuous. The
   cores are continuous in the moments there (`Muon.continuousAt_coreIter`), so they enter as coefficients continuous
   in the moments (`msStab_smul`). -/
import TensorEngine.Proofs.MuonBatch.Rows
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp
import TensorEngine.Proofs.Programs.Muon.Cont

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

section Stab

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}
  {k : ℕ} {m0 : Fin k → ℝ}

lemma continuousAt_coreB {w : ℕ} (hnz : ContinuousAt nz (tauB C μ (eg m0) w)) (s r : Fin ((w + 1) * C.B)) :
    ContinuousAt (fun m : Fin k → ℝ => coreB C μ ks nz (eg m) w s r) m0 := by
  have hP : Continuous fun m : Fin k → ℝ => gdB C (eg m) ((w + 1) * C.B) :=
    continuous_pi fun r => continuous_pi fun s => continuous_eg _
  have hQ : Continuous fun m : Fin k → ℝ => gxB C (eg m) ((w + 1) * C.B) :=
    continuous_pi fun r => continuous_pi fun s => continuous_eg _
  have h := Muon.continuousAt_coreIter ks hP hQ (nestB C μ w ((w + 1) * C.B)) hnz
  exact (continuous_apply r).continuousAt.comp ((continuous_apply s).continuousAt.comp h)

/-- A sum of core entries times moments: a coefficient continuous at m0. -/
lemma continuousAt_coreSum {w : ℕ} (hnz : ContinuousAt nz (tauB C μ (eg m0) w))
    (i j : Fin ((w + 1) * C.B) → Fin ((w + 1) * C.B)) (idx : Fin ((w + 1) * C.B) → ℕ) :
    ContinuousAt (fun m : Fin k → ℝ => ∑ s : Fin ((w + 1) * C.B), coreB C μ ks nz (eg m) w (i s) (j s)
      * eg m (idx s)) m0 :=
  tendsto_finset_sum _ fun s _ => (continuousAt_coreB hnz (i s) (j s)).mul (continuous_eg _).continuousAt

variable {B : ℝ} (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) {W : ℕ}
  (hnz : ∀ w < W, ContinuousAt nz (tauB C μ (eg m0) w))
include ha hd hB hnz

lemma msStab_h1B : ∀ p, p / C.B ≤ W →
    MsStab (fun (m u : Fin k → ℝ) => h1B C μ ks nz act dact η lam (eg u) (eg m) p) m0 := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp
  have hlt : ∀ {q}, q < p → q / C.B ≤ W := fun hq => (Nat.div_le_div_right hq.le).trans hp
  refine msStab_congr (msStab_sub (msStab_finset_sum (univ : Finset (Fin C.d)) fun j _ => msStab_smulc (C.x (p % C.B) j)
    (msStab_eg (k := k) (m0 := m0) (j : ℕ))) (msStab_smulc (η / C.B)
    (msStab_finset_sum (univ : Finset (Fin (p / C.B))) fun w _ => msStab_finset_sum (univ : Finset (Fin C.B))
      fun a' _ => msStab_smulc (C.ker a' (p % C.B)) ?_))) fun m u => by rw [h1B_eq]
  have hq : (w : ℕ) * C.B + a' < p := col_lt' w.isLt a'.isLt
  refine msStab_congr (msStab_comp_bdd hd hB (ih _ hq (hlt hq)) (msStab_sub
    (msStab_eg (k := k) (m0 := m0) (C.lay.bIdx (w * C.B + a')))
    (msStab_smulc lam (msStab_finset_sum (univ : Finset (Fin w)) fun w' _ =>
      msStab_finset_sum (univ : Finset (Fin ((w' + 1) * C.B))) fun r _ =>
      msStab_smul (continuousAt_coreSum (ks := ks) (hnz w' ?_) (fun s => s) (fun _ => r)
          fun s => C.lay.qIdx s (w * C.B + a'))
        (msStab_comp ha (ih r (col_lt w.isLt w'.isLt r.isLt) (hlt (col_lt w.isLt w'.isLt r.isLt)))))))) fun m u => ?_
  · exact lt_of_lt_of_le (w'.isLt.trans w.isLt) hp
  · ring

lemma msStab_h2B (hl : ∀ b, Continuous (dl b)) : ∀ p, p / C.B ≤ W →
    MsStab (fun (m u : Fin k → ℝ) => h2B C μ ks nz act dact dl η lam (eg u) (eg m) p) m0 := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp
  have hlt : ∀ {q}, q < p → q / C.B ≤ W := fun hq => (Nat.div_le_div_right hq.le).trans hp
  refine msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) (C.lay.fIdx p)) (msStab_smulc lam
    (msStab_finset_sum (univ : Finset (Fin (p / C.B))) fun w _ =>
      msStab_finset_sum (univ : Finset (Fin ((w + 1) * C.B))) fun s _ => ?_))) fun m u => by rw [h2B_eq]
  have hs : (s : ℕ) < p := col_lt''' w.isLt s.isLt
  have hv : MsStab (fun (m u : Fin k → ℝ) => vB C μ ks nz act dact dl η lam (eg u) (eg m) s) m0 :=
    msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) C.d) (msStab_smulc (η / C.B)
      (msStab_finset_sum (univ : Finset (Fin (((s : ℕ) / C.B) * C.B))) fun q _ => msStab_smul
        (c := fun m : Fin k → ℝ => dl ((q : ℕ) % C.B) (eg m (C.lay.outIdx q)))
        ((hl _).comp (continuous_eg _)).continuousAt (msStab_comp ha (ih q (col_lt'' hs q.isLt) (hlt (col_lt'' hs q.isLt))))))) fun m u => by rw [vB]
  refine msStab_congr (msStab_smul (continuousAt_coreSum (ks := ks) (hnz w (lt_of_lt_of_le w.isLt hp))
      (fun _ => s) (fun r => r) fun r => C.lay.pIdx r p)
    (msStab_smul (c := fun m : Fin k → ℝ => dl ((s : ℕ) % C.B) (eg m (C.lay.outIdx s)))
      ((hl _).comp (continuous_eg _)).continuousAt (msStab_comp_bdd hd hB (ih s hs (hlt hs)) hv))) fun m u => ?_
  rw [d2B]
  ring

variable (hl : ∀ b, Continuous (dl b))
include hl

lemma msStab_vB (p : ℕ) (hp : p / C.B ≤ W) :
    MsStab (fun (m u : Fin k → ℝ) => vB C μ ks nz act dact dl η lam (eg u) (eg m) p) m0 :=
  msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) C.d) (msStab_smulc (η / C.B)
    (msStab_finset_sum (univ : Finset (Fin ((p / C.B) * C.B))) fun q _ => msStab_smul
      (c := fun m : Fin k → ℝ => dl ((q : ℕ) % C.B) (eg m (C.lay.outIdx q)))
      ((hl _).comp (continuous_eg _)).continuousAt (msStab_comp ha (msStab_h2B ha hd hB hnz hl q ((Nat.div_le_div_right
        (lt_of_lt_of_le q.isLt (Nat.div_mul_le_self p C.B)).le).trans hp)))))) fun m u => by rw [vB]

lemma msStab_d2B (p : ℕ) (hp : p / C.B ≤ W) :
    MsStab (fun (m u : Fin k → ℝ) => d2B C μ ks nz act dact dl η lam (eg u) (eg m) p) m0 :=
  msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (p % C.B) (eg m (C.lay.outIdx p)))
    ((hl _).comp (continuous_eg _)).continuousAt
    (msStab_comp_bdd hd hB (msStab_h2B ha hd hB hnz hl p hp) (msStab_vB ha hd hB hnz hl p hp))) fun m u => by
      rw [d2B]
      ring

end Stab

section Prog

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}
  {k : ℕ} {m0 : Fin k → ℝ} {B : ℝ} (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B)
  (hl : ∀ b, Continuous (dl b)) (hnz : ∀ w < C.lay.stepOf k / C.B, ContinuousAt nz (tauB C μ (eg m0) w))
include ha hd hB hl hnz

theorem msStab_muPhi : MsStab (muPhi C μ ks nz act dact dl η lam k) m0 := by
  have h1B := msStab_h1B (ks := ks) (η := η) (lam := lam) ha hd hB hnz
  have d2B := msStab_d2B (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl
  by_cases h1 : C.lay.e ≤ k ∧ C.lay.posOf k = C.lay.S
  · exact msStab_congr (msStab_comp ha (h1B _ le_rfl)) fun m u => by simp only [muPhi, if_pos h1]
  by_cases h2 : C.lay.e ≤ k ∧ C.lay.posOf k = 2 * C.lay.S + 2 ∧ C.lay.stepOf k < C.lay.S
  · exact msStab_congr (d2B _ le_rfl) fun m u => by simp only [muPhi, if_neg h1, if_pos h2]
  · exact msStab_congr (msStab_const 1) fun m u => by simp only [muPhi, if_neg h1, if_neg h2]

theorem avgStab_muPsi : AvgStab (muPsi C μ ks nz act dact dl η lam k) m0 := by
  have h1B := msStab_h1B (ks := ks) (η := η) (lam := lam) ha hd hB hnz
  have h2B := msStab_h2B (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl
  have vB := msStab_vB (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl
  have d2B := msStab_d2B (ks := ks) (η := η) (lam := lam) ha hd hB hnz hl
  have hle : ∀ {q}, q ≤ C.lay.stepOf k → q / C.B ≤ C.lay.stepOf k / C.B := fun h => Nat.div_le_div_right h
  by_cases h1 : C.lay.e ≤ k ∧ C.lay.posOf k < C.lay.S ∧ C.lay.posOf k ≤ C.lay.stepOf k
  · exact avgStab_congr (avgStab_mul (msStab_comp ha (h1B _ (hle h1.2.2))) (msStab_comp ha (h1B _ le_rfl)))
      fun m u => by simp only [muPsi, if_pos h1]
  by_cases h2 : C.lay.e ≤ k ∧ C.lay.posOf k = C.lay.S + 1
  · exact avgStab_congr (avgStab_mul (vB _ le_rfl) (msStab_comp ha (h2B _ le_rfl))) fun m u => by
      simp only [muPsi, if_neg h1, if_pos h2]
  by_cases h3 : C.lay.e ≤ k ∧ C.lay.S + 2 ≤ C.lay.posOf k ∧ C.lay.posOf k < 2 * C.lay.S + 2
      ∧ C.lay.posOf k - (C.lay.S + 2) ≤ C.lay.stepOf k
  · exact avgStab_congr (avgStab_mul (d2B _ (hle h3.2.2.2)) (d2B _ le_rfl)) fun m u => by
      simp only [muPsi, if_neg h1, if_neg h2, if_pos h3]
  · exact avgStab_congr avgStab_const_zero fun m u => by simp only [muPsi, if_neg h1, if_neg h2, if_neg h3]

end Prog

end TensorEngine.Programs.GenX.MuonBatch
