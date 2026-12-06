/- Row stability reads only continuity of the individual core coefficients. -/
import TensorEngine.Proofs.SpanBatch.Defs
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch (Cfg col_lt col_lt' col_lt'' col_lt''')

section Stab

variable {C : Cfg} {c : ℕ → ℝ} {K : Core C.B} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}
  {k : ℕ} {m0 : Fin k → ℝ}

lemma continuousAt_coreSum {w : ℕ}
    (hK : ∀ i j, ContinuousAt (fun m : Fin k → ℝ => K (eg m) w i j) m0)
    (i j : Fin ((w + 1) * C.B) → Fin ((w + 1) * C.B)) (idx : Fin ((w + 1) * C.B) → ℕ) :
    ContinuousAt (fun m : Fin k → ℝ => ∑ s : Fin ((w + 1) * C.B), K (eg m) w (i s) (j s)
      * eg m (idx s)) m0 :=
  tendsto_finset_sum _ fun s _ => (hK (i s) (j s)).mul (continuous_eg _).continuousAt

variable {B : ℝ} (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) {W : ℕ}
  (hK : ∀ w < W, ∀ i j, ContinuousAt (fun m : Fin k → ℝ => K (eg m) w i j) m0)
include ha hd hB hK

lemma msStab_h1 : ∀ p, p / C.B ≤ W →
    MsStab (fun (m u : Fin k → ℝ) => h1 C c K act dact η lam (eg u) (eg m) p) m0 := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp
  have hlt : ∀ {q}, q < p → q / C.B ≤ W := fun hq => (Nat.div_le_div_right hq.le).trans hp
  refine msStab_congr (msStab_sub (msStab_finset_sum (univ : Finset (Fin C.d)) fun j _ => msStab_smulc (C.x (p % C.B) j)
    (msStab_eg (k := k) (m0 := m0) (j : ℕ))) (msStab_smulc (η / C.B)
    (msStab_finset_sum (univ : Finset (Fin (p / C.B))) fun w _ => msStab_finset_sum (univ : Finset (Fin C.B))
      fun a' _ => msStab_smulc (C.ker a' (p % C.B)) ?_))) fun m u => by rw [h1]
  have hq : (w : ℕ) * C.B + a' < p := col_lt' w.isLt a'.isLt
  refine msStab_congr (msStab_comp_bdd hd hB (ih _ hq (hlt hq)) (msStab_sub
    (msStab_smulc (decay c 0 w) (msStab_eg (k := k) (m0 := m0) (C.lay.bIdx (w * C.B + a'))))
    (msStab_smulc lam (msStab_finset_sum (univ : Finset (Fin w)) fun w' _ =>
      msStab_smulc (decay c (w' + 1) w) (msStab_finset_sum (univ : Finset (Fin ((w' + 1) * C.B))) fun r _ =>
      msStab_smul (continuousAt_coreSum (K := K) (hK w' ?_) (fun s => s) (fun _ => r)
          fun s => C.lay.qIdx s (w * C.B + a'))
        (msStab_comp ha (ih r (col_lt w.isLt w'.isLt r.isLt) (hlt (col_lt w.isLt w'.isLt r.isLt))))))))) fun m u => ?_
  · exact lt_of_lt_of_le (w'.isLt.trans w.isLt) hp
  · ring

lemma msStab_h2 (hl : ∀ b, Continuous (dl b)) : ∀ p, p / C.B ≤ W →
    MsStab (fun (m u : Fin k → ℝ) => h2 C c K act dact dl η lam (eg u) (eg m) p) m0 := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp
  have hlt : ∀ {q}, q < p → q / C.B ≤ W := fun hq => (Nat.div_le_div_right hq.le).trans hp
  refine msStab_congr (msStab_sub (msStab_smulc (decay c 0 (p / C.B)) (msStab_eg (k := k) (m0 := m0) (C.lay.fIdx p))) (msStab_smulc lam
    (msStab_finset_sum (univ : Finset (Fin (p / C.B))) fun w _ =>
      msStab_smulc (decay c (w + 1) (p / C.B)) (msStab_finset_sum (univ : Finset (Fin ((w + 1) * C.B))) fun s _ => ?_)))) fun m u => by rw [h2]
  have hs : (s : ℕ) < p := col_lt''' w.isLt s.isLt
  have hv : MsStab (fun (m u : Fin k → ℝ) => readout C c K act dact dl η lam (eg u) (eg m) s) m0 :=
    msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) C.d) (msStab_smulc (η / C.B)
      (msStab_finset_sum (univ : Finset (Fin (((s : ℕ) / C.B) * C.B))) fun q _ => msStab_smul
        (c := fun m : Fin k → ℝ => dl ((q : ℕ) % C.B) (eg m (C.lay.outIdx q)))
        ((hl _).comp (continuous_eg _)).continuousAt (msStab_comp ha (ih q (col_lt'' hs q.isLt) (hlt (col_lt'' hs q.isLt))))))) fun m u => by rw [readout]
  refine msStab_congr (msStab_smul (continuousAt_coreSum (K := K) (hK w (lt_of_lt_of_le w.isLt hp))
      (fun _ => s) (fun r => r) fun r => C.lay.pIdx r p)
    (msStab_smul (c := fun m : Fin k → ℝ => dl ((s : ℕ) % C.B) (eg m (C.lay.outIdx s)))
      ((hl _).comp (continuous_eg _)).continuousAt (msStab_comp_bdd hd hB (ih s hs (hlt hs)) hv))) fun m u => ?_
  ring

variable (hl : ∀ b, Continuous (dl b))
include hl

lemma msStab_readout (p : ℕ) (hp : p / C.B ≤ W) :
    MsStab (fun (m u : Fin k → ℝ) => readout C c K act dact dl η lam (eg u) (eg m) p) m0 :=
  msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) C.d) (msStab_smulc (η / C.B)
    (msStab_finset_sum (univ : Finset (Fin ((p / C.B) * C.B))) fun q _ => msStab_smul
      (c := fun m : Fin k → ℝ => dl ((q : ℕ) % C.B) (eg m (C.lay.outIdx q)))
      ((hl _).comp (continuous_eg _)).continuousAt (msStab_comp ha (msStab_h2 (c := c) (η := η) (lam := lam) ha hd hB hK hl q ((Nat.div_le_div_right
        (lt_of_lt_of_le q.isLt (Nat.div_mul_le_self p C.B)).le).trans hp)))))) fun m u => by rw [readout]

lemma msStab_delta (p : ℕ) (hp : p / C.B ≤ W) :
    MsStab (fun (m u : Fin k → ℝ) => delta C c K act dact dl η lam (eg u) (eg m) p) m0 :=
  msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (p % C.B) (eg m (C.lay.outIdx p)))
    ((hl _).comp (continuous_eg _)).continuousAt
    (msStab_comp_bdd hd hB (msStab_h2 (c := c) (η := η) (lam := lam) ha hd hB hK hl p hp) (msStab_readout (c := c) (η := η) (lam := lam) ha hd hB hK hl p hp))) fun m u => by
      simp only [SpanBatch.delta]
      ring

end Stab

section Prog

variable {C : Cfg} {c : ℕ → ℝ} {K : Core C.B} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}
  {k : ℕ} {m0 : Fin k → ℝ} {B : ℝ} (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B)
  (hl : ∀ b, Continuous (dl b)) (hK : ∀ w < C.lay.stepOf k / C.B, ∀ i j, ContinuousAt (fun m : Fin k → ℝ => K (eg m) w i j) m0)
include ha hd hB hl hK

theorem msStab_phi : MsStab (phi C c K act dact dl η lam k) m0 := by
  have hs1 := msStab_h1 (K := K) (c := c) (η := η) (lam := lam) ha hd hB hK
  have delta := msStab_delta (K := K) (c := c) (η := η) (lam := lam) ha hd hB hK hl
  by_cases h1 : C.lay.e ≤ k ∧ C.lay.posOf k = C.lay.S
  · exact msStab_congr (msStab_comp ha (hs1 _ le_rfl)) fun m u => by simp only [phi, if_pos h1]
  by_cases h2 : C.lay.e ≤ k ∧ C.lay.posOf k = 2 * C.lay.S + 2 ∧ C.lay.stepOf k < C.lay.S
  · exact msStab_congr (delta _ le_rfl) fun m u => by simp only [phi, if_neg h1, if_pos h2]
  · exact msStab_congr (msStab_const 1) fun m u => by simp only [phi, if_neg h1, if_neg h2]

theorem avgStab_psi : AvgStab (psi C c K act dact dl η lam k) m0 := by
  have hs1 := msStab_h1 (K := K) (c := c) (η := η) (lam := lam) ha hd hB hK
  have hs2 := msStab_h2 (K := K) (c := c) (η := η) (lam := lam) ha hd hB hK hl
  have readout := msStab_readout (K := K) (c := c) (η := η) (lam := lam) ha hd hB hK hl
  have delta := msStab_delta (K := K) (c := c) (η := η) (lam := lam) ha hd hB hK hl
  have hle : ∀ {q}, q ≤ C.lay.stepOf k → q / C.B ≤ C.lay.stepOf k / C.B := fun h => Nat.div_le_div_right h
  by_cases h1 : C.lay.e ≤ k ∧ C.lay.posOf k < C.lay.S ∧ C.lay.posOf k ≤ C.lay.stepOf k
  · exact avgStab_congr (avgStab_mul (msStab_comp ha (hs1 _ (hle h1.2.2))) (msStab_comp ha (hs1 _ le_rfl)))
      fun m u => by simp only [psi, if_pos h1]
  by_cases h2 : C.lay.e ≤ k ∧ C.lay.posOf k = C.lay.S + 1
  · exact avgStab_congr (avgStab_mul (readout _ le_rfl) (msStab_comp ha (hs2 _ le_rfl))) fun m u => by
      simp only [psi, if_neg h1, if_pos h2]
  by_cases h3 : C.lay.e ≤ k ∧ C.lay.S + 2 ≤ C.lay.posOf k ∧ C.lay.posOf k < 2 * C.lay.S + 2
      ∧ C.lay.posOf k - (C.lay.S + 2) ≤ C.lay.stepOf k
  · exact avgStab_congr (avgStab_mul (delta _ (hle h3.2.2.2)) (delta _ le_rfl)) fun m u => by
      simp only [psi, if_neg h1, if_neg h2, if_pos h3]
  by_cases h4 : C.lay.e ≤ k ∧ 2 * C.lay.S + 3 ≤ C.lay.posOf k ∧ C.lay.posOf k < 3 * C.lay.S + 3
      ∧ C.lay.posOf k - (2 * C.lay.S + 3) ≤ C.lay.stepOf k
  · exact avgStab_congr (avgStab_mul (delta _ (hle h4.2.2.2)) (msStab_comp ha (hs1 _ le_rfl)))
      fun m u => by simp only [psi, if_neg h1, if_neg h2, if_neg h3, if_pos h4]
  by_cases h5 : C.lay.e ≤ k ∧ 3 * C.lay.S + 3 ≤ C.lay.posOf k ∧ C.lay.posOf k < 4 * C.lay.S + 3
      ∧ C.lay.posOf k - (3 * C.lay.S + 3) ≤ C.lay.stepOf k
  · exact avgStab_congr (avgStab_mul (msStab_comp ha (hs1 _ (hle h5.2.2.2))) (delta _ le_rfl))
      fun m u => by simp only [psi, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_pos h5]
  · exact avgStab_congr avgStab_const_zero fun m u => by
      simp only [psi, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_neg h5]

end Prog

end TensorEngine.Programs.GenX.SpanBatch
