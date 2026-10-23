/- The batch program's inputs are mean-square stable and its moment averages are stable at every moment vector, when
   act is Lipschitz, act' is bounded and Lipschitz, and each ℓ'_b is continuous (the hypotheses of the stable master
   theorem `netsorGenM_master_frozen`). Port of `Degenerate/FrozenMlp.lean` (T-step, one input). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.PL
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip MsStab AvgStab msStab_eg continuous_eg msStab_comp_bdd msStab_smul msStab_sub
  msStab_add msStab_smulc msStab_finset_sum msStab_comp msStab_congr msStab_const avgStab_mul avgStab_congr
  avgStab_const_zero)

namespace Cfg

variable {c : Cfg} {B : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hB : ∀ x, |c.dact x| ≤ B)
  (hl : ∀ b, Continuous (c.dl b))

include ha hd hB

lemma msStab_h1F {k : ℕ} (m0 : Fin k → ℝ) : ∀ s,
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => c.h1F (eg u) (eg m) s) m0 := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  have hq : ∀ (r : Fin (c.cut s)) (q : Fin (c.cut r)), MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) =>
      c.wt (c.ex q) * (eg m (c.qIdx q r) * c.act (c.h1F (eg u) (eg m) q))) m0 := fun r q =>
    msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => c.wt (c.ex q) * eg m (c.qIdx q r))
      (continuous_const.mul (continuous_eg _)).continuousAt
      (msStab_comp ha (ih q (c.lt_of_cut2 q.isLt r.isLt)))) fun m u => by ring
  have hr : ∀ r : Fin (c.cut s), MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => c.wt (c.ex r) *
      (c.gram (c.ex r) (c.ex s) * ((eg u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q)
          * (eg m (c.qIdx q r) * c.act (c.h1F (eg u) (eg m) q))) * c.dact (c.h1F (eg u) (eg m) r)))) m0 := fun r =>
    msStab_congr (msStab_smulc (c.wt (c.ex r) * c.gram (c.ex r) (c.ex s))
      (msStab_comp_bdd hd hB (ih r (c.lt_of_cut r.isLt)) (msStab_sub (msStab_eg (k := k) (m0 := m0) _)
        (msStab_smulc c.η (msStab_finset_sum (Finset.univ : Finset (Fin (c.cut r))) fun q _ => hq r q))))) fun m u => by ring
  refine msStab_congr (msStab_sub (msStab_finset_sum (Finset.univ : Finset (Fin c.d)) fun j _ =>
    msStab_smulc (c.X (c.ex s) j) (msStab_eg (k := k) (m0 := m0) (j : ℕ)))
    (msStab_smulc c.η (msStab_finset_sum (Finset.univ : Finset (Fin (c.cut s))) fun r _ => hr r))) fun m u => ?_
  rw [c.h1F_eq]

include hl

lemma msStab_h2F {k : ℕ} (m0 : Fin k → ℝ) : ∀ s,
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => c.h2F (eg u) (eg m) s) m0 := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  have hq : ∀ (r : Fin (c.cut s)) (q : Fin (c.cut r)), MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) =>
      c.wt (c.ex q) * (c.dl (c.ex q) (eg m (c.outIdx q)) * c.act (c.h2F (eg u) (eg m) q))) m0 := fun r q =>
    msStab_smulc (c.wt (c.ex q)) (msStab_smul (c := fun m : Fin k → ℝ => c.dl (c.ex q) (eg m (c.outIdx q)))
      ((hl _).comp (continuous_eg _)).continuousAt (msStab_comp ha (ih q (c.lt_of_cut2 q.isLt r.isLt))))
  have hr : ∀ r : Fin (c.cut s), MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => c.wt (c.ex r) *
      (eg m (c.pIdx r s) * (c.dl (c.ex r) (eg m (c.outIdx r))
        * (eg u c.d - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (c.dl (c.ex q) (eg m (c.outIdx q))
            * c.act (c.h2F (eg u) (eg m) q)))
        * c.dact (c.h2F (eg u) (eg m) r)))) m0 := fun r =>
    msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => c.wt (c.ex r) * eg m (c.pIdx r s)
        * c.dl (c.ex r) (eg m (c.outIdx r)))
      ((continuous_const.mul (continuous_eg _)).mul ((hl _).comp (continuous_eg _))).continuousAt
      (msStab_comp_bdd hd hB (ih r (c.lt_of_cut r.isLt)) (msStab_sub (msStab_eg (k := k) (m0 := m0) _)
        (msStab_smulc c.η (msStab_finset_sum (Finset.univ : Finset (Fin (c.cut r))) fun q _ => hq r q))))) fun m u => by ring
  refine msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) (c.fIdx s))
    (msStab_smulc c.η (msStab_finset_sum (Finset.univ : Finset (Fin (c.cut s))) fun r _ => hr r))) fun m u => ?_
  rw [h2F]

lemma msStab_vF {k : ℕ} (m0 : Fin k → ℝ) (s : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => c.vF (eg u) (eg m) s) m0 :=
  msStab_congr (msStab_sub (msStab_eg (k := k) (m0 := m0) c.d) (msStab_smulc c.η
    (msStab_finset_sum (Finset.univ : Finset (Fin (c.cut s))) fun (q : Fin (c.cut s)) _ => msStab_smulc (c.wt (c.ex q))
      (msStab_smul (c := fun m : Fin k → ℝ => c.dl (c.ex q) (eg m (c.outIdx q)))
        ((hl _).comp (continuous_eg _)).continuousAt (msStab_comp ha (msStab_h2F ha hd hB hl m0 q))))))
    fun m u => by rw [vF]

lemma msStab_d2F {k : ℕ} (m0 : Fin k → ℝ) (s : ℕ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => c.d2F (eg u) (eg m) s) m0 :=
  msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => c.dl (c.ex s) (eg m (c.outIdx s)))
    ((hl _).comp (continuous_eg _)).continuousAt
    (msStab_comp_bdd hd hB (msStab_h2F ha hd hB hl m0 s) (msStab_vF ha hd hB hl m0 s)))
    fun m u => by
      rw [d2F]
      ring

theorem msStab_tPhi {k : ℕ} (m0 : Fin k → ℝ) : MsStab (c.tPhi k) m0 := by
  by_cases h1 : c.o ≤ k ∧ c.posOf k = c.N
  · exact msStab_congr (msStab_comp ha (msStab_h1F ha hd hB m0 (c.stepOf k))) fun m u => by
      simp only [tPhi, if_pos h1]
  by_cases h2 : c.o ≤ k ∧ c.posOf k = 2 * c.N + 2 ∧ c.stepOf k < c.N ∧ c.ex (c.stepOf k) < c.B
  · exact msStab_congr (msStab_d2F ha hd hB hl m0 (c.stepOf k)) fun m u => by
      simp only [tPhi, if_neg h1, if_pos h2]
  · exact msStab_congr (msStab_const 1) fun m u => by simp only [tPhi, if_neg h1, if_neg h2]

theorem avgStab_tPsi {k : ℕ} (m0 : Fin k → ℝ) : AvgStab (c.tPsi k) m0 := by
  by_cases h1 : c.o ≤ k ∧ c.posOf k < c.N ∧ c.posOf k < c.cut (c.stepOf k)
  · exact avgStab_congr (avgStab_mul (msStab_comp ha (msStab_h1F ha hd hB m0 (c.posOf k)))
      (msStab_comp ha (msStab_h1F ha hd hB m0 (c.stepOf k)))) fun m u => by simp only [tPsi, if_pos h1]
  by_cases h2 : c.o ≤ k ∧ c.posOf k = c.N + 1
  · exact avgStab_congr (avgStab_mul (msStab_vF ha hd hB hl m0 (c.stepOf k))
      (msStab_comp ha (msStab_h2F ha hd hB hl m0 (c.stepOf k)))) fun m u => by
        simp only [tPsi, if_neg h1, if_pos h2]
  by_cases h3 : c.o ≤ k ∧ c.N + 2 ≤ c.posOf k ∧ c.posOf k < 2 * c.N + 2 ∧
      c.posOf k - (c.N + 2) < c.cut (c.stepOf k)
  · exact avgStab_congr (avgStab_mul (msStab_d2F ha hd hB hl m0 (c.posOf k - (c.N + 2)))
      (msStab_d2F ha hd hB hl m0 (c.stepOf k)))
      fun m u => by simp only [tPsi, if_neg h1, if_neg h2, if_pos h3]
  · exact avgStab_congr avgStab_const_zero fun m u => by simp only [tPsi, if_neg h1, if_neg h2, if_neg h3]

end Cfg

end TensorEngine.BatchLimit
