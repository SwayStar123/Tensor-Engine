/- Limit identification for the network-law claim on the original batch layout. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.ReluObs
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (momStar momF master_frozen_avg netsorGenM_master_frozen)
open TensorEngine.Programs.GenX (Lip MsStab AvgStab msStab_eg msStab_comp_bdd msStab_smul msStab_sub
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

namespace Cfg

variable {c : Cfg}

/-- The smooth network-law claim still names the limit constants of the original layout. -/
theorem exec_out_limit_free {B : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hB : ∀ x, |c.dact x| ≤ B)
    (hl : ∀ b, Lip (c.dl b)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |netOut c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0) := by
  apply out_of_moments _ ht hb
  exact (netsorGenM_master_frozen c.tMat c.tTr (fun _ => 1) (K := c.K)
    (fun k _ => msStab_tPhi ha hd hB (fun b => (hl b).continuous) _)
    (fun j _ => avgStab_tPsi ha hd hB (fun b => (hl b).continuous) _)).2

lemma avgStab_phi_Q {B : ℝ} {φ : ℝ → ℝ} (hφ : Lip φ) (Q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ)
    (hQ : ∀ m0 : Fin c.K → ℝ, MsStab (fun (m u : Fin c.K → ℝ) => Q (eg u) (eg m)) m0)
    (m0 : Fin c.K → ℝ) : AvgStab (fun (m u : Fin c.K → ℝ) => φ (Q (eg u) (eg m))) m0 :=
  avgStab_congr (avgStab_mul (msStab_comp hφ (hQ _)) (msStab_const 1)) fun m u => mul_one _

/-- The generic average theorem for the batch program: Lipschitz φ of a mean-square stable quantity Q of the row and the
    moments. -/
theorem avg_limit_gen {B : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hB : ∀ x, |c.dact x| ≤ B)
    (hl : ∀ b, Lip (c.dl b)) {φ : ℝ → ℝ} (hφ : Lip φ) (Q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ)
    (hQ : ∀ m0 : Fin c.K → ℝ, MsStab (fun (m u : Fin c.K → ℝ) => Q (eg u) (eg m)) m0) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (Q (c.tRw Ws i)
        (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b))) / n
      - ∫ ξ, φ (Q (eg (c.zRow ξ)) c.mStar) ∂(stdPi c.K)|}) atTop (𝓝 0) := by
  have hφS : ∀ k < c.K, MsStab (c.tPhi k) (fun b : Fin k => momStar c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K b) :=
    fun k _ => msStab_tPhi ha hd hB (fun b => (hl b).continuous) _
  have hψS : ∀ b ≤ c.K, AvgStab (c.tPsi b)
      (fun a : Fin b => momStar c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K a) :=
    fun b _ => avgStab_tPsi ha hd hB (fun b => (hl b).continuous) _
  have hF := avgStab_phi_Q (c := c) (B := B) hφ Q hQ
    (fun b : Fin c.K => momStar c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K b)
  exact master_frozen_avg c.tMat c.tTr (fun _ => 1) hφS hψS
    (F := fun (m u : Fin c.K → ℝ) => φ (Q (eg u) (eg m))) hF

/-- **The empirical distribution of the trained first layer, second layer and readout weights of the EXECUTED network
    on a fixed input after t ≤ T batch SGD steps converges**: for every Lipschitz φ, the average over the n coordinates
    of φ(h1), φ(h2), φ(v) converges in probability to the Gaussian expectation of φ of the limit expression
    (`h1F`, `h2F`, `vF` evaluated on the limit row `zRow` and the limit moments `mStar`). -/
theorem trained_avg_limit_free {B : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hB : ∀ x, |c.dact x| ≤ B)
    (hl : ∀ b, Lip (c.dl b)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) {φ : ℝ → ℝ} (hφ : Lip φ) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH1 (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH2 c.act (c.tState Ws t).2.1
        (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ ((c.tState Ws t).2.2 i)) / n
      - ∫ ξ, φ (c.vF (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) := by
  have hs : t * c.P + b < c.nb := c.sub_lt_nb ht hb
  have hO := fun n (Ws : Idx (c.K + 1) n → ℝ) => c.tState_out Ws ht hb
  refine ⟨?_, ?_, ?_⟩
  · have h := avg_limit_gen ha hd hB hl hφ (fun u m => c.h1F u m (t * c.P + b))
      (fun m0 => msStab_h1F ha hd hB m0 (t * c.P + b))
    exact trained_congr (X := fun n Ws i => netH1 (c.tState Ws t).1 (c.inp b) i)
      (Q := fun u m => c.h1F u m (t * c.P + b))
      (fun n Ws i => (hO n Ws).2.1 i) (fun n Ws i => h1F_tMo_eq Ws hs i) h
  · have h := avg_limit_gen ha hd hB hl hφ (fun u m => c.h2F u m (t * c.P + b))
      (fun m0 => msStab_h2F ha hd hB (fun b => (hl b).continuous) m0 (t * c.P + b))
    exact trained_congr (X := fun n Ws i => netH2 c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.inp b) i)
      (Q := fun u m => c.h2F u m (t * c.P + b))
      (fun n Ws i => (hO n Ws).2.2.1 i) (fun n Ws i => h2F_tMo_eq Ws hs i) h
  · have h := avg_limit_gen ha hd hB hl hφ (fun u m => c.vF u m (t * c.P + b))
      (fun m0 => msStab_vF ha hd hB (fun b => (hl b).continuous) m0 (t * c.P + b))
    exact trained_congr (X := fun n Ws i => (c.tState Ws t).2.2 i) (Q := fun u m => c.vF u m (t * c.P + b))
      (fun n Ws i => (hO n Ws).2.2.2 i) (fun n Ws i => vF_tMo_eq Ws hs i) h

end Cfg

end TensorEngine.BatchLimit
