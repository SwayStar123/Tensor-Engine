/- The class FwdThenBwd (one forward then one backward pass per matrix, `netsor_transpose_master_theorem`) as a
   special case of general NETSOR⊤ WITHOUT nondegeneracy hypotheses (round 3): the general limit row map is
   the stage-3 limit `phiT k θ*` at every Gaussian row (`zG_eq_phiT`, a direct computation; round 2 identified the
   two limits only through the uniqueness of limits, which needed both nondegeneracy hypotheses). The Ż term of a
   transposed use k of the matrix used forward at s is c*_sk λ_s x̃^s with c*_sk = E[ξ_s x̃^k] and λ_s = 1/a*_s,
   while stage 3 writes it b*_k x̃^s with b*_k = E[Z_s x̃^k]/E[(x̃^s)²] = a*_s E[ξ_s x̃^k]/(a*_s)²: equal, also
   when a*_s = 0 (both are 0 with 0⁻¹ = 0). Hence the stage-3 master theorem holds without `NonDegenerateT`
   (`netsorT_master_free`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.General.X.MPivot
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

lemma thetaStar_fst_nonneg (k : ℕ) (a : Fin k) : 0 ≤ (thetaStar mat tr σ φ k a).1 := by
  have hc : (Fin.castLE a.isLt (Fin.last a) : Fin k) = a := Fin.ext rfl
  rw [← hc, thetaStar_castLE mat tr σ φ k ((a : ℕ) + 1) a.isLt (Fin.last a)]
  simp only [thetaStar, Fin.snoc_last]
  exact Real.sqrt_nonneg _

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
include hφ

set_option maxHeartbeats 1000000 in
/-- **The general limit row map is the stage-3 limit for programs of class FwdThenBwd** (no nondegeneracy). -/
theorem zG_eq_phiT {K : ℕ} (hFB : FwdThenBwd mat tr K) :
    ∀ k, k ≤ K → GenX.zG mat tr σ (phiMF φ) k (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k)
      = phiT mat σ φ k (thetaStar mat tr σ φ k) := by
  have hφ' := jointPL_phiMF φ hφ
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  have hcontP : ∀ s, Continuous (phiT mat σ φ s (thetaStar mat tr σ φ s)) := fun s =>
    continuous_pi fun a => (locPL_phiT mat σ φ hφ s _ a).continuous_at₀
  intro k
  induction k with
  | zero => intro _; funext ξ c; exact c.elim0
  | succ k ih =>
  intro hk
  have hkK : k < K := hk
  have ihk : GenX.zG mat tr σ (phiMF φ) k (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k)
      = phiT mat σ φ k (thetaStar mat tr σ φ k) := ih (Nat.le_of_succ_le hk)
  set θ := GenX.thetaStarG mat tr σ (phiMF φ) psi0 K (k + 1) with hθ
  set θk := GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k with hθk
  have hrest : GenX.restP θ = θk := GenX.restP_growP _ _
  have hFBk : FwdThenBwd mat tr (k + 1) := fun s t hst htk hm => hFB s t hst (lt_of_lt_of_le htk hk) hm
  have hinit3 : Fin.init (thetaStar mat tr σ φ (k + 1)) = thetaStar mat tr σ φ k := by
    simp only [thetaStar, Fin.init_snoc]
  -- the stored row of instruction k
  have hrowk : ∀ (t : ℕ) (ht : t < k + 1) (q : Fin 5),
      GenX.pg θ q k t = GenX.newRowStar mat tr σ (phiMF φ) psi0 K k θk ⟨t, ht⟩ q := fun t ht q =>
    GenX.pg_growP_new _ _ q ht
  -- no earlier use of k's class
  have hnosame : ∀ s < k, cls mat tr s ≠ cls mat tr k := by
    intro s hs hc
    obtain ⟨hm, ht⟩ := (cls_eq_iff mat tr).1 hc
    have := hFB s k hs hkK hm
    rw [this.1, this.2] at ht
    exact absurd ht (by simp)
  -- the Gram matrix of stage k is the stage-3 one
  have hgram : ∀ a b, GenX.gramG mat tr σ (phiMF φ) k θk a b
      = ∫ ξ, inp σ φ k a (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ)
          * inp σ φ k b (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ∂(stdPi k) := by
    intro a b
    unfold GenX.gramG
    simp only [ihk, ← inp_eq_inpM σ φ θk]
  -- the pivot of a use with no earlier use of its class
  have hpivfresh : ∀ s ≤ k, (∀ t < s, cls mat tr t ≠ cls mat tr s) →
      cholRec (cls mat tr) (GenX.gramG mat tr σ (phiMF φ) k θk) s s
        = Real.sqrt (GenX.gramG mat tr σ (phiMF φ) k θk s s) := by
    intro s _ hfr
    rw [cholRec_diag, Finset.sum_eq_zero fun (t : Fin s) _ => if_neg (hfr t t.isLt), sub_zero]
  funext ξ c
  refine Fin.lastCases ?_ (fun c' => ?_) c
  · -- the new coordinate
    show GenX.stG mat tr σ (phiMF φ) (k + 1) θ ξ (Fin.last k) 0
      = phiT mat σ φ (k + 1) (thetaStar mat tr σ φ (k + 1)) ξ (Fin.last k)
    simp only [GenX.stG, Fin.snoc_last, Matrix.cons_val_zero, phiT, hinit3]
    rw [hrest]
    set S := GenX.stG mat tr σ (phiMF φ) k θk (Fin.init ξ) with hS
    have hZS : ∀ a, GenX.inpM σ (phiMF φ) θk k a (fun s => S s 0)
        = inp σ φ k a (phiT mat σ φ k (thetaStar mat tr σ φ k) (Fin.init ξ)) := by
      intro a
      rw [← inp_eq_inpM σ φ θk]
      congr 1
      exact congrFun ihk (Fin.init ξ)
    unfold GenX.newG
    -- the same-class sum vanishes
    rw [Finset.sum_eq_zero fun (s : Fin k) _ => if_neg (hnosame s s.isLt), zero_add]
    -- the answer coordinate of k is ξ_k
    have haRow : GenX.aRow mat tr θ S (eg ξ) k = ξ (Fin.last k) := by
      unfold GenX.aRow
      rw [Finset.sum_eq_zero fun t _ => ?_, sub_zero, eg_last]
      split_ifs
      · rw [hrowk t (t.isLt.trans (Nat.lt_succ_self k)) 1]
        simp [GenX.newRowStar]
      · rfl
    rw [haRow]
    -- the pivot of k is a*_k
    have hpk : GenX.pg θ 0 k k = (thetaStar mat tr σ φ (k + 1) (Fin.last k)).1 := by
      rw [hrowk k (Nat.lt_succ_self k) 0]
      show cholRec (cls mat tr) (GenX.gramG mat tr σ (phiMF φ) k θk) k k = _
      rw [hpivfresh k le_rfl hnosame, hgram]
      simp only [thetaStar, Fin.snoc_last, sq]
    rw [hpk]
    by_cases htr : tr k = true
    · by_cases hp : ∃ s0 < k, mat s0 = mat k
      · obtain ⟨s0, hs0, hm⟩ := hp
        have htr0 : tr s0 = false := (hFB s0 k hs0 hkK hm).1
        have hopp : cls mat tr s0 = oppClass mat tr k := by
          rw [cls_eq_opp_iff]
          exact ⟨hm, by rw [htr0, htr]; simp⟩
        have hfresh0 : ∀ t < s0, mat t ≠ mat s0 := fresh_of_partner mat tr hFBk hs0 hm
        have hfresh0c : ∀ t < s0, cls mat tr t ≠ cls mat tr s0 := fun t ht hc =>
          hfresh0 t ht ((cls_eq_iff mat tr).1 hc).1
        -- the Ż sum is the partner's term
        rw [Finset.sum_eq_single ⟨s0, hs0⟩]
        swap
        · intro t _ ht
          rw [if_neg]
          intro hc
          exact ht (Fin.ext (partner_unique mat tr hFBk t.isLt hs0 ((cls_eq_opp_iff mat tr).1 hc).1 hm))
        swap
        · simp
        rw [if_pos hopp]
        -- a*_s0 and the inverse pivot
        set a0 := (thetaStar mat tr σ φ k ⟨s0, hs0⟩).1 with ha0
        have ha0n : 0 ≤ a0 := thetaStar_fst_nonneg mat tr σ φ k _
        have hint0 : ∫ ξ, inp σ φ k s0 (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ^ 2 ∂(stdPi k) = a0 ^ 2 :=
          integral_inp_sq mat tr σ φ hs0 hφc (hcontP s0)
        have hpiv0 : cholRec (cls mat tr) (GenX.gramG mat tr σ (phiMF φ) k θk) s0 s0 = a0 := by
          rw [hpivfresh s0 hs0.le hfresh0c, hgram]
          simp only [← sq]
          rw [hint0, Real.sqrt_sq ha0n]
        -- the direction of s0
        have hdir : sg S 1 s0 = a0⁻¹ * inp σ φ k s0 (phiT mat σ φ k (thetaStar mat tr σ φ k) (Fin.init ξ)) := by
          rw [hS, GenX.sg_dir_rec mat tr σ (phiMF φ) hs0 θk (Fin.init ξ),
            GenX.pg_star_inv mat tr σ psi0 hφ' hs0 hkK hm.symm, hpiv0,
            Finset.sum_eq_zero fun (t : Fin s0) _ => if_neg (hfresh0c t t.isLt), sub_zero]
          congr 1
          rw [← inp_eq_inpM σ φ θk]
          congr 1
          exact congrFun ihk (Fin.init ξ)
        rw [hdir]
        -- the Ż coefficient
        set C := ∫ ξ', ξ' ⟨s0, hs0⟩ * inp σ φ k k (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ') ∂(stdPi k) with hC
        have hc : GenX.pg θ 2 k s0 = C := by
          rw [hrowk s0 (hs0.trans (Nat.lt_succ_self k)) 2]
          show (if cls mat tr s0 = oppClass mat tr k then
              (∫ ξ', GenX.aRow mat tr θk (GenX.stG mat tr σ (phiMF φ) k θk ξ') (eg ξ') s0
                  * GenX.inpM σ (phiMF φ) θk k k (GenX.zG mat tr σ (phiMF φ) k θk ξ') ∂(stdPi k))
                - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
                    cholRec (cls mat tr) (GenX.gramG mat tr σ (phiMF φ) k θk) k u
                    * ∫ ξ', GenX.aRow mat tr θk (GenX.stG mat tr σ (phiMF φ) k θk ξ') (eg ξ') s0
                        * sg (GenX.stG mat tr σ (phiMF φ) k θk ξ') 1 u ∂(stdPi k)
                  else 0
            else 0) = C
          rw [if_pos hopp, Finset.sum_eq_zero fun (u : Fin k) _ => if_neg (hnosame u u.isLt), sub_zero, hC]
          refine integral_congr_ae (Eventually.of_forall fun ξ' => ?_)
          have haR : GenX.aRow mat tr θk (GenX.stG mat tr σ (phiMF φ) k θk ξ') (eg ξ') s0 = ξ' ⟨s0, hs0⟩ := by
            unfold GenX.aRow
            rw [Finset.sum_eq_zero fun (t : Fin s0) _ => if_neg (fun hc' => hfresh0 t t.isLt
              (((cls_eq_opp_iff mat tr).1 hc').1)), sub_zero, eg_of_lt ξ' ⟨s0, hs0⟩]
          simp only
          rw [haR, ihk, ← inp_eq_inpM σ φ θk]
        rw [hc]
        -- the stage-3 side
        have hb : (thetaStar mat tr σ φ (k + 1) (Fin.last k)).2 = (a0 * C) / a0 ^ 2 := by
          simp only [thetaStar, Fin.snoc_last, htr, if_true]
          have hout : ∀ ξ' : Fin k → ℝ, partOut mat k (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ')
              = a0 * ξ' ⟨s0, hs0⟩ := by
            intro ξ'
            unfold partOut
            rw [sum_partner mat tr hFBk hs0 hm]
            exact phiT_fwd_coord mat tr σ φ hs0 htr0 ξ'
          have hin : ∀ ξ' : Fin k → ℝ, partIn mat σ φ k (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ')
              = inp σ φ k s0 (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ') := by
            intro ξ'
            unfold partIn
            rw [sum_partner mat tr hFBk hs0 hm]
          simp_rw [hout, hin, hint0, mul_assoc]
          rw [integral_const_mul]
        have hpartIn : partIn mat σ φ k (phiT mat σ φ k (thetaStar mat tr σ φ k) (Fin.init ξ))
            = inp σ φ k s0 (phiT mat σ φ k (thetaStar mat tr σ φ k) (Fin.init ξ)) := by
          unfold partIn
          rw [sum_partner mat tr hFBk hs0 hm]
        rw [hb, hpartIn]
        rcases eq_or_ne a0 0 with h0 | h0
        · simp [h0]
        · field_simp
          ring
      · -- no forward partner: no Ż term on either side
        have hno : ∀ s < k, mat s ≠ mat k := fun s hs hm => hp ⟨s, hs, hm⟩
        rw [Finset.sum_eq_zero fun (t : Fin k) _ => if_neg fun hc => hno t t.isLt ((cls_eq_opp_iff mat tr).1 hc).1]
        have hpartIn : partIn mat σ φ k (phiT mat σ φ k (thetaStar mat tr σ φ k) (Fin.init ξ)) = 0 := by
          unfold partIn
          exact sum_no_partner mat hno _
        rw [hpartIn]
        ring
    · -- a forward use: no Ż term on either side
      have htrf : tr k = false := by simpa using htr
      have hno := fresh_of_false mat tr hFBk htrf
      rw [Finset.sum_eq_zero fun (t : Fin k) _ => if_neg fun hc => hno t t.isLt ((cls_eq_opp_iff mat tr).1 hc).1]
      simp only [thetaStar, Fin.snoc_last, htrf]
      simp
  · show GenX.stG mat tr σ (phiMF φ) (k + 1) θ ξ (Fin.castSucc c') 0
      = phiT mat σ φ (k + 1) (thetaStar mat tr σ φ (k + 1)) ξ (Fin.castSucc c')
    simp only [GenX.stG, Fin.snoc_castSucc, phiT, hinit3]
    rw [hrest]
    exact congrFun (congrFun ihk (Fin.init ξ)) c'

/-- **Master theorem for NETSOR⊤ programs of class FwdThenBwd, no nondegeneracy hypothesis.** -/
theorem netsorT_master_free (k : ℕ) (hFB : FwdThenBwd mat tr k) :
    ∀ (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n k Ws i)) / n
          - ∫ ξ, ψ (phiT mat σ φ k (thetaStar mat tr σ φ k) ξ) ∂(stdPi k)|}) atTop (𝓝 0) := by
  intro ψ L p hψ ε hε
  have h := netsorGen_master_free mat tr σ φ hφ k ψ L p hψ ε hε
  rw [zG_eq_genX mat tr σ φ k, zG_eq_phiT mat tr σ φ hφ hFB k le_rfl] at h
  exact h

end TensorEngine.Programs
