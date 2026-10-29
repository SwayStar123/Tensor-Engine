/- The empirical distribution of the TRAINED quantities converges: for every Lipschitz φ, the average over the n rows of
   φ(first layer), φ(second layer) or φ(readout weight) of the executed network on a fixed input after t batch SGD
   steps converges in probability to the Gaussian expectation of φ of the corresponding limit expression.

   The frozen-program closeness of `netsorGenM_master_frozen` (`frozen_close`, `Programs/Degenerate/Frozen.lean`)
   controls the actual program's G-vars against the frozen program's, whose master theorem holds for every
   pseudo-Lipschitz test function (`Good`); `master_frozen_avg` applies `AvgStab` of an arbitrary nonlinearity
   F(m; u) of the moments and the last row to that closeness (the first layer etc. are such functions of the
   row and the moments, `Cfg.h1F`, `h2F`, `vF`; they are not degree-1 pseudo-Lipschitz functions of the row alone). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.BatchLimit.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open Limits (PseudoLipschitz)

section Generic

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **Averages of nonlinearities of the moments and the row** (hypotheses of `netsorGenM_master_frozen`): for F with stable
    averages at the limit moments, (1/n) Σ_i F(m; g_i) → E F(m*; Z) in probability, m the empirical moments. -/
theorem master_frozen_avg (hψ : JointPL ψ) {K : ℕ}
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c))
    {F : (Fin K → ℝ) → (Fin K → ℝ) → ℝ} (hF : AvgStab F (fun c : Fin K => momStar mat tr σ φ ψ K c)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, F
        (fun c : Fin K => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) c) (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
      - ∫ ξ, F (fun c : Fin K => momStar mat tr σ φ ψ K c)
          (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  have hGood : ∀ k ≤ K, Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) := fun k hk => good_frozen mat tr σ hψ hφS hk
  obtain ⟨hcl, hmom⟩ := frozen_close mat tr σ
    (fun b hb => frozen_mom_lln mat tr σ (hGood b hb) (LocPL.of_pl (hψS b hb).1.choose_spec.choose_spec))
    (fun k hk => (hφS k hk).2 _ _ (hGood k hk.le)) (fun b hb => (hψS b hb).2 _ _ (hGood b hb))
  have hA := hF.2 _ _ (hGood K le_rfl) (fun n Ws => gvarsT mat tr (xM σ φ ψ) n K Ws)
    (fun n Ws (c : Fin K) => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) c) hcl (fun c => hmom c c.isLt.le)
  have hL := (hGood K le_rfl).cvp (LocPL.of_pl hF.1.choose_spec.choose_spec)
  exact CvP.congr_lim (zero_add _) (CvP.congr (fun n Ws => sub_add_cancel _ _) (hA.add hL))

end Generic

namespace Cfg

variable (c : Cfg)

/-- The limit row at the horizon K: the limit row map Z = `zG K θ*` at ξ ~ N(0, I_K). -/
def zRow (ξ : Fin c.K → ℝ) : Fin c.K → ℝ :=
  zG c.tMat c.tTr (fun _ => 1) c.tPhi c.K (thetaStarG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K c.K) ξ

/-- The limit moments, by index (0 beyond K). -/
def mStar : ℕ → ℝ := eg fun b : Fin c.K => c.momLim b

variable {c}

lemma bS_lt_K {s : ℕ} (hs : s < c.nb) : c.bS s < c.K := by
  have := c.idx_lt_K (p := 0) (by unfold bsz; omega) hs
  unfold bS
  omega

lemma h1F_tMo_eq {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) {s : ℕ} (hs : s < c.nb) (i : Fin n) :
    c.h1F (c.tRw Ws i) (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b) s = c.h1F (c.tRw Ws i) (c.tMo Ws) s :=
  c.h1F_congr2 _ _ _ _ s hs (fun _ _ => rfl) (fun b hb => eg_mom (fun b => momF c.tPsi (c.tG Ws) b) (hb.trans (bS_lt_K hs)))

lemma h2F_tMo_eq {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) {s : ℕ} (hs : s < c.nb) (i : Fin n) :
    c.h2F (c.tRw Ws i) (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b) s = c.h2F (c.tRw Ws i) (c.tMo Ws) s :=
  (c.h2F_congr2 _ _ _ _ s hs (fun _ _ => rfl)
    (fun b hb => eg_mom (fun b => momF c.tPsi (c.tG Ws) b) (hb.trans (c.fIdx_lt_K hs)))).1

lemma vF_tMo_eq {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) {s : ℕ} (hs : s < c.nb) (i : Fin n) :
    c.vF (c.tRw Ws i) (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b) s = c.vF (c.tRw Ws i) (c.tMo Ws) s :=
  (c.h2F_congr2 _ _ _ _ s hs (fun _ _ => rfl)
    (fun b hb => eg_mom (fun b => momF c.tPsi (c.tG Ws) b) (hb.trans (c.fIdx_lt_K hs)))).2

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
  have hψ := jointPL_tPsi (c := c) ha hd hl
  have hφS : ∀ k < c.K, MsStab (c.tPhi k) (fun b : Fin k => momStar c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K b) :=
    fun k _ => msStab_tPhi ha hd hB (fun b => (hl b).continuous) _
  have hψS : ∀ b ≤ c.K, AvgStab (c.tPsi b)
      (fun a : Fin b => momStar c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K a) :=
    fun b _ => avgStab_tPsi ha hd hB (fun b => (hl b).continuous) _
  have hF := avgStab_phi_Q (c := c) (B := B) hφ Q hQ
    (fun b : Fin c.K => momStar c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K b)
  exact master_frozen_avg c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi hψ hφS hψS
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
  refine ⟨fun ε hε => ?_, fun ε hε => ?_, fun ε hε => ?_⟩
  · have h := avg_limit_gen ha hd hB hl hφ (fun u m => c.h1F u m (t * c.P + b))
      (fun m0 => msStab_h1F ha hd hB m0 (t * c.P + b)) ε hε
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq]
    simp only [h1F_tMo_eq Ws hs, (c.tState_out Ws ht hb).2.1]
  · have h := avg_limit_gen ha hd hB hl hφ (fun u m => c.h2F u m (t * c.P + b))
      (fun m0 => msStab_h2F ha hd hB (fun b => (hl b).continuous) m0 (t * c.P + b)) ε hε
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq]
    simp only [h2F_tMo_eq Ws hs, (c.tState_out Ws ht hb).2.2.1]
  · have h := avg_limit_gen ha hd hB hl hφ (fun u m => c.vF u m (t * c.P + b))
      (fun m0 => msStab_vF ha hd hB (fun b => (hl b).continuous) m0 (t * c.P + b)) ε hε
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq]
    simp only [vF_tMo_eq Ws hs, (c.tState_out Ws ht hb).2.2.2]

end Cfg

end TensorEngine.BatchLimit
