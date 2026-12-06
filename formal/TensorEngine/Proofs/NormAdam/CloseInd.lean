/- Closeness of the executed and the ideal NormAdam programs: the induction over the training steps
   (as `AdamMlp.CloseInd`).

   With the G-var columns below an instruction close, every row quantity of the steps it reads is close. Step t:
   h1_t (Adam on U: products of the bounded act'(h1_r) of a close pre-activation without atoms at the kinks,
   `CQ_dact`, with the G-var-like dA_r, the Lipschitz Adam map), the gain g_t (Adam on g, bounded: `gm_bound`; its
   update reads gG_r = (s(μ_r) δx1_r) act(h1_r), a product of two unbounded close rows under the bounded Lipschitz
   Adam map: `CQ_lip_mul`), the RMS moment μ_t (an average of a product of two unbounded close rows, `mom_close`),
   x1_t = s(μ_t) g_t act(h1_t) (a random scalar converging to the frozen ideal event s(μ*_t) times a row,
   `CQ_ev_mul`, `mStar_psi`, s Lipschitz), the forward outer event, h2_t, v_t, f_t, ℓ'(f_t) act(h2_t), δh2_t; for
   t < T the transposed outer event, δx1_t, the radial moment τ_t, dA_t = s(μ_t) g_t δx1_t − s(μ_t)³ τ_t act(h1_t).
   Then every G-var column is close (`gvars_close`). act need not be bounded. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.CloseBase

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open Stab GenX Limits InProb

variable {c : Cfg} [AdamMlp.Plan c.adam] {T : ℕ} {Fs Gs : OuterFns}

/-! ### Moments -/

section Calc

lemma lip_id : Lip id := ⟨1, zero_le_one, fun x y => by simp⟩

variable {e : NonSmooth.PExpr 1} (H : PwHyp c T e Fs Gs)
include H

/-- An average of a product of two close row functionals: executed and ideal moments agree in the limit. -/
lemma mom_close {k : ℕ} {q r : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hpsi : ∀ u z, psiRow c k u z = q u z * r u z)
    (hq : CQ c T Fs Gs q) (hr : CQ c T Fs Gs r) (hqP : GenPW c T Fs Gs q) (hrP : GenPW c T Fs Gs r) :
    ToZero fun n Ws => momE c T k n Ws - momI c T Fs Gs k n Ws := by
  have h := (rowsLLN H).avg_mul_close hq hr hqP hrP
  have e : (fun n (Ws : Idx (K T + 1) n → ℝ) => momE c T k n Ws - momI c T Fs Gs k n Ws) = fun n Ws =>
      (∑ i, eq c T q n Ws i * eq c T r n Ws i) / n - (∑ i, iq c T Fs Gs q n Ws i * iq c T Fs Gs r n Ws i) / n := by
    funext n Ws
    simp only [momE, momI, hpsi]
  rw [e]
  exact h

/-- Multiplication by g(m_e) for a moment event e (hosted by k = e + 2 < K T) whose executed and ideal values agree
    in the limit, g Lipschitz. -/
lemma CQ_ev_mul {e' k : ℕ} (he : IsMom e') (hek : e' + 2 = k) (hk : k < K T)
    (hmom : ToZero fun n Ws => momE c T k n Ws - momI c T Fs Gs k n Ws) {g : ℝ → ℝ} (hg : Lip g)
    {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hqP : GenPW c T Fs Gs q) :
    CQ c T Fs Gs fun u z => g (z e') * q u z := by
  subst hek
  have hm : ToConst (momE c T (e' + 2)) (mStar c T Fs Gs (e' + 2)) := by
    rw [mStar_psi H.pair hk]
    exact ToConst.of_toZero (momI_lim H hk.le) hmom
  exact (rowsLLN H).rowClose_mul_lip hq hqP hm (fun _ Ws i => aZ_mom he Ws i)
    (fun _ Ws i => idZ_mom he Ws i) hg

/-- A bounded Lipschitz map of products of close row functionals is close (the Adam map of the gain's gradients). -/
lemma CQ_lip_mul {t : ℕ} {q r : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : ∀ i, CQ c T Fs Gs (q i))
    (hr : ∀ i, CQ c T Fs Gs (r i)) (hqP : ∀ i, GenPW c T Fs Gs (q i)) (hrP : ∀ i, GenPW c T Fs Gs (r i))
    {g : (Fin t → ℝ) → ℝ} {B L : ℝ} (hB : ∀ x, |g x| ≤ B) (hL : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) :
    CQ c T Fs Gs fun u z => g fun i => q i u z * r i u z :=
  close_lip_bdd_mul (X := fun i => rowVal (fun _ Ws => aA c T Ws) (fun _ Ws => aZ c T Ws) (q i))
    (Y := fun i => rowVal (fun _ Ws => aA c T Ws) (fun _ Ws => aZ c T Ws) (r i)) hq hr
    (fun i => (rowsLLN H).msBdd (hqP i)) (fun i => (rowsLLN H).msBdd (hrP i)) hB hL

end Calc

/-! ### The induction -/

section Ind

/-- The moment hosted by instruction k: executed and ideal values agree in the limit. -/
abbrev MomClose (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ) (Fs Gs : OuterFns) (k : ℕ) : Prop :=
  ToZero fun n Ws => momE c T k n Ws - momI c T Fs Gs k n Ws

/-- The forward part of step t is close: h1_t, g_t, x1_t, μ_t, the forward outer event, h2_t, v_t, f_t, gV_t,
    δh2_t. -/
def FwdClose (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : Prop :=
  CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => gm c u z t) ∧
  CQ c T Fs Gs (fun u z => x1 c u z t) ∧ MomClose c T Fs Gs (muI t) ∧
  CQ c T Fs Gs (fun _ z => z (5 * t + 1)) ∧ CQ c T Fs Gs (fun u z => h2 c u z t) ∧
  CQ c T Fs Gs (fun u z => vv c u z t) ∧ MomClose c T Fs Gs (oI t) ∧ CQ c T Fs Gs (fun u z => gV c u z t) ∧
  CQ c T Fs Gs (fun u z => dd c u z t)

/-- Everything of step t is close, including its backward part: the transposed event, δx1_t, τ_t, dA_t and the
    scaled signal s(μ_t) δx1_t (a factor of the gain gradient gG_t). -/
def StepClose (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : Prop :=
  FwdClose c T Fs Gs t ∧ CQ c T Fs Gs (fun _ z => z (5 * t + 3)) ∧ CQ c T Fs Gs (fun u z => dx c u z t) ∧
  MomClose c T Fs Gs (tauI t) ∧ CQ c T Fs Gs (fun u z => dA c u z t) ∧
  CQ c T Fs Gs (fun u z => c.scale (z (5 * t)) * dx c u z t)

abbrev StepsClose (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : Prop := ∀ r < t, StepClose c T Fs Gs r

abbrev ColsClose (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ) (Fs Gs : OuterFns) (B : ℕ) : Prop := ∀ s < B, CQ c T Fs Gs fun u _ => u s

variable {e : NonSmooth.PExpr 1} (H : PwHyp c T e Fs Gs) (hcons : Consistent c T Fs Gs)
include H hcons

omit hcons in
lemma step_x1 {t : ℕ} (ht : t ≤ T) (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (muI t)) :
    CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => gm c u z t) ∧
      CQ c T Fs Gs (fun u z => x1 c u z t) ∧ MomClose c T Fs Gs (muI t) := by
  obtain ⟨Bd, hBd⟩ := H.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  obtain ⟨Bg, hBg0, hBg⟩ := gm_bound H.hc t
  have hhg : CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => gm c u z t) := by
    cases t with
    | zero =>
        have h1e : (fun u z => h1 c u z 0) = fun (u : ℕ → ℝ) (_ : ℕ → ℝ) => u 0 := by
          funext u z; exact h1_zero c u z
        have gme : (fun u z => gm c u z 0) = fun (_ _ : ℕ → ℝ) => c.γ := by funext u z; exact gm_zero c u z
        rw [h1e, gme]
        exact ⟨hcol 0 (by unfold muI; omega), rowClose_const _⟩
    | succ t =>
        have he : (fun u z => h1 c u z (t + 1)) = fun u z => AdamMlp.uCarry c.adam 1 (h1 c u z t)
            - c.η * AdamMlp.uDir c.adam t (fun r : Fin (t + 1) => c.dact (h1 c u z r) * dA c u z r) := by
          funext u z
          exact h1_succ c u z t
        have hge : (fun u z => gm c u z (t + 1)) = fun u z => AdamMlp.vCarry c.adam 1 (gm c u z t)
            - c.ηG * AdamMlp.vDir c.adam t (fun r : Fin (t + 1) =>
              (c.scale (z (5 * r)) * dx c u z r) * aa c u z r) := by
          funext u z
          have hr : (fun r : Fin (t + 1) => gG c u z r)
              = fun r : Fin (t + 1) => (c.scale (z (5 * r)) * dx c u z r) * aa c u z r :=
            funext fun r => by
              unfold gG sc
              ring
          rw [gm_succ, hr]
        simp only [he, hge, AdamMlp.uCarry_eq, AdamMlp.vCarry_eq]
        obtain ⟨-, Lu, -, hu⟩ := H.hc.adam.input t
        obtain ⟨Ba, Lv, hBa, hv⟩ := H.hc.adam.readout t
        refine ⟨rowClose_sub (rowClose_const_mul (hS t (Nat.lt_succ_self t)).1.1 _)
            (rowClose_const_mul (rowClose_vec (fun r => ?_) hu) _),
          rowClose_sub (rowClose_const_mul (hS t (Nat.lt_succ_self t)).1.2.1 _) (rowClose_const_mul (CQ_lip_mul H (fun r => ?_)
            (fun r => rowClose_comp (hS r (by have := r.isLt; omega)).1.1 H.hc.act) (fun r => ?_)
            (fun r => genPW_aa H (by have := r.isLt; omega)) hBa hv) _)⟩
        · have hr := hS r (by have := r.isLt; omega)
          have hrT : (r : ℕ) < T := by
            have := r.isLt
            omega
          have h := (rowsLLN H).rowClose_mul_bdd hr.2.2.2.2.1
            (CQ_dact H hr.1.1 (genPW_h1 H hrT.le) (H.hk.1 r hrT)) (genPW_dA H hrT.le) hBd0 fun u z => hBd _
          refine close_of_eq ?_ ?_ h <;> funext n Ws i <;> exact mul_comm _ _
        · exact (hS r (by have := r.isLt; omega)).2.2.2.2.2
        · exact genPW_sdx H (by have := r.isLt; omega)
  have ha : CQ c T Fs Gs (fun u z => aa c u z t) := rowClose_comp hhg.1 H.hc.act
  have hμ : MomClose c T Fs Gs (muI t) :=
    mom_close H (fun u z => by rw [psiRow_muI, sq]) ha ha (genPW_aa H ht) (genPW_aa H ht)
  have hx : CQ c T Fs Gs (fun u z => c.scale (z (5 * t)) * (aa c u z t * gm c u z t)) :=
    CQ_ev_mul H (e' := 5 * t) (Or.inl (by omega)) (by unfold muI; omega) (muI_lt_K ht) hμ H.hc.scale
      ((rowsLLN H).rowClose_mul_bdd ha hhg.2 (genPW_aa H ht) hBg0 hBg) ((genPW_aa H ht).mul (genPW_gm H ht))
  refine ⟨hhg.1, hhg.2, close_of_eq ?_ ?_ hx, hμ⟩ <;> funext n Ws i <;> (unfold x1 sc; ring)

lemma step_mid {t : ℕ} (ht : t ≤ T) (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (oI t)) :
    FwdClose c T Fs Gs t := by
  obtain ⟨Bd, hBd⟩ := H.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  obtain ⟨hh, hg, hx, hμ⟩ := step_x1 H ht hS fun s hs => hcol s (by unfold muI oI at *; omega)
  have hz : CQ c T Fs Gs (fun _ z => z (5 * t + 1)) := by
    refine close_fwd_event H hcons ht fun d => ?_
    unfold rowF
    by_cases h1 : (d : ℕ) < t
    · simp only [ite_eq_left h1]
      exact (hS d h1).1.2.2.2.2.2.2.2.2.2
    simp only [ite_eq_right h1]
    by_cases h2 : (d : ℕ) < t + t
    · simp only [ite_eq_left h2]
      exact (hS (d - t) (by omega)).1.2.2.1
    simp only [ite_eq_right h2]
    exact hx
  have hh2 : CQ c T Fs Gs (fun u z => h2 c u z t) :=
    by
      simp only [h2, AdamMlp.mCarry_eq]
      exact rowClose_sub (rowClose_const_mul (hcol (fI t) (by unfold fI oI; omega)) _) (rowClose_const_mul hz c.η)
  have hv : CQ c T Fs Gs (fun u z => vv c u z t) := by
    simp only [vv, AdamMlp.vCarry_eq]
    refine rowClose_sub (rowClose_const_mul (hcol 1 (by unfold oI; omega)) _)
      (rowClose_const_mul (rowClose_sum fun s => rowClose_const_mul ?_ _) c.η)
    obtain ⟨-, L, -, hL⟩ := H.hc.adam.readout s
    exact rowClose_vec (fun r => (hS r (by have := r.isLt; have := s.isLt; omega)).1.2.2.2.2.2.2.2.2.1) hL
  have hout : MomClose c T Fs Gs (oI t) :=
    mom_close H (fun u z => psiRow_oI c t u z) hv (rowClose_comp hh2 H.hc.act) (genPW_vv H ht)
      ((genPW_h2 H ht).fn H.hc.act)
  have hdl : ∀ {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}, CQ c T Fs Gs q → GenPW c T Fs Gs q →
      CQ c T Fs Gs fun u z => c.dl (z (5 * t + 2)) * q u z := fun hq hqP =>
    CQ_ev_mul H (Or.inr (Or.inl (by omega))) (by unfold oI; omega) (oI_lt_K ht) hout H.hc.dl hq hqP
  have hgV : CQ c T Fs Gs (fun u z => gV c u z t) :=
    hdl (rowClose_comp hh2 H.hc.act) ((genPW_h2 H ht).fn H.hc.act)
  have hdd : CQ c T Fs Gs (fun u z => dd c u z t) := by
    have he : (fun u z => dd c u z t) = fun u z => c.dl (z (5 * t + 2)) * (vv c u z t * c.dact (h2 c u z t)) := by
      funext u z
      unfold dd
      ring
    rw [he]
    exact hdl ((rowsLLN H).rowClose_mul_bdd hv (CQ_dact H hh2 (genPW_h2 H ht) (H.hk.2 t ht)) (genPW_vv H ht) hBd0
      fun u z => hBd _) ((genPW_vv H ht).mul (genPW_dact H (genPW_h2 H ht) (H.hk.2 t ht)))
  exact ⟨hh, hg, hx, hμ, hz, hh2, hv, hout, hgV, hdd⟩

lemma step_bwd {t : ℕ} (ht : t < T) (hS : StepsClose c T Fs Gs t) (hfw : FwdClose c T Fs Gs t)
    (hcol : ColsClose c T Fs Gs (tauI t)) : StepClose c T Fs Gs t := by
  obtain ⟨Bg, hBg0, hBg⟩ := gm_bound H.hc t
  have ha : CQ c T Fs Gs (fun u z => aa c u z t) := rowClose_comp hfw.1 H.hc.act
  have hz : CQ c T Fs Gs (fun _ z => z (5 * t + 3)) := by
    refine close_bwd_event H hcons ht.le fun d => ?_
    unfold rowG
    by_cases h1 : (d : ℕ) < t
    · simp only [ite_eq_left h1]
      exact (hS d h1).1.2.2.2.2.2.2.2.2.2
    simp only [ite_eq_right h1]
    by_cases h2 : (d : ℕ) < t + t
    · simp only [ite_eq_left h2]
      exact (hS (d - t) (by omega)).1.2.2.1
    simp only [ite_eq_right h2]
    exact hfw.2.2.2.2.2.2.2.2.2
  have hdx : CQ c T Fs Gs (fun u z => dx c u z t) :=
    by
      simp only [dx, AdamMlp.mCarry_eq]
      exact rowClose_sub (rowClose_const_mul (hcol (bI t) (by unfold bI tauI; omega)) _) (rowClose_const_mul hz c.η)
  have hgdx : CQ c T Fs Gs (fun u z => dx c u z t * gm c u z t) :=
    (rowsLLN H).rowClose_mul_bdd hdx hfw.2.1 (genPW_dx H ht.le) hBg0 hBg
  have hgdxP : GenPW c T Fs Gs fun u z => dx c u z t * gm c u z t := (genPW_dx H ht.le).mul (genPW_gm H ht.le)
  have hτ : MomClose c T Fs Gs (tauI t) :=
    mom_close H (fun u z => by rw [psiRow_tauI]; ring) hgdx ha hgdxP (genPW_aa H ht.le)
  have hs : ∀ {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}, CQ c T Fs Gs q → GenPW c T Fs Gs q →
      CQ c T Fs Gs fun u z => c.scale (z (5 * t)) * q u z := fun hq hqP =>
    CQ_ev_mul H (Or.inl (by omega)) (by unfold muI; omega) (muI_lt_K ht.le) hfw.2.2.2.1 H.hc.scale hq hqP
  have hsP : ∀ {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}, GenPW c T Fs Gs q →
      GenPW c T Fs Gs fun u z => c.scale (z (5 * t)) * q u z := fun hq =>
    ((genPW_ev H (by unfold K; omega)).fn H.hc.scale).mul hq
  have hτa : CQ c T Fs Gs (fun u z => id (z (5 * t + 4)) * aa c u z t) :=
    CQ_ev_mul H (Or.inr (Or.inr (by omega))) (by unfold tauI; omega) (tauI_lt_K ht) hτ lip_id ha (genPW_aa H ht.le)
  have hτaP : GenPW c T Fs Gs fun u z => id (z (5 * t + 4)) * aa c u z t :=
    (genPW_ev H (by unfold K; omega)).mul (genPW_aa H ht.le)
  have h3 := hs (hs (hs hτa hτaP) (hsP hτaP)) (hsP (hsP hτaP))
  have hdA := rowClose_sub (hs hgdx hgdxP) h3
  refine ⟨hfw, hz, hdx, hτ, close_of_eq ?_ ?_ hdA, hs hdx (genPW_dx H ht.le)⟩ <;> funext n Ws i <;>
    simp only [dA, sc, id] <;> ring

lemma steps_close : ∀ t ≤ T, ColsClose c T Fs Gs (muI t) → StepsClose c T Fs Gs t := by
  intro t
  induction t with
  | zero => intro _ _ r hr; omega
  | succ t ih =>
      intro ht hcol
      have hS := ih (by omega) fun s hs => hcol s (by unfold muI at *; omega)
      have hfw := step_mid H hcons (by omega) hS fun s hs => hcol s (by unfold muI oI at *; omega)
      have hst := step_bwd H hcons (by omega) hS hfw fun s hs => hcol s (by unfold muI tauI at *; omega)
      intro r hr
      rcases (show r < t ∨ r = t by omega) with h | rfl
      · exact hS r h
      · exact hst

/-- **Every input of the executed program is close to the ideal one** once the earlier G-vars are. -/
theorem input_close {k : ℕ} (hk : k < K T) (hcol : ColsClose c T Fs Gs k) :
    CQ c T Fs Gs fun u z => phiRow c k u z := by
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 5 = 1
  · have he : (fun u z => phiRow c k u z) = fun u z => x1 c u z ((k - 2) / 5) := by
      funext u z
      unfold phiRow
      rw [ite_eq_left h1]
    rw [he]
    set t := (k - 2) / 5
    have htT : t ≤ T := by
      unfold K at hk
      omega
    have hS := steps_close H hcons t htT fun s hs => hcol s (by unfold muI at hs; omega)
    exact (step_x1 H htT hS fun s hs => hcol s (by unfold muI at hs; omega)).2.2.1
  by_cases h3 : 2 ≤ k ∧ (k - 2) % 5 = 3
  · have he : (fun u z => phiRow c k u z) = fun u z => dd c u z ((k - 2) / 5) := by
      funext u z
      unfold phiRow
      rw [ite_eq_right h1, ite_eq_left h3]
    rw [he]
    set t := (k - 2) / 5
    have htT : t < T := by
      unfold K at hk
      omega
    have hS := steps_close H hcons t htT.le fun s hs => hcol s (by unfold muI at hs; omega)
    exact (step_mid H hcons htT.le hS fun s hs => hcol s (by unfold oI at hs; omega)).2.2.2.2.2.2.2.2.2
  · have he : (fun u z => phiRow c k u z) = fun _ _ => 1 := by
      funext u z
      unfold phiRow
      rw [ite_eq_right h1, ite_eq_right h3]
    rw [he]
    exact rowClose_const 1

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close : ColsClose c T Fs Gs (K T) :=
  rows_close (aMat T) aTr (phiRow c) (fun Ws _ hk j => xin_Xexec c T Ws hk.le j)
    (fun Ws _ hk j => xin_ideal c T Fs Gs Ws hk j) fun _ hk hcol => input_close H hcons hk hcol

/-- **The forward part of every step t ≤ T is close.** -/
theorem fwd_close {t : ℕ} (ht : t ≤ T) : FwdClose c T Fs Gs t := by
  have hcols := gvars_close H hcons
  exact step_mid H hcons ht
    (steps_close H hcons t ht fun s hs => hcols s (by unfold muI K at *; omega))
    fun s hs => hcols s (by unfold oI K at *; omega)

end Ind

end TensorEngine.Programs.NormAdamExec
