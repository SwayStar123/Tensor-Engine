/- Closeness of the executed and the ideal Adam programs: the induction over the training steps.

   With all G-var columns below an instruction close (the hypothesis of the program stability theorem
   `Stab.gvars_msClose'`), every row quantity of the steps it reads is close, and so is its input
   (`input_close`). Step t: h1_t (Adam on U: products d1_r act'(h1_r) of a G-var-like factor with a bounded one, the
   Lipschitz Adam map), x1_t, the forward outer event (`close_fwd_event`), h2_t, v_t, the output f_t (an average,
   `avg_close`; it tends to the limit m* the frozen ideal events read, `mStar_oI`), ℓ'(f_t) act(h2_t), δh2_t = ℓ'(f_t) (v_t act'(h2_t)), the transposed outer event and δx1_t. Then
   every G-var column is close (`gvars_close`) and the executed outputs approach the ideal ones (`out_close`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Adam.CloseBase

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open Stab GenX Limits InProb

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

/-- Multiplication by ℓ'(f_t), a scalar of the step (t ≤ T). -/
lemma CQ_dl_mul (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) {t : ℕ} (ht : t ≤ T)
    (hout : ToZero fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws) {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}
    (hq : CQ c T Fs Gs q) (hqPL : GenPL q) : CQ c T Fs Gs fun u z => c.dl (z (3 * t + 1)) * q u z := by
  obtain ⟨L, hL0, hL⟩ := hc.dl
  have hm : ToConst (outE c T t) (mStar c T Fs Gs (oI t)) := by
    rw [mStar_oI hc hF hG ht]
    exact ToConst.of_toZero (fI_lim hc hF hG t) hout
  exact (rowsLLN hc T hF hG).rowClose_mul_scl hq hqPL ((SCl.of_toConst hm (toConst_const _)).lip hL0 hL)
    (fun _ Ws i => by rw [aZ_out']) fun _ Ws i => by rw [idZ_out Ws i t]

/-! ### The induction -/

section Ind

/-- Everything of step t is close. -/
def StepClose (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : Prop :=
  CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => x1 c u z t) ∧
  CQ c T Fs Gs (fun u z => h2 c u z t) ∧ CQ c T Fs Gs (fun u z => vv c u z t) ∧
  CQ c T Fs Gs (fun u z => dd c u z t) ∧ CQ c T Fs Gs (fun u z => d1 c u z t) ∧
  CQ c T Fs Gs (fun u z => gV c u z t) ∧ CQ c T Fs Gs (fun _ z => z (3 * t)) ∧
  CQ c T Fs Gs (fun _ z => z (3 * t + 2)) ∧ ToZero (fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws)

/-- Everything of the steps before t is close. -/
abbrev StepsClose (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : Prop := ∀ r < t, StepClose c T Fs Gs r

/-- All G-var columns below B are close. -/
abbrev ColsClose (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (B : ℕ) : Prop := ∀ s < B, CQ c T Fs Gs fun u _ => u s

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hcons : Consistent c T Fs Gs)
include hc hF hG hcons

omit hc hF hG hcons in
lemma rowF_coord_close {t : ℕ} (hS : StepsClose c T Fs Gs t) (hx : CQ c T Fs Gs fun u z => x1 c u z t)
    (d : Fin (t + t + 1)) : CQ c T Fs Gs fun u z => rowF c t u z d := by
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]; exact (hS d h1).2.2.2.2.1
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]; exact (hS (d - t) (by omega)).2.1
  simp only [if_neg h2]; exact hx

omit hc hF hG hcons in
lemma rowG_coord_close {t : ℕ} (hS : StepsClose c T Fs Gs t) (hd : CQ c T Fs Gs fun u z => dd c u z t)
    (d : Fin (t + t + 1)) : CQ c T Fs Gs fun u z => rowG c t u z d := by
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]; exact (hS d h1).2.2.2.2.1
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]; exact (hS (d - t) (by omega)).2.1
  simp only [if_neg h2]; exact hd

omit hcons in
lemma step_h1 {t : ℕ} (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (fI t)) :
    CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => x1 c u z t) := by
  obtain ⟨Bd, hBd⟩ := hc.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  have hh : CQ c T Fs Gs (fun u z => h1 c u z t) := by
    cases t with
    | zero =>
        have : (fun u z => h1 c u z 0) = fun (u : ℕ → ℝ) (_ : ℕ → ℝ) => u 0 := by funext u z; exact h1_zero c u z
        rw [this]; exact hcol 0 (by unfold fI; omega)
    | succ t =>
        have he : (fun u z => h1 c u z (t + 1)) = fun u z => h1 c u z t
            - c.η * adS c (fun r : Fin (t + 1) => d1 c u z r * c.dact (h1 c u z r)) := by
          funext u z; exact h1_succ c u z t
        rw [he]
        obtain ⟨L, -, hL⟩ := adS_lip hc.β₂pos hc.β₂lt hc.εpos (c := c) (t + 1)
        refine rowClose_sub (hS t (Nat.lt_succ_self t)).1 (rowClose_const_mul (rowClose_vec (fun r => ?_) hL) _)
        have hr := hS r (by have := r.isLt; omega)
        exact (rowsLLN hc T hF hG).rowClose_mul_bdd hr.2.2.2.2.2.1 (rowClose_comp hr.1 hc.dact) (genPL_d1 hc r) hBd0
          fun u z => hBd _
  exact ⟨hh, rowClose_comp hh hc.act⟩

lemma step_mid {t : ℕ} (ht : t ≤ T) (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (oI t))
    (hx : CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => x1 c u z t)) :
    CQ c T Fs Gs (fun _ z => z (3 * t)) ∧ CQ c T Fs Gs (fun u z => h2 c u z t) ∧
      CQ c T Fs Gs (fun u z => vv c u z t) ∧ ToZero (fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws) ∧
      CQ c T Fs Gs (fun u z => gV c u z t) ∧ CQ c T Fs Gs (fun u z => dd c u z t) := by
  obtain ⟨Ba, hBa⟩ := hc.actB
  obtain ⟨Bd, hBd⟩ := hc.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  have hz : CQ c T Fs Gs (fun _ z => z (3 * t)) :=
    close_fwd_event hc hF hG hcons t (rowF_coord_close hS hx.2)
  have hh2 : CQ c T Fs Gs (fun u z => h2 c u z t) :=
    rowClose_sub (hcol (fI t) (by unfold fI oI; omega)) (rowClose_const_mul hz c.η)
  have hv : CQ c T Fs Gs (fun u z => vv c u z t) := by
    refine rowClose_sub (hcol 1 (by unfold oI; omega)) (rowClose_const_mul (rowClose_sum fun s => ?_) c.η)
    obtain ⟨L, -, hL⟩ := adS_lip hc.β₂pos hc.β₂lt hc.εpos (c := c) (s + 1)
    exact rowClose_vec (fun r => (hS r (by have := r.isLt; have := s.isLt; omega)).2.2.2.2.2.2.1) hL
  have ha : CQ c T Fs Gs (fun u z => c.act (h2 c u z t)) := rowClose_comp hh2 hc.act
  have hout : ToZero (fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws) :=
    avg_close (X := eq c T fun u z => vv c u z t) (X' := iq c T Fs Gs fun u z => vv c u z t)
      (Y := eq c T fun u z => c.act (h2 c u z t)) (Y' := iq c T Fs Gs fun u z => c.act (h2 c u z t))
      hv ha ((rowsLLN hc T hF hG).msBdd (genPL_vv hc t)) (fun _ _ _ => hBa _)
  have hgV : CQ c T Fs Gs (fun u z => gV c u z t) :=
    CQ_dl_mul hc hF hG ht hout ha (genPL_comp (genPL_h2 hc t) hc.act)
  have hdd : CQ c T Fs Gs (fun u z => dd c u z t) := by
    have he : (fun u z => dd c u z t) = fun u z => c.dl (z (3 * t + 1)) * (vv c u z t * c.dact (h2 c u z t)) := by
      funext u z; unfold dd; ring
    rw [he]
    exact CQ_dl_mul hc hF hG ht hout ((rowsLLN hc T hF hG).rowClose_mul_bdd hv (rowClose_comp hh2 hc.dact) (genPL_vv hc t) hBd0
      fun u z => hBd _) (genPL_mul (genPL_vv hc t) (genPL_comp (genPL_h2 hc t) hc.dact))
  exact ⟨hz, hh2, hv, hout, hgV, hdd⟩

lemma steps_close : ∀ t ≤ T, ColsClose c T Fs Gs (fI t) → StepsClose c T Fs Gs t := by
  intro t
  induction t with
  | zero => intro _ _ r hr; omega
  | succ t ih =>
      intro ht hcol
      have hS := ih (by omega) fun s hs => hcol s (by unfold fI at *; omega)
      have hx := step_h1 hc hF hG hS fun s hs => hcol s (by unfold fI at *; omega)
      obtain ⟨hz, hh2, hv, hout, hgV, hdd⟩ := step_mid hc hF hG hcons (by omega) hS
        (fun s hs => hcol s (by unfold fI oI at *; omega)) hx
      have hzb : CQ c T Fs Gs (fun _ z => z (3 * t + 2)) :=
        close_bwd_event hc hF hG hcons t (rowG_coord_close hS hdd)
      have hd1 : CQ c T Fs Gs (fun u z => d1 c u z t) :=
        rowClose_sub (hcol (bI t) (by unfold bI fI; omega)) (rowClose_const_mul hzb c.η)
      intro r hr
      rcases (show r < t ∨ r = t by omega) with h | rfl
      · exact hS r h
      · exact ⟨hx.1, hx.2, hh2, hv, hdd, hd1, hgV, hz, hzb, hout⟩

/-- **Every input of the executed program is close to the ideal one** once the earlier G-vars are. -/
theorem input_close {k : ℕ} (hk : k < K T) (hcol : ColsClose c T Fs Gs k) :
    CQ c T Fs Gs fun u z => phiRow c k u z := by
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 3 = 0
  · have he : (fun u z => phiRow c k u z) = fun u z => x1 c u z ((k - 2) / 3) := by
      funext u z; unfold phiRow; rw [if_pos h0]
    rw [he]
    set t := (k - 2) / 3
    have hkt : k = fI t := by unfold fI; omega
    have hS := steps_close hc hF hG hcons t (by unfold K at hk; unfold fI at hkt; omega)
      fun s hs => hcol s (by omega)
    exact (step_h1 hc hF hG hS fun s hs => hcol s (by omega)).2
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 3 = 2
  · have he : (fun u z => phiRow c k u z) = fun u z => dd c u z ((k - 2) / 3) := by
      funext u z; unfold phiRow; rw [if_neg h0, if_pos h2]
    rw [he]
    set t := (k - 2) / 3
    have hkt : k = bI t := by unfold bI; omega
    have htT : t < T := by unfold K at hk; omega
    have hS := steps_close hc hF hG hcons t htT.le fun s hs => hcol s (by unfold fI at hs; omega)
    have hx := step_h1 hc hF hG hS fun s hs => hcol s (by unfold fI at hs; omega)
    exact (step_mid hc hF hG hcons htT.le hS (fun s hs => hcol s (by unfold oI at hs; omega)) hx).2.2.2.2.2
  · have he : (fun u z => phiRow c k u z) = fun _ _ => 1 := by
      funext u z; unfold phiRow; rw [if_neg h0, if_neg h2]
    rw [he]; exact rowClose_const 1

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close : ColsClose c T Fs Gs (K T) :=
  rows_close (aMat T) aTr (phiRow c) (fun Ws _ hk j => xin_Xexec c T Ws hk.le j)
    (fun Ws _ hk j => xin_ideal c T Fs Gs Ws hk j) fun _ hk hcol => input_close hc hF hG hcons hk hcol

/-- **The executed output moments approach the ideal ones.** -/
theorem out_close {t : ℕ} (ht : t ≤ T) : ToZero fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws := by
  have hcols := gvars_close hc hF hG hcons
  have hS := steps_close hc hF hG hcons t ht fun s hs => hcols s (by unfold fI K at *; omega)
  have hx := step_h1 hc hF hG hS fun s hs => hcols s (by unfold fI K at *; omega)
  exact (step_mid hc hF hG hcons ht hS (fun s hs => hcols s (by unfold oI K at *; omega)) hx).2.2.2.1

end Ind

end TensorEngine.Programs.AdamMlp
