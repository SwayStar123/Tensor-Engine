/- Closeness of the executed and the ideal batch Adam programs: the induction over the training steps.

   With all G-var columns below an instruction close (the hypothesis of the program stability theorem
   `Stab.gvars_msClose`), every row quantity of the steps it reads is close, and so is its input
   (`input_close`). Step t: hh_t and h1_(t,b) (Adam on U: batch-mean products d1_r act'(h1_r) of a G-var-like factor
   with the bounded act' of a close pre-activation without atoms at the kinks, `CQ_dact`, the Lipschitz Adam map),
   x1_(t,b), the forward outer events (`close_fwd_event`), h2_(t,b), v_t, the outputs f_(t,b) (averages of a product
   of two unbounded close factors, `RowsLLN.avg_mul_close`; they tend to the limit m* the frozen ideal events read,
   `mStar_oI`), ℓ_b'(f_(t,b)) act(h2_(t,b)), δh2_(t,b) = ℓ_b'(f_(t,b)) (v_t act'(h2_(t,b))), the transposed outer
   events and δx1_(t,b). Then every G-var column is close (`gvars_close`) and the executed outputs approach the ideal
   ones (`out_close`). act need not be bounded. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.CloseBase

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open Stab GenX Limits InProb

variable {d : ℕ} {c : Cfg d} [AdamMlp.Plan c.ad] {T : ℕ} {e : NonSmooth.PExpr 1} {Fs Gs : OuterFns c.B}

/-- Multiplication by ℓ_b'(f_(t,b)), a scalar of the slot (t ≤ T, b < B). -/
lemma CQ_dl_mul (H : PwHyp c T e Fs Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B)
    (hout : ToZero fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws)
    {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hqP : GenPW c T Fs Gs q) :
    CQ c T Fs Gs fun u z => c.dl b (z (eO c.B t b)) * q u z := by
  have hm : ToConst (outE c T t b) (mStar c T Fs Gs (oI c.B d t b)) := by
    rw [mStar_oI H.pair ht hb]
    exact ToConst.of_toZero (fI_lim H ht hb) hout
  exact (rowsLLN H).rowClose_mul_lip hq hqP hm (fun _ Ws i => aZ_out' Ws i hb)
    (fun _ Ws i => idZ_out Ws i hb) (H.hc.dl b hb)

/-! ### The induction -/

section Ind

/-- Everything of step t is close. -/
def StepClose (c : Cfg d) [AdamMlp.Plan c.ad] (T : ℕ) (Fs Gs : OuterFns c.B) (t : ℕ) : Prop :=
  (∀ j, CQ c T Fs Gs fun u z => hh c u z t j) ∧
  (∀ b < c.B, CQ c T Fs Gs fun u z => h1 c u z t b) ∧
  (∀ b < c.B, CQ c T Fs Gs fun u z => x1 c u z t b) ∧
  (∀ b < c.B, CQ c T Fs Gs fun u z => h2 c u z t b) ∧
  CQ c T Fs Gs (fun u z => vv c u z t) ∧
  (∀ b < c.B, CQ c T Fs Gs fun u z => dd c u z t b) ∧
  (∀ b < c.B, CQ c T Fs Gs fun u z => d1 c u z t b) ∧
  CQ c T Fs Gs (fun u z => gV c u z t) ∧
  (∀ b < c.B, CQ c T Fs Gs fun _ z => z (eF c.B t b)) ∧
  (∀ b < c.B, CQ c T Fs Gs fun _ z => z (eB c.B t b)) ∧
  (∀ b < c.B, ToZero fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws)

/-- Everything of the steps before t is close. -/
abbrev StepsClose (c : Cfg d) [AdamMlp.Plan c.ad] (T : ℕ) (Fs Gs : OuterFns c.B) (t : ℕ) : Prop := ∀ r < t, StepClose c T Fs Gs r

/-- All G-var columns below B are close. -/
abbrev ColsClose (c : Cfg d) [AdamMlp.Plan c.ad] (T : ℕ) (Fs Gs : OuterFns c.B) (B : ℕ) : Prop := ∀ s < B, CQ c T Fs Gs fun u _ => u s

variable (H : PwHyp c T e Fs Gs) (hcons : Consistent c T Fs Gs)
include H hcons

omit H hcons in
lemma rowF_coord_close {t : ℕ} (hS : StepsClose c T Fs Gs t) {b : ℕ} (hx : CQ c T Fs Gs fun u z => x1 c u z t b)
    (e : Fin (t * c.B + t * c.B + 1)) : CQ c T Fs Gs fun u z => rowF c t b u z e := by
  unfold rowF
  have hbB := bOf_lt c.Bpos (e : ℕ)
  by_cases h1 : (e : ℕ) < t * c.B
  · simp only [ite_eq_left h1]
    exact (hS _ (tOf_lt (B := c.B) (p := e) h1)).2.2.2.2.2.1 _ hbB
  simp only [ite_eq_right h1]
  by_cases h2 : (e : ℕ) < t * c.B + t * c.B
  · simp only [ite_eq_left h2]
    have : ((e : ℕ) - t * c.B) / c.B < t := tOf_lt (B := c.B) (p := (e : ℕ) - t * c.B) (by omega)
    exact (hS _ this).2.2.1 _ (Nat.mod_lt _ c.Bpos)
  simp only [ite_eq_right h2]
  exact hx

omit H hcons in
lemma rowG_coord_close {t : ℕ} (hS : StepsClose c T Fs Gs t) {b : ℕ} (hd : CQ c T Fs Gs fun u z => dd c u z t b)
    (e : Fin (t * c.B + t * c.B + 1)) : CQ c T Fs Gs fun u z => rowG c t b u z e := by
  unfold rowG
  by_cases h1 : (e : ℕ) < t * c.B
  · simp only [ite_eq_left h1]
    exact (hS _ (tOf_lt (B := c.B) (p := e) h1)).2.2.2.2.2.1 _ (Nat.mod_lt _ c.Bpos)
  simp only [ite_eq_right h1]
  by_cases h2 : (e : ℕ) < t * c.B + t * c.B
  · simp only [ite_eq_left h2]
    have : ((e : ℕ) - t * c.B) / c.B < t := tOf_lt (B := c.B) (p := (e : ℕ) - t * c.B) (by omega)
    exact (hS _ this).2.2.1 _ (Nat.mod_lt _ c.Bpos)
  simp only [ite_eq_right h2]
  exact hd

omit hcons in
/-- Stage t of the first layer: hh_t, h1_(t,b), x1_(t,b) are close once the columns below the stage are. -/
lemma step_h1 {t : ℕ} (ht : t ≤ T) (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (sI c.B d t)) :
    (∀ j, CQ c T Fs Gs fun u z => hh c u z t j) ∧ (∀ b < c.B, CQ c T Fs Gs fun u z => h1 c u z t b) ∧
      (∀ b < c.B, CQ c T Fs Gs fun u z => x1 c u z t b) := by
  obtain ⟨Bd, hBd⟩ := H.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  have hhq : ∀ j, CQ c T Fs Gs fun u z => hh c u z t j := by
    intro j
    cases t with
    | zero =>
        have : (fun u z => hh c u z 0 j) = fun (u : ℕ → ℝ) (_ : ℕ → ℝ) => u j := by
          funext u z
          exact hh_zero c u z j
        rw [this]
        exact hcol j (by unfold sI; omega)
    | succ t =>
        have he : (fun u z => hh c u z (t + 1) j) = fun u z => AdamMlp.uCarry c.ad 1 (hh c u z t j)
            - c.η * AdamMlp.uDir c.ad t (fun r : Fin (t + 1) =>
              (∑ b ∈ range c.B, d1 c u z r b * c.dact (h1of c (hh c u z r) b) * c.xs b j) / c.B) := by
          funext u z
          exact hh_succ c u z t j
        simp only [he, AdamMlp.uCarry_eq]
        obtain ⟨-, L, -, hL⟩ := H.hc.ad.input t
        refine rowClose_sub (rowClose_const_mul ((hS t (Nat.lt_succ_self t)).1 j) _) (rowClose_const_mul (rowClose_vec (fun r => ?_) hL) _)
        refine rowClose_div_const (rowClose_fsum _ fun b hb => ?_) _
        have hbB := mem_range.1 hb
        have hr := hS r (by have := r.isLt; omega)
        have hrT : (r : ℕ) < T := by
          have := r.isLt
          omega
        refine rowClose_mul_const ((rowsLLN H).rowClose_mul_bdd (hr.2.2.2.2.2.2.1 b hbB)
          (CQ_dact H (hr.2.1 b hbB) (genPW_h1 H hrT.le b) ((H.hk b hbB).1 r hrT)) (genPW_d1 H hrT.le hbB) hBd0
          fun u z => hBd _) _
  have hh1q : ∀ b < c.B, CQ c T Fs Gs fun u z => h1 c u z t b := by
    intro b _
    have : (fun u z => h1 c u z t b) = fun u z => ∑ j : Fin d, c.xs b j * hh c u z t j := rfl
    rw [this]
    exact rowClose_sum fun j => rowClose_const_mul (hhq j) _
  exact ⟨hhq, hh1q, fun b hb => rowClose_comp (hh1q b hb) H.hc.act⟩

/-- The forward outer event of slot (t, b) is close. -/
lemma step_F {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hS : StepsClose c T Fs Gs t)
    (hx : CQ c T Fs Gs fun u z => x1 c u z t b) : CQ c T Fs Gs fun _ z => z (eF c.B t b) :=
  close_fwd_event H hcons ht hb (rowF_coord_close hS hx)

omit hcons in
/-- v_t is close once the columns below the stage are. -/
lemma step_vv {t : ℕ} (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (sI c.B d t)) :
    CQ c T Fs Gs fun u z => vv c u z t := by
  simp only [vv, AdamMlp.vCarry_eq]
  refine rowClose_sub (rowClose_const_mul (hcol d (by unfold sI; omega)) _)
    (rowClose_const_mul (rowClose_sum fun s => rowClose_const_mul ?_ _) c.η)
  obtain ⟨-, L, -, hL⟩ := H.hc.ad.readout s
  exact rowClose_vec (fun r => (hS r (by have := r.isLt; have := s.isLt; omega)).2.2.2.2.2.2.2.1) hL

omit hcons in
/-- The slot-(t, b) quantities that need the columns up to fI t b: h2, the output, ℓ'(f) act(h2), δh2. -/
lemma step_mid {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hcol : ColsClose c T Fs Gs (oI c.B d t b))
    (hz : CQ c T Fs Gs fun _ z => z (eF c.B t b))
    (hv : CQ c T Fs Gs fun u z => vv c u z t) :
    CQ c T Fs Gs (fun u z => h2 c u z t b) ∧ ToZero (fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws) ∧
      CQ c T Fs Gs (fun u z => c.dl b (z (eO c.B t b)) * c.act (h2 c u z t b)) ∧
      CQ c T Fs Gs (fun u z => dd c u z t b) := by
  obtain ⟨Bd, hBd⟩ := H.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  have hh2 : CQ c T Fs Gs (fun u z => h2 c u z t b) :=
    by
      simp only [h2, AdamMlp.mCarry_eq]
      exact rowClose_sub (rowClose_const_mul (hcol (fI c.B d t b) (by unfold fI oI; omega)) _)
        (rowClose_const_mul hz c.η)
  have hAct : GenPW c T Fs Gs (fun u z => c.act (h2 c u z t b)) := (genPW_h2 H ht hb).fn H.hc.act
  have ha : CQ c T Fs Gs (fun u z => c.act (h2 c u z t b)) := rowClose_comp hh2 H.hc.act
  have hout : ToZero (fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws) :=
    (rowsLLN H).avg_mul_close hv ha (genPW_vv H ht) hAct
  have hgV : CQ c T Fs Gs (fun u z => c.dl b (z (eO c.B t b)) * c.act (h2 c u z t b)) :=
    CQ_dl_mul H ht hb hout ha hAct
  have hdd : CQ c T Fs Gs (fun u z => dd c u z t b) := by
    have he : (fun u z => dd c u z t b)
        = fun u z => c.dl b (z (eO c.B t b)) * (vv c u z t * c.dact (h2 c u z t b)) := by
      funext u z
      unfold dd
      ring
    rw [he]
    have hk := (H.hk b hb).2 t ht
    exact CQ_dl_mul H ht hb hout ((rowsLLN H).rowClose_mul_bdd hv (CQ_dact H hh2 (genPW_h2 H ht hb) hk)
      (genPW_vv H ht) hBd0 fun u z => hBd _)
      ((genPW_vv H ht).mul (genPW_dact H (genPW_h2 H ht hb) hk))
  exact ⟨hh2, hout, hgV, hdd⟩

lemma steps_close : ∀ t ≤ T + 1, ColsClose c T Fs Gs (sI c.B d t) → StepsClose c T Fs Gs t := by
  intro t
  induction t with
  | zero =>
      intro _ _ r hr
      omega
  | succ t ih =>
      intro ht hcol
      have hcol' : ColsClose c T Fs Gs (sI c.B d t) := fun s hs => hcol s (lt_of_lt_of_le hs (sI_mono (by omega)))
      have hS := ih (by omega) hcol'
      obtain ⟨hhh, hh1, hx⟩ := step_h1 H (by omega) hS hcol'
      have hv := step_vv H hS hcol'
      have hmid : ∀ b < c.B, CQ c T Fs Gs (fun u z => h2 c u z t b) ∧
          ToZero (fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws) ∧
          CQ c T Fs Gs (fun u z => c.dl b (z (eO c.B t b)) * c.act (h2 c u z t b)) ∧
          CQ c T Fs Gs (fun u z => dd c u z t b) := fun b hb =>
        step_mid H (by omega) hb
          (fun s hs => hcol s (lt_of_lt_of_le hs (by have := fI_succ_le (B := c.B) (d := d) (r := t) (s := t) (b := b) le_rfl hb; unfold oI fI at *; omega)))
          (step_F H hcons (by omega) hb hS (hx b hb)) hv
      have hzb : ∀ b < c.B, CQ c T Fs Gs (fun _ z => z (eB c.B t b)) := fun b hb =>
        close_bwd_event H hcons (by omega) hb (rowG_coord_close hS (hmid b hb).2.2.2)
      intro r hr
      rcases (show r < t ∨ r = t by omega) with h | rfl
      · exact hS r h
      · refine ⟨hhh, hh1, hx, fun b hb => (hmid b hb).1, hv, fun b hb => (hmid b hb).2.2.2, fun b hb => ?_, ?_,
          fun b hb => step_F H hcons (by omega) hb hS (hx b hb), hzb, fun b hb => (hmid b hb).2.1⟩
        · simp only [d1, AdamMlp.mCarry_eq]
          exact rowClose_sub (rowClose_const_mul (hcol (bI c.B d r b) (bI_lt_sI (Nat.lt_succ_self r) hb)) _)
            (rowClose_const_mul (hzb b hb) c.η)
        · have : (fun u z => gV c u z r) = fun u z =>
              (∑ b ∈ range c.B, c.dl b (z (eO c.B r b)) * c.act (h2 c u z r b)) / c.B := rfl
          rw [this]
          exact rowClose_div_const (rowClose_fsum _ fun b hb => (hmid b (mem_range.1 hb)).2.2.1) _

/-- **Every input of the executed program is close to the ideal one** once the earlier G-vars are. -/
theorem input_close {k : ℕ} (hk : k < K c.B d T) (hcol : ColsClose c T Fs Gs k) :
    CQ c T Fs Gs fun u z => phiRow c k u z := by
  have hdec := slot_decomp c.B ((k - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((k - (d + 1)) / 3)
  have hbB := bOf_lt c.Bpos ((k - (d + 1)) / 3)
  set t := tOf c.B ((k - (d + 1)) / 3) with ht
  set b := bOf c.B ((k - (d + 1)) / 3) with hb
  by_cases h0 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 0
  · have he : (fun u z => phiRow c k u z) = fun u z => x1 c u z t b := by
      funext u z
      unfold phiRow
      rw [ite_eq_left h0]
    rw [he]
    have hkt : k = fI c.B d t b := by
      unfold fI
      omega
    have htT : t ≤ T := by
      unfold K at hk
      by_contra hcon
      have : (T + 1) * c.B ≤ t * c.B := Nat.mul_le_mul_right c.B (by omega)
      omega
    have hS := steps_close H hcons t (Nat.le_succ_of_le htT) fun s hs => hcol s (by have := sI_le_fI (B := c.B) (d := d) t b; omega)
    exact (step_h1 H htT hS fun s hs => hcol s (by have := sI_le_fI (B := c.B) (d := d) t b; omega)).2.2 b hbB
  by_cases h2 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2
  · have he : (fun u z => phiRow c k u z) = fun u z => dd c u z t b := by
      funext u z
      unfold phiRow
      rw [ite_eq_right h0, ite_eq_left h2]
    rw [he]
    have hkt : k = bI c.B d t b := by
      unfold bI
      omega
    have htT : t ≤ T := by
      unfold K at hk
      by_contra hcon
      have : (T + 1) * c.B ≤ t * c.B := Nat.mul_le_mul_right c.B (by omega)
      omega
    have hs := sI_le_fI (B := c.B) (d := d) t b
    have hcol1 : ColsClose c T Fs Gs (sI c.B d t) := fun s hs' => hcol s (by unfold fI bI at *; unfold sI at *; omega)
    have hS := steps_close H hcons t (Nat.le_succ_of_le htT) hcol1
    obtain ⟨-, -, hx⟩ := step_h1 H htT hS hcol1
    exact (step_mid H htT hbB (fun s hs' => hcol s (by unfold oI at hs'; unfold bI at hkt; omega))
      (step_F H hcons htT hbB hS (hx b hbB)) (step_vv H hS hcol1)).2.2.2
  · have he : (fun u z => phiRow c k u z) = fun _ _ => 1 := by
      funext u z
      unfold phiRow
      rw [ite_eq_right h0, ite_eq_right h2]
    rw [he]
    exact rowClose_const 1

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close : ColsClose c T Fs Gs (K c.B d T) :=
  rows_close (aMat c.B d T) (aTr d) (phiRow c) (fun Ws _ hk j => xin_Xexec c T Ws hk.le j)
    (fun Ws _ hk j => xin_ideal c T Fs Gs Ws hk j) fun _ hk hcol => input_close H hcons hk hcol

/-- Everything of steps ≤ T is close. -/
theorem stepClose_all {t : ℕ} (ht : t ≤ T) : StepClose c T Fs Gs t := by
  have hcols := gvars_close H hcons
  have hS := steps_close H hcons (t + 1) (by omega) fun s hs => hcols s (lt_of_lt_of_le hs (sI_mono (by omega)))
  exact hS t (Nat.lt_succ_self t)

end Ind

end TensorEngine.Programs.AdamBatch
