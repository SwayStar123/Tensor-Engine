/- Closeness of the executed and the ideal batch Adam programs: the induction over the training steps.

   With all G-var columns below an instruction close (the hypothesis of the program stability theorem
   `Stab.gvars_msClose'`), every row quantity of the steps it reads is close, and so is its input
   (`input_close`). Step t: hh_t and h1_(t,b) (Adam on U: batch-mean products d1_r act'(h1_r) of a G-var-like factor
   with a bounded one, the Lipschitz Adam map), x1_(t,b), the forward outer events (`close_fwd_event`), h2_(t,b), v_t,
   the outputs f_(t,b) (averages, `avg_close`), ℓ_b'(f_(t,b)) act(h2_(t,b)), δh2_(t,b) = ℓ_b'(f_(t,b)) (v_t act'(h2_(t,b))),
   the transposed outer events and δx1_(t,b). Then every G-var column is close (`gvars_close`) and the executed
   outputs approach the ideal ones (`out_close`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.CloseBase
import TensorEngine.Proofs.Programs.Stability.Program

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open Stab GenX Limits InProb

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-! ### The calculus on row functionals -/

section Calc

lemma CQ_add {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hq' : CQ c T Fs Gs q') :
    CQ c T Fs Gs fun u z => q u z + q' u z :=
  close_add (X := eq c T q) (X' := iq c T Fs Gs q) (Y := eq c T q') (Y' := iq c T Fs Gs q') hq hq'

lemma CQ_sub {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hq' : CQ c T Fs Gs q') :
    CQ c T Fs Gs fun u z => q u z - q' u z :=
  close_sub (X := eq c T q) (X' := iq c T Fs Gs q) (Y := eq c T q') (Y' := iq c T Fs Gs q') hq hq'

lemma CQ_const_mul {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (a : ℝ) :
    CQ c T Fs Gs fun u z => a * q u z :=
  close_const_mul (X := eq c T q) (X' := iq c T Fs Gs q) hq a

lemma CQ_mul_const {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (a : ℝ) :
    CQ c T Fs Gs fun u z => q u z * a := by
  have : (fun u z => q u z * a) = fun u z => a * q u z := by funext u z; exact mul_comm _ _
  rw [this]; exact CQ_const_mul hq a

lemma CQ_div_const {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (a : ℝ) :
    CQ c T Fs Gs fun u z => q u z / a := by
  have : (fun u z => q u z / a) = fun u z => q u z * (1 / a) := by funext u z; exact div_eq_mul_one_div _ _
  rw [this]; exact CQ_mul_const hq _

lemma CQ_comp {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) {g : ℝ → ℝ} (hg : Lip g) :
    CQ c T Fs Gs fun u z => g (q u z) := by
  obtain ⟨L, -, hL⟩ := hg
  exact close_lip (X := eq c T q) (X' := iq c T Fs Gs q) hq hL

lemma CQ_vec {t : ℕ} {Q : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, CQ c T Fs Gs (Q r)) {g : (Fin t → ℝ) → ℝ}
    {L : ℝ} (hg : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) : CQ c T Fs Gs fun u z => g fun r => Q r u z :=
  close_vec_lip (X := fun r => eq c T (Q r)) (X' := fun r => iq c T Fs Gs (Q r)) h hg

lemma CQ_sum {t : ℕ} {Q : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, CQ c T Fs Gs (Q r)) :
    CQ c T Fs Gs fun u z => ∑ r, Q r u z := by
  have hg : ∀ x y : Fin t → ℝ, |(∑ r, x r) - ∑ r, y r| ≤ t * ‖x - y‖ := by
    intro x y
    rw [← sum_sub_distrib]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ r, |x r - y r| ≤ ∑ _r : Fin t, ‖x - y‖ := sum_le_sum fun r _ => by
          rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (x - y) r
      _ = t * ‖x - y‖ := by simp
  exact CQ_vec h (g := fun x => ∑ r, x r) hg

lemma CQ_sum_range (m : ℕ) {Q : ℕ → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ b < m, CQ c T Fs Gs (Q b)) :
    CQ c T Fs Gs fun u z => ∑ b ∈ range m, Q b u z := by
  have : (fun u z => ∑ b ∈ range m, Q b u z) = fun u z => ∑ b : Fin m, Q b u z := by
    funext u z; exact (Fin.sum_univ_eq_sum_range (fun b => Q b u z) m).symm
  rw [this]
  exact CQ_sum (Q := fun b : Fin m => Q b) (fun b => h b b.isLt)

lemma CQ_col (s : ℕ) (h : Close (fun n (Ws : Idx (K c.B d T + 1) n → ℝ) i => aA c T Ws i s)
    (fun n Ws i => idA c T Fs Gs Ws i s)) : CQ c T Fs Gs fun u _ => u s := h

lemma CQ_const (a : ℝ) : CQ c T Fs Gs fun _ _ => a := close_refl _

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hRS : GenX.RankStableG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T))
include hc hF hG hRS

lemma CQ_mul_bdd {q r : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hr : CQ c T Fs Gs r) (hqPL : GenPL q)
    {B : ℝ} (hB : 0 ≤ B) (hrB : ∀ u z, |r u z| ≤ B) : CQ c T Fs Gs fun u z => q u z * r u z :=
  close_mul_bdd (X := eq c T q) (X' := iq c T Fs Gs q) (Y := eq c T r) (Y' := iq c T Fs Gs r) hq hr hB
    (fun _ _ _ => hrB _ _) (fun _ _ _ => hrB _ _) (bdd4_iq hc hF hG hRS q hqPL)

/-- Multiplication by ℓ_b'(f_(t,b)), a scalar of the slot (t ≤ T, b < B). -/
lemma CQ_dl_mul {t b : ℕ} (ht : t ≤ T) (hb : b < c.B)
    (hout : ToZero fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws)
    {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hqPL : GenPL q) :
    CQ c T Fs Gs fun u z => c.dl b (z (eO c.B t b)) * q u z := by
  obtain ⟨L, hL0, hL⟩ := hc.dl b hb
  have hα : ToZero (M := K c.B d T + 1) fun n Ws => c.dl b (outE c T t b n Ws) - c.dl b (outI c T Fs Gs t b n Ws) :=
    toZero_of_le (fun n Ws => (hL _ _).trans (by rw [abs_mul, abs_of_nonneg hL0]))
      (toZero_const_mul hout L)
  have hlim := fI_lim hc hF hG hRS (T := T) t b
  have hα' : BddInProb (M := K c.B d T + 1) fun n Ws => |c.dl b (outI c T Fs Gs t b n Ws)| := by
    refine ToConst.abs_bdd (c := c.dl b (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T)))) ?_
    exact toZero_of_le (fun n Ws => (hL _ _).trans (by rw [abs_mul, abs_of_nonneg hL0])) (toZero_const_mul hlim L)
  have h := close_smul (α := fun n Ws => c.dl b (outE c T t b n Ws)) (α' := fun n Ws => c.dl b (outI c T Fs Gs t b n Ws))
    (X := eq c T q) (X' := iq c T Fs Gs q) hα hα' hq (msBdd_iq hc hF hG hRS q hqPL)
  refine close_of_eq ?_ ?_ h
  · funext n Ws i; show c.dl b (aZ c T Ws i (eO c.B t b)) * _ = _; rw [aZ_out' Ws i hb]
  · funext n Ws i; show c.dl b (idZ c T Fs Gs Ws i (eO c.B t b)) * _ = _; rw [idZ_out Ws i ht hb]

end Calc

/-! ### The induction -/

section Ind

/-- Everything of step t is close. -/
def StepClose (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) (t : ℕ) : Prop :=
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
abbrev StepsClose (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) (t : ℕ) : Prop := ∀ r < t, StepClose c T Fs Gs r

/-- All G-var columns below B are close. -/
abbrev ColsClose (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) (B : ℕ) : Prop := ∀ s < B, CQ c T Fs Gs fun u _ => u s

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hcons : Consistent c T Fs Gs)
  (hRS : GenX.RankStableG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T))
include hc hF hG hcons hRS

lemma rowF_coord_close {t : ℕ} (hS : StepsClose c T Fs Gs t) {b : ℕ} (hx : CQ c T Fs Gs fun u z => x1 c u z t b)
    (e : Fin (t * c.B + t * c.B + 1)) : CQ c T Fs Gs fun u z => rowF c t b u z e := by
  unfold rowF
  have hbB := bOf_lt c.Bpos (e : ℕ)
  by_cases h1 : (e : ℕ) < t * c.B
  · simp only [if_pos h1]
    exact (hS _ (tOf_lt (B := c.B) (p := e) h1)).2.2.2.2.2.1 _ hbB
  simp only [if_neg h1]
  by_cases h2 : (e : ℕ) < t * c.B + t * c.B
  · simp only [if_pos h2]
    have : ((e : ℕ) - t * c.B) / c.B < t := tOf_lt (B := c.B) (p := (e : ℕ) - t * c.B) (by omega)
    exact (hS _ this).2.2.1 _ (Nat.mod_lt _ c.Bpos)
  simp only [if_neg h2]; exact hx

lemma rowG_coord_close {t : ℕ} (hS : StepsClose c T Fs Gs t) {b : ℕ} (hd : CQ c T Fs Gs fun u z => dd c u z t b)
    (e : Fin (t * c.B + t * c.B + 1)) : CQ c T Fs Gs fun u z => rowG c t b u z e := by
  unfold rowG
  by_cases h1 : (e : ℕ) < t * c.B
  · simp only [if_pos h1]
    exact (hS _ (tOf_lt (B := c.B) (p := e) h1)).2.2.2.2.2.1 _ (Nat.mod_lt _ c.Bpos)
  simp only [if_neg h1]
  by_cases h2 : (e : ℕ) < t * c.B + t * c.B
  · simp only [if_pos h2]
    have : ((e : ℕ) - t * c.B) / c.B < t := tOf_lt (B := c.B) (p := (e : ℕ) - t * c.B) (by omega)
    exact (hS _ this).2.2.1 _ (Nat.mod_lt _ c.Bpos)
  simp only [if_neg h2]; exact hd

/-- Stage t of the first layer: hh_t, h1_(t,b), x1_(t,b) are close once the columns below the stage are. -/
lemma step_h1 {t : ℕ} (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (sI c.B d t)) :
    (∀ j, CQ c T Fs Gs fun u z => hh c u z t j) ∧ (∀ b < c.B, CQ c T Fs Gs fun u z => h1 c u z t b) ∧
      (∀ b < c.B, CQ c T Fs Gs fun u z => x1 c u z t b) := by
  obtain ⟨Bd, hBd⟩ := hc.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  have hhq : ∀ j, CQ c T Fs Gs fun u z => hh c u z t j := by
    intro j
    cases t with
    | zero =>
        have : (fun u z => hh c u z 0 j) = fun (u : ℕ → ℝ) (_ : ℕ → ℝ) => u j := by
          funext u z; exact hh_zero c u z j
        rw [this]; exact hcol j (by unfold sI; omega)
    | succ t =>
        have he : (fun u z => hh c u z (t + 1) j) = fun u z => hh c u z t j
            - c.η * adS c (fun r : Fin (t + 1) =>
              (∑ b ∈ range c.B, d1 c u z r b * c.dact (h1of c (hh c u z r) b) * c.xs b j) / c.B) := by
          funext u z; exact hh_succ c u z t j
        rw [he]
        obtain ⟨L, -, hL⟩ := AdamMlp.adS_lip hc.β₂pos hc.β₂lt hc.εpos (c := c.ad) (t + 1)
        refine CQ_sub ((hS t (Nat.lt_succ_self t)).1 j) (CQ_const_mul (CQ_vec (fun r => ?_) hL) _)
        refine CQ_div_const (CQ_sum_range _ fun b hb => ?_) _
        have hr := hS r (by have := r.isLt; omega)
        refine CQ_mul_const (CQ_mul_bdd hc hF hG hRS (hr.2.2.2.2.2.2.1 b hb) (CQ_comp (hr.2.1 b hb) hc.dact)
          (genPL_d1 hc r b) hBd0 fun u z => hBd _) _
  have hh1q : ∀ b < c.B, CQ c T Fs Gs fun u z => h1 c u z t b := by
    intro b _
    have : (fun u z => h1 c u z t b) = fun u z => ∑ j : Fin d, c.xs b j * hh c u z t j := rfl
    rw [this]
    exact CQ_sum fun j => CQ_const_mul (hhq j) _
  exact ⟨hhq, hh1q, fun b hb => CQ_comp (hh1q b hb) hc.act⟩

/-- The forward outer event of slot (t, b) is close. -/
lemma step_F {t b : ℕ} (hb : b < c.B) (hS : StepsClose c T Fs Gs t) (hx : CQ c T Fs Gs fun u z => x1 c u z t b) :
    CQ c T Fs Gs fun _ z => z (eF c.B t b) :=
  close_fwd_event hc hF hG hRS hcons t b hb (rowF_coord_close hc hF hG hcons hRS hS hx)

/-- v_t is close once the columns below the stage are. -/
lemma step_vv {t : ℕ} (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (sI c.B d t)) :
    CQ c T Fs Gs fun u z => vv c u z t := by
  refine CQ_sub (hcol d (by unfold sI; omega)) (CQ_const_mul (CQ_sum fun s => ?_) c.η)
  obtain ⟨L, -, hL⟩ := AdamMlp.adS_lip hc.β₂pos hc.β₂lt hc.εpos (c := c.ad) (s + 1)
  exact CQ_vec (fun r => (hS r (by have := r.isLt; have := s.isLt; omega)).2.2.2.2.2.2.2.1) hL

/-- The slot-(t, b) quantities that need the columns up to fI t b: h2, the output, ℓ'(f) act(h2), δh2. -/
lemma step_mid {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hS : StepsClose c T Fs Gs t)
    (hcol : ColsClose c T Fs Gs (oI c.B d t b)) (hz : CQ c T Fs Gs fun _ z => z (eF c.B t b))
    (hv : CQ c T Fs Gs fun u z => vv c u z t) :
    CQ c T Fs Gs (fun u z => h2 c u z t b) ∧ ToZero (fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws) ∧
      CQ c T Fs Gs (fun u z => c.dl b (z (eO c.B t b)) * c.act (h2 c u z t b)) ∧
      CQ c T Fs Gs (fun u z => dd c u z t b) := by
  obtain ⟨Ba, hBa⟩ := hc.actB
  obtain ⟨Bd, hBd⟩ := hc.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  have hh2 : CQ c T Fs Gs (fun u z => h2 c u z t b) :=
    CQ_sub (hcol (fI c.B d t b) (by unfold fI oI; omega)) (CQ_const_mul hz c.η)
  have hout : ToZero (fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws) :=
    avg_close (X := eq c T fun u z => vv c u z t) (X' := iq c T Fs Gs fun u z => vv c u z t)
      (Y := eq c T fun u z => c.act (h2 c u z t b)) (Y' := iq c T Fs Gs fun u z => c.act (h2 c u z t b))
      hv (CQ_comp hh2 hc.act) (msBdd_iq hc hF hG hRS _ (genPL_vv hc t)) (fun _ _ _ => hBa _)
  have hgV : CQ c T Fs Gs (fun u z => c.dl b (z (eO c.B t b)) * c.act (h2 c u z t b)) :=
    CQ_dl_mul hc hF hG hRS ht hb hout (CQ_comp hh2 hc.act) (genPL_comp (genPL_h2 hc t b) hc.act)
  have hdd : CQ c T Fs Gs (fun u z => dd c u z t b) := by
    have he : (fun u z => dd c u z t b) = fun u z => c.dl b (z (eO c.B t b)) * (vv c u z t * c.dact (h2 c u z t b)) := by
      funext u z; unfold dd; ring
    rw [he]
    exact CQ_dl_mul hc hF hG hRS ht hb hout (CQ_mul_bdd hc hF hG hRS hv (CQ_comp hh2 hc.dact) (genPL_vv hc t) hBd0
      fun u z => hBd _) (genPL_mul (genPL_vv hc t) (genPL_comp (genPL_h2 hc t b) hc.dact))
  exact ⟨hh2, hout, hgV, hdd⟩

lemma steps_close : ∀ t ≤ T + 1, ColsClose c T Fs Gs (sI c.B d t) → StepsClose c T Fs Gs t := by
  intro t
  induction t with
  | zero => intro _ _ r hr; omega
  | succ t ih =>
      intro ht hcol
      have hcol' : ColsClose c T Fs Gs (sI c.B d t) := fun s hs => hcol s (lt_of_lt_of_le hs (sI_mono (by omega)))
      have hS := ih (by omega) hcol'
      obtain ⟨hhh, hh1, hx⟩ := step_h1 hc hF hG hcons hRS hS hcol'
      have hv := step_vv hc hF hG hcons hRS hS hcol'
      have hmid : ∀ b < c.B, CQ c T Fs Gs (fun u z => h2 c u z t b) ∧
          ToZero (fun n Ws => outE c T t b n Ws - outI c T Fs Gs t b n Ws) ∧
          CQ c T Fs Gs (fun u z => c.dl b (z (eO c.B t b)) * c.act (h2 c u z t b)) ∧
          CQ c T Fs Gs (fun u z => dd c u z t b) := fun b hb =>
        step_mid hc hF hG hcons hRS (by omega) hb hS
          (fun s hs => hcol s (lt_of_lt_of_le hs (by have := fI_succ_le (B := c.B) (d := d) (r := t) (s := t) (b := b) le_rfl hb; unfold oI fI at *; omega)))
          (step_F hc hF hG hcons hRS hb hS (hx b hb)) hv
      have hzb : ∀ b < c.B, CQ c T Fs Gs (fun _ z => z (eB c.B t b)) := fun b hb =>
        close_bwd_event hc hF hG hRS hcons t b hb (rowG_coord_close hc hF hG hcons hRS hS (hmid b hb).2.2.2)
      intro r hr
      rcases (show r < t ∨ r = t by omega) with h | rfl
      · exact hS r h
      · refine ⟨hhh, hh1, hx, fun b hb => (hmid b hb).1, hv, fun b hb => (hmid b hb).2.2.2, fun b hb => ?_, ?_,
          fun b hb => step_F hc hF hG hcons hRS hb hS (hx b hb), hzb, fun b hb => (hmid b hb).2.1⟩
        · exact CQ_sub (hcol (bI c.B d r b) (bI_lt_sI (Nat.lt_succ_self r) hb))
            (CQ_const_mul (hzb b hb) c.η)
        · have : (fun u z => gV c u z r) = fun u z =>
              (∑ b ∈ range c.B, c.dl b (z (eO c.B r b)) * c.act (h2 c u z r b)) / c.B := rfl
          rw [this]
          exact CQ_div_const (CQ_sum_range _ fun b hb => (hmid b hb).2.2.1) _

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
      funext u z; unfold phiRow; rw [if_pos h0]
    rw [he]
    have hkt : k = fI c.B d t b := by unfold fI; omega
    have htT : t ≤ T := by
      unfold K at hk
      by_contra hcon
      have : (T + 1) * c.B ≤ t * c.B := Nat.mul_le_mul_right c.B (by omega)
      omega
    have hS := steps_close hc hF hG hcons hRS t (Nat.le_succ_of_le htT) fun s hs => hcol s (by have := sI_le_fI (B := c.B) (d := d) t b; omega)
    exact (step_h1 hc hF hG hcons hRS hS fun s hs => hcol s (by have := sI_le_fI (B := c.B) (d := d) t b; omega)).2.2 b hbB
  by_cases h2 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2
  · have he : (fun u z => phiRow c k u z) = fun u z => dd c u z t b := by
      funext u z; unfold phiRow; rw [if_neg h0, if_pos h2]
    rw [he]
    have hkt : k = bI c.B d t b := by unfold bI; omega
    have htT : t ≤ T := by
      unfold K at hk
      by_contra hcon
      have : (T + 1) * c.B ≤ t * c.B := Nat.mul_le_mul_right c.B (by omega)
      omega
    have hs := sI_le_fI (B := c.B) (d := d) t b
    have hcol1 : ColsClose c T Fs Gs (sI c.B d t) := fun s hs' => hcol s (by unfold fI bI at *; unfold sI at *; omega)
    have hS := steps_close hc hF hG hcons hRS t (Nat.le_succ_of_le htT) hcol1
    obtain ⟨-, -, hx⟩ := step_h1 hc hF hG hcons hRS hS hcol1
    exact (step_mid hc hF hG hcons hRS htT hbB hS (fun s hs' => hcol s (by unfold oI at hs'; unfold bI at hkt; omega))
      (step_F hc hF hG hcons hRS hbB hS (hx b hbB)) (step_vv hc hF hG hcons hRS hS hcol1)).2.2.2
  · have he : (fun u z => phiRow c k u z) = fun _ _ => 1 := by
      funext u z; unfold phiRow; rw [if_neg h0, if_neg h2]
    rw [he]; exact CQ_const 1

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close : ColsClose c T Fs Gs (K c.B d T) := by
  have h := gvars_msClose' (aMat c.B d T) (aTr d) (Xexec c) (idX c Fs Gs) (K c.B d T) fun k hk hprev => by
    have hcol : ColsClose c T Fs Gs k := fun s hs => by
      have := hprev ⟨s, by omega⟩ hs
      refine close_of_eq ?_ ?_ this <;> funext n Ws i
      · show eg _ s = _; simp only [eg, dif_pos (show s < K c.B d T by omega)]
      · show eg _ s = _; simp only [eg, dif_pos (show s < K c.B d T by omega)]
    have hin := input_close hc hF hG hcons hRS hk hcol
    refine close_of_eq ?_ ?_ hin
    · funext n Ws j; exact (xin_Xexec c T Ws hk.le j)
    · funext n Ws j; exact (xin_ideal c T Fs Gs Ws hk.le j)
  intro s hs
  refine close_of_eq ?_ ?_ (h ⟨s, hs⟩) <;> funext n Ws i
  · show eg _ s = _; simp only [eg, dif_pos hs]
  · show eg _ s = _; simp only [eg, dif_pos hs]

/-- Everything of steps ≤ T is close. -/
theorem stepClose_all {t : ℕ} (ht : t ≤ T) : StepClose c T Fs Gs t := by
  have hcols := gvars_close hc hF hG hcons hRS
  have hS := steps_close hc hF hG hcons hRS (t + 1) (by omega) fun s hs => hcols s (lt_of_lt_of_le hs (sI_mono (by omega)))
  exact hS t (Nat.lt_succ_self t)

end Ind

end TensorEngine.Programs.AdamBatch
