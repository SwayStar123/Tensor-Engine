/- Closeness of the executed and the ideal batch Adam programs, row quantity by row quantity: the setting (an
   instance of `GenX.FrozenClose`, as `AdamMlp.CloseBase`).

   `CQ q`: q is close on the executed and the frozen ideal rows (`GenX.RowClose`). The ideal rows obey the LLN for row
   functionals (`rowsLLN`). The outer events are close (`close_fwd_event`, `close_bwd_event`) once the row
   coordinates they read are (`GenX.RowsLLN.outer_close`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.Exec
import TensorEngine.Proofs.AdamBatch.IdealProg
import TensorEngine.Proofs.Programs.Degenerate.FrozenClose

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open Stab GenX Limits InProb

variable {d : ℕ} (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B)

/-- A row functional evaluated on the executed rows and on the ideal rows. -/
abbrev eq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K c.B d T + 1) := fun _ Ws i => q (aA c T Ws i) (aZ c T Ws i)
abbrev iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K c.B d T + 1) :=
  fun _ Ws i => q (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)

/-- The executed and the ideal values of q are close in mean square. -/
abbrev CQ (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  RowClose (fun _ Ws => aA c T Ws) (fun _ Ws => aZ c T Ws) (fun _ Ws => idA c T Fs Gs Ws) (fun _ Ws => idZ c T Fs Gs Ws) q

/-- The executed and the ideal output moments f_(t,b). -/
def outE (t b : ℕ) : RV (K c.B d T + 1) := fun n Ws =>
  (∑ l, vv c (aA c T Ws l) (aZ c T Ws l) t * c.act (h2 c (aA c T Ws l) (aZ c T Ws l) t b)) / n
def outI (t b : ℕ) : RV (K c.B d T + 1) := fun n Ws =>
  (∑ l, vv c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t
    * c.act (h2 c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t b)) / n

variable {c T Fs Gs}

/-! ### Events of the two programs -/

lemma aZ_out' {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    aZ c T Ws i (eO c.B t b) = outE c T t b n Ws :=
  aZ_out c T Ws i hb

/-- The ideal output event is the limit output m*_(oI t b) (the program is frozen). -/
lemma idZ_out {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    idZ c T Fs Gs Ws i (eO c.B t b) = mStar c T Fs Gs (oI c.B d t b) :=
  idealZ_eO _ _ hb

lemma aZ_fwd' {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    aZ c T Ws i (eF c.B t b) = (∑ j, QF c t (rowF c t b (aA c T Ws i) (aZ c T Ws i))
      (rowF c t b (aA c T Ws j) (aZ c T Ws j))) / n := by
  rw [aZ_fwd c T Ws i hb]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [sum_qW]
  unfold QF
  rw [rowF_iC]

lemma aZ_bwd' {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (j : Fin n) {t b : ℕ} (hb : b < c.B) :
    aZ c T Ws j (eB c.B t b) = (∑ l, QG c t (rowG c t b (aA c T Ws j) (aZ c T Ws j))
      (rowG c t b (aA c T Ws l) (aZ c T Ws l))) / n := by
  rw [aZ_bwd c T Ws j hb]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [sum_qW' (b := b)]
  unfold QG
  rw [rowG_iC, pairP_swap]

lemma outerLim_congrF {t : ℕ} (Φ : (Fin (K c.B d T) → ℝ) → Fin (t * c.B + t * c.B + 1) → ℝ)
    {u u' : Fin (t * c.B + t * c.B + 1) → ℝ} (h : ∀ s b', u (iA c.B t s b') = u' (iA c.B t s b')) :
    Outer.outerLim (stdPi (K c.B d T)) Φ (QF c t) u = Outer.outerLim (stdPi (K c.B d T)) Φ (QF c t) u' := by
  unfold Outer.outerLim; congr 1; funext ξ; exact QF_congr t h _

lemma outerLim_congrG {t : ℕ} (Φ : (Fin (K c.B d T) → ℝ) → Fin (t * c.B + t * c.B + 1) → ℝ)
    {u u' : Fin (t * c.B + t * c.B + 1) → ℝ} (h : ∀ s b', u (iB c.B t s b') = u' (iB c.B t s b')) :
    Outer.outerLim (stdPi (K c.B d T)) Φ (QG c t) u = Outer.outerLim (stdPi (K c.B d T)) Φ (QG c t) u' := by
  unfold Outer.outerLim; congr 1; funext ξ; exact QG_congr t h _

lemma histD_iA (u z : ℕ → ℝ) (t : ℕ) (s : Fin t) (b' : Fin c.B) :
    histD c u z t ⟨s * c.B + b', by have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt; omega⟩
      = dd c u z s b' := by
  unfold histD
  simp only [slot_div b'.isLt, slot_mod b'.isLt]

lemma histX_iB (u z : ℕ → ℝ) (t : ℕ) (s : Fin t) (b' : Fin c.B) :
    histX c u z t ⟨s * c.B + b', by have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt; omega⟩
      = x1 c u z s b' := by
  unfold histX
  simp only [slot_div b'.isLt, slot_mod b'.isLt]

lemma idZ_fwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ}
    (hb : b < c.B) :
    idZ c T Fs Gs Ws i (eF c.B t b) = Outer.outerLim (stdPi (K c.B d T)) (PhiF c T Fs Gs t b) (QF c t)
      (rowF c t b (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_pos (by unfold eF; omega), show eF c.B t b / 3 = t * c.B + b by unfold eF; omega, tOf_slot hb, bOf_slot hb,
    hcons.1 t b hb]
  unfold Fform
  exact outerLim_congrF _ fun s b' => by rw [embA_iA, histD_iA, rowF_iA]

lemma idZ_bwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (j : Fin n) {t b : ℕ}
    (hb : b < c.B) :
    idZ c T Fs Gs Ws j (eB c.B t b) = Outer.outerLim (stdPi (K c.B d T)) (PhiG c T Fs Gs t b) (QG c t)
      (rowG c t b (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by unfold eB; omega), if_neg (by unfold eB; omega),
    show eB c.B t b / 3 = t * c.B + b by unfold eB; omega, tOf_slot hb, bOf_slot hb, hcons.2 t b hb]
  unfold Gform
  exact outerLim_congrG _ fun s b' => by rw [embB_iB, histX_iB, rowG_iB]

/-! ### Ideal-PL row functionals and the control of the ideal side -/

section Ideal

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)

lemma genPL_hh (hc : Reg c) (t : ℕ) (j : Fin d) : GenPL fun u z => hh c u z t j := fun _ _ _ hU hZ =>
  plx_hh hc hU (E := 3 * (t * c.B)) (fun e _ => hZ e) t le_rfl j
lemma genPL_h1 (hc : Reg c) (t b : ℕ) : GenPL fun u z => h1 c u z t b := fun _ _ _ hU hZ =>
  plx_h1 hc hU (E := 3 * (t * c.B)) (fun e _ => hZ e) b le_rfl
lemma genPL_x1 (hc : Reg c) (t b : ℕ) : GenPL fun u z => x1 c u z t b := fun _ _ _ hU hZ =>
  plx_x1 hc hU (E := 3 * (t * c.B)) (fun e _ => hZ e) b le_rfl
lemma genPL_h2 (hc : Reg c) (t b : ℕ) : GenPL fun u z => h2 c u z t b := fun _ _ _ hU hZ =>
  plx_h2 hc hU (E := eF c.B t b + 1) (fun e _ => hZ e) (by omega)
lemma genPL_vv (hc : Reg c) (t : ℕ) : GenPL fun u z => vv c u z t := fun _ _ _ hU hZ =>
  plx_vv hc hU (E := 3 * (t * c.B)) (fun e _ => hZ e) le_rfl
lemma genPL_dd (hc : Reg c) (t : ℕ) {b : ℕ} (hb : b < c.B) : GenPL fun u z => dd c u z t b := fun _ _ _ hU hZ =>
  plx_dd hc hU (E := eO c.B t b + 1) (fun e _ => hZ e) hb (by omega)
lemma genPL_d1 (hc : Reg c) (t b : ℕ) : GenPL fun u z => d1 c u z t b := fun _ _ _ hU hZ =>
  plx_d1 hc hU (E := eB c.B t b + 1) (fun e _ => hZ e) (by omega)
lemma genPL_gV (hc : Reg c) (t : ℕ) : GenPL fun u z => gV c u z t := fun _ _ _ hU hZ =>
  plx_gV hc hU (E := 3 * ((t + 1) * c.B)) (fun e _ => hZ e) le_rfl
lemma genPL_rowF (hc : Reg c) (t b : ℕ) (e : Fin (t * c.B + t * c.B + 1)) : GenPL fun u z => rowF c t b u z e :=
  fun _ _ _ hU hZ => plx_rowF hc hU hZ t b e
lemma genPL_rowG (hc : Reg c) (t b : ℕ) (hb : b < c.B) (e : Fin (t * c.B + t * c.B + 1)) :
    GenPL fun u z => rowG c t b u z e :=
  fun _ _ _ hU hZ => plx_rowG hc hU hZ t b hb e

/-- The ideal rows obey the LLN for row functionals. -/
lemma rowsLLN (hc : Reg c) (T : ℕ) (hF : OuterPL Fs) (hG : OuterPL Gs) :
    RowsLLN GenPL (fun _ Ws => idA c T Fs Gs Ws) (fun _ Ws => idZ c T Fs Gs Ws) (uStar c T Fs Gs) (zStar c T Fs Gs) :=
  ⟨ideal_rows_lln hc T hF hG, genPL_pb (plx_uStar hc T hF hG) (plx_zStar hc T hF hG)⟩

include hc hF hG

/-- The ideal output moment converges to its limit E[v*_t act(h2*_(t,b))]. -/
lemma fI_lim (t b : ℕ) : ToConst (outI c T Fs Gs t b)
    (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T))) :=
  (rowsLLN hc T hF hG).toConst_avg (genPL_mul (genPL_vv hc t) (genPL_comp (genPL_h2 hc t b) hc.act))

/-! ### The outer events -/

lemma close_fwd_event (hcons : Consistent c T Fs Gs) (t b : ℕ) (hb : b < c.B)
    (hR : ∀ e : Fin (t * c.B + t * c.B + 1), CQ c T Fs Gs fun u z => rowF c t b u z e) :
    CQ c T Fs Gs fun _ z => z (eF c.B t b) :=
  (rowsLLN hc T hF hG).outer_close (genPL_rowF hc t b) hR (QF_lipT hc t) (regular_QF hc t)
    (fun _ Ws i => aZ_fwd' Ws i hb) fun _ Ws i => idZ_fwd hcons Ws i hb

lemma close_bwd_event (hcons : Consistent c T Fs Gs) (t b : ℕ) (hb : b < c.B)
    (hR : ∀ e : Fin (t * c.B + t * c.B + 1), CQ c T Fs Gs fun u z => rowG c t b u z e) :
    CQ c T Fs Gs fun _ z => z (eB c.B t b) :=
  (rowsLLN hc T hF hG).outer_close (genPL_rowG hc t b hb) hR (QG_lipT hc t) (regular_QG hc t)
    (fun _ Ws i => aZ_bwd' Ws i hb) fun _ Ws i => idZ_bwd hcons Ws i hb

end Ideal

end TensorEngine.Programs.AdamBatch
