/- Closeness of the executed and the ideal batch Adam programs, row quantity by row quantity: the setting.

   On the same matrices, a row functional q (a function of the row's G-vars and events) is evaluated on the executed
   rows (`eq`) and on the ideal rows (`iq`); `CQ q` says they are close in mean square. The ideal side is
   controlled by the LLN for ideal rows (`msBdd_iq`, `bdd4_iq`, for any ideal-PL q). The outer events are close
   (`close_fwd_event`, `close_bwd_event`) once the row coordinates they read are: the executed outer average is
   close to the same average over the ideal rows (`close_outer`), which is close to its limit (`Outer.outer_lln`
   with the ideal-row LLN as its hypothesis), which IS the ideal event (consistency). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.IdealProg
import TensorEngine.Proofs.Programs.InProb.Outer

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
def CQ (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop := Close (eq c T q) (iq c T Fs Gs q)

/-- The executed and the ideal output moments f_(t,b). -/
def outE (t b : ℕ) : RV (K c.B d T + 1) := fun n Ws =>
  (∑ l, vv c (aA c T Ws l) (aZ c T Ws l) t * c.act (h2 c (aA c T Ws l) (aZ c T Ws l) t b)) / n
def outI (t b : ℕ) : RV (K c.B d T + 1) := fun n Ws =>
  (∑ l, vv c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t
    * c.act (h2 c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t b)) / n

variable {c T Fs Gs}

lemma close_trans {M : ℕ} {X Y Z : RVec M} (h1 : Close X Y) (h2 : Close Y Z) : Close X Z := by
  have := msToZero_add h1 h2
  refine msToZero_of_le (c := 1) (fun n Ws => le_of_eq ?_) this
  rw [one_mul]; congr 1; funext i; simp only [Pi.add_apply]; ring

/-! ### Events of the two programs -/

lemma aZ_out' {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    aZ c T Ws i (eO c.B t b) = outE c T t b n Ws :=
  aZ_out c T Ws i hb

lemma idZ_out {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    idZ c T Fs Gs Ws i (eO c.B t b) = outI c T Fs Gs t b n Ws := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by unfold eO; omega), if_pos (by unfold eO; omega),
    show eO c.B t b / 3 = t * c.B + b by unfold eO; omega, tOf_slot hb, bOf_slot hb]
  exact idMo_oI c T Fs Gs Ws ht hb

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

/-- q is pseudo-Lipschitz in v whenever the row and the events are. -/
def GenPL (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  ∀ (m : ℕ) (U Zs : (Fin m → ℝ) → ℕ → ℝ), (∀ b, Plx fun v => U v b) → (∀ e, Plx fun v => Zs v e) →
    Plx fun v => q (U v) (Zs v)

include hc hF hG in
lemma idealPL_of_gen {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) : IdealPL c Fs Gs q := fun a =>
  hq _ _ _ (fun b => plx_eg_right b) (plx_idealZ hc hF hG (fun b => plx_eg_right b) (fun b => plx_eg_left b))

lemma genPL_col (s : ℕ) : GenPL fun u _ => u s := fun _ _ _ hU _ => hU s
lemma genPL_ev (e : ℕ) : GenPL fun _ z => z e := fun _ _ _ _ hZ => hZ e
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
lemma genPL_mul {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (hq' : GenPL q') :
    GenPL fun u z => q u z * q' u z := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).mul (hq' _ _ _ hU hZ)
lemma genPL_comp {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) {g : ℝ → ℝ} (hg : Lip g) :
    GenPL fun u z => g (q u z) := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).comp hg

variable (hRS : GenX.RankStableG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T))
include hc hF hG hRS

lemma ideal_lln1 (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) {f : ℝ → ℝ}
    (hf : Plx fun v : Fin 1 → ℝ => f (v 0)) :
    ToConst (M := K c.B d T + 1) (fun n Ws => (∑ i, f (iq c T Fs Gs q n Ws i)) / n)
      (∫ ξ, f (q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K c.B d T))) := by
  obtain ⟨L, p, hpl⟩ := hf.pl
  have h := ideal_rows_lln hc T hF hG hRS (fun _ : Fin 1 => q) (fun _ => idealPL_of_gen hc hF hG hq)
    (fun v => f (v 0)) hpl
  exact h

lemma msBdd_iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) : MsBdd (iq c T Fs Gs q) :=
  (ideal_lln1 hc hF hG hRS q hq (f := fun x => x ^ 2) (by
    simpa [sq] using (plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1)))).bdd

lemma bdd4_iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) : Bdd4 (iq c T Fs Gs q) :=
  (ideal_lln1 hc hF hG hRS q hq (f := fun x => x ^ 4) (by
    have h := ((plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1))).mul
      ((plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1)))
    refine LocPL.congr (fun _ v => ?_) h
    ring)).bdd

/-- The ideal output moment converges to its limit E[v*_t act(h2*_(t,b))]. -/
lemma fI_lim (t b : ℕ) : ToConst (outI c T Fs Gs t b)
    (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T))) :=
  ideal_lln1 hc hF hG hRS (fun u z => vv c u z t * c.act (h2 c u z t b))
    (genPL_mul (genPL_vv hc t) (genPL_comp (genPL_h2 hc t b) hc.act))
    (f := id) (plx_coord 0)

/-! ### The outer events -/

lemma close_fwd_event (hcons : Consistent c T Fs Gs) (t b : ℕ) (hb : b < c.B)
    (hR : ∀ e : Fin (t * c.B + t * c.B + 1), CQ c T Fs Gs fun u z => rowF c t b u z e) :
    CQ c T Fs Gs fun _ z => z (eF c.B t b) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := QF_lipT hc t
  have h1 := close_outer (R := fun n Ws i => rowF c t b (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => rowF c t b (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) hL hB hQ hR
    (fun e => msBdd_iq hc hF hG hRS (fun u z => rowF c t b u z e) (genPL_rowF hc t b e))
  obtain ⟨hcont, hmom⟩ := AdamMlp.gauss_row_regular _ (PhiF_pl hc T hF hG t b)
  obtain ⟨B', L', -, hreg⟩ := regular_QF hc t
  have h2 := Outer.outer_lln (stdPi (K c.B d T)) (PhiF c T Fs Gs t b) hcont.measurable.aemeasurable hmom
    (fun n Ws i => rowF c t b (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (fun f Lf hf ε hε => ideal_rows_lln hc T hF hG hRS (fun e u z => rowF c t b u z e)
      (fun e => idealPL_of_gen hc hF hG (genPL_rowF hc t b e)) f hf ε hε) (QF c t) hreg
  have e1 : eq c T (fun _ z => z (eF c.B t b)) = fun (n : ℕ) Ws i =>
      (∑ j, QF c t (rowF c t b (aA c T Ws i) (aZ c T Ws i)) (rowF c t b (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i; exact aZ_fwd' Ws i hb
  have e2 : iq c T Fs Gs (fun _ z => z (eF c.B t b)) = fun n Ws i => Outer.outerLim (stdPi (K c.B d T))
      (PhiF c T Fs Gs t b) (QF c t) (rowF c t b (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    funext n Ws i; exact idZ_fwd hcons Ws i hb
  unfold CQ
  rw [e1, e2]
  exact close_trans h1 h2

lemma close_bwd_event (hcons : Consistent c T Fs Gs) (t b : ℕ) (hb : b < c.B)
    (hR : ∀ e : Fin (t * c.B + t * c.B + 1), CQ c T Fs Gs fun u z => rowG c t b u z e) :
    CQ c T Fs Gs fun _ z => z (eB c.B t b) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := QG_lipT hc t
  have h1 := close_outer (R := fun n Ws i => rowG c t b (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => rowG c t b (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) hL hB hQ hR
    (fun e => msBdd_iq hc hF hG hRS (fun u z => rowG c t b u z e) (genPL_rowG hc t b hb e))
  obtain ⟨hcont, hmom⟩ := AdamMlp.gauss_row_regular _ (PhiG_pl hc T hF hG t b hb)
  obtain ⟨B', L', -, hreg⟩ := regular_QG hc t
  have h2 := Outer.outer_lln (stdPi (K c.B d T)) (PhiG c T Fs Gs t b) hcont.measurable.aemeasurable hmom
    (fun n Ws i => rowG c t b (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (fun f Lf hf ε hε => ideal_rows_lln hc T hF hG hRS (fun e u z => rowG c t b u z e)
      (fun e => idealPL_of_gen hc hF hG (genPL_rowG hc t b hb e)) f hf ε hε) (QG c t) hreg
  have e1 : eq c T (fun _ z => z (eB c.B t b)) = fun (n : ℕ) Ws i =>
      (∑ j, QG c t (rowG c t b (aA c T Ws i) (aZ c T Ws i)) (rowG c t b (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i; exact aZ_bwd' Ws i hb
  have e2 : iq c T Fs Gs (fun _ z => z (eB c.B t b)) = fun n Ws i => Outer.outerLim (stdPi (K c.B d T))
      (PhiG c T Fs Gs t b) (QG c t) (rowG c t b (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    funext n Ws i; exact idZ_bwd hcons Ws i hb
  unfold CQ
  rw [e1, e2]
  exact close_trans h1 h2

end Ideal

end TensorEngine.Programs.AdamBatch
