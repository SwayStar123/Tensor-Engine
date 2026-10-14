/- Closeness of the executed and the ideal Adam programs, row quantity by row quantity: the setting.

   On the same matrices, a row functional q (a function of the row's G-vars and events) is evaluated on the executed
   rows (`eq`) and on the ideal rows (`iq`); `CQ q` says they are close in mean square. The ideal side is
   controlled by the LLN for ideal rows (`msBdd_iq`, `bdd4_iq`, for any ideal-PL q). The outer events are close
   (`close_fwd_event`, `close_bwd_event`) once the row coordinates they read are: the executed outer average is
   close to the same average over the ideal rows (`close_outer`), which is close to its limit (`Outer.outer_lln`
   with the ideal-row LLN as its hypothesis), which IS the ideal event (consistency). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.Programs.Adam.OuterClose

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open Stab GenX Limits InProb

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- A row functional evaluated on the executed rows and on the ideal rows. -/
abbrev eq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K T + 1) := fun _ Ws i => q (aA c T Ws i) (aZ c T Ws i)
abbrev iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K T + 1) := fun _ Ws i => q (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)

/-- The executed and the ideal values of q are close in mean square. -/
def CQ (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop := Close (eq c T q) (iq c T Fs Gs q)

/-- The executed and the ideal output moments f_t. -/
def outE (t : ℕ) : RV (K T + 1) := fun n Ws =>
  (∑ l, vv c (aA c T Ws l) (aZ c T Ws l) t * c.act (h2 c (aA c T Ws l) (aZ c T Ws l) t)) / n
def outI (t : ℕ) : RV (K T + 1) := fun n Ws =>
  (∑ l, vv c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t * c.act (h2 c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t)) / n

variable {c T Fs Gs}

lemma close_trans {M : ℕ} {X Y Z : RVec M} (h1 : Close X Y) (h2 : Close Y Z) : Close X Z := by
  have := msToZero_add h1 h2
  refine msToZero_of_le (c := 1) (fun n Ws => le_of_eq ?_) this
  rw [one_mul]; congr 1; funext i; simp only [Pi.add_apply]; ring

/-! ### Events of the two programs -/

lemma aZ_out' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) : aZ c T Ws i (3 * t + 1) = outE c T t n Ws :=
  aZ_out c T Ws i t

lemma idZ_out {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) {t : ℕ} (ht : t ≤ T) :
    idZ c T Fs Gs Ws i (3 * t + 1) = outI c T Fs Gs t n Ws := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by omega), if_pos (by omega), show (3 * t + 1) / 3 = t by omega]
  exact idMo_oI c T Fs Gs Ws ht

lemma aZ_fwd' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    aZ c T Ws i (3 * t) = (∑ j, QF c t (rowF c t (aA c T Ws i) (aZ c T Ws i)) (rowF c t (aA c T Ws j) (aZ c T Ws j))) / n := by
  rw [aZ_fwd]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [sum_qW]
  unfold QF
  rw [rowF_iC]

lemma aZ_bwd' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (j : Fin n) (t : ℕ) :
    aZ c T Ws j (3 * t + 2) = (∑ l, QG c t (rowG c t (aA c T Ws j) (aZ c T Ws j)) (rowG c t (aA c T Ws l) (aZ c T Ws l))) / n := by
  rw [aZ_bwd]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [sum_qW']
  unfold QG
  rw [rowG_iC]

lemma outerLim_congrF {t : ℕ} (Φ : (Fin (K T) → ℝ) → Fin (t + t + 1) → ℝ) {u u' : Fin (t + t + 1) → ℝ}
    (h : ∀ s, u (iA t s) = u' (iA t s)) :
    Outer.outerLim (stdPi (K T)) Φ (QF c t) u = Outer.outerLim (stdPi (K T)) Φ (QF c t) u' := by
  unfold Outer.outerLim; congr 1; funext ξ; exact QF_congr t h _

lemma outerLim_congrG {t : ℕ} (Φ : (Fin (K T) → ℝ) → Fin (t + t + 1) → ℝ) {u u' : Fin (t + t + 1) → ℝ}
    (h : ∀ s, u (iB t s) = u' (iB t s)) :
    Outer.outerLim (stdPi (K T)) Φ (QG c t) u = Outer.outerLim (stdPi (K T)) Φ (QG c t) u' := by
  unfold Outer.outerLim; congr 1; funext ξ; exact QG_congr t h _

lemma idZ_fwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws i (3 * t) = Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t) (QF c t)
      (rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_pos (by omega), show 3 * t / 3 = t by omega, hcons.1]
  unfold Fform
  exact outerLim_congrF _ fun s => by rw [embA_iA, rowF_iA]

lemma idZ_bwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (j : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws j (3 * t + 2) = Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t) (QG c t)
      (rowG c t (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by omega), if_neg (by omega), show (3 * t + 2) / 3 = t by omega, hcons.2]
  unfold Gform
  exact outerLim_congrG _ fun s => by rw [embB_iB, rowG_iB]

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

variable {hc} in
lemma genPL_col (s : ℕ) : GenPL fun u _ => u s := fun _ _ _ hU _ => hU s
lemma genPL_ev (e : ℕ) : GenPL fun _ z => z e := fun _ _ _ _ hZ => hZ e
lemma genPL_h1 (hc : Reg c) (t : ℕ) : GenPL fun u z => h1 c u z t := fun _ _ _ hU hZ =>
  plx_h1 hc hU (E := 3 * t) (fun e _ => hZ e) t le_rfl
lemma genPL_x1 (hc : Reg c) (t : ℕ) : GenPL fun u z => x1 c u z t := fun _ _ _ hU hZ =>
  plx_x1 hc hU (E := 3 * t) (fun e _ => hZ e) le_rfl
lemma genPL_h2 (hc : Reg c) (t : ℕ) : GenPL fun u z => h2 c u z t := fun _ _ _ hU hZ =>
  plx_h2 hc hU (E := 3 * t + 1) (fun e _ => hZ e) (by omega)
lemma genPL_vv (hc : Reg c) (t : ℕ) : GenPL fun u z => vv c u z t := fun _ _ _ hU hZ =>
  plx_vv hc hU (E := 3 * t) (fun e _ => hZ e) le_rfl
lemma genPL_dd (hc : Reg c) (t : ℕ) : GenPL fun u z => dd c u z t := fun _ _ _ hU hZ =>
  plx_dd hc hU (E := 3 * t + 2) (fun e _ => hZ e) (by omega)
lemma genPL_d1 (hc : Reg c) (t : ℕ) : GenPL fun u z => d1 c u z t := fun _ _ _ hU hZ =>
  plx_d1 hc hU (E := 3 * t + 3) (fun e _ => hZ e) (by omega)
lemma genPL_gV (hc : Reg c) (t : ℕ) : GenPL fun u z => gV c u z t := fun _ _ _ hU hZ =>
  plx_gV hc hU (E := 3 * t + 2) (fun e _ => hZ e) (by omega)
lemma genPL_rowF (hc : Reg c) (t : ℕ) (d : Fin (t + t + 1)) : GenPL fun u z => rowF c t u z d :=
  fun _ _ _ hU hZ => plx_rowF hc hU hZ t d
lemma genPL_rowG (hc : Reg c) (t : ℕ) (d : Fin (t + t + 1)) : GenPL fun u z => rowG c t u z d :=
  fun _ _ _ hU hZ => plx_rowG hc hU hZ t d
lemma genPL_mul {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (hq' : GenPL q') :
    GenPL fun u z => q u z * q' u z := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).mul (hq' _ _ _ hU hZ)
lemma genPL_comp {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) {g : ℝ → ℝ} (hg : Lip g) :
    GenPL fun u z => g (q u z) := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).comp hg

variable (hRS : GenX.RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))
include hc hF hG hRS

lemma ideal_lln1 (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) {f : ℝ → ℝ}
    (hf : Plx fun v : Fin 1 → ℝ => f (v 0)) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f (iq c T Fs Gs q n Ws i)) / n)
      (∫ ξ, f (q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K T))) := by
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

/-- The ideal output moment converges to its limit E[v*_t act(h2*_t)]. -/
lemma fI_lim (t : ℕ) : ToConst (outI c T Fs Gs t)
    (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t)
      ∂(stdPi (K T))) :=
  ideal_lln1 hc hF hG hRS (fun u z => vv c u z t * c.act (h2 c u z t))
    (genPL_mul (genPL_vv hc t) (genPL_comp (genPL_h2 hc t) hc.act))
    (f := id) (plx_coord 0)

/-! ### The outer events -/

lemma close_fwd_event (hcons : Consistent c T Fs Gs) (t : ℕ)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowF c t u z d) : CQ c T Fs Gs fun _ z => z (3 * t) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := QF_lipT hc t
  have h1 := close_outer (R := fun n Ws i => rowF c t (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) hL hB hQ hR
    (fun d => msBdd_iq hc hF hG hRS (fun u z => rowF c t u z d) (genPL_rowF hc t d))
  obtain ⟨hcont, hmom⟩ := gauss_row_regular _ (PhiF_pl hc T hF hG t)
  obtain ⟨B', L', -, hreg⟩ := regular_QF hc t
  have h2 := Outer.outer_lln (stdPi (K T)) (PhiF c T Fs Gs t) hcont.measurable.aemeasurable hmom
    (fun n Ws i => rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (fun f Lf hf ε hε => ideal_rows_lln hc T hF hG hRS (fun d u z => rowF c t u z d)
      (fun d => idealPL_of_gen hc hF hG (genPL_rowF hc t d)) f hf ε hε) (QF c t) hreg
  have e1 : eq c T (fun _ z => z (3 * t)) = fun (n : ℕ) Ws i =>
      (∑ j, QF c t (rowF c t (aA c T Ws i) (aZ c T Ws i)) (rowF c t (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i; exact aZ_fwd' Ws i t
  have e2 : iq c T Fs Gs (fun _ z => z (3 * t)) = fun n Ws i => Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t)
      (QF c t) (rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    funext n Ws i; exact idZ_fwd hcons Ws i t
  unfold CQ
  rw [e1, e2]
  exact close_trans h1 h2

lemma close_bwd_event (hcons : Consistent c T Fs Gs) (t : ℕ)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowG c t u z d) :
    CQ c T Fs Gs fun _ z => z (3 * t + 2) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := QG_lipT hc t
  have h1 := close_outer (R := fun n Ws i => rowG c t (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) hL hB hQ hR
    (fun d => msBdd_iq hc hF hG hRS (fun u z => rowG c t u z d) (genPL_rowG hc t d))
  obtain ⟨hcont, hmom⟩ := gauss_row_regular _ (PhiG_pl hc T hF hG t)
  obtain ⟨B', L', -, hreg⟩ := regular_QG hc t
  have h2 := Outer.outer_lln (stdPi (K T)) (PhiG c T Fs Gs t) hcont.measurable.aemeasurable hmom
    (fun n Ws i => rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (fun f Lf hf ε hε => ideal_rows_lln hc T hF hG hRS (fun d u z => rowG c t u z d)
      (fun d => idealPL_of_gen hc hF hG (genPL_rowG hc t d)) f hf ε hε) (QG c t) hreg
  have e1 : eq c T (fun _ z => z (3 * t + 2)) = fun (n : ℕ) Ws i =>
      (∑ j, QG c t (rowG c t (aA c T Ws i) (aZ c T Ws i)) (rowG c t (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i; exact aZ_bwd' Ws i t
  have e2 : iq c T Fs Gs (fun _ z => z (3 * t + 2)) = fun n Ws i => Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t)
      (QG c t) (rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    funext n Ws i; exact idZ_bwd hcons Ws i t
  unfold CQ
  rw [e1, e2]
  exact close_trans h1 h2

end Ideal

end TensorEngine.Programs.AdamMlp
