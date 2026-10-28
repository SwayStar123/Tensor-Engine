/- Closeness of the executed and the ideal NormAdam programs, row quantity by row quantity: the setting
   (as `AdamMlp.CloseBase`).

   A row functional q is evaluated on the executed rows (`eq`) and the ideal rows (`iq`); `CQ q` says they are close
   in mean square. The moment events μ_t, f_t, τ_t (event e, hosted by instruction e + 2) are the executed / ideal
   averages `momE` / `momI` of that instruction's moment summand (`aZ_mom`, `idZ_mom`); the ideal ones converge
   (`momI_lim`). The outer events are close once the row coordinates they read are (`close_fwd_event`,
   `close_bwd_event`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.Exec
import TensorEngine.Proofs.NormAdam.IdealProg
import TensorEngine.Proofs.Programs.Adam.CloseBase

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open Stab GenX Limits InProb

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

abbrev eq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K T + 1) := fun _ Ws i => q (aA c T Ws i) (aZ c T Ws i)
abbrev iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K T + 1) := fun _ Ws i => q (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)

/-- The executed and the ideal values of q are close in mean square. -/
def CQ (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop := Close (eq c T q) (iq c T Fs Gs q)

/-- The executed and the ideal averages of the moment summand of instruction k. -/
def momE (k : ℕ) : RV (K T + 1) := fun n Ws => (∑ l, psiRow c k (aA c T Ws l) (aZ c T Ws l)) / n
def momI (k : ℕ) : RV (K T + 1) := fun n Ws =>
  (∑ l, psiRow c k (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l)) / n

/-- The moment events: μ_t (e = 5t), f_t (e = 5t + 2), τ_t (e = 5t + 4). -/
def IsMom (e : ℕ) : Prop := e % 5 = 0 ∨ e % 5 = 2 ∨ e % 5 = 4

variable {c T Fs Gs}

/-! ### Events of the two programs -/

lemma aZ_mom {e : ℕ} (he : IsMom e) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) :
    aZ c T Ws i e = momE c T (e + 2) n Ws := by
  unfold momE
  rcases he with h | h | h
  · obtain ⟨t, rfl⟩ : ∃ t, e = 5 * t := ⟨e / 5, by omega⟩
    rw [aZ_mu, show 5 * t + 2 = muI t by unfold muI; omega]
    simp_rw [psiRow_muI]
  · obtain ⟨t, rfl⟩ : ∃ t, e = 5 * t + 2 := ⟨e / 5, by omega⟩
    rw [aZ_out, show 5 * t + 2 + 2 = oI t by unfold oI; omega]
    simp_rw [psiRow_oI]
  · obtain ⟨t, rfl⟩ : ∃ t, e = 5 * t + 4 := ⟨e / 5, by omega⟩
    rw [aZ_tau, show 5 * t + 4 + 2 = tauI t by unfold tauI; omega]
    simp_rw [psiRow_tauI]

lemma idZ_mom {e : ℕ} (he : IsMom e) (hk : e + 2 < K T) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) :
    idZ c T Fs Gs Ws i e = momI c T Fs Gs (e + 2) n Ws := by
  unfold momI
  rw [← idMo_eq c T Fs Gs Ws hk]
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rcases he with h | h | h
  · rw [if_pos h, show muI (e / 5) = e + 2 by unfold muI; omega]
  · rw [if_neg (by omega), if_neg (by omega), if_pos h, show oI (e / 5) = e + 2 by unfold oI; omega]
  · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      show tauI (e / 5) = e + 2 by unfold tauI; omega]

lemma aZ_fwd' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    aZ c T Ws i (5 * t + 1) = (∑ j, AdamMlp.QF c.adam t (rowF c t (aA c T Ws i) (aZ c T Ws i))
      (rowF c t (aA c T Ws j) (aZ c T Ws j))) / n := by
  rw [aZ_fwd]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [sum_qW]
  unfold AdamMlp.QF
  rw [rowF_iC]

lemma aZ_bwd' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (j : Fin n) (t : ℕ) :
    aZ c T Ws j (5 * t + 3) = (∑ l, AdamMlp.QG c.adam t (rowG c t (aA c T Ws j) (aZ c T Ws j))
      (rowG c t (aA c T Ws l) (aZ c T Ws l))) / n := by
  rw [aZ_bwd]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [sum_qW']
  unfold AdamMlp.QG
  rw [rowG_iC]

lemma idZ_fwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws i (5 * t + 1) = Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t) (AdamMlp.QF c.adam t)
      (rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by omega), if_pos (by omega), show (5 * t + 1) / 5 = t by omega, hcons.1]
  unfold Fform Outer.outerLim
  congr 1
  funext ξ
  exact AdamMlp.QF_congr t (fun s => by rw [AdamMlp.embA_iA, rowF_iA]) _

lemma idZ_bwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (j : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws j (5 * t + 3) = Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t) (AdamMlp.QG c.adam t)
      (rowG c t (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega),
    show (5 * t + 3) / 5 = t by omega, hcons.2]
  unfold Gform Outer.outerLim
  congr 1
  funext ξ
  exact AdamMlp.QG_congr t (fun s => by rw [AdamMlp.embB_iB, rowG_iB]) _

/-! ### Row functionals pseudo-Lipschitz in the row and the events -/

/-- q is pseudo-Lipschitz in v whenever the row and the events are. -/
def GenPL (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  ∀ (m : ℕ) (U Zs : (Fin m → ℝ) → ℕ → ℝ), (∀ b, Plx fun v => U v b) → (∀ e, Plx fun v => Zs v e) →
    Plx fun v => q (U v) (Zs v)

section Gen

variable (hc : Reg c)
include hc

lemma genPL_h1 (t : ℕ) : GenPL fun u z => h1 c u z t := fun _ _ _ hU hZ =>
  plx_h1 hc hU (E := 5 * t) (fun e _ => hZ e) t le_rfl
lemma genPL_gm (t : ℕ) : GenPL fun u z => gm c u z t := fun _ _ _ hU hZ =>
  plx_gm hc hU (E := 5 * t) (fun e _ => hZ e) t le_rfl
lemma genPL_gG (t : ℕ) : GenPL fun u z => gG c u z t := fun _ _ _ hU hZ =>
  plx_gG hc hU (E := 5 * t + 4) (fun e _ => hZ e) (by omega)
lemma genPL_aa (t : ℕ) : GenPL fun u z => aa c u z t := fun _ _ _ hU hZ =>
  plx_aa hc hU (E := 5 * t) (fun e _ => hZ e) le_rfl
lemma genPL_x1 (t : ℕ) : GenPL fun u z => x1 c u z t := fun _ _ _ hU hZ =>
  plx_x1 hc hU (E := 5 * t + 1) (fun e _ => hZ e) (by omega)
omit hc in
lemma genPL_h2 (t : ℕ) : GenPL fun u z => h2 c u z t := fun _ _ _ hU hZ =>
  plx_h2 hU (E := 5 * t + 2) (fun e _ => hZ e) (by omega)
lemma genPL_vv (t : ℕ) : GenPL fun u z => vv c u z t := fun _ _ _ hU hZ =>
  plx_vv hc hU (E := 5 * t) (fun e _ => hZ e) le_rfl
lemma genPL_dd (t : ℕ) : GenPL fun u z => dd c u z t := fun _ _ _ hU hZ =>
  plx_dd hc hU (E := 5 * t + 3) (fun e _ => hZ e) (by omega)
omit hc in
lemma genPL_dx (t : ℕ) : GenPL fun u z => dx c u z t := fun _ _ _ hU hZ =>
  plx_dx hU (E := 5 * t + 4) (fun e _ => hZ e) (by omega)
lemma genPL_dA (t : ℕ) : GenPL fun u z => dA c u z t := fun _ _ _ hU hZ =>
  plx_dA hc hU (E := 5 * t + 5) (fun e _ => hZ e) (by omega)
lemma genPL_psiRow (k : ℕ) : GenPL fun u z => psiRow c k u z := fun _ _ _ hU hZ =>
  plx_psiRow hc hU (E := k) (fun e _ => hZ e) k (by omega)
lemma genPL_rowF (t : ℕ) (d : Fin (t + t + 1)) : GenPL fun u z => rowF c t u z d :=
  fun _ _ _ hU hZ => plx_rowF hc hU hZ t d
lemma genPL_rowG (t : ℕ) (d : Fin (t + t + 1)) : GenPL fun u z => rowG c t u z d :=
  fun _ _ _ hU hZ => plx_rowG hc hU hZ t d

end Gen

lemma genPL_col (s : ℕ) : GenPL fun u _ => u s := fun _ _ _ hU _ => hU s
lemma genPL_ev (e : ℕ) : GenPL fun _ z => z e := fun _ _ _ _ hZ => hZ e
lemma genPL_const (a : ℝ) : GenPL fun _ _ => a := fun _ _ _ _ _ => plx_const a
lemma genPL_mul {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) (hq' : GenPL q') :
    GenPL fun u z => q u z * q' u z := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).mul (hq' _ _ _ hU hZ)
lemma genPL_comp {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) {g : ℝ → ℝ} (hg : Lip g) :
    GenPL fun u z => g (q u z) := fun _ _ _ hU hZ => (hq _ _ _ hU hZ).comp hg

/-! ### Control of the ideal side -/

section Ideal

variable (hc : Reg c) (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs)

include hc hF hG in
lemma idealPL_of_gen {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPL q) : IdealPL c Fs Gs q := fun _ =>
  hq _ _ _ (fun b => plx_eg_right b) (plx_idealZ hc hF hG (fun b => plx_eg_right b) (fun b => plx_eg_left b))

variable (hRS : GenX.RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))
include hc hF hG hRS

lemma ideal_lln1 (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) {f : ℝ → ℝ}
    (hf : Plx fun v : Fin 1 → ℝ => f (v 0)) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f (iq c T Fs Gs q n Ws i)) / n)
      (∫ ξ, f (q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K T))) := by
  obtain ⟨L, p, hpl⟩ := hf.pl
  exact ideal_rows_lln hc T hF hG hRS (fun _ : Fin 1 => q) (fun _ => idealPL_of_gen hc hF hG hq)
    (fun v => f (v 0)) hpl

lemma msBdd_iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) : MsBdd (iq c T Fs Gs q) :=
  (ideal_lln1 hc hF hG hRS q hq (f := fun x => x ^ 2) (by
    simpa [sq] using (plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1)))).bdd

lemma bdd4_iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenPL q) : Bdd4 (iq c T Fs Gs q) :=
  (ideal_lln1 hc hF hG hRS q hq (f := fun x => x ^ 4) (by
    have h := ((plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1))).mul
      ((plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1)))
    refine LocPL.congr (fun _ v => ?_) h
    ring)).bdd

/-- The ideal average of the moment summand of instruction k converges to its limit moment. -/
lemma momI_lim (k : ℕ) : ToConst (momI c T Fs Gs k)
    (∫ ξ, psiRow c k (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) ∂(stdPi (K T))) :=
  ideal_lln1 hc hF hG hRS (fun u z => psiRow c k u z) (genPL_psiRow hc k) (f := id) (plx_coord 0)

/-! ### The outer events -/

lemma close_fwd_event (hcons : Consistent c T Fs Gs) (t : ℕ)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowF c t u z d) :
    CQ c T Fs Gs fun _ z => z (5 * t + 1) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := AdamMlp.QF_lipT hc.adam t
  have h1 := close_outer (R := fun n Ws i => rowF c t (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) hL hB hQ hR
    (fun d => msBdd_iq hc hF hG hRS (fun u z => rowF c t u z d) (genPL_rowF hc t d))
  obtain ⟨hcont, hmom⟩ := AdamMlp.gauss_row_regular _ (PhiF_pl hc T hF hG t)
  obtain ⟨B', L', -, hreg⟩ := AdamMlp.regular_QF hc.adam t
  have h2 := Outer.outer_lln (stdPi (K T)) (PhiF c T Fs Gs t) hcont.measurable.aemeasurable hmom
    (fun n Ws i => rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (fun f Lf hf ε hε => ideal_rows_lln hc T hF hG hRS (fun d u z => rowF c t u z d)
      (fun d => idealPL_of_gen hc hF hG (genPL_rowF hc t d)) f hf ε hε) (AdamMlp.QF c.adam t) hreg
  have e1 : eq c T (fun _ z => z (5 * t + 1)) = fun (n : ℕ) Ws i =>
      (∑ j, AdamMlp.QF c.adam t (rowF c t (aA c T Ws i) (aZ c T Ws i)) (rowF c t (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i; exact aZ_fwd' Ws i t
  have e2 : iq c T Fs Gs (fun _ z => z (5 * t + 1)) = fun n Ws i => Outer.outerLim (stdPi (K T))
      (PhiF c T Fs Gs t) (AdamMlp.QF c.adam t) (rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    funext n Ws i; exact idZ_fwd hcons Ws i t
  unfold CQ
  rw [e1, e2]
  exact AdamMlp.close_trans h1 h2

lemma close_bwd_event (hcons : Consistent c T Fs Gs) (t : ℕ)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowG c t u z d) :
    CQ c T Fs Gs fun _ z => z (5 * t + 3) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := AdamMlp.QG_lipT hc.adam t
  have h1 := close_outer (R := fun n Ws i => rowG c t (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) hL hB hQ hR
    (fun d => msBdd_iq hc hF hG hRS (fun u z => rowG c t u z d) (genPL_rowG hc t d))
  obtain ⟨hcont, hmom⟩ := AdamMlp.gauss_row_regular _ (PhiG_pl hc T hF hG t)
  obtain ⟨B', L', -, hreg⟩ := AdamMlp.regular_QG hc.adam t
  have h2 := Outer.outer_lln (stdPi (K T)) (PhiG c T Fs Gs t) hcont.measurable.aemeasurable hmom
    (fun n Ws i => rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (fun f Lf hf ε hε => ideal_rows_lln hc T hF hG hRS (fun d u z => rowG c t u z d)
      (fun d => idealPL_of_gen hc hF hG (genPL_rowG hc t d)) f hf ε hε) (AdamMlp.QG c.adam t) hreg
  have e1 : eq c T (fun _ z => z (5 * t + 3)) = fun (n : ℕ) Ws i =>
      (∑ j, AdamMlp.QG c.adam t (rowG c t (aA c T Ws i) (aZ c T Ws i)) (rowG c t (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i; exact aZ_bwd' Ws i t
  have e2 : iq c T Fs Gs (fun _ z => z (5 * t + 3)) = fun n Ws i => Outer.outerLim (stdPi (K T))
      (PhiG c T Fs Gs t) (AdamMlp.QG c.adam t) (rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    funext n Ws i; exact idZ_bwd hcons Ws i t
  unfold CQ
  rw [e1, e2]
  exact AdamMlp.close_trans h1 h2

end Ideal

end TensorEngine.Programs.NormAdamExec
