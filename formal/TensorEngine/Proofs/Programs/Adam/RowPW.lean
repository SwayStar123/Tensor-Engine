/- The row functions of the Adam MLP program (`h1`, `x1`, `h2`, `vv`, `dd`, ... of `Defs.lean`) and the ideal events
   are piecewise-expressible (`PW`) when act is Lipschitz and act' is a well-formed piecewise expression e
   (`fnE act' (var 0)` for a Lipschitz act', `step (var 0)` for relu'). act' enters only through e(h1_r) (in the Adam
   history of the first layer) and e(h2_r) (in δh2_r), so the kinks of a row function of step t are those of e along
   h1_r (r < t) and h2_r (r ≤ t).

   Generic part: the row u and the events z are functions U v, Zs v of the d variables v with piecewise coordinates;
   then every row function is, as soon as the events it reads are and e has no atom along the pre-activations it is
   applied to (`KinksBelow`). Ideal part (stage a, variables v = (moments, row), `NonSmooth.rowV`, `NonSmooth.momV`):
   with moments M v the events are piecewise (`pw_idealZ`). With the zero measure (no atom condition) the ideal program
   of every Lipschitz pair is a program with well-formed piecewise nonlinearities (`PairHyp.prog`). -/
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.Programs.NonSmooth.FrozenRowsPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### act' as an expression: a Lipschitz act' has no step, relu' is step(var 0) -/

section Act

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin 1 → ℝ}

lemma lipWF_fnE {g : ℝ → ℝ} (hg : Lip g) : (fnE g (.var 0 : PExpr 1)).LipWF := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine ⟨⟨L, fun v v' => ?_⟩, fun i => by fin_cases i; trivial⟩
  simp only [pow_zero, mul_one]
  refine (hL _ _).trans ?_
  gcongr
  simpa [Real.norm_eq_abs] using norm_le_pi_norm (v - v') 0

lemma noKink_fnE (g : ℝ → ℝ) : (fnE g (.var 0 : PExpr 1)).NoKinkAtom μ u := fun i => by
  fin_cases i
  trivial

lemma noKink_step_var : (PExpr.step (.var 0 : PExpr 1)).NoKinkAtom μ u ↔ μ {ω | u ω 0 = 0} = 0 :=
  ⟨fun h => h.2, fun h => ⟨trivial, h⟩⟩

end Act

section Row

variable {c : Cfg} [Plan c] {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin d → ℝ}
  {f : (Fin d → ℝ) → ℝ} {e : PExpr 1}

/-- e has no atom along h1_r (3r + 5 ≤ a) and h2_r (3r + 3 ≤ a): the kinks of the instructions below a. -/
def KinksBelow (c : Cfg) [Plan c] (e : PExpr 1) (μ : Measure Ω) (pt : Ω → Fin d → ℝ) (U Zs : (Fin d → ℝ) → ℕ → ℝ)
    (a : ℕ) : Prop :=
  ∀ r, (3 * r + 5 ≤ a → NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) ∧
    (3 * r + 3 ≤ a → NoKinkAlong μ pt e fun v => h2 c (U v) (Zs v) r)

variable (hc : EntryRegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) {U Zs : (Fin d → ℝ) → ℕ → ℝ}
  (hU : ∀ b, PW μ pt fun v => U v b) {E : ℕ} (hZ : ∀ e < E, PW μ pt fun v => Zs v e)

include hU hZ in
lemma pw_d1 {s : ℕ} (h : 3 * s + 2 < E) : PW μ pt fun v => d1 c (U v) (Zs v) s := by
  simp only [d1, mCarry_eq]
  exact ((PW.const _).mul (hU _)).sub ((PW.const _).mul (hZ _ h))

include hc he hde hU hZ in
lemma pw_h1 : ∀ t, 3 * t ≤ E → (∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) →
    PW μ pt fun v => h1 c (U v) (Zs v) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht hn
  cases t with
  | zero =>
      simp only [h1_zero]
      exact hU 0
  | succ t =>
      simp only [h1_succ, uCarry_eq]
      obtain ⟨L, hL⟩ := history_pl hc.input t
      refine ((PW.const _).mul (ih t (Nat.lt_succ_self t) (by omega) fun r hr => hn r (by omega))).sub
        ((PW.const _).mul (PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (t + 1)) v => d1 c (U v) (Zs v) r
          * c.dact (h1 c (U v) (Zs v) r)) fun r => ?_))
      have := r.isLt
      exact (pw_d1 hU hZ (by omega)).mul (PW.dact he hde (ih r (by omega) (by omega) fun r' hr' => hn r' (by omega))
        (hn r (by omega)))

include hc he hde hU hZ in
lemma pw_x1 {t : ℕ} (ht : 3 * t ≤ E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => x1 c (U v) (Zs v) t :=
  (pw_h1 hc he hde hU hZ t ht hn).fn hc.act

include hU hZ in
lemma pw_h2 {t : ℕ} (ht : 3 * t < E) : PW μ pt fun v => h2 c (U v) (Zs v) t := by
  simp only [h2, mCarry_eq]
  exact ((PW.const _).mul (hU _)).sub ((PW.const _).mul (hZ _ ht))

include hc hU hZ in
lemma pw_gV {r : ℕ} (hr : 3 * r + 1 < E) : PW μ pt fun v => gV c (U v) (Zs v) r := by
  unfold gV
  exact ((hZ _ hr).fn hc.dl).mul ((pw_h2 hU hZ (by omega)).fn hc.act)

include hc hU hZ in
lemma pw_vv {t : ℕ} (ht : 3 * t ≤ E) : PW μ pt fun v => vv c (U v) (Zs v) t := by
  simp only [vv, vCarry_eq]
  refine ((PW.const _).mul (hU 1)).sub ((PW.const _).mul (PW.sum fun s => ?_))
  obtain ⟨L, hL⟩ := history_pl hc.readout s
  refine (PW.const _).mul (PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (s + 1)) v => gV c (U v) (Zs v) r) fun r => ?_)
  have := r.isLt
  have := s.isLt
  exact pw_gV hc hU hZ (by omega)

include hc he hde hU hZ in
lemma pw_dd {t : ℕ} (ht : 3 * t + 1 < E) (hn : NoKinkAlong μ pt e fun v => h2 c (U v) (Zs v) t) :
    PW μ pt fun v => dd c (U v) (Zs v) t := by
  unfold dd
  exact (((hZ _ ht).fn hc.dl).mul (pw_vv hc hU hZ (by omega))).mul
    (PW.dact he hde (pw_h2 hU hZ (by omega)) hn)

include hc he hde hU hZ in
lemma pw_phiRow (k : ℕ) (hk : k ≤ E + 2) (hn : KinksBelow c e μ pt U Zs k) :
    PW μ pt fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 3 = 0
  · simp only [ite_eq_left h0]
    exact pw_x1 hc he hde hU hZ (by omega) fun r hr => (hn r).1 (by omega)
  simp only [ite_eq_right h0]
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 3 = 2
  · simp only [ite_eq_left h2]
    exact pw_dd hc he hde hU hZ (by omega) ((hn ((k - 2) / 3)).2 (by omega))
  simp only [ite_eq_right h2]
  exact PW.const 1

include hc hU hZ in
lemma pw_psiRow (k : ℕ) (hk : k ≤ E + 2) : PW μ pt fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 3 = 1
  · simp only [ite_eq_left h1]
    exact (pw_vv hc hU hZ (by omega)).mul ((pw_h2 hU hZ (by omega)).fn hc.act)
  simp only [ite_eq_right h1]
  exact PW.const 0

end Row

/-! ### The ideal program at stage a: variables v = (moments, row) -/

section Ideal

variable {a : ℕ}

lemma pw_rowV {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin (a + a) → ℝ} (b : ℕ) :
    PW μ pt fun v => rowV v b := by
  unfold rowV eg
  by_cases h : b < a
  · simp only [dite_eq_left h]
    exact PW.var _
  · simp only [dite_eq_right h]
    exact PW.const 0

lemma pw_momV {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin (a + a) → ℝ} (b : ℕ) :
    PW μ pt fun v => momV v b := by
  unfold momV eg
  by_cases h : b < a
  · simp only [dite_eq_left h]
    exact PW.var _
  · simp only [dite_eq_right h]
    exact PW.const 0

/-- The ideal events of the variables, read at their moments. -/
abbrev zV (c : Cfg) [Plan c] (Fs Gs : OuterFns) (v : Fin (a + a) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (rowV v) (momV v)

variable {c : Cfg} [Plan c] {Fs Gs : OuterFns} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin (a + a) → ℝ}
  {e : PExpr 1}

/-- **Every ideal event up to e' ≤ B is piecewise-expressible** (Fs_t, Gs_t Lipschitz) when the moments M v are and e
    has no atom along the pre-activations below B. -/
theorem pw_idealZ (hc : EntryRegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) (hF : OuterPL Fs)
    (hG : OuterPL Gs) {M : (Fin (a + a) → ℝ) → ℕ → ℝ} (hM : ∀ b, PW μ pt fun v => M v b) {B : ℕ}
    (hN : KinksBelow c e μ pt rowV (fun v => idealZ c Fs Gs (rowV v) (M v)) B) :
    ∀ e', e' ≤ B → PW μ pt fun v => idealZ c Fs Gs (rowV v) (M v) e' := by
  intro e'
  induction e' using Nat.strong_induction_on with
  | _ e' ih =>
  intro hea
  have hZ : ∀ e'' < e', PW μ pt fun v => idealZ c Fs Gs (rowV v) (M v) e'' :=
    fun e'' he'' => ih e'' he'' (he''.le.trans hea)
  have hq : (fun v : Fin (a + a) → ℝ => idealZ c Fs Gs (rowV v) (M v) e')
      = fun v => evIdeal c Fs Gs (rowV v) (M v) (idealZ c Fs Gs (rowV v) (M v)) e' :=
    funext fun v => idealZ_eq Fs Gs _ _ e'
  rw [hq]
  unfold evIdeal
  have := Nat.div_mul_le_self e' 3
  have := Nat.mod_add_div e' 3
  by_cases h0 : e' % 3 = 0
  · simp only [ite_eq_left h0]
    obtain ⟨L, hL⟩ := hF (e' / 3)
    refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (e' / 3)) v => dd c (rowV v) (idealZ c Fs Gs (rowV v) (M v)) r)
      fun r => ?_
    have := r.isLt
    exact pw_dd hc he hde pw_rowV hZ (by omega) ((hN r).2 (by omega))
  simp only [ite_eq_right h0]
  by_cases h1 : e' % 3 = 1
  · simp only [ite_eq_left h1]
    exact hM _
  simp only [ite_eq_right h1]
  obtain ⟨L, hL⟩ := hG (e' / 3)
  refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (e' / 3)) v => x1 c (rowV v) (idealZ c Fs Gs (rowV v) (M v)) r)
    fun r => ?_
  have := r.isLt
  exact pw_x1 hc he hde pw_rowV hZ (by omega) fun r' hr' => (hN r').1 (by omega)

lemma atV_idealPhi (k : ℕ) : atV (idealPhi c Fs Gs k) = fun v => phiRow c k (rowV v) (zV c Fs Gs v) := rfl

lemma atV_idealPsi (k : ℕ) : atV (idealPsi c Fs Gs k) = fun v => psiRow c k (rowV v) (zV c Fs Gs v) := rfl

lemma kinksBelow_zero {d : ℕ} (B : ℕ) {U Zs : (Fin d → ℝ) → ℕ → ℝ} :
    KinksBelow c e (0 : Measure Unit) (fun _ => 0) U Zs B := fun _ =>
  ⟨fun _ => PExpr.noKinkAtom_zero _ e, fun _ => PExpr.noKinkAtom_zero _ e⟩

/-- A Lipschitz pair (Fs, Gs) for a configuration with act' the well-formed piecewise expression e. -/
structure PairHyp (c : Cfg) [Plan c] (e : PExpr 1) (Fs Gs : OuterFns) : Prop where
  hc : EntryRegA c
  he : e.WF
  hde : ∀ x, e.eval ![x] = c.dact x
  hF : OuterPL Fs
  hG : OuterPL Gs

/-- Every ideal event is a well-formed piecewise expression of the variables (no atom condition). -/
lemma PairHyp.pw0Z (H : PairHyp c e Fs Gs) (e' : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => zV c Fs Gs v e' :=
  pw_idealZ H.hc H.he H.hde H.hF H.hG pw_momV (kinksBelow_zero e') e' le_rfl

/-- **The ideal program of a Lipschitz pair has well-formed piecewise nonlinearities** (no atom condition). -/
theorem PairHyp.prog (H : PairHyp c e Fs Gs) : ProgWF (idealPhi c Fs Gs) (idealPsi c Fs Gs) :=
  ⟨fun k => by
    rw [atV_idealPhi]
    exact pw_phiRow H.hc H.he H.hde pw_rowV (E := k) (fun e' _ => H.pw0Z e') k (by omega) (kinksBelow_zero _),
  fun k => by
    rw [atV_idealPsi]
    exact pw_psiRow H.hc pw_rowV (E := k) (fun e' _ => H.pw0Z e') k (by omega)⟩

end Ideal

end TensorEngine.Programs.AdamMlp
