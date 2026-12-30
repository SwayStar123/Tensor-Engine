/- The first-layer row functions of the batch Adam program (`hh`, `h1`, `h2`, `d1` of `Defs.lean`) are
   piecewise-expressible (`PW`) when act is Lipschitz and act' is a well-formed piecewise expression e: act' enters
   `hh` only through e(h1_(r,b)), so its kinks are those of e along h1_(r,b) (r below the step).

   Ideal part (variables v = (moments, row), `NonSmooth.rowV`, `NonSmooth.momV`): the ideal program of every
   Lipschitz pair has well-formed piecewise nonlinearities (`PairHyp.prog`, the net's `AdamNet.pw0_prog` through
   `idealPhi_ab`). -/
import TensorEngine.Proofs.AdamBatch.NetRun
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

section Row

variable {d : ℕ} {c : Cfg d} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {m : ℕ} {pt : Ω → Fin m → ℝ}
  {f : (Fin m → ℝ) → ℝ} {e : PExpr 1}

/-- e has no atom along h1_(r,b) (sI (r+1) ≤ N: read by hh_(r+1)) and along h2_(r,b) (fI r b < N), b < B. -/
def KinksBelow (c : Cfg d) (e : PExpr 1) (μ : Measure Ω) (pt : Ω → Fin m → ℝ)
    (U Zs : (Fin m → ℝ) → ℕ → ℝ) (N : ℕ) : Prop :=
  ∀ r b, b < c.B → (sI c.B d (r + 1) ≤ N → NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r b) ∧
    (fI c.B d r b < N → NoKinkAlong μ pt e fun v => h2 c (U v) (Zs v) r b)

variable (hc : RegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) {U Zs : (Fin m → ℝ) → ℕ → ℝ}
  (hU : ∀ b, PW μ pt fun v => U v b) {E : ℕ} (hZ : ∀ e < E, PW μ pt fun v => Zs v e)

include hU hZ in
lemma pw_d1 {s b : ℕ} (h : eB c.B s b < E) : PW μ pt fun v => d1 c (U v) (Zs v) s b := by
  unfold d1
  exact (hU _).sub ((PW.const _).mul (hZ _ h))

include hc he hde hU hZ in
lemma pw_hh : ∀ t, 3 * (t * c.B) ≤ E →
    (∀ r < t, ∀ b < c.B, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r b) →
      ∀ j, PW μ pt fun v => hh c (U v) (Zs v) t j := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht hn j
  cases t with
  | zero =>
      simp only [hh_zero]
      exact hU j
  | succ t =>
      simp only [hh_succ]
      obtain ⟨L, hL⟩ := adS_pl hc (t + 1)
      have hm := slot_mono (B := c.B) (s := t) (t := t + 1) (by omega)
      refine (ih t (Nat.lt_succ_self t) (by omega) (fun r hr b hb => hn r (by omega) b hb) j).sub
        ((PW.const _).mul (PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (t + 1)) v =>
          (∑ b ∈ range c.B, d1 c (U v) (Zs v) r b * c.dact (h1of c (hh c (U v) (Zs v) r) b) * c.xs b j) / c.B)
          fun r => ?_))
      have hr := r.isLt
      have hmr := slot_mono (B := c.B) (s := r) (t := t + 1) (by omega)
      refine (PW.sum_range fun b hb => ?_).div_const _
      have hlt := slot_lt (B := c.B) (r := r) (t := t + 1) (b := b) hr hb
      refine ((pw_d1 hU hZ (by unfold eB; omega)).mul ?_).mul (PW.const _)
      refine PW.dact he hde ?_ (hn r (by omega) b hb)
      exact PW.sum fun j' => (PW.const _).mul
        (ih r hr (by omega) (fun r' hr' b' hb' => hn r' (by omega) b' hb') j')

include hc he hde hU hZ in
lemma pw_h1 {t : ℕ} (b : ℕ) (ht : 3 * (t * c.B) ≤ E)
    (hn : ∀ r < t, ∀ b' < c.B, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r b') :
    PW μ pt fun v => h1 c (U v) (Zs v) t b := by
  unfold h1 h1of
  exact PW.sum fun j => (PW.const _).mul (pw_hh hc he hde hU hZ t ht hn j)

include hU hZ in
lemma pw_h2 {t b : ℕ} (h : eF c.B t b < E) : PW μ pt fun v => h2 c (U v) (Zs v) t b := by
  unfold h2
  exact (hU _).sub ((PW.const _).mul (hZ _ h))

end Row

/-! ### The ideal program at stage a: variables v = (moments, row) -/

section Ideal

variable {d a : ℕ}

/-- The ideal events of the variables, read at their moments. -/
abbrev zV (c : Cfg d) (Fs Gs : OuterFns c.B) (v : Fin (a + a) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (rowV v) (momV v)

variable {c : Cfg d} {Fs Gs : OuterFns c.B} {e : PExpr 1}

lemma kinksBelow_zero (N : ℕ) {U Zs : (Fin (a + a) → ℝ) → ℕ → ℝ} :
    KinksBelow c e (0 : Measure Unit) (fun _ => 0) U Zs N := fun _ _ _ =>
  ⟨fun _ => PExpr.noKinkAtom_zero _ e, fun _ => PExpr.noKinkAtom_zero _ e⟩

/-- A Lipschitz pair (Fs, Gs) for a configuration with act' the bounded, Lipschitz-well-formed piecewise expression
    e. -/
structure PairHyp (c : Cfg d) (e : PExpr 1) (Fs Gs : OuterFns c.B) : Prop where
  hc : RegA c
  hdb : ∃ B, ∀ x, |c.dact x| ≤ B
  hl : e.LipWF
  hde : ∀ x, e.eval ![x] = c.dact x
  hF : OuterPL Fs
  hG : OuterPL Gs

lemma PairHyp.he (H : PairHyp c e Fs Gs) : e.WF := H.hl.wf

lemma PairHyp.reg (H : PairHyp c e Fs Gs) : (AsNet.net c e).RegPW := AsNet.net_reg H.hc H.hdb H.hl trivial H.hde

/-- Every ideal event is a well-formed piecewise expression of the variables (no atom condition). -/
lemma PairHyp.pw0Z (H : PairHyp c e Fs Gs) (e' : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => zV c Fs Gs v e' := by
  simpa only [AsNet.idealZ_ab H.hde] using
    AdamNet.pw0_idealZ (a := a) H.reg (AsNet.outerPL_ofPair H.hF H.hG) (d + 1 + e')

/-- **The ideal program of a Lipschitz pair has well-formed piecewise nonlinearities** (no atom condition). -/
theorem PairHyp.prog (H : PairHyp c e Fs Gs) : ProgWF (idealPhi c Fs Gs) (idealPsi c Fs Gs) := by
  have hφ : (AsNet.net c e).idealPhi (AsNet.ofPair Fs Gs) = idealPhi c Fs Gs :=
    funext (AsNet.idealPhi_ab H.hde Fs Gs)
  have hψ : (AsNet.net c e).idealPsi (AsNet.ofPair Fs Gs) = idealPsi c Fs Gs :=
    funext (AsNet.idealPsi_ab H.hde Fs Gs)
  exact hφ ▸ hψ ▸ AdamNet.pw0_prog H.reg (AsNet.outerPL_ofPair H.hF H.hG)

end Ideal

end TensorEngine.Programs.AdamBatch
