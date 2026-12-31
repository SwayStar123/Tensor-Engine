/- The ideal program of the batch Adam net at stage a, variables v = (moments, row) (`NonSmooth.rowV`,
   `NonSmooth.momV`): every Lipschitz pair has well-formed piecewise nonlinearities (`PairHyp.prog`, the net's
   `AdamNet.pw0_prog` through `idealPhi_ab`), and its first-layer rows (`h1`, `d1`, `h2` of `Defs.lean`) are
   piecewise, instances of the net's regular row expressions (`AdamNet.pw0_reR`). -/
import TensorEngine.Proofs.AdamBatch.NetRun

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### The ideal program at stage a: variables v = (moments, row) -/

section Ideal

variable {d a : ℕ}

/-- The ideal events of the variables, read at their moments. -/
abbrev zV (c : Cfg d) (Fs Gs : OuterFns c.B) (v : Fin (a + a) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (rowV v) (momV v)

variable {c : Cfg d} {Fs Gs : OuterFns c.B} {e : PExpr 1}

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

lemma PairHyp.reg (H : PairHyp c e Fs Gs) : (AsNet.net c e).RegPW := AsNet.net_reg H.hc H.he (AdamNet.kerPW_of H.hdb H.hl H.hde)

/-- A regular row expression of the net, read at the ideal events, is piecewise in the variables. -/
lemma PairHyp.pw0_reR (H : PairHyp c e Fs Gs) (t : ℕ) {E : AdamNet.RE (AsNet.Tg c) (AsNet.Vc d)}
    (hE : E.RegPW (AsNet.net c e).Bdd) {q : RowFn}
    (hq : ∀ u z, (AsNet.net c e).reR u z t E = q u (AsNet.zs d z)) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => q (rowV v) (zV c Fs Gs v) :=
  (AdamNet.pw0_reR ((AsNet.net c e).idealZ (AsNet.ofPair Fs Gs))
    (AdamNet.pw0_idealZ H.reg (AsNet.outerPL_ofPair H.hF H.hG)) H.reg t hE).congr fun v => by
    simp only [hq]
    congr 1
    exact funext (AsNet.idealZ_ab H.hde _ _ _ _)

lemma PairHyp.pw0_h1 (H : PairHyp c e Fs Gs) (t b : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => h1 c (rowV v) (zV c Fs Gs v) t b :=
  H.pw0_reR t (AsNet.regH1 b) (q := fun u z => h1 c u z t b) fun u z => by
    simp [AsNet.reR_h1, h1, AsNet.vparR_col H.hde]

lemma PairHyp.pw0_d1 (H : PairHyp c e Fs Gs) (t : ℕ) {b : ℕ} (hb : b < c.B) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => d1 c (rowV v) (zV c Fs Gs v) t b :=
  H.pw0_reR t (E := .row (AsNet.d1T c ⟨b, hb⟩)) trivial (q := fun u z => d1 c u z t b) fun u z =>
    AsNet.reR_row_d1 u z t ⟨b, hb⟩

lemma PairHyp.pw0_h2 (H : PairHyp c e Fs Gs) (t : ℕ) {b : ℕ} (hb : b < c.B) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => h2 c (rowV v) (zV c Fs Gs v) t b :=
  H.pw0_reR t (E := .row (AsNet.h2T c ⟨b, hb⟩)) trivial (q := fun u z => h2 c u z t b) fun u z =>
    AsNet.reR_row_h2 u z t ⟨b, hb⟩

/-- **The ideal program of a Lipschitz pair has well-formed piecewise nonlinearities** (no atom condition). -/
theorem PairHyp.prog (H : PairHyp c e Fs Gs) : ProgWF (idealPhi c Fs Gs) (idealPsi c Fs Gs) := by
  have hφ : (AsNet.net c e).idealPhi (AsNet.ofPair Fs Gs) = idealPhi c Fs Gs :=
    funext (AsNet.idealPhi_ab H.hde Fs Gs)
  have hψ : (AsNet.net c e).idealPsi (AsNet.ofPair Fs Gs) = idealPsi c Fs Gs :=
    funext (AsNet.idealPsi_ab H.hde Fs Gs)
  exact hφ ▸ hψ ▸ AdamNet.pw0_prog H.reg (AsNet.outerPL_ofPair H.hF H.hG)

end Ideal

end TensorEngine.Programs.AdamBatch
