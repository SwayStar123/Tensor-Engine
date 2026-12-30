/- The first-layer and gain row functions of the NormAdam program (`h1`, the gain `gm`, `dA`, `h2`, ... of
   `Construction.lean`) are piecewise-expressible (`PW`) when act and the norm scale are Lipschitz and act' is a
   well-formed piecewise expression e (`step (var 0)` for relu'): act' enters `h1` and `gm` only through e(h1_r) (in
   the Adam histories of the first layer), so their kinks at step t are those of e along h1_r (r < t).

   Ideal part (stage a, variables v = (moments, row)): the ideal program of every Lipschitz pair has well-formed
   piecewise nonlinearities (`PairHyp.prog`, the net's `AdamNet.pw0_prog` through `idealPhi_ab`). -/
import TensorEngine.Proofs.NormAdam.NetLimit
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth

section Row

variable {c : Cfg} {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin d → ℝ} {e : PExpr 1}

/-- e has no atom along h1_r (5r + 7 ≤ a) and h2_r (5r + 5 ≤ a): the kinks of the instructions below a. -/
def KinksBelow (c : Cfg) (e : PExpr 1) (μ : Measure Ω) (pt : Ω → Fin d → ℝ) (U Zs : (Fin d → ℝ) → ℕ → ℝ)
    (a : ℕ) : Prop :=
  ∀ r, (5 * r + 7 ≤ a → NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) ∧
    (5 * r + 5 ≤ a → NoKinkAlong μ pt e fun v => h2 c (U v) (Zs v) r)

variable (hc : RegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) {U Zs : (Fin d → ℝ) → ℕ → ℝ}
  (hU : ∀ b, PW μ pt fun v => U v b) {E : ℕ} (hZ : ∀ e < E, PW μ pt fun v => Zs v e)

include hc hZ in
lemma pw_sc {t : ℕ} (h : 5 * t < E) : PW μ pt fun v => sc c (Zs v) t :=
  (hZ _ h).fn hc.scale

include hU hZ in
lemma pw_dx {t : ℕ} (h : 5 * t + 3 < E) : PW μ pt fun v => dx c (U v) (Zs v) t :=
  (hU _).sub ((PW.const _).mul (hZ _ h))

/-- dA_t and the gain gradient gG_t are piecewise given the pieces they read. -/
lemma pw_dA_of {t : ℕ} (hh : PW μ pt fun v => h1 c (U v) (Zs v) t) (hg : PW μ pt fun v => gm c (U v) (Zs v) t)
    (hx : PW μ pt fun v => dx c (U v) (Zs v) t) (hs : PW μ pt fun v => sc c (Zs v) t)
    (hz : PW μ pt fun v => Zs v (5 * t + 4)) (hca : Lip c.act) : PW μ pt fun v => dA c (U v) (Zs v) t := by
  unfold dA aa
  exact (((hg.mul hx).mul hs).sub (((hh.fn hca).mul hz).mul (hs.mul (hs.mul hs)))).congr fun v => by ring

lemma pw_gG_of {t : ℕ} (hh : PW μ pt fun v => h1 c (U v) (Zs v) t) (hx : PW μ pt fun v => dx c (U v) (Zs v) t)
    (hs : PW μ pt fun v => sc c (Zs v) t) (hca : Lip c.act) : PW μ pt fun v => gG c (U v) (Zs v) t := by
  unfold gG aa
  exact (hx.mul (hh.fn hca)).mul hs

include hc he hde hU hZ in
/-- The first layer and the gain, jointly (the recursion of `hg`), when e has no atom along the earlier h1_r. -/
lemma pw_hg : ∀ t, 5 * t ≤ E → (∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) →
    (PW μ pt fun v => h1 c (U v) (Zs v) t) ∧ PW μ pt fun v => gm c (U v) (Zs v) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht hn
  cases t with
  | zero =>
      simp only [h1_zero, gm_zero]
      exact ⟨hU 0, PW.const _⟩
  | succ t =>
      simp only [h1_succ, gm_succ]
      have hr : ∀ r : Fin (t + 1), ((PW μ pt fun v => h1 c (U v) (Zs v) r) ∧ PW μ pt fun v => gm c (U v) (Zs v) r) ∧
          (PW μ pt fun v => dx c (U v) (Zs v) r) ∧ PW μ pt fun v => sc c (Zs v) r := fun r => by
        have := r.isLt
        exact ⟨ih r (by omega) (by omega) fun r' hr' => hn r' (by omega), pw_dx hU hZ (by omega),
          pw_sc hc hZ (by omega)⟩
      obtain ⟨L, hL⟩ := AdamMlp.adS_pl hc.adam (t + 1)
      have ht' := ih t (Nat.lt_succ_self t) (by omega) fun r hr => hn r (by omega)
      refine ⟨ht'.1.sub ((PW.const _).mul (PW.comp ⟨L, 0, hL⟩
          (F := fun (r : Fin (t + 1)) v => c.dact (h1 c (U v) (Zs v) r) * dA c (U v) (Zs v) r) fun r => ?_)),
        ht'.2.sub ((PW.const _).mul (PW.comp ⟨L, 0, hL⟩
          (F := fun (r : Fin (t + 1)) v => gG c (U v) (Zs v) r) fun r => ?_))⟩
      · obtain ⟨⟨hh, hg⟩, hx, hs⟩ := hr r
        have := r.isLt
        exact (PW.dact he hde hh (hn r (by omega))).mul
          (pw_dA_of hh hg hx hs (hZ _ (by omega)) hc.act)
      · obtain ⟨⟨hh, -⟩, hx, hs⟩ := hr r
        exact pw_gG_of hh hx hs hc.act

include hc he hde hU hZ in
lemma pw_h1 {t : ℕ} (ht : 5 * t ≤ E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => h1 c (U v) (Zs v) t :=
  (pw_hg hc he hde hU hZ t ht hn).1

include hc he hde hU hZ in
lemma pw_gm {t : ℕ} (ht : 5 * t ≤ E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => gm c (U v) (Zs v) t :=
  (pw_hg hc he hde hU hZ t ht hn).2

include hc he hde hU hZ in
lemma pw_dA {t : ℕ} (ht : 5 * t + 4 < E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => dA c (U v) (Zs v) t :=
  pw_dA_of (pw_h1 hc he hde hU hZ (by omega) hn) (pw_gm hc he hde hU hZ (by omega) hn) (pw_dx hU hZ (by omega))
    (pw_sc hc hZ (by omega)) (hZ _ ht) hc.act

include hU hZ in
lemma pw_h2 {t : ℕ} (ht : 5 * t + 1 < E) : PW μ pt fun v => h2 c (U v) (Zs v) t := by
  unfold h2
  exact (hU _).sub ((PW.const _).mul (hZ _ ht))

end Row

/-! ### The ideal program at stage a: variables v = (moments, row) -/

section Ideal

variable {a : ℕ}

/-- The ideal events of the variables, read at their moments. -/
abbrev zV (c : Cfg) (Fs Gs : OuterFns) (v : Fin (a + a) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (rowV v) (momV v)

variable {c : Cfg} {Fs Gs : OuterFns} {e : PExpr 1}

lemma kinksBelow_zero {d : ℕ} (B : ℕ) {U Zs : (Fin d → ℝ) → ℕ → ℝ} :
    KinksBelow c e (0 : Measure Unit) (fun _ => 0) U Zs B := fun _ =>
  ⟨fun _ => PExpr.noKinkAtom_zero _ e, fun _ => PExpr.noKinkAtom_zero _ e⟩

/-- A Lipschitz pair (Fs, Gs) for a configuration with act' the bounded, Lipschitz-well-formed piecewise expression
    e. -/
structure PairHyp (c : Cfg) (e : PExpr 1) (Fs Gs : OuterFns) : Prop where
  hc : RegA c
  hdb : ∃ B, ∀ x, |c.dact x| ≤ B
  hl : e.LipWF
  hde : ∀ x, e.eval ![x] = c.dact x
  hF : AdamMlp.OuterPL Fs
  hG : AdamMlp.OuterPL Gs

lemma PairHyp.reg (H : PairHyp c e Fs Gs) : (AsNet.net c e).RegPW :=
  AsNet.net_reg (ker := fun _ => True) H.hc H.hdb H.hl trivial H.hde

/-- Every ideal event is a well-formed piecewise expression of the variables (no atom condition). -/
lemma PairHyp.pw0Z (H : PairHyp c e Fs Gs) (e' : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => zV c Fs Gs v e' := by
  simpa only [AsNet.idealZ_ab H.hde] using
    AdamNet.pw0_idealZ (a := a) H.reg (AsNet.outerPL_ofPair H.hF H.hG) (3 + e')

/-- **The ideal program of a Lipschitz pair has well-formed piecewise nonlinearities** (no atom condition). -/
theorem PairHyp.prog (H : PairHyp c e Fs Gs) : ProgWF (idealPhi c Fs Gs) (idealPsi c Fs Gs) := by
  have hφ : (AsNet.net c e).idealPhi (AsNet.ofPair Fs Gs) = idealPhi c Fs Gs :=
    funext (AsNet.idealPhi_ab H.hde Fs Gs)
  have hψ : (AsNet.net c e).idealPsi (AsNet.ofPair Fs Gs) = idealPsi c Fs Gs :=
    funext (AsNet.idealPsi_ab H.hde Fs Gs)
  exact hφ ▸ hψ ▸ AdamNet.pw0_prog H.reg (AsNet.outerPL_ofPair H.hF H.hG)

end Ideal

end TensorEngine.Programs.NormAdamExec
