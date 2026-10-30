/- The frozen ideal Adam program with act' a Lipschitz piecewise expression e: the hypotheses (`KinkFree`: e has no
   atom along the limit pre-activations h1*_r, r < T, and h2*_t, t ≤ T), the program is piecewise up to the horizon
   (`PwHyp.prog`: every kink of a nonlinearity is a kink of e along h1*_r or h2*_r, read off the top-stage limit row,
   `kinksBelow_top`), so its rows obey the LLN for piecewise row functionals with no pivot hypothesis (`rowsLLN`, from
   `NonSmooth.frozen_rows_lln_pw`); the row functions are such functionals (`genPW_*`); and the stored limit output
   is the expectation over the limit rows (`mStar_oI`). -/
import TensorEngine.Proofs.Programs.Adam.Exec
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX GenX.NonSmooth

/-- **The no-atom hypothesis**: e has no atom along the limit pre-activations h1*_r (r < T, read by h1_(r+1)) and
    h2*_t (t ≤ T, read by δh2_t) of the ideal program of (Fs, Gs). -/
def KinkFree (c : Cfg) (T : ℕ) (e : PExpr 1) (Fs Gs : OuterFns) : Prop :=
  (∀ r < T, e.NoKinkAtom (stdPi (K T)) fun ξ => ![h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r]) ∧
    ∀ t ≤ T, e.NoKinkAtom (stdPi (K T)) fun ξ => ![h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t]

/-- The hypotheses of the act-generic closeness for a pair (Fs, Gs): `RegA c`, act' bounded and equal to e, a
    Lipschitz piecewise expression without atoms along the limit pre-activations, Fs and Gs Lipschitz. -/
structure PwHyp (c : Cfg) (T : ℕ) (e : PExpr 1) (Fs Gs : OuterFns) : Prop where
  hc : RegA c
  dactB : ∃ B, ∀ x, |c.dact x| ≤ B
  he : e.LipWF
  hde : ∀ x, e.eval ![x] = c.dact x
  hF : OuterPL Fs
  hG : OuterPL Gs
  hk : KinkFree c T e Fs Gs

variable {c : Cfg} {T : ℕ} {e : PExpr 1} {Fs Gs : OuterFns}

/-- The stage-a limit point read off the top-stage row. -/
abbrev ptT (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (a : ℕ) (ha : a ≤ K T) : (Fin (K T) → ℝ) → Fin (a + a) → ℝ :=
  topPt (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) a ha

lemma zV_ptT {a : ℕ} (ha : a ≤ K T) (ξ : Fin (K T) → ℝ) {e' : ℕ} (he' : e' + 3 ≤ a) :
    zV c Fs Gs (ptT c T Fs Gs a ha ξ) e' = zStar c T Fs Gs ξ e' :=
  idealZ_congr Fs Gs _ _ _ _ e' (fun b hb => rowV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ)
    fun b hb => momV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ

/-- **No kink of a stage-a nonlinearity has an atom**: they are kinks of e along h1*_r, h2*_r. -/
lemma kinksBelow_top (hk : KinkFree c T e Fs Gs) {a : ℕ} (ha : a ≤ K T) :
    KinksBelow c e (stdPi (K T)) (ptT c T Fs Gs a ha) rowV (zV c Fs Gs) a := by
  intro r
  refine ⟨fun hr => ?_, fun hr => ?_⟩
  · have hpt : (fun ξ => ![h1 c (rowV (ptT c T Fs Gs a ha ξ)) (zV c Fs Gs (ptT c T Fs Gs a ha ξ)) r])
        = fun ξ => ![h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r] := funext fun ξ => by
      rw [h1_congr _ _ _ _ r (fun i hi => rowV_topPt_lt _ _ _ _ _ _ ha (by unfold fI at hi; omega) ξ)
        fun e' he' => zV_ptT ha ξ (by omega)]
      rfl
    unfold NoKinkAlong
    rw [hpt]
    exact hk.1 r (by unfold K at ha; omega)
  · have hpt : (fun ξ => ![h2 c (rowV (ptT c T Fs Gs a ha ξ)) (zV c Fs Gs (ptT c T Fs Gs a ha ξ)) r])
        = fun ξ => ![h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r] := funext fun ξ => by
      rw [h2_congr _ _ _ _ r (fun i hi => rowV_topPt_lt _ _ _ _ _ _ ha (by unfold oI at hi; omega) ξ)
        fun e' he' => zV_ptT ha ξ (by omega)]
      rfl
    unfold NoKinkAlong
    rw [hpt]
    exact hk.2 r (by unfold K at ha; omega)

variable (H : PwHyp c T e Fs Gs)
include H

/-- The Lipschitz pair of the hypotheses. -/
lemma PwHyp.pair : PairHyp c e Fs Gs := ⟨H.hc, H.he.wf, H.hde, H.hF, H.hG⟩

/-- The events below a are piecewise at the stage-a limit point. -/
lemma pw_zV {a : ℕ} (ha : a ≤ K T) : ∀ e' < a, PW (stdPi (K T)) (ptT c T Fs Gs a ha) fun v => zV c Fs Gs v e' :=
  fun e' he' => pw_idealZ H.hc H.he.wf H.hde H.hF H.hG pw_momV (kinksBelow_top H.hk ha) e' he'.le

/-- **The frozen ideal program is piecewise up to the horizon.** -/
theorem PwHyp.prog : ProgPW (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) where
  toProgWF := H.pair.prog
  phi a ha := by
    rw [atV_idealPhi]
    exact pw_phiRow H.hc H.he.wf H.hde pw_rowV (pw_zV H ha.le) a (by omega) (kinksBelow_top H.hk ha.le)
  psi b hb := by
    rw [atV_idealPsi]
    exact pw_psiRow H.hc pw_rowV (pw_zV H hb) b (by omega)

omit H in
/-- A row functional is piecewise at the top-stage limit point (events read at the moments). -/
abbrev GenPW (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) : GenX.RowFn → Prop :=
  GenPWAt (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (idealZ c Fs Gs)

/-- **The frozen ideal rows obey the LLN for piecewise row functionals**, no pivot hypothesis. -/
theorem rowsLLN :
    RowsLLN (GenPW c T Fs Gs) (fun _ Ws => idA c T Fs Gs Ws) (fun _ Ws => idZ c T Fs Gs Ws) (uStar c T Fs Gs)
      (zStar c T Fs Gs) :=
  frozen_rows_lln_pw H.prog (idealZ c Fs Gs)

/-! ### The row functions are piecewise -/

/-- act' of a piecewise functional along whose limit e has no atom is piecewise. -/
lemma genPW_dact {q : GenX.RowFn} (hq : GenPW c T Fs Gs q)
    (hk : e.NoKinkAtom (stdPi (K T)) fun ξ => ![q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)]) :
    GenPW c T Fs Gs fun u z => c.dact (q u z) :=
  (hq.expr H.he.wf hk).congr fun _ => H.hde _

lemma genPW_h1 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => h1 c u z t :=
  pw_h1 H.hc H.he.wf H.hde pw_rowV (pw_zV H le_rfl) t (by unfold K; omega)
    fun r hr => (kinksBelow_top H.hk le_rfl r).1 (by unfold K; omega)

lemma genPW_x1 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => x1 c u z t :=
  (genPW_h1 H ht).fn H.hc.act

lemma genPW_h2 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => h2 c u z t :=
  pw_h2 pw_rowV (pw_zV H le_rfl) (by unfold K; omega)

lemma genPW_vv {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => vv c u z t :=
  pw_vv H.hc pw_rowV (pw_zV H le_rfl) (by unfold K; omega)

lemma genPW_dd {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => dd c u z t :=
  pw_dd H.hc H.he.wf H.hde pw_rowV (pw_zV H le_rfl) (by unfold K; omega)
    ((kinksBelow_top H.hk le_rfl t).2 (by unfold K; omega))

lemma genPW_d1 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => d1 c u z t :=
  pw_d1 pw_rowV (pw_zV H le_rfl) (by unfold K; omega)

lemma genPW_rowF {t : ℕ} (ht : t ≤ T) (d : Fin (t + t + 1)) : GenPW c T Fs Gs fun u z => rowF c t u z d := by
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [ite_eq_left h1]
    exact genPW_dd H (by omega)
  simp only [ite_eq_right h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [ite_eq_left h2]
    exact genPW_x1 H (by omega)
  simp only [ite_eq_right h2]
  exact genPW_x1 H ht

lemma genPW_rowG {t : ℕ} (ht : t ≤ T) (d : Fin (t + t + 1)) : GenPW c T Fs Gs fun u z => rowG c t u z d := by
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [ite_eq_left h1]
    exact genPW_dd H (by omega)
  simp only [ite_eq_right h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [ite_eq_left h2]
    exact genPW_x1 H (by omega)
  simp only [ite_eq_right h2]
  exact genPW_dd H ht

/-- The stored limit output is the stated limit output E[v*_t act(h2*_t)]. -/
lemma mStar_oI {t : ℕ} (ht : t ≤ T) :
    mStar c T Fs Gs (oI t) = ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t) ∂(stdPi (K T)) := by
  rw [mStar_psi_of (by unfold oI K; omega) (H.prog.measurable_psi _ _ _)]
  simp only [psiRow_oI]

end TensorEngine.Programs.AdamMlp
