/- The frozen ideal batch Adam program with act' a Lipschitz piecewise expression e (batch copy of
   `Programs/Adam/IdealPW.lean`): the hypotheses (`KinkFree`: e has no atom along the limit pre-activations h1*_(r,b),
   r < T, and h2*_(t,b), t ≤ T), the program is piecewise up to the horizon (`PwHyp.prog`: every kink of a
   nonlinearity is a kink of e along h1*_(r,b) or h2*_(r,b), read off the top-stage limit row, `kinksBelow_top`), so
   its rows obey the LLN for piecewise row functionals with no pivot hypothesis (`rowsLLN`, from
   `NonSmooth.frozen_rows_lln_pw`); the row functions are such functionals (`genPW_*`); and the stored limit output
   is the expectation over the limit rows (`mStar_oI`). -/
import TensorEngine.Proofs.AdamBatch.IdealProg
import TensorEngine.Proofs.AdamBatch.RowPW
import TensorEngine.Proofs.Programs.Adam.IdealProg

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth

variable {d : ℕ}

/-- **The no-atom hypothesis**: e has no atom along the limit pre-activations h1*_(r,b) (r < T, read by hh_(r+1)) and
    h2*_(t,b) (t ≤ T, read by δh2_(t,b)) of the ideal program of (Fs, Gs). -/
def KinkFree (c : Cfg d) (T : ℕ) (e : PExpr 1) (Fs Gs : OuterFns c.B) : Prop :=
  ∀ b < c.B,
    (∀ r < T, e.NoKinkAtom (stdPi (K c.B d T)) fun ξ => ![h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r b]) ∧
    ∀ t ≤ T, e.NoKinkAtom (stdPi (K c.B d T)) fun ξ => ![h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b]

/-- The hypotheses of the act-generic closeness for a pair (Fs, Gs): `RegA c`, act' bounded and equal to e, a
    Lipschitz piecewise expression without atoms along the limit pre-activations, Fs and Gs Lipschitz. -/
structure PwHyp (c : Cfg d) (T : ℕ) (e : PExpr 1) (Fs Gs : OuterFns c.B) : Prop where
  hc : RegA c
  dactB : ∃ B, ∀ x, |c.dact x| ≤ B
  he : e.LipWF
  hde : ∀ x, e.eval ![x] = c.dact x
  hF : OuterPL Fs
  hG : OuterPL Gs
  hk : KinkFree c T e Fs Gs

variable {c : Cfg d} {T : ℕ} {e : PExpr 1} {Fs Gs : OuterFns c.B}

/-- The stage-a limit point read off the top-stage row. -/
abbrev ptT (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) (a : ℕ) (ha : a ≤ K c.B d T) :
    (Fin (K c.B d T) → ℝ) → Fin (a + a) → ℝ :=
  topPt (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) a ha

lemma zV_ptT {a : ℕ} (ha : a ≤ K c.B d T) (ξ : Fin (K c.B d T) → ℝ) {e' : ℕ} (he' : e' + (d + 1) + 1 ≤ a) :
    zV c Fs Gs (ptT c T Fs Gs a ha ξ) e' = zStar c T Fs Gs ξ e' :=
  idealZ_congr Fs Gs _ _ _ _ e' (fun b hb => rowV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ)
    fun b hb => momV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ

/-- **No kink of a stage-a nonlinearity below N has an atom**: they are kinks of e along h1*_(r,b), h2*_(r,b). -/
lemma kinksBelow_top (hk : KinkFree c T e Fs Gs) {a N : ℕ} (ha : a ≤ K c.B d T) (hNa : N ≤ a)
    (hNK : N < K c.B d T) : KinksBelow c e (stdPi (K c.B d T)) (ptT c T Fs Gs a ha) rowV (zV c Fs Gs) N := by
  intro r b hb
  refine ⟨fun hr => ?_, fun hr => ?_⟩
  · have hrT : r < T := by
      have : (r + 1) * c.B < (T + 1) * c.B := by unfold sI K at *; omega
      have := Nat.lt_of_mul_lt_mul_right this
      omega
    have hs := sI_mono (B := c.B) (d := d) (show r ≤ r + 1 by omega)
    have hpt : (fun ξ => ![h1 c (rowV (ptT c T Fs Gs a ha ξ)) (zV c Fs Gs (ptT c T Fs Gs a ha ξ)) r b])
        = fun ξ => ![h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r b] := funext fun ξ => by
      rw [h1_congr _ _ _ _ r b (fun i hi => rowV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ)
        fun e' he' => zV_ptT ha ξ (by unfold sI at *; omega)]
      rfl
    unfold NoKinkAlong
    rw [hpt]
    exact (hk b hb).1 r hrT
  · have hrT : r ≤ T := by
      by_contra hcon
      have := Nat.mul_le_mul_right c.B (show T + 1 ≤ r by omega)
      unfold fI K at *
      omega
    have hpt : (fun ξ => ![h2 c (rowV (ptT c T Fs Gs a ha ξ)) (zV c Fs Gs (ptT c T Fs Gs a ha ξ)) r b])
        = fun ξ => ![h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r b] := funext fun ξ => by
      rw [h2_congr _ _ _ _ r b (fun i hi => rowV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ)
        fun e' he' => zV_ptT ha ξ (by unfold fI eF at *; omega)]
      rfl
    unfold NoKinkAlong
    rw [hpt]
    exact (hk b hb).2 r hrT

/-- The stored limit output is the stated limit output E[v*_t act(h2*_(t,b))] (stage invariance of the limit
    parameters and of the row map, `GenX.momStar_full`). -/
lemma mStar_oI (H : PairHyp c e Fs Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    mStar c T Fs Gs (oI c.B d t b) = ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T)) := by
  have hk := oI_lt_K (d := d) ht hb
  have h := GenX.momStar_full (aMat c.B d T) (aTr d) (fun _ => 1) hk (H.prog.measurable_psi _ _ _)
  rw [← GenX.pg_star4_eq _ _ _ _ _ hk] at h
  have key : mStar c T Fs Gs (oI c.B d t b)
      = ∫ ξ, psiRow c (oI c.B d t b) (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) ∂(stdPi (K c.B d T)) := by
    refine h.trans (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
    have hu : ∀ i < oI c.B d t b, eg (fun j : Fin (oI c.B d t b) => GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1)
        (idealPhi c Fs Gs) (K c.B d T) (thStar c T Fs Gs) ξ (Fin.castLE hk.le j)) i = uStar c T Fs Gs ξ i :=
      fun i hi => AdamMlp.eg_castLE' hk.le _ hi
    exact psiRow_congr _ _ _ _ _ hu fun e he => idealZ_congr Fs Gs _ _ _ _ e (fun i hi => hu i (by omega))
      fun i hi => GenX.eg_momStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hk.le
        (by omega)
  rw [key]
  simp only [psiRow_oI c hb]

variable (H : PwHyp c T e Fs Gs)
include H

/-- The Lipschitz pair of the hypotheses. -/
lemma PwHyp.pair : PairHyp c e Fs Gs := ⟨H.hc, H.he.wf, H.hde, H.hF, H.hG⟩

/-- The events below N are piecewise at the stage-a limit point (N ≤ a, N < K). -/
lemma pw_zV {a N : ℕ} (ha : a ≤ K c.B d T) (hNa : N ≤ a) (hNK : N < K c.B d T) :
    ∀ e', e' + (d + 1) ≤ N → PW (stdPi (K c.B d T)) (ptT c T Fs Gs a ha) fun v => zV c Fs Gs v e' :=
  pw_idealZ H.hc H.he.wf H.hde H.hF H.hG AdamMlp.pw_momV (kinksBelow_top H.hk ha hNa hNK)

/-- **The frozen ideal program is piecewise up to the horizon.** -/
theorem PwHyp.prog : ProgPW (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) where
  toProgWF := H.pair.prog
  phi a ha := by
    rw [atV_idealPhi]
    exact pw_phiRow H.hc H.he.wf H.hde AdamMlp.pw_rowV (E := a - d)
      (fun e' he' => pw_zV H ha.le le_rfl ha e' (by omega)) a (by omega) (kinksBelow_top H.hk ha.le le_rfl ha)
  psi b hb := by
    rw [atV_idealPsi]
    have : 0 < K c.B d T := by unfold K; omega
    exact pw_psiRow H.hc AdamMlp.pw_rowV (E := b - (d + 1))
      (fun e' he' => pw_zV H hb (N := b - 1) (Nat.sub_le _ _) (by omega) e' (by omega)) b (by omega)

omit H in
/-- A row functional is piecewise at the top-stage limit point (events read at the moments). -/
abbrev GenPW (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) : GenX.RowFn → Prop :=
  GenPWAt (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) (idealZ c Fs Gs)

/-- **The frozen ideal rows obey the LLN for piecewise row functionals**, no pivot hypothesis. -/
theorem rowsLLN :
    RowsLLN (GenPW c T Fs Gs) (fun _ Ws => idA c T Fs Gs Ws) (fun _ Ws => idZ c T Fs Gs Ws) (uStar c T Fs Gs)
      (zStar c T Fs Gs) :=
  frozen_rows_lln_pw H.prog (idealZ c Fs Gs)

/-! ### The row functions are piecewise -/

/-- act' of a piecewise functional along whose limit e has no atom is piecewise. -/
lemma genPW_dact {q : GenX.RowFn} (hq : GenPW c T Fs Gs q)
    (hk : e.NoKinkAtom (stdPi (K c.B d T)) fun ξ => ![q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)]) :
    GenPW c T Fs Gs fun u z => c.dact (q u z) :=
  (hq.expr H.he.wf hk).congr fun _ => H.hde _

/-- The events below 3 (T + 1) B at the top stage, and the kinks below K − 1 (all steps ≤ T). -/
lemma pwTop : ∀ e', e' < 3 * ((T + 1) * c.B) →
    PW (stdPi (K c.B d T)) (ptT c T Fs Gs (K c.B d T) le_rfl) fun v => zV c Fs Gs v e' :=
  fun e' he' => pw_zV H le_rfl (N := K c.B d T - 1) (Nat.sub_le _ _) (by unfold K; omega) e' (by unfold K; omega)

lemma kinksTop : KinksBelow c e (stdPi (K c.B d T)) (ptT c T Fs Gs (K c.B d T) le_rfl) rowV (zV c Fs Gs)
    (K c.B d T - 1) :=
  kinksBelow_top H.hk le_rfl (Nat.sub_le _ _) (by unfold K; omega)

omit H in
lemma sI_lt_top {t : ℕ} (ht : t ≤ T) (hB : 0 < c.B) : sI c.B d t < K c.B d T := by
  have := slot_lt (B := c.B) (r := t) (t := T + 1) (b := 0) (by omega) hB
  unfold sI K
  omega

omit H in
lemma fI_lt_top {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : fI c.B d t b + 1 < K c.B d T := by
  have := slot_lt (B := c.B) (r := t) (t := T + 1) (b := b) (by omega) hb
  unfold fI K
  omega

lemma genPW_h1 {t : ℕ} (ht : t ≤ T) (b : ℕ) : GenPW c T Fs Gs fun u z => h1 c u z t b := by
  have := slot_mono (B := c.B) (s := t) (t := T + 1) (by omega)
  exact pw_h1 H.hc H.he.wf H.hde AdamMlp.pw_rowV (pwTop H) b (by omega) fun r hr b' hb' =>
    (kinksTop H r b' hb').1 (by have := sI_lt_top (d := d) (c := c) (T := T) (t := r + 1) (by omega) c.Bpos; omega)

lemma genPW_x1 {t : ℕ} (ht : t ≤ T) (b : ℕ) : GenPW c T Fs Gs fun u z => x1 c u z t b :=
  (genPW_h1 H ht b).fn H.hc.act

lemma genPW_h2 {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : GenPW c T Fs Gs fun u z => h2 c u z t b :=
  pw_h2 AdamMlp.pw_rowV (pwTop H) (by have := slot_lt (B := c.B) (r := t) (t := T + 1) (b := b) (by omega) hb
                                      unfold eF; omega)

lemma genPW_vv {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => vv c u z t := by
  have := slot_mono (B := c.B) (s := t) (t := T + 1) (by omega)
  exact pw_vv H.hc AdamMlp.pw_rowV (pwTop H) (by omega)

lemma genPW_d1 {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : GenPW c T Fs Gs fun u z => d1 c u z t b :=
  pw_d1 AdamMlp.pw_rowV (pwTop H) (by have := slot_lt (B := c.B) (r := t) (t := T + 1) (b := b) (by omega) hb
                                      unfold eB; omega)

lemma genPW_dd {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : GenPW c T Fs Gs fun u z => dd c u z t b := by
  have := slot_lt (B := c.B) (r := t) (t := T + 1) (b := b) (by omega) hb
  exact pw_dd H.hc H.he.wf H.hde AdamMlp.pw_rowV (pwTop H) hb (by unfold eO; omega)
    ((kinksTop H t b hb).2 (by have := fI_lt_top (d := d) (c := c) (T := T) ht hb; omega))

lemma genPW_rowF {t : ℕ} (ht : t ≤ T) (b : ℕ) (i : Fin (t * c.B + t * c.B + 1)) :
    GenPW c T Fs Gs fun u z => rowF c t b u z i := by
  have := slot_mono (B := c.B) (s := t) (t := T + 1) (by omega)
  exact pw_rowF H.hc H.he.wf H.hde AdamMlp.pw_rowV (pwTop H) b (kinksTop H)
    (by have := sI_lt_top (d := d) (c := c) (T := T) ht c.Bpos; omega) (by omega) i

lemma genPW_rowG {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (i : Fin (t * c.B + t * c.B + 1)) :
    GenPW c T Fs Gs fun u z => rowG c t b u z i := by
  have := slot_lt (B := c.B) (r := t) (t := T + 1) (b := b) (by omega) hb
  exact pw_rowG H.hc H.he.wf H.hde AdamMlp.pw_rowV (pwTop H) hb (kinksTop H)
    (by have := fI_lt_top (d := d) (c := c) (T := T) ht hb; omega) (by unfold eO; omega) i

end TensorEngine.Programs.AdamBatch
