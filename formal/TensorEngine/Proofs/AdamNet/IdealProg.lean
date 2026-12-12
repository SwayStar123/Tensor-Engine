/- The frozen ideal AdamNet program is piecewise up to its horizon (`ProgPW`) under one premise on the limit: no kernel
   site has an atom along its argument (`Net.NoAtom`). The kernel sites of the net lift to the stage-a limit point
   (`slotSites_top`), where the induction over the slots of `idealZ_pw` makes the ideal events, inputs and moments
   piecewise (`pwTop_idealZ`, `progPW`); the rows then obey the LLN for piecewise row functionals and closeness goes
   through kernels (`frozenRowsLLN`, `rowCloseExpr`). -/
import TensorEngine.Proofs.AdamNet.Consistent

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec}

namespace Net

/-- A kernel site at step t has no atom along the plain net's row at the limit rows of Of. -/
def SiteNA (net : Net Tag Mat Vec) (T : ℕ) (Of : net.OuterFns) (t : ℕ) (p : PExpr 1) (e : RE Tag Vec) : Prop :=
  p.NoKinkAtom (stdPi (net.K T)) fun ξ => ![net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) t e]

/-- **No kink atom**: no kernel `p` of a `bmul` of the net has an atom along the limit row of its argument, for the
    instructions at steps t ≤ T and the gradients at steps t < T. -/
def NoAtom (net : Net Tag Mat Vec) (T : ℕ) (Of : net.OuterFns) : Prop :=
  (∀ t ≤ T, net.InsSites (net.SiteNA T Of t)) ∧ ∀ t < T, net.GradSites (net.SiteNA T Of t)

/-- The stage-a limit point of the ideal program of Of. -/
abbrev ptA (T : ℕ) (Of : net.OuterFns) {a : ℕ} (ha : a ≤ net.K T) : (Fin (net.K T) → ℝ) → Fin (a + a) → ℝ :=
  topPt (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) a ha

omit [Fintype Mat] in
lemma le_of_slot_lt_K {a : Tag} {t T : ℕ} (h : net.slot a t < net.K T) : t ≤ T := by
  by_contra hc
  have h2 : (T + 1) * Fintype.card Tag ≤ t * Fintype.card Tag := Nat.mul_le_mul_right _ (by omega)
  unfold slot K at h
  omega

end Net

/-- Step-free kernels (a regular net) satisfy the no-atom premise. -/
lemma Net.NoAtom.of_reg (hreg : net.Reg) (T : ℕ) (Of : net.OuterFns) : net.NoAtom T Of := by
  have hS : ∀ t p e, p.LipWF → p.StepFree → net.SiteNA T Of t p e := fun _ p _ _ hp =>
    PExpr.noKinkAtom_of_stepFree _ _ p hp
  exact ⟨fun t _ => Net.RegWith.insSites (hS t) hreg, fun t _ => Net.RegWith.gradSites (hS t) hreg⟩

section Top

variable {T : ℕ} {Of : net.OuterFns} (hwf : net.WF) {a : ℕ} (ha : a ≤ net.K T)

/-- The row functionals piecewise at the stage-a limit point, the events below j read, the others 0. -/
abbrev PwA (net : Net Tag Mat Vec) (T : ℕ) (Of : net.OuterFns) {a : ℕ} (ha : a ≤ net.K T) (j : ℕ) : RowFn → Prop :=
  PwAt (stdPi (net.K T)) (net.ptA T Of ha) (net.zLt Of j)

/-- The kernels with no atom along their argument at the stage-a limit point. -/
abbrev KkA (net : Net Tag Mat Vec) (T : ℕ) (Of : net.OuterFns) {a : ℕ} (ha : a ≤ net.K T) (j : ℕ) :
    PExpr 1 → RowFn → Prop :=
  NoAtomAt (stdPi (net.K T)) (net.ptA T Of ha) (net.zLt Of j)

include ha in
/-- A kernel site of the net at step r with no atom along the limit row is fine at the stage-a point, when its
    argument reads the rows and events below j ≤ a only. -/
lemma siteAt_top {j : ℕ} (hja : j ≤ a) {r : ℕ} {p : PExpr 1} {e' : RE Tag Vec} (hp : net.SiteNA T Of r p e')
    (hq : ∀ u u' z z' : ℕ → ℝ, (∀ i < j, u i = u' i) → (∀ i < j, z i = z' i) → net.reR u z r e' = net.reR u' z' r e') :
    net.SiteAt (KkA net T Of ha j) (fun _ => 1) r p e' := by
  simp only [Net.SiteAt, Net.reR_scaleLr_one]
  refine noKinkAlong_of_eq (fun ξ => ?_) hp
  refine hq _ _ _ _ (fun i hi => rowV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ) fun i hi => ?_
  simp only [Net.zLt, hi, ↓reduceIte]
  exact Net.idealZ_congr i (fun b hb => rowV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ)
    fun b hb => momV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ

include hwf ha

/-- **The kernel sites of instruction a' at step t lift to the stage-a point**, when its slot is at most a and below
    the horizon. -/
lemma slotSites_top (hno : net.NoAtom T Of) {a' : Tag} {t : ℕ} (hja : net.slot a' t ≤ a)
    (hK : net.slot a' t < net.K T) :
    net.SlotSites (KkA net T Of ha (net.slot a' t)) (fun a' b => net.N.rk b < net.N.rk a') a' t := by
  have ht := Net.le_of_slot_lt_K hK
  have hprev : ∀ r < t, ∀ p e', net.SiteNA T Of r p e' →
      net.SiteAt (KkA net T Of ha (net.slot a' t)) (fun _ => 1) r p e' :=
    fun r hr p e' hp => siteAt_top ha hja hp fun u u' z z' hu hz =>
      Net.reR_congr_all hu hz (fun v => Net.vslot_lt_slot v a' t) r
        (fun b r' hr' => Net.slot_lt_slot_step (lt_of_le_of_lt hr' hr) a' b) e'
  have hat : ∀ e', e'.Reads (fun c => net.N.rk c < net.N.rk a') → ∀ p, net.SiteNA T Of t p e' →
      net.SiteAt (KkA net T Of ha (net.slot a' t)) (fun _ => 1) t p e' :=
    fun e' hr p hp => siteAt_top ha hja hp fun u u' z z' hu hz => Net.reR_congr hwf hu hz hr
  refine ⟨Net.PrevSites.of_lift hwf (S := net.SiteNA T Of) (fun r hr => hno.1 r (by omega))
      (fun r hr => hno.2 r (by omega)) hprev,
    Net.RowSites.of_lift hwf (S := net.SiteNA T Of t) (fun b e hb hI => by
      have h := hno.1 t ht b
      rw [hI] at h
      exact h) (fun b hb e' hr p hp => hat e' (RE.Reads.mono (fun c hc => lt_trans hc hb) e' hr) p hp),
    Ins.Sites.mono_reads (fun p e' hr hp => hat e' hr p hp) _ (hwf a') (hno.1 t ht a')⟩

end Top

section Prog

variable {T : ℕ} {Of : net.OuterFns} (hwf : net.WF) (hreg : net.RegPW) (hO : net.OuterPL Of) (hno : net.NoAtom T Of)
  {a : ℕ} (ha : a ≤ net.K T)
include hwf hreg hO hno ha

/-- **Every ideal event below a is piecewise at the stage-a limit point.** -/
theorem pwTop_idealZ : ∀ j, j < a →
    PW (stdPi (net.K T)) (net.ptA T Of ha) fun v => net.idealZ Of (rowV v) (momV v) j :=
  Net.idealZ_pw _ _ hreg hO (Pa := fun a' b => net.N.rk b < net.N.rk a') (fun _ _ _ hb hc => lt_trans hc hb) hwf
    (J := (· < a)) (fun _ _ hi hj => hi.trans hj) fun j a' t hj hl => by
      obtain rfl := Net.slot_of_lab hl
      exact slotSites_top hwf ha hno hj.le (hj.trans_le ha)

/-- The events below j ≤ a are piecewise at the stage-a point, as the events read by the class. -/
lemma pwA_ev {j : ℕ} (hja : j ≤ a) : ∀ e, PwA net T Of ha j fun _ z => z e := fun e => by
  by_cases h : e < j
  · simpa only [PwA, PwAt, Net.zLt, h, ↓reduceIte] using pwTop_idealZ hwf hreg hO hno ha e (h.trans_le hja)
  · simpa only [PwA, PwAt, Net.zLt, h, ↓reduceIte] using PW.const (μ := stdPi (net.K T)) 0

/-- The input of a slot j ≤ a below the horizon is piecewise at the stage-a point, as the events below j. -/
lemma pwA_phiR {j : ℕ} (hja : j ≤ a) (hjK : j < net.K T) : PwA net T Of ha j fun u z => net.phiR u z j :=
  Net.phiR_slot (pwClass _ _ (net.zLt Of j)) (pwA_ev hwf hreg hO hno ha hja) hreg
    (Pa := fun a' b => net.N.rk b < net.N.rk a') (fun _ _ _ hb hc => lt_trans hc hb) hwf j fun a' t hl => by
      obtain rfl := Net.slot_of_lab hl
      exact slotSites_top hwf ha hno hja hjK

/-- The moment summand of a slot j ≤ a below the horizon is piecewise at the stage-a point. -/
lemma pwA_psiR {j : ℕ} (hja : j ≤ a) (hjK : j < net.K T) : PwA net T Of ha j fun u z => net.psiR u z j :=
  Net.psiR_slot (pwClass _ _ (net.zLt Of j)) (pwA_ev hwf hreg hO hno ha hja) hreg
    (Pa := fun a' b => net.N.rk b < net.N.rk a') (fun _ _ _ hb hc => lt_trans hc hb) hwf j fun a' t hl => by
      obtain rfl := Net.slot_of_lab hl
      exact slotSites_top hwf ha hno hja hjK

end Prog

section ProgPW

variable {T : ℕ} {Of : net.OuterFns} (hwf : net.WF) (hreg : net.RegPW) (hO : net.OuterPL Of) (hno : net.NoAtom T Of)

variable (T Of) in
lemma thetaStar_psiCut_ideal : GenX.thetaStarG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of)
    (psiCut (net.idealPsi Of) (net.K T)) (net.K T) (net.K T) = net.thStar T Of :=
  thetaStar_psiCut _ _ _ le_rfl

variable (T Of) in
lemma topPt_psiCut {a : ℕ} (ha : a ≤ net.K T) :
    topPt (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (psiCut (net.idealPsi Of) (net.K T)) (net.K T) a ha
      = net.ptA T Of ha := by
  unfold topPt
  rw [thetaStar_psiCut_ideal]
  rfl

/-- The frozen input map does not read the moments at and past the horizon. -/
lemma xM_psiCut : @Eq InMap (xM (fun _ => 1) (phiFrozen (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of)
    (psiCut (net.idealPsi Of) (net.K T)) (net.K T)) (psiCut (net.idealPsi Of) (net.K T)))
    (xM (fun _ => 1) (phiFrozen (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T))
      (net.idealPsi Of)) := by
  refine funext fun {n} => funext fun a => funext fun G => funext fun j => ?_
  simp only [xM, phiFrozen]
  split_ifs with h
  · rw [momStar_psiCut_vec _ _ _ h.le]
  · rfl

lemma mS_psiCut : mS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (psiCut (net.idealPsi Of) (net.K T))
    (net.K T) = mS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) := by
  unfold mS
  rw [thetaStar_psiCut_ideal]
  rfl

lemma uS_psiCut : uS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (psiCut (net.idealPsi Of) (net.K T))
    (net.K T) = uS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) := by
  unfold uS
  rw [thetaStar_psiCut_ideal]
  rfl

lemma genPWAt_psiCut (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) :
    GenPWAt (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (psiCut (net.idealPsi Of) (net.K T)) (net.K T) Ev =
      GenPWAt (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) Ev := by
  funext q
  unfold GenPWAt
  rw [topPt_psiCut]

include hwf hreg hO hno

/-- **The frozen ideal program is piecewise up to its horizon** under no kink atom (its moments at and past the
    horizon cut to 0, which no limit reads). -/
theorem progPW :
    ProgPW (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (psiCut (net.idealPsi Of) (net.K T)) (net.K T) where
  phi0 := (pw0_prog hreg hO).phi0
  psi0 b := by
    by_cases h : b < net.K T
    · exact PW.congr (fun v => by simp only [psiCut, atV, h, ↓reduceIte]) ((pw0_prog hreg hO).psi0 b)
    · exact PW.congr (fun v => by simp only [psiCut, atV, h, ↓reduceIte]) (PW.const (μ := 0) 0)
  phi a h := by
    rw [topPt_psiCut]
    exact PW.congr (fun v => Net.phiR_congr hwf (fun _ _ => rfl) fun i hi => Net.zLt_eq _ _ hi)
      (pwA_phiR hwf hreg hO hno h.le le_rfl h)
  psi b h := by
    rw [topPt_psiCut]
    by_cases hb : b < net.K T
    · exact PW.congr (fun v => by
        simp only [psiCut, atV, hb, ↓reduceIte]
        exact Net.psiR_congr hwf (fun _ _ => rfl) fun i hi => Net.zLt_eq _ _ hi)
        (pwA_psiR hwf hreg hO hno h le_rfl hb)
    · exact PW.congr (fun v => by simp only [psiCut, atV, hb, ↓reduceIte]) (PW.const 0)

/-- **LLN for the frozen ideal rows** at the row functionals piecewise at the top-stage limit point. -/
theorem frozenRowsLLN (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) :
    RowsLLN (GenPWAt (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) Ev)
      (fun n Ws i => eg (GenX.gvarsT (net.pMat T) net.pTr (xM (fun _ => 1) (phiFrozen (net.pMat T) net.pTr (fun _ => 1)
        (net.idealPhi Of) (net.idealPsi Of) (net.K T)) (net.idealPsi Of)) n (net.K T) Ws i))
      (fun n Ws i => Ev (eg (GenX.gvarsT (net.pMat T) net.pTr (xM (fun _ => 1) (phiFrozen (net.pMat T) net.pTr
        (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T)) (net.idealPsi Of)) n (net.K T) Ws i))
        (mS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T)))
      (uS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T)) fun ξ =>
        Ev (uS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) ξ)
          (mS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T)) := by
  have H := frozen_rows_lln_pw (progPW hwf hreg hO hno) Ev
  rw [genPWAt_psiCut, mS_psiCut, uS_psiCut, xM_psiCut] at H
  exact H

/-- **Closeness through a Lipschitz piecewise kernel** of a close functional, kernel with no atom along its limit. -/
theorem rowCloseExpr (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) {A Z : Rows (net.nMat T)} {q : RowFn}
    (hq : RowClose A Z (fun n Ws i => eg (GenX.gvarsT (net.pMat T) net.pTr (xM (fun _ => 1)
        (phiFrozen (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T))
        (net.idealPsi Of)) n (net.K T) Ws i))
      (fun n Ws i => Ev (eg (GenX.gvarsT (net.pMat T) net.pTr (xM (fun _ => 1)
        (phiFrozen (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T))
        (net.idealPsi Of)) n (net.K T) Ws i))
        (mS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T))) q)
    (hqP : GenPWAt (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) Ev q)
    {e : PExpr 1} (he : e.LipWF)
    (hk : e.NoKinkAtom (stdPi (net.K T)) fun ξ => ![q (net.uStar T Of ξ) (Ev (net.uStar T Of ξ) (net.mStar T Of))]) :
    RowClose A Z (fun n Ws i => eg (GenX.gvarsT (net.pMat T) net.pTr (xM (fun _ => 1)
        (phiFrozen (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T))
        (net.idealPsi Of)) n (net.K T) Ws i))
      (fun n Ws i => Ev (eg (GenX.gvarsT (net.pMat T) net.pTr (xM (fun _ => 1)
        (phiFrozen (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T))
        (net.idealPsi Of)) n (net.K T) Ws i))
        (mS (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T)))
      fun u z => e.eval ![q u z] := by
  rw [← mS_psiCut, ← xM_psiCut] at hq ⊢
  rw [← genPWAt_psiCut] at hqP
  refine rowClose_expr (progPW hwf hreg hO hno) Ev hq hqP he ?_
  rw [uS_psiCut, mS_psiCut]
  exact hk

end ProgPW

end TensorEngine.Programs.AdamNet
