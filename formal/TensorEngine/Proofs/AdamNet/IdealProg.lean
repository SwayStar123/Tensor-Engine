/- The frozen ideal AdamNet program is piecewise up to its horizon (`ProgPW`) under one premise on the limit: no kernel
   site has an atom along its argument (`Net.NoAtom`). The kernel sites of the net lift to the stage-a limit point
   (`slotSites_top`), where the induction over the slots of `idealZ_pw` makes the ideal events, inputs and moments
   piecewise (`pwTop_idealZ`, `progPW`); the rows then obey the LLN for piecewise row functionals (`rowsLLN_pw`). -/
import TensorEngine.Proofs.AdamNet.Consistent

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec}

namespace Net

/-- A kernel site at step t has no atom along the limit row of its argument (η = 1, frozen). -/
def SiteNA (net : Net Tag Mat Vec) (T : ℕ) (Of : net.OuterFns) (t : ℕ) (p : PExpr 1) (e : RE Tag Vec) : Prop :=
  p.NoKinkAtom (stdPi (net.K T)) fun ξ => ![net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) t e]

/-- **No kink atom**: no kernel `p` of a `bmul` of the net has an atom along the limit row of its argument, at every
    step t ≤ T and in the first instruction of step T + 1 (the program's horizon reads its moment). -/
def NoAtom (net : Net Tag Mat Vec) (T : ℕ) (Of : net.OuterFns) : Prop :=
  (∀ t ≤ T, net.Sites (net.SiteNA T Of t)) ∧
    ∀ a, net.lab (net.K T) = some (a, T + 1) → (net.ins a).Sites (net.SiteNA T Of (T + 1))

/-- The stage-a limit point of the ideal program of Of. -/
abbrev ptA (T : ℕ) (Of : net.OuterFns) {a : ℕ} (ha : a ≤ net.K T) : (Fin (net.K T) → ℝ) → Fin (a + a) → ℝ :=
  topPt (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) a ha

omit [Fintype Mat] in
lemma slot_le_K {a : Tag} {t T : ℕ} (h : net.slot a t ≤ net.K T) : t ≤ T + 1 := by
  have ha := net.N.lt_card a
  by_contra hc
  have h2 : (T + 2) * Fintype.card Tag ≤ t * Fintype.card Tag := Nat.mul_le_mul_right _ (by omega)
  have e1 : (T + 1) * Fintype.card Tag = T * Fintype.card Tag + Fintype.card Tag := add_one_mul _ _
  have e2 : (T + 2) * Fintype.card Tag = T * Fintype.card Tag + 2 * Fintype.card Tag := by ring
  unfold slot K at h
  omega

omit [Fintype Mat] in
lemma le_of_slot_lt_K {a : Tag} {t T : ℕ} (h : net.slot a t < net.K T) : t ≤ T := by
  by_contra hc
  have h2 : (T + 1) * Fintype.card Tag ≤ t * Fintype.card Tag := Nat.mul_le_mul_right _ (by omega)
  unfold slot K at h
  omega

omit [Fintype Mat] in
/-- A slot below the horizon past step T is the first of step T + 1, so no instruction of lower rank has a slot there.
    -/
lemma slot_succ_eq_K {a : Tag} {T : ℕ} (h : net.slot a (T + 1) ≤ net.K T) : net.slot a (T + 1) = net.K T := by
  unfold slot K at h ⊢
  omega

omit [Fintype Mat] in
lemma K_le_slot_succ (a : Tag) (T : ℕ) : net.K T ≤ net.slot a (T + 1) := by
  unfold slot K
  omega

end Net

/-- Step-free kernels (a regular net) satisfy the no-atom premise. -/
lemma Net.NoAtom.of_reg (hreg : net.Reg) (T : ℕ) (Of : net.OuterFns) : net.NoAtom T Of := by
  have hS : ∀ t p e, p.LipWF → p.StepFree → net.SiteNA T Of t p e := fun _ p _ _ hp =>
    PExpr.noKinkAtom_of_stepFree _ _ p hp
  exact ⟨fun t _ => Net.RegWith.sites (hS t) hreg, fun a _ => Ins.RegWith.sites (hS _) _ (hreg.ins a)⟩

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
/-- A kernel with no atom along the limit of q at the top stage has none at the stage-a point, when q reads the rows
    and events below j ≤ a only. -/
lemma noAtomA {j : ℕ} (hja : j ≤ a) {q : RowFn} {p : PExpr 1}
    (hp : p.NoKinkAtom (stdPi (net.K T)) fun ξ => ![q (net.uStar T Of ξ) (net.zStar T Of ξ)])
    (hq : ∀ u u' z z' : ℕ → ℝ, (∀ i < j, u i = u' i) → (∀ i < j, z i = z' i) → q u z = q u' z') :
    KkA net T Of ha j p q := by
  refine noKinkAlong_of_eq (fun ξ => ?_) hp
  refine hq _ _ _ _ (fun i hi => rowV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ) fun i hi => ?_
  simp only [Net.zLt, hi, ↓reduceIte]
  exact Net.idealZ_congr i (fun b hb => rowV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ)
    fun b hb => momV_topPt_lt _ _ _ _ _ _ ha (by omega) ξ

include ha in
/-- A kernel site of the net at step r with no atom along the limit row is fine at the stage-a point, when its
    argument reads the rows and events below j ≤ a only. -/
lemma siteAt_top {j : ℕ} (hja : j ≤ a) {r : ℕ} {p : PExpr 1} {e' : RE Tag Vec} (hp : net.SiteNA T Of r p e')
    (hq : ∀ u u' z z' : ℕ → ℝ, (∀ i < j, u i = u' i) → (∀ i < j, z i = z' i) → net.reR u z r e' = net.reR u' z' r e') :
    net.SiteAt (KkA net T Of ha j) (fun _ => 1) r p e' := by
  simp only [Net.SiteAt, Net.reR_scaleLr_one]
  exact noAtomA ha hja hp hq

/-- The sites of the instructions read by instruction a at step t, and its own, are those of the premise. -/
lemma noAtom_slot (hno : net.NoAtom T Of) {a : Tag} {t : ℕ} (hja : net.slot a t ≤ net.K T) :
    (∀ b, net.N.rk b < net.N.rk a → (net.ins b).Sites (net.SiteNA T Of t)) ∧ (net.ins a).Sites (net.SiteNA T Of t) := by
  by_cases h : t ≤ T
  · exact ⟨fun b _ => (hno.1 t h).1 b, (hno.1 t h).1 a⟩
  · obtain rfl : t = T + 1 := by
      have := Net.slot_le_K hja
      omega
    refine ⟨fun b hb => absurd (Net.slot_lt_slot_rk hb (T + 1)) ?_, hno.2 a ?_⟩
    · exact not_lt.2 ((Net.slot_succ_eq_K hja).le.trans (Net.K_le_slot_succ b T))
    · rw [← Net.slot_succ_eq_K hja]
      exact Net.lab_slot a (T + 1)

include hwf ha

/-- **The kernel sites of instruction a' at step t lift to the stage-a point**, when its slot is at most a. -/
lemma slotSites_top (hno : net.NoAtom T Of) {a' : Tag} {t : ℕ} (hja : net.slot a' t ≤ a) :
    net.SlotSites (KkA net T Of ha (net.slot a' t)) (fun a' b => net.N.rk b < net.N.rk a') a' t := by
  have hK := hja.trans ha
  have hprev : ∀ r < t, ∀ p e', net.SiteNA T Of r p e' → net.SiteAt (KkA net T Of ha (net.slot a' t)) (fun _ => 1) r p
      e' :=
    fun r hr p e' hp => siteAt_top ha hja hp fun u u' z z' hu hz =>
      Net.reR_congr_all hu hz (fun v => Net.vslot_lt_slot v a' t) r
        (fun b r' hr' => Net.slot_lt_slot_step (lt_of_le_of_lt hr' hr) a' b) e'
  have hat : ∀ e', e'.Reads (fun c => net.N.rk c < net.N.rk a') → ∀ p, net.SiteNA T Of t p e' →
      net.SiteAt (KkA net T Of ha (net.slot a' t)) (fun _ => 1) t p e' :=
    fun e' hr p hp => siteAt_top ha hja hp fun u u' z z' hu hz => Net.reR_congr hwf hu hz hr
  obtain ⟨hrow, hins⟩ := noAtom_slot hno hK
  have ht := Net.slot_le_K hK
  refine ⟨Net.PrevSites.of_lift hwf (S := net.SiteNA T Of) (fun r hr => (hno.1 r (by omega))) hprev,
    Net.RowSites.of_lift hwf (S := net.SiteNA T Of t) (fun b e hb hI => by
      have h := hrow b hb
      rw [hI] at h
      exact h) (fun b hb e' hr p hp => hat e' (RE.Reads.mono (fun c hc => lt_trans hc hb) e' hr) p hp),
    Ins.Sites.mono_reads (fun p e' hr hp => hat e' hr p hp) _ (hwf a') hins⟩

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
      exact slotSites_top hwf ha hno hj.le

/-- The events below j ≤ a are piecewise at the stage-a point, as the events read by the class. -/
lemma pwA_ev {j : ℕ} (hja : j ≤ a) : ∀ e, PwA net T Of ha j fun _ z => z e := fun e => by
  by_cases h : e < j
  · simpa only [PwA, PwAt, Net.zLt, h, ↓reduceIte] using pwTop_idealZ hwf hreg hO hno ha e (h.trans_le hja)
  · simpa only [PwA, PwAt, Net.zLt, h, ↓reduceIte] using PW.const (μ := stdPi (net.K T)) 0

/-- The input of a slot j ≤ a is piecewise at the stage-a point, as the events below j. -/
lemma pwA_phiR {j : ℕ} (hja : j ≤ a) : PwA net T Of ha j fun u z => net.phiR u z j :=
  Net.phiR_slot (pwClass _ _ (net.zLt Of j)) (pwA_ev hwf hreg hO hno ha hja) hreg
    (Pa := fun a' b => net.N.rk b < net.N.rk a') (fun _ _ _ hb hc => lt_trans hc hb) hwf j fun a' t hl => by
      obtain rfl := Net.slot_of_lab hl
      exact slotSites_top hwf ha hno hja

/-- The moment summand of a slot j ≤ a is piecewise at the stage-a point, as the events below j. -/
lemma pwA_psiR {j : ℕ} (hja : j ≤ a) : PwA net T Of ha j fun u z => net.psiR u z j :=
  Net.psiR_slot (pwClass _ _ (net.zLt Of j)) (pwA_ev hwf hreg hO hno ha hja) hreg
    (Pa := fun a' b => net.N.rk b < net.N.rk a') (fun _ _ _ hb hc => lt_trans hc hb) hwf j fun a' t hl => by
      obtain rfl := Net.slot_of_lab hl
      exact slotSites_top hwf ha hno hja

end Prog

section ProgPW

variable {T : ℕ} {Of : net.OuterFns} (hwf : net.WF) (hreg : net.RegPW) (hO : net.OuterPL Of) (hno : net.NoAtom T Of)
include hwf hreg hO hno

/-- **The frozen ideal program is piecewise up to its horizon** under no kink atom. -/
theorem progPW : ProgPW (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) where
  toProgWF := pw0_prog hreg hO
  phi a h := PW.congr (fun v => Net.phiR_congr hwf (fun _ _ => rfl) fun i hi => Net.zLt_eq _ _ hi)
    (pwA_phiR hwf hreg hO hno h.le le_rfl)
  psi b h := PW.congr (fun v => Net.psiR_congr hwf (fun _ _ => rfl) fun i hi => Net.zLt_eq _ _ hi)
    (pwA_psiR hwf hreg hO hno h le_rfl)

end ProgPW

end TensorEngine.Programs.AdamNet
