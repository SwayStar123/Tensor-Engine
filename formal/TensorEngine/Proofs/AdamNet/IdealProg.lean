/- The frozen ideal AdamNet program is piecewise up to its horizon (`ProgPW`) under one premise on the limit: no kernel
   site has an atom along its argument (`Net.NoAtom`: for every kernel `p` of a `bmul` of the net applied to a row
   expression `e`, the limit row of `e` at the frozen program (η = 1) puts no mass on a kink of `p`). The row
   calculus (`RowCalc.lean`) in the class of functionals piecewise at the stage-a limit point `ptA` puts every row
   expression of a slot in the class (`reR_top`), given that the kernel sites it reads agree with the top-stage ones
   (they read the rows and events below the slot only), so by induction over the slots the ideal events are piecewise
   (`pwTop_idealZ`) and the inputs and moments are (`progPW`). The rows of the frozen program then obey the LLN for
   piecewise row functionals (`rowsLLN_pw`). -/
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
    step t ≤ T + 1 (the step T + 1 only for the moment at the last slot of the horizon). -/
def NoAtom (net : Net Tag Mat Vec) (T : ℕ) (Of : net.OuterFns) : Prop :=
  ∀ t ≤ T + 1, net.Sites (net.SiteNA T Of t)

/-- The events below j, the others 0. -/
def zLt (Of : net.OuterFns) (j : ℕ) (u m : ℕ → ℝ) : ℕ → ℝ := fun e => if e < j then net.idealZ Of u m e else 0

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
lemma slot_lt_K_iff {a : Tag} {t T : ℕ} (h : net.slot a t < net.K T) : t ≤ T := by
  have ha := net.N.lt_card a
  by_contra hc
  have h2 : (T + 1) * Fintype.card Tag ≤ t * Fintype.card Tag := Nat.mul_le_mul_right _ (by omega)
  unfold slot K at h
  omega

end Net

omit [Fintype Mat] in
lemma zLt_eq {Of : net.OuterFns} {j : ℕ} (u m : ℕ → ℝ) {i : ℕ} (hi : i < j) :
    net.zLt Of j u m i = net.idealZ Of u m i := by
  simp only [Net.zLt, hi, ↓reduceIte]

/-- Step-free kernels (a regular net) satisfy the no-atom premise. -/
lemma Net.NoAtom.of_reg (hreg : net.Reg) (T : ℕ) (Of : net.OuterFns) : net.NoAtom T Of := fun t _ =>
  have hS : ∀ p e, p.LipWF → p.StepFree → net.SiteNA T Of t p e := fun p _ _ hp => PExpr.noKinkAtom_of_stepFree _ _ p hp
  ⟨fun a => by
    have h := hreg.ins a
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [hi] at h
    · exact RE.Reg.sites hS e h
    · exact RE.Reg.sites hS e h
    · exact RE.Reg.sites hS e h
    · exact ⟨RE.Reg.sites hS e h.1, RE.Reg.sites hS e' h.2⟩,
   fun k p => ⟨RE.Reg.sites hS _ (hreg.mgrad k p).1, RE.Reg.sites hS _ (hreg.mgrad k p).2⟩,
   fun v p => ⟨RE.Reg.sites hS _ (hreg.vgrad v p).1, RE.Reg.sites hS _ (hreg.vgrad v p).2⟩⟩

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

omit [Fintype Mat] in
lemma eval_guard {b : Tag} {e' : RE Tag Vec} (hr : e'.Reads fun c => net.N.rk c < net.N.rk b) (u z : ℕ → ℝ) (r : ℕ) :
    e'.eval (fun c => if net.N.rk c < net.N.rk b then net.rowVal (net.fbR u z r) (net.momR z r)
      (fun v => net.vparR u z v r) c else 0) (net.momR z r) (fun v => net.vparR u z v r) = net.reR u z r e' := by
  unfold Net.reR Net.ev
  exact RE.eval_congr _ (P := fun c => net.N.rk c < net.N.rk b) (fun c hc => by simp [hc]) (fun _ _ => rfl) e' hr

omit [Fintype Mat] in
lemma siteAt_one {K' : PExpr 1 → RowFn → Prop} (r : ℕ) (p : PExpr 1) (e' : RE Tag Vec) :
    net.SiteAt K' (fun _ => 1) r p e' = K' p fun u z => net.reR u z r e' := by
  simp only [Net.SiteAt, Net.reR_scaleLr_one]

include ha hwf

/-- The kernel sites of the expressions of the row instructions of P at step t are fine at the stage-a point, when the
    row expressions they read agree with the top ones. -/
lemma rowSites_top {j : ℕ} (hja : j ≤ a) {t : ℕ} {P : Tag → Prop} (hno : net.Sites (net.SiteNA T Of t))
    (hread : ∀ b e', P b → e'.Reads (fun c => net.N.rk c < net.N.rk b) → ∀ u u' z z' : ℕ → ℝ,
      (∀ i < j, u i = u' i) → (∀ i < j, z i = z' i) → net.reR u z t e' = net.reR u' z' t e') :
    net.RowSites (KkA net T Of ha j) (fun _ => 1) t P := by
  intro b e hb hI
  have hs := hno.1 b
  rw [hI] at hs
  refine RE.Sites.mono_reads (P := fun c => net.N.rk c < net.N.rk b) (fun p e' hr hp => ?_) e
    (by have h := hwf b; rw [hI] at h; exact h) hs
  have h1 : (fun u z => e'.eval (fun c => if net.N.rk c < net.N.rk b then net.rowVal
      ((net.scaleLr ((fun _ => 1) z)).fbR u z t) (net.momR z t) (fun v => (net.scaleLr ((fun _ => 1) z)).vparR u z v t) c
      else 0) (net.momR z t) fun v => (net.scaleLr ((fun _ => 1) z)).vparR u z v t) =
      fun u z => net.reR u z t e' := by
    funext u z
    simp only [Net.scaleLr_one]
    exact eval_guard hr u z t
  rw [h1]
  exact noAtomA ha hja hp (hread b e' hb hr)

/-- The kernel sites at the steps before t are fine at the stage-a point, when the slots of those steps lie below j. -/
lemma prevSites_top {j : ℕ} (hja : j ≤ a) {t : ℕ} (ht : t ≤ T + 1) (hno : net.NoAtom T Of)
    (hJ : ∀ b r, r < t → net.slot b r < j) (hv : ∀ v, net.vslot v < j) :
    net.PrevSites (KkA net T Of ha j) (fun _ => 1) t := by
  intro r hr
  have hall : ∀ p e', net.SiteNA T Of r p e' → net.SiteAt (KkA net T Of ha j) (fun _ => 1) r p e' :=
    fun p e' hp => by
      rw [siteAt_one]
      exact noAtomA ha hja hp fun u u' z z' hu hz =>
        Net.reR_congr_all hu hz hv r (fun b r' hr' => hJ b r' (lt_of_le_of_lt hr' hr)) e'
  have hn := hno r (by omega)
  refine ⟨rowSites_top hwf ha hja hn (fun b e' _ _ u u' z z' hu hz => Net.reR_congr_all hu hz hv r
      (fun b r' hr' => hJ b r' (lt_of_le_of_lt hr' hr)) e'), fun k p => ?_, fun v p => ?_⟩
  · exact ⟨RE.Sites.mono hall _ (hn.2.1 k p).1, RE.Sites.mono hall _ (hn.2.1 k p).2⟩
  · exact ⟨RE.Sites.mono hall _ (hn.2.2 v p).1, RE.Sites.mono hall _ (hn.2.2 v p).2⟩

/-- **A row expression of the instruction a' at step t is piecewise at the stage-a point**, for the slot j of (a', t) ≤ a
    and events below j piecewise. -/
lemma reR_top {a' : Tag} {t : ℕ} (hja : net.slot a' t ≤ a) (hno : net.NoAtom T Of) (hreg : net.RegPW)
    (hEv : ∀ e, PwA net T Of ha (net.slot a' t) fun _ z => z e) {e : RE Tag Vec} (he : e.RegPW net.Bdd)
    (hr : e.Reads fun c => net.N.rk c < net.N.rk a') (hse : e.Sites (net.SiteNA T Of t))
    (ht : t ≤ T + 1) : PwA net T Of ha (net.slot a' t) fun u z => net.reR u z t e := by
  have hJ : ∀ b r, r < t → net.slot b r < net.slot a' t := fun b r hr => Net.slot_lt_slot_step hr a' b
  have hread : ∀ e', e'.Reads (fun c => net.N.rk c < net.N.rk a') → ∀ u u' z z' : ℕ → ℝ,
      (∀ i < net.slot a' t, u i = u' i) → (∀ i < net.slot a' t, z i = z' i) → net.reR u z t e' = net.reR u' z' t e' :=
    fun e' hr' u u' z z' hu hz => Net.reR_congr hwf hu hz hr'
  refine Net.reR_c1 (pwClass _ _ _) hEv hreg t (P := fun c => net.N.rk c < net.N.rk a')
    (fun a b hb hab => lt_trans hab hb) (prevSites_top hwf ha hja ht hno hJ fun v => Net.vslot_lt_slot v a' t)
    (rowSites_top hwf ha hja (hno t ht) fun b e' hb hr' u u' z z' hu hz =>
      Net.reR_congr hwf hu hz (RE.Reads.mono (fun c hc => lt_trans hc hb) e' hr')) he hr ?_
  refine RE.Sites.mono_reads (P := fun c => net.N.rk c < net.N.rk a') (fun p e' hr' hp => ?_) e hr hse
  rw [siteAt_one]
  exact noAtomA ha hja hp (hread e' hr')

end Top

section Prog

variable {T : ℕ} {Of : net.OuterFns} (hwf : net.WF) (hreg : net.RegPW) (hO : net.OuterPL Of) (hno : net.NoAtom T Of)
  {a : ℕ} (ha : a ≤ net.K T)
include hwf hreg hO hno ha

/-- **Every ideal event below a is piecewise at the stage-a limit point** (induction over the slots). -/
theorem pwTop_idealZ : ∀ j, j < a →
    PW (stdPi (net.K T)) (net.ptA T Of ha) fun v => net.idealZ Of (rowV v) (momV v) j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  have hEv : ∀ e, PwA net T Of ha j fun _ z => z e := fun e => by
    by_cases h : e < j
    · simpa only [PwA, PwAt, Net.zLt, h, ↓reduceIte] using ih e h (h.trans hj)
    · simpa only [PwA, PwAt, Net.zLt, h, ↓reduceIte] using PW.const (μ := stdPi (net.K T)) 0
  have e1 : (fun v : Fin (a + a) → ℝ => net.idealZ Of (rowV v) (momV v) j) =
      fun v => net.evIdeal Of (rowV v) (momV v) (net.zLt Of j (rowV v) (momV v)) j :=
    funext fun v => Net.idealZ_unfold _ _ _
  rw [e1]
  unfold Net.evIdeal
  rcases hl : net.lab j with _ | ⟨a', t⟩
  · exact PW.const 0
  · simp only
    obtain rfl := Net.slot_of_lab hl
    have ht : t ≤ T + 1 := Net.slot_le_K (hj.trans_le ha).le
    have he := hreg.ins a'
    have hR := hwf a'
    have hn := (hno t ht).1 a'
    have hJ : ∀ b r, r < t → net.slot b r < net.slot a' t := fun b r hr => Net.slot_lt_slot_step hr a' b
    have hS := prevSites_top hwf ha hj.le ht hno hJ fun v => Net.vslot_lt_slot v a' t
    rcases hi : net.ins a' with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · rw [hi] at he hR hn
      obtain ⟨L, hL⟩ := hO a' k t
      exact PW.comp ⟨L, 0, hL⟩ (F := fun c v => net.oRow k false e t (rowV v)
        (net.zLt Of (net.slot a' t) (rowV v) (momV v)) _) fun c =>
        Net.oRow_c1 (pwClass _ _ _) hEv hreg k false t hS (reR_top hwf ha hj.le hno hreg hEv he hR hn ht) _
    · rw [hi] at he hR hn
      obtain ⟨L, hL⟩ := hO a' k t
      exact PW.comp ⟨L, 0, hL⟩ (F := fun c v => net.oRow k true e t (rowV v)
        (net.zLt Of (net.slot a' t) (rowV v) (momV v)) _) fun c =>
        Net.oRow_c1 (pwClass _ _ _) hEv hreg k true t hS (reR_top hwf ha hj.le hno hreg hEv he hR hn ht) _
    · exact PW.const 0
    · exact AdamMlp.pw_momV _

/-- The events below j ≤ a are piecewise at the stage-a point, as the events read by the class. -/
lemma pwA_ev {j : ℕ} (hja : j ≤ a) : ∀ e, PwA net T Of ha j fun _ z => z e := fun e => by
  by_cases h : e < j
  · simpa only [PwA, PwAt, Net.zLt, h, ↓reduceIte] using pwTop_idealZ hwf hreg hO hno ha e (h.trans_le hja)
  · simpa only [PwA, PwAt, Net.zLt, h, ↓reduceIte] using PW.const (μ := stdPi (net.K T)) 0

/-- The moment summand of a slot j ≤ a is piecewise at the stage-a point, as the events below j. -/
lemma pwA_psiR {j : ℕ} (hja : j ≤ a) : PwA net T Of ha j fun u z => net.psiR u z j :=
  Net.psiR_c (net := net) (pwClass _ _ (net.zLt Of j)) j fun a' t e e' hl hI => by
    obtain rfl := Net.slot_of_lab hl
    have ht : t ≤ T + 1 := Net.slot_le_K (hja.trans ha)
    have he := hreg.ins a'
    have hR := hwf a'
    have hn := (hno t ht).1 a'
    rw [hI] at he hR hn
    exact ⟨reR_top hwf ha hja hno hreg (pwA_ev hwf hreg hO hno ha hja) he.1 hR.1 hn.1 ht,
      reR_top hwf ha hja hno hreg (pwA_ev hwf hreg hO hno ha hja) he.2 hR.2 hn.2 ht⟩

end Prog

section ProgPW

variable {T : ℕ} {Of : net.OuterFns} (hwf : net.WF) (hreg : net.RegPW) (hO : net.OuterPL Of) (hno : net.NoAtom T Of)
include hwf hreg hO hno

/-- **The frozen ideal program is piecewise up to its horizon** under no kink atom. -/
theorem progPW : ProgPW (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) where
  toProgWF := pw0_prog hreg hO
  phi a h := by
    have ha := h.le
    have hc : PwA net T Of ha a fun u z => net.phiR u z a :=
      Net.phiR_c (net := net) (pwClass _ _ (net.zLt Of a)) a fun a' t k e hl hI => by
        obtain rfl := Net.slot_of_lab hl
        have ht : t ≤ T + 1 := Net.slot_le_K ha
        have he := hreg.ins a'
        have hR := hwf a'
        have hn := (hno t ht).1 a'
        rcases hI with hI | hI <;> rw [hI] at he hR hn <;>
          exact reR_top hwf ha le_rfl hno hreg (pwA_ev hwf hreg hO hno ha le_rfl) he hR hn ht
    exact PW.congr (fun v => Net.phiR_congr hwf (fun _ _ => rfl) fun i hi => zLt_eq _ _ hi) hc
  psi b h := PW.congr (fun v => Net.psiR_congr hwf (fun _ _ => rfl) fun i hi => zLt_eq _ _ hi)
    (pwA_psiR hwf hreg hO hno h le_rfl)

end ProgPW

end TensorEngine.Programs.AdamNet
