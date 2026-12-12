/- The closeness induction: the executed AdamNet program at learning rates η_n → η₀ against the frozen ideal program
   at η₀ (setting: `Close.lean`). At the constant sequence η ≡ 1 it gives the limits at fixed learning rates
   (`Limit.lean`).

   At width n the executed program is that of `net.scaleLr (η n)` (`Xseq`). Its event rows carry η n at slot K, past
   the horizon (`seqZ`), the frozen program's carry η₀ (`frzZ`); the row functionals read the learning rate there
   (`rdLr`, clamped to a bound Λ of the sequence), so both programs share one family of row functionals (calculus:
   `ContRows.lean`) and the learning rate is a pair of close random scalars (`lrScl`). The class of row functionals
   is the one piecewise at the top-stage limit point of the frozen program (`FrzC`), kernels off their atoms
   (`FrzK`, from `Net.NoAtom`); regular nets (kernels without steps) satisfy it for free. By induction over the slots
   (`sgood_succ`) every executed column, event and moment is close to the frozen one at η₀ (`sgood_all`): a G-var by
   the program stability theorem `GenX.rows_close` (its input is close once the earlier columns are: `input_close_s`);
   a use event because the executed outer average is close to the same average over the frozen rows, whose limit IS
   the frozen event (consistency: `RowsLLN.outer_close`, `idealZ_use`); a moment because the executed one, an average
   of products of close rows, is close to the average over the frozen rows (`avg_mul_close`), which converges to the
   limit moment (`toConst_avgI`). Hence the executed moments converge to the limit moments at η₀ (`mE_seq`), and so
   do the mean square of the own-update direction of a matrix (`own_seq`) and the averages of that of vector
   parameters (`vdir_seq`). -/
import TensorEngine.Proofs.AdamNet.Close
import TensorEngine.Proofs.AdamNet.ContRows
import TensorEngine.Proofs.AdamNet.Own
import TensorEngine.Proofs.StableDegree.Domination

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX GenX.NonSmooth InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] (net : Net Tag Mat Vec)

namespace Net

variable (T : ℕ) (Λ : ℝ) (η : ℕ → ℝ) (η₀ : ℝ)

/-- The learning rate read from an event row: its entry at slot K (past the horizon), clamped to [-Λ, Λ] so that the
    constant-init vector parameters stay bounded functionals (`bdd_svparR`). -/
def rdLr (z : ℕ → ℝ) : ℝ := max (-Λ) (min Λ (z (net.K T)))

/-- An event row with the learning rate c written at slot K and nothing past it, so the row class reads the events up
    to K only. -/
def putLr (c : ℝ) (z : ℕ → ℝ) : ℕ → ℝ := fun e => if e < net.K T then z e else if e = net.K T then c else 0

/-- The executed program at the learning rates η n (width n). -/
def Xseq : InMap := fun {n} a G j => (net.scaleLr (η n)).Xexec a G j

/-- Its rows. -/
abbrev seqA : Rows (net.nMat T) := fun n Ws => (net.scaleLr (η n)).aA T Ws

/-- Its events, with the learning rate at slot K. -/
abbrev seqZ : Rows (net.nMat T) := fun n Ws i => net.putLr T (η n) ((net.scaleLr (η n)).aZ T Ws i)

/-- The limit outer functions at learning rate η₀. -/
abbrev Of0 : (net.scaleLr η₀).OuterFns := (net.scaleLr η₀).Ostar T

/-- The rows of the frozen ideal program at η₀. -/
abbrev frzA : Rows (net.nMat T) := fun _ Ws => (net.scaleLr η₀).idA T (net.Of0 T η₀) Ws

/-- Its events, with the learning rate at slot K. -/
abbrev frzZ : Rows (net.nMat T) := fun _ Ws i => net.putLr T η₀ ((net.scaleLr η₀).idZ T (net.Of0 T η₀) Ws i)

/-- Its limit events, with the learning rate at slot K. -/
abbrev frzZs (ξ : Fin (net.K T) → ℝ) : ℕ → ℝ := net.putLr T η₀ ((net.scaleLr η₀).zStar T (net.Of0 T η₀) ξ)

/-- A row functional is close on the executed program along η and the frozen program at η₀. -/
abbrev SC (q : RowFn) : Prop := RowClose (net.seqA T η) (net.seqZ T η) (net.frzA T η₀) (net.frzZ T η₀) q

variable {net T Λ η η₀}

/-! ### The learning rate read from the events -/

section Lr

omit [Fintype Mat] in
lemma putLr_lt {c : ℝ} {z : ℕ → ℝ} {j : ℕ} (hj : j < net.K T) : net.putLr T c z j = z j :=
  by simp only [putLr, hj, ↓reduceIte]

omit [Fintype Mat] in
lemma rdLr_putLr {c : ℝ} (hc : |c| ≤ Λ) (z : ℕ → ℝ) : net.rdLr T Λ (net.putLr T c z) = c := by
  obtain ⟨h1, h2⟩ := abs_le.1 hc
  simp only [rdLr, putLr, lt_self_iff_false, ↓reduceIte, min_eq_right h2, max_eq_right h1]

lemma lip_clamp (Λ : ℝ) : Lip fun x : ℝ => max (-Λ) (min Λ x) := by
  refine ⟨1, zero_le_one, fun x y => ?_⟩
  refine (abs_max_sub_max_le_max _ _ _ _).trans (max_le (by simp) ?_)
  exact (abs_min_sub_min_le_max _ _ _ _).trans (max_le (by simp) (by rw [one_mul]))

omit [Fintype Mat] in
lemma abs_rdLr (hΛ : 0 ≤ Λ) (z : ℕ → ℝ) : |net.rdLr T Λ z| ≤ Λ :=
  abs_le.2 ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

/-- The learning rate read on the two programs: η n and η₀, close scalars. -/
lemma lrScl (hη : Tendsto η atTop (𝓝 η₀)) (hΛ : ∀ n, |η n| ≤ Λ) (hΛ₀ : |η₀| ≤ Λ) :
    LrScl (net.rdLr T Λ) (net.seqZ T η) (net.frzZ T η₀) :=
  ⟨fun n _ => η n, fun _ _ => η₀,
    SCl.of_toConst (toZero_det (by simpa using hη.sub_const η₀)) (toConst_const η₀),
    fun n Ws i => rdLr_putLr (hΛ n) _, fun n Ws i => rdLr_putLr hΛ₀ _⟩

end Lr

/-! ### Reading the programs' rows through the learning rate at slot K -/

section Bridge

variable {c : ℝ} (u z : ℕ → ℝ)

omit [Fintype Mat] in
lemma reR_putLr' {t : ℕ} (ht : t ≤ T) (e : RE Tag Vec) :
    (net.scaleLr c).reR u (net.putLr T c z) t e = (net.scaleLr c).reR u z t e :=
  reR_congr_all (net := net.scaleLr c) (J := net.K T) (fun _ _ => rfl) (fun _ hj => putLr_lt hj)
    (fun v => vslot_lt_K T v) t (fun b _ hr => slot_lt_K (hr.trans ht) b) e

omit [Fintype Mat] in
lemma vdirQ_putLr' {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) :
    net.vdirQ vs rs t c u (net.putLr T c z) = net.vdirQ vs rs t c u z := by
  unfold vdirQ
  refine sum_congr rfl fun d _ => ?_
  have hh : (fun r : Fin (t + 1) => (net.scaleLr c).vOuterR u (net.putLr T c z) (vs d) r) =
      fun r : Fin (t + 1) => (net.scaleLr c).vOuterR u z (vs d) r := funext fun r => by
    have := r.isLt
    simp only [vOuterR_scaleLr, reR_putLr' u z (by omega : (r : ℕ) ≤ T)]
  rw [hh, reR_putLr' u z ht]

end Bridge

omit [Fintype Mat] in
/-- The own update of vector parameters of the scaled net is η times its direction. -/
lemma vownQ_scaleLr {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) (u z : ℕ → ℝ) :
    (net.scaleLr η).vownQ vs rs t u z = η * net.vdirQ vs rs t η u z := by
  unfold vownQ vdirQ
  rw [mul_sum]
  refine sum_congr rfl fun d _ => ?_
  rw [vparR_scaleLr, vparR_scaleLr, accUpd_succ]
  ring

section BridgeLr

variable {c : ℝ} (hc : |c| ≤ Λ) (u z : ℕ → ℝ)
include hc

omit [Fintype Mat] in
lemma phiR_putLr (hwf : net.WF) {j : ℕ} (hj : j < net.K T) :
    (net.scaleLr (net.rdLr T Λ (net.putLr T c z))).phiR u (net.putLr T c z) j = (net.scaleLr c).phiR u z j := by
  rw [rdLr_putLr hc]
  exact phiR_congr (scaleLr_wf hwf c) (fun _ _ => rfl) fun i hi => putLr_lt (hi.trans hj)

omit [Fintype Mat] in
lemma psiR_putLr (hwf : net.WF) {j : ℕ} (hj : j < net.K T) :
    (net.scaleLr (net.rdLr T Λ (net.putLr T c z))).psiR u (net.putLr T c z) j = (net.scaleLr c).psiR u z j := by
  rw [rdLr_putLr hc]
  exact psiR_congr (scaleLr_wf hwf c) (fun _ _ => rfl) fun i hi => putLr_lt (hi.trans hj)

omit [Fintype Mat] in
lemma oRow_putLr (hwf : net.WF) {a : Tag} {t : ℕ} (ht : t ≤ T) (k : Mat) (tr : Bool) {e : RE Tag Vec}
    (he : e.Reads fun b => net.N.rk b < net.N.rk a) :
    (net.scaleLr (net.rdLr T Λ (net.putLr T c z))).oRow k tr e t u (net.putLr T c z) =
      (net.scaleLr c).oRow k tr e t u z := by
  rw [rdLr_putLr hc]
  exact oRow_congr (scaleLr_wf hwf c) k tr he (fun _ _ => rfl) fun i hi => putLr_lt (hi.trans (slot_lt_K ht a))

end BridgeLr

omit [Fintype Mat] in
lemma le_of_slot_lt_K {a : Tag} {t : ℕ} (h : net.slot a t < net.K T) : t ≤ T := by
  by_contra hc
  have h2 : (T + 1) * Fintype.card Tag ≤ t * Fintype.card Tag := Nat.mul_le_mul_right _ (by omega)
  unfold slot K at h
  omega

/-! ### The frozen program at η₀ in the piecewise row class -/

section Frz

variable (net T η₀) in
/-- The events of the frozen program at η₀ as its row class reads them: the learning rate at slot K, nothing past it. -/
abbrev frzEv : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ :=
  fun u m => net.putLr T η₀ ((net.scaleLr η₀).idealZ (net.Of0 T η₀) u m)

variable (net T η₀) in
/-- The row functionals piecewise at the top-stage limit point of the frozen program at η₀. -/
abbrev FrzC : RowFn → Prop :=
  PwAt (stdPi ((net.scaleLr η₀).K T)) ((net.scaleLr η₀).ptA T (net.Of0 T η₀) (le_refl _)) (net.frzEv T η₀)

variable (net T η₀) in
/-- The kernels with no atom along their argument at that point. -/
abbrev FrzK : PExpr 1 → RowFn → Prop :=
  NoAtomAt (stdPi ((net.scaleLr η₀).K T)) ((net.scaleLr η₀).ptA T (net.Of0 T η₀) (le_refl _)) (net.frzEv T η₀)

/-- **The frozen program at η₀ obeys the LLN for the row functionals piecewise at its limit point.** -/
theorem rowsLLN_frz (hwf : net.WF) (hreg : net.RegPW) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀)) :
    RowsLLN (net.FrzC T η₀) (net.frzA T η₀) (net.frzZ T η₀) ((net.scaleLr η₀).uStar T (net.Of0 T η₀))
      (net.frzZs T η₀) :=
  frozen_rows_lln_pw (progPW (scaleLr_wf hwf η₀) (scaleLr_regPW hreg η₀) (outerPL_star T (scaleLr_regPW hreg η₀)) hno)
    (net.frzEv T η₀)

/-- Every event is piecewise there: those below K from the ideal program, the learning rate at K, 0 past it. -/
lemma frz_ev (hwf : net.WF) (hreg : net.RegPW) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀)) (e : ℕ) :
    net.FrzC T η₀ fun _ z => z e := by
  by_cases h : e < net.K T
  · exact PW.congr (fun v => by simp [putLr, h]) (pwTop_idealZ (scaleLr_wf hwf η₀) (scaleLr_regPW hreg η₀)
      (outerPL_star T (scaleLr_regPW hreg η₀)) hno (le_refl _) e h)
  · by_cases h' : e = net.K T
    · exact PW.congr (fun v => by simp [putLr, h']) (PW.const (μ := stdPi ((net.scaleLr η₀).K T)) η₀)
    · exact PW.congr (fun v => by simp [putLr, h, h']) (PW.const (μ := stdPi ((net.scaleLr η₀).K T)) 0)

/-- A kernel with no atom along q at the point has none along the limit row of q. -/
lemma frzK_noKink {p : PExpr 1} {q : RowFn} (h : net.FrzK T η₀ p q) :
    p.NoKinkAtom (stdPi (net.K T)) fun ξ => ![q ((net.scaleLr η₀).uStar T (net.Of0 T η₀) ξ) (net.frzZs T η₀ ξ)] := by
  unfold FrzK NoAtomAt NoKinkAlong at h
  simp only [rowV_topPt, momV_topPt] at h
  exact h

/-- **Closeness through the kernels**: the closeness class of the frozen program at η₀. -/
theorem frzCls (hwf : net.WF) (hreg : net.RegPW) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀))
    {A Z : Rows (net.nMat T)} :
    CloseCls (net.FrzC T η₀) (net.FrzK T η₀) A Z (net.frzA T η₀) (net.frzZ T η₀)
      ((net.scaleLr η₀).uStar T (net.Of0 T η₀)) (net.frzZs T η₀) where
  cls := pwClass _ _ _
  ev := frz_ev hwf hreg hno
  lln := rowsLLN_frz hwf hreg hno
  expr hq hqP hp hk := rowClose_expr (progPW (scaleLr_wf hwf η₀) (scaleLr_regPW hreg η₀)
    (outerPL_star T (scaleLr_regPW hreg η₀)) hno) (net.frzEv T η₀) hq hqP hp (frzK_noKink hk)

/-- The learning rate read from the events is in the class. -/
lemma rdLr_c (hwf : net.WF) (hreg : net.RegPW) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀)) :
    net.FrzC T η₀ fun _ z => net.rdLr T Λ z :=
  (pwClass _ _ _).fn (g := fun x => max (-Λ) (min Λ x)) (frz_ev hwf hreg hno (net.K T)) (lip_clamp Λ)

/-! The kernel sites of the net, read through the learning rate at slot K, from the premise at η₀. -/

lemma siteAt_frz (hΛ₀ : |η₀| ≤ Λ) {r : ℕ} (hr : r ≤ T) {p : PExpr 1} {e' : RE Tag Vec}
    (h : (net.scaleLr η₀).SiteNA T (net.Of0 T η₀) r p e') : net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) r p e' := by
  unfold SiteAt FrzK NoAtomAt
  refine noKinkAlong_of_eq (fun ξ => ?_) h
  simp only [rowV_topPt, momV_topPt]
  show (net.scaleLr (net.rdLr T Λ (net.putLr T η₀ _))).reR _ (net.putLr T η₀ _) r e' = _
  rw [rdLr_putLr hΛ₀]
  exact reR_putLr' _ _ hr e'

omit [Fintype Mat] in
/-- A row expression reading ranks below that of b, over the guarded rows, is the row expression of the scaled net. -/
lemma eval_guard_scaled {b : Tag} {e' : RE Tag Vec} (hr : e'.Reads fun c => net.N.rk c < net.N.rk b) (c : ℝ)
    (u z : ℕ → ℝ) (r : ℕ) :
    e'.eval (fun d => if net.N.rk d < net.N.rk b then net.rowVal ((net.scaleLr c).fbR u z r) (net.momR z r)
      (fun v => (net.scaleLr c).vparR u z v r) d else 0) (net.momR z r) (fun v => (net.scaleLr c).vparR u z v r) =
      (net.scaleLr c).reR u z r e' := by
  rw [reR_scaleLr]
  exact RE.eval_congr _ (P := fun c => net.N.rk c < net.N.rk b) (fun c hc => by simp [hc]) (fun _ _ => rfl) e' hr

lemma rowSites_frz (hwf : net.WF) (hΛ₀ : |η₀| ≤ Λ) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀)) {r : ℕ}
    (hr : r ≤ T) : net.RowSites (net.FrzK T η₀) (net.rdLr T Λ) r (fun _ => True) := by
  intro b e _ hI
  have hs : (net.ins b).Sites ((net.scaleLr η₀).SiteNA T (net.Of0 T η₀) r) := (hno r (by omega)).1 b
  rw [hI] at hs
  refine RE.Sites.mono_reads (P := fun c => net.N.rk c < net.N.rk b) (fun p e' hrd hp => ?_) e
    (by have h := hwf b; rw [hI] at h; exact h) hs
  have h1 : (fun u z => e'.eval (fun c => if net.N.rk c < net.N.rk b then net.rowVal
      ((net.scaleLr (net.rdLr T Λ z)).fbR u z r) (net.momR z r) (fun v => (net.scaleLr (net.rdLr T Λ z)).vparR u z v r) c
      else 0) (net.momR z r) fun v => (net.scaleLr (net.rdLr T Λ z)).vparR u z v r) =
      fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z r e' :=
    funext fun u => funext fun z => eval_guard_scaled hrd _ u z r
  rw [h1]
  exact siteAt_frz hΛ₀ hr hp

/-- **The kernel sites of the steps up to T are fine in the frozen class.** -/
lemma prevSites_frz (hwf : net.WF) (hΛ₀ : |η₀| ≤ Λ) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀)) :
    net.PrevSites (net.FrzK T η₀) (net.rdLr T Λ) (T + 1) := by
  intro r hr
  have hn := hno r (by omega)
  have hall : ∀ p e', (net.scaleLr η₀).SiteNA T (net.Of0 T η₀) r p e' → net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) r p e' :=
    fun p e' h => siteAt_frz hΛ₀ (by omega) h
  refine ⟨rowSites_frz hwf hΛ₀ hno (by omega), fun k p => ⟨RE.Sites.mono hall _ (hn.2.1 k p).1,
    RE.Sites.mono hall _ (hn.2.1 k p).2⟩, fun v p => ⟨RE.Sites.mono hall _ (hn.2.2 v p).1,
    RE.Sites.mono hall _ (hn.2.2 v p).2⟩⟩

/-- The kernel sites of the expressions of an instruction at step t ≤ T. -/
lemma ins_sites_frz (hΛ₀ : |η₀| ≤ Λ) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀)) {t : ℕ} (ht : t ≤ T) (a : Tag) :
    (net.ins a).Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) t) :=
  Ins.Sites.mono (fun _ _ h => siteAt_frz hΛ₀ ht h) _ ((hno t (by omega)).1 a)

/-- The kernel sites of a regular expression (kernels without steps), at any step. -/
lemma reg_sites_frz {t : ℕ} {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    e.Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) t) :=
  RE.Reg.sites (fun _ e' hp hs => (pwClass (stdPi ((net.scaleLr η₀).K T))
    ((net.scaleLr η₀).ptA T (net.Of0 T η₀) (le_refl _)) (net.frzEv T η₀)).reg
      (fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e') hp hs) e he

/-- A row expression at step t ≤ T of the net or of the user (kernel sites fine) is in the frozen class. -/
lemma frz_reR (hwf : net.WF) (hreg : net.RegPW) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀)) (hΛ₀ : |η₀| ≤ Λ)
    {t : ℕ} (ht : t ≤ T) {e : RE Tag Vec} (he : e.RegPW net.Bdd)
    (hse : e.Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) t)) :
    net.FrzC T η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
  reR_all (pwClass _ _ _) (frz_ev hwf hreg hno) (rdLr_c hwf hreg hno) hreg
    ((prevSites_frz hwf hΛ₀ hno).mono (by omega)) he hse

end Frz

/-! ### The closeness induction -/

variable (net T η η₀) in
/-- The columns, events and moments below B are close. -/
structure SGood (B : ℕ) : Prop where
  col : ∀ b < B, net.SC T η η₀ fun u _ => u b
  ev : ∀ e < B, net.SC T η η₀ fun _ z => z e
  mom : ∀ j < B, ToZero (M := net.nMat T) fun n Ws =>
    (net.scaleLr (η n)).mE T j n Ws - (net.scaleLr η₀).mStar T (net.Of0 T η₀) j

/-- The moment of a step-t instruction below B is a close scalar (0 for the instructions that are not moments). -/
lemma SGood.scl_momR (hwf : net.WF) {B : ℕ} (h : net.SGood T η η₀ B) (hB : B ≤ net.K T) {b : Tag} {t : ℕ}
    (hb : net.slot b t < B) :
    ∃ α α' : RV (net.nMat T), SCl α α' ∧ (∀ n Ws i, net.momR (net.seqZ T η n Ws i) t b = α n Ws) ∧
      ∀ n Ws i, net.momR (net.frzZ T η₀ n Ws i) t b = α' n Ws := by
  have hK := hb.trans_le hB
  have h0 : (∀ z : ℕ → ℝ, net.momR z t b = 0) → ∃ α α' : RV (net.nMat T), SCl α α' ∧
      (∀ n Ws i, net.momR (net.seqZ T η n Ws i) t b = α n Ws) ∧
        ∀ n Ws i, net.momR (net.frzZ T η₀ n Ws i) t b = α' n Ws :=
    fun hz => ⟨fun _ _ => 0, fun _ _ => 0, SCl.const 0, fun _ _ _ => hz _, fun _ _ _ => hz _⟩
  rcases hi : net.ins b with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · exact h0 fun z => by simp only [momR, hi]
  · exact h0 fun z => by simp only [momR, hi]
  · exact h0 fun z => by simp only [momR, hi]
  · refine ⟨fun n Ws => (net.scaleLr (η n)).mE T (net.slot b t) n Ws,
      fun _ _ => (net.scaleLr η₀).mStar T (net.Of0 T η₀) (net.slot b t),
      SCl.of_toConst (h.mom _ hb) (toConst_const _), fun n Ws i => ?_, fun n Ws i => ?_⟩
    · simp only [momR, hi, putLr_lt hK]
      exact aZ_mom (net := net.scaleLr (η n)) T Ws (scaleLr_wf hwf (η n)) hi i
    · simp only [momR, hi, putLr_lt hK]
      exact idealZ_mom (net := net.scaleLr η₀) (Of := net.Of0 T η₀) hi t _ _

section Ind

variable (hreg : net.RegPW) (hwf : net.WF) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀))
  (hη : Tendsto η atTop (𝓝 η₀)) (hΛ : ∀ n, |η n| ≤ Λ) (hΛ₀ : |η₀| ≤ Λ)

include hreg hwf hno hη hΛ hΛ₀ in
lemma SC_sfbR {B : ℕ} (h : net.SGood T η η₀ B) {b : Tag} {t : ℕ} (hb : net.slot b t < B) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).fbR u z t b :=
  close_sfbR (frzCls hwf hreg hno) (lrScl hη hΛ hΛ₀) t b (h.col _ hb) (h.ev _ hb)

lemma SC_initR {B : ℕ} (h : net.SGood T η η₀ B) {v : Vec} (hv : net.vslot v < B) :
    net.SC T η η₀ fun u _ => net.initR u v := by
  unfold initR
  rcases net.vinit v with _ | c
  · exact h.col _ hv
  · exact rowClose_const c

include hreg hwf hno hη hΛ hΛ₀

/-- Row expressions of a step t ≤ T are close given the outputs, moments and vector parameters below B. -/
lemma SC_sreR_of {B : ℕ} (h : net.SGood T η η₀ B) (hB : B ≤ net.K T) {t ρ : ℕ} (htT : t ≤ T)
    (hfb : ∀ b, net.N.rk b < ρ → net.slot b t < B)
    (hw : ∀ v, net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).vparR u z v t) {e : RE Tag Vec}
    (he : e.RegPW net.Bdd) (hr : e.Reads fun b => net.N.rk b < ρ)
    (hse : e.Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) t)) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
  close_sreR (frzCls hwf hreg hno) hreg (rdLr_c hwf hreg hno) hwf (abs_rdLr ((abs_nonneg _).trans hΛ₀)) t
    ((prevSites_frz hwf hΛ₀ hno).mono (Nat.succ_le_succ htT))
    (fun b hb => SC_sfbR hreg hwf hno hη hΛ hΛ₀ h (hfb b hb)) (fun b hb => h.scl_momR hwf hB (hfb b hb)) hw he hr hse

/-- The vector parameters at step t ≤ T are close, given the slots of the steps below t and the inits. -/
lemma SC_svparR {B : ℕ} (h : net.SGood T η η₀ B) (hB : B ≤ net.K T) {t : ℕ} (htT : t ≤ T)
    (ht : ∀ b r, r < t → net.slot b r < B) (hv : ∀ v, net.vslot v < B) (v : Vec) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).vparR u z v t := by
  induction t using Nat.strong_induction_on generalizing v with
  | _ t ih =>
  obtain ⟨ρ, hρ⟩ := net.exists_rank_bound
  have hw : ∀ r < t, ∀ v', net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).vparR u z v' r :=
    fun r hr v' => ih r hr (hr.le.trans htT) (fun b r' hr' => ht b r' (hr'.trans hr)) v'
  have hs := fun r (hr : r < t) => prevSites_frz hwf hΛ₀ hno r (by omega)
  exact close_svparR (frzCls hwf hreg hno) hreg (rdLr_c hwf hreg hno) (lrScl hη hΛ hΛ₀) v t
    ((prevSites_frz hwf hΛ₀ hno).mono (Nat.le_succ_of_le htT)) (SC_initR h (hv v))
    fun r hr p => ⟨SC_sreR_of hreg hwf hno hη hΛ hΛ₀ h hB (hr.le.trans htT) (fun b _ => ht b r hr) (hw r hr)
      (hreg.vgrad v p).1 (RE.reads_of_all hρ _) ((hs r hr).2.2 v p).1,
      SC_sreR_of hreg hwf hno hη hΛ hΛ₀ h hB (hr.le.trans htT) (fun b _ => ht b r hr) (hw r hr)
        (hreg.vgrad v p).2 (RE.reads_of_all hρ _) ((hs r hr).2.2 v p).2⟩

/-- Every row expression of a step r ≤ T whose slots are below B is close. -/
lemma SC_sreR_all {B : ℕ} (h : net.SGood T η η₀ B) (hB : B ≤ net.K T) {r : ℕ} (hrT : r ≤ T)
    (hr : ∀ b, net.slot b r < B) (hv : ∀ v, net.vslot v < B) {e : RE Tag Vec} (he : e.RegPW net.Bdd)
    (hse : e.Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) r)) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z r e := by
  obtain ⟨ρ, hρ⟩ := net.exists_rank_bound
  exact SC_sreR_of hreg hwf hno hη hΛ hΛ₀ h hB hrT (fun b _ => hr b)
    (SC_svparR hreg hwf hno hη hΛ hΛ₀ h hB hrT (fun b r' hr' => (slot_lt_slot_step hr' b b).trans (hr b)) hv) he
    (RE.reads_of_all hρ _) hse

/-- Every row expression of step t ≤ T reading ranks below that of instruction a, with the slots below `slot a t`
    close, is close. -/
lemma SC_sreR_rank {a : Tag} {t B : ℕ} (h : net.SGood T η η₀ B) (hB : net.slot a t ≤ B) (hBK : B ≤ net.K T)
    (htT : t ≤ T) {e : RE Tag Vec} (he : e.RegPW net.Bdd) (hr : e.Reads fun b => net.N.rk b < net.N.rk a)
    (hse : e.Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) t)) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
  SC_sreR_of hreg hwf hno hη hΛ hΛ₀ h hBK htT (fun _ hb => (slot_lt_slot_rk hb t).trans_le hB)
    (SC_svparR hreg hwf hno hη hΛ hΛ₀ h hBK htT (fun b _ hr => (slot_lt_slot_step hr a b).trans_le hB)
      fun v => (vslot_lt_slot v a t).trans_le hB) he hr hse

/-- The rows of every outer row of a use of instruction a at step t ≤ T are close. -/
lemma SC_soRow {a : Tag} {t B : ℕ} (h : net.SGood T η η₀ B) (hB : net.slot a t ≤ B) (hBK : B ≤ net.K T)
    (htT : t ≤ T) (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.RegPW net.Bdd)
    (hr : e.Reads fun b => net.N.rk b < net.N.rk a) (hse : e.Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) t))
    (c : Fin (t * net.oP k + t * net.oP k + 1)) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).oRow k tr e t u z c := by
  have hfac : ∀ (left : Bool) (c : Fin (t * net.oP k)), net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR
      u z (finProdFinEquiv.symm c).1 (if left then (net.mgrad k).l (finProdFinEquiv.symm c).2
        else (net.mgrad k).r (finProdFinEquiv.symm c).2) := by
    intro left c
    have hrt : ((finProdFinEquiv.symm c).1 : ℕ) < t := (finProdFinEquiv.symm c).1.isLt
    have hs := (prevSites_frz hwf hΛ₀ hno (finProdFinEquiv.symm c).1 (by omega)).2.1 k (finProdFinEquiv.symm c).2
    refine SC_sreR_all hreg hwf hno hη hΛ hΛ₀ h hBK (by omega)
      (fun b => (slot_lt_slot_step (finProdFinEquiv.symm c).1.isLt a b).trans_le hB)
      (fun v => (vslot_lt_slot v a t).trans_le hB) ?_ ?_
    · cases left
      · exact (hreg.mgrad k _).2
      · exact (hreg.mgrad k _).1
    · cases left
      · exact hs.2
      · exact hs.1
  induction c using Fin.addCases with
  | left c =>
      induction c using Fin.addCases with
      | left c =>
          simp only [oRow_own]
          exact hfac _ c
      | right c =>
          simp only [oRow_other]
          exact hfac _ c
  | right c =>
      simp only [oRow_in]
      exact SC_sreR_rank hreg hwf hno hη hΛ hΛ₀ h hB hBK htT he hr hse

omit hη in
/-- The executed moment converges to the limit moment at η₀ once the two factors of its summand are close. -/
lemma mom_close_s {j : ℕ} (hj : j < net.K T) {q q' : RowFn}
    (he : ∀ u z, (net.scaleLr (net.rdLr T Λ z)).psiR u z j = q u z * q' u z) (hq : net.SC T η η₀ q)
    (hq' : net.SC T η η₀ q') (hqC : net.FrzC T η₀ q) (hqC' : net.FrzC T η₀ q') :
    ToZero (M := net.nMat T) fun n Ws =>
      (net.scaleLr (η n)).mE T j n Ws - (net.scaleLr η₀).mStar T (net.Of0 T η₀) j := by
  have h := (rowsLLN_frz hwf hreg hno).avg_mul_close hq hq' hqC hqC'
  have h2 := toConst_avgI (net := net.scaleLr η₀) (scaleLr_wf hwf η₀) (scaleLr_regPW hreg η₀)
    (outerPL_star T (scaleLr_regPW hreg η₀)) hno hj
  have hE : ∀ n (Ws : Idx (net.nMat T) n → ℝ), (net.scaleLr (η n)).mE T j n Ws =
      rowAvg (net.seqA T η) (net.seqZ T η) (fun u z => q u z * q' u z) n Ws := fun n Ws => by
    simp only [mE, rowAvg, ← he]
    exact congrArg (· / (n : ℝ)) (sum_congr rfl fun l _ => (psiR_putLr (hΛ n) _ _ hwf hj).symm)
  have hI : ∀ n (Ws : Idx (net.nMat T) n → ℝ), (net.scaleLr η₀).avgI T ((net.scaleLr η₀).Ostar T) j n Ws =
      rowAvg (net.frzA T η₀) (net.frzZ T η₀) (fun u z => q u z * q' u z) n Ws := fun n Ws => by
    simp only [avgI, rowAvg, ← he]
    exact congrArg (· / (n : ℝ)) (sum_congr rfl fun l _ => (psiR_putLr hΛ₀ _ _ hwf hj).symm)
  refine toZero_of_le (fun n Ws => le_of_eq (congrArg _ ?_)) (toZero_add h h2)
  rw [hE n Ws, hI n Ws]
  ring

/-- The moment at the slot B < K converges to the limit moment at η₀ once everything below B is close. -/
lemma mom_succ_s {B : ℕ} (hB : B < net.K T) (h : net.SGood T η η₀ B) :
    ToZero (M := net.nMat T) fun n Ws =>
      (net.scaleLr (η n)).mE T B n Ws - (net.scaleLr η₀).mStar T (net.Of0 T η₀) B := by
  have hz : (∀ u z, (net.scaleLr (net.rdLr T Λ z)).psiR u z B = 0) → ToZero (M := net.nMat T) fun n Ws =>
      (net.scaleLr (η n)).mE T B n Ws - (net.scaleLr η₀).mStar T (net.Of0 T η₀) B := fun h0 =>
    mom_close_s hreg hwf hno hΛ hΛ₀ hB (q := fun _ _ => 0) (q' := fun _ _ => 0) (fun u z => by simp [h0 u z])
      (rowClose_const 0) (rowClose_const 0) ((pwClass _ _ _).const 0)
      ((pwClass _ _ _).const 0)
  rcases hl : net.lab B with _ | ⟨a, t⟩
  · exact hz fun u z => by simp only [psiR_scaleLr, hl]
  · obtain rfl := slot_of_lab hl
    have ht := le_of_slot_lt_K hB
    have he := hreg.ins a
    have hR := hwf a
    have hs := ins_sites_frz (net := net) (η₀ := η₀) (Λ := Λ) hΛ₀ hno ht a
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · exact hz fun u z => by simp only [psiR_scaleLr, lab_slot, hi]
    · exact hz fun u z => by simp only [psiR_scaleLr, lab_slot, hi]
    · exact hz fun u z => by simp only [psiR_scaleLr, lab_slot, hi]
    · rw [hi] at he hR hs
      exact mom_close_s hreg hwf hno hΛ hΛ₀ hB
        (q := fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e)
        (q' := fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e')
        (fun u z => by simp only [psiR_scaleLr, lab_slot, hi])
        (SC_sreR_rank hreg hwf hno hη hΛ hΛ₀ h le_rfl hB.le ht he.1 hR.1 hs.1)
        (SC_sreR_rank hreg hwf hno hη hΛ hΛ₀ h le_rfl hB.le ht he.2 hR.2 hs.2)
        (frz_reR hwf hreg hno hΛ₀ ht he.1 hs.1) (frz_reR hwf hreg hno hΛ₀ ht he.2 hs.2)

/-- The event of a use is close once everything below it is: the executed outer average is close to the same
    average over the frozen rows, whose limit is the frozen event (consistency at η₀). -/
lemma ev_use_s {a : Tag} {t : ℕ} {k : Mat} {e : RE Tag Vec} {tr : Bool}
    (hu : net.ins a = .fwd k e ∧ tr = false ∨ net.ins a = .bwd k e ∧ tr = true) (hB : net.slot a t < net.K T)
    (h : net.SGood T η η₀ (net.slot a t)) : net.SC T η η₀ fun _ z => z (net.slot a t) := by
  have ht := le_of_slot_lt_K hB
  have he : e.RegPW net.Bdd ∧ (e.Reads fun b => net.N.rk b < net.N.rk a) ∧
      e.Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) t) := by
    have h1 := hreg.ins a
    have h2 := hwf a
    have h3 := ins_sites_frz (net := net) (η₀ := η₀) (Λ := Λ) hΛ₀ hno ht a
    rcases hu with ⟨hi, -⟩ | ⟨hi, -⟩
    · rw [hi] at h1 h2 h3
      exact ⟨h1, h2, h3⟩
    · rw [hi] at h1 h2 h3
      exact ⟨h1, h2, h3⟩
  have hr : ∀ c, |c| ≤ Λ → ∀ u z : ℕ → ℝ, (net.scaleLr (net.rdLr T Λ (net.putLr T c z))).oRow k tr e t u
      (net.putLr T c z) = (net.scaleLr c).oRow k tr e t u z := fun c hc u z => oRow_putLr hc u z hwf ht k tr he.2.1
  refine (rowsLLN_frz hwf hreg hno).outer_close
    (R := fun (d : Fin (t * net.oP k + t * net.oP k + 1)) u z => (net.scaleLr (net.rdLr T Λ z)).oRow k tr e t u z d)
    (fun d => soRow_c (pwClass _ _ _) (frz_ev hwf hreg hno) (rdLr_c hwf hreg hno) hreg k tr t
      ((prevSites_frz hwf hΛ₀ hno).mono (Nat.le_succ_of_le ht)) (frz_reR hwf hreg hno hΛ₀ ht he.1 he.2.2) d)
    (fun d => SC_soRow hreg hwf hno hη hΛ hΛ₀ h le_rfl hB.le ht k tr he.1 he.2.1 he.2.2 d)
    (net.oQ_regular hreg k t).1 (net.oQ_regular hreg k t).2 (fun n Ws i => ?_) (fun n Ws i => ?_)
  · simp only [hr _ (hΛ n), putLr_lt hB]
    rcases hu with ⟨hi, rfl⟩ | ⟨hi, rfl⟩
    · exact aZ_fwd (net := net.scaleLr (η n)) T Ws (scaleLr_wf hwf _) hi i
    · exact aZ_bwd (net := net.scaleLr (η n)) T Ws (scaleLr_wf hwf _) hi i
  · simp only [hr _ hΛ₀, putLr_lt hB]
    exact idealZ_use (net := net.scaleLr η₀) (consistent_star T (scaleLr_wf hwf η₀)) hu _ _

/-- The event at the slot B < K is close once everything below B is. -/
lemma ev_succ_s {B : ℕ} (hB : B < net.K T) (h : net.SGood T η η₀ B) : net.SC T η η₀ fun _ z => z B := by
  have h0 : (∀ n Ws (i : Fin n), (net.scaleLr (η n)).aZ T Ws i B = 0) →
      (∀ n Ws (i : Fin n), (net.scaleLr η₀).idZ T (net.Of0 T η₀) Ws i B = 0) → net.SC T η η₀ fun _ z => z B :=
    fun h1 h2 => by
      refine close_of_eq ?_ ?_ (close_refl (M := net.nMat T) fun _ _ _ => (0 : ℝ))
      · funext n Ws i
        exact (putLr_lt hB).trans (h1 n Ws i)
      · funext n Ws i
        exact (putLr_lt hB).trans (h2 n Ws i)
  rcases hl : net.lab B with _ | ⟨a, t⟩
  · exact h0 (fun n Ws i => aZ_none (net := net.scaleLr (η n)) Ws (scaleLr_wf hwf _) hl i)
      fun n Ws i => idealZ_none (net := net.scaleLr η₀) hl _ _
  · obtain rfl := slot_of_lab hl
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · exact ev_use_s hreg hwf hno hη hΛ hΛ₀ (Or.inl ⟨hi, rfl⟩) hB h
    · exact ev_use_s hreg hwf hno hη hΛ hΛ₀ (Or.inr ⟨hi, rfl⟩) hB h
    · exact h0 (fun n Ws i => aZ_row (net := net.scaleLr (η n)) Ws (scaleLr_wf hwf _) hi t i)
        fun n Ws i => idealZ_row (net := net.scaleLr η₀) hi t _ _
    · exact rowClose_ev (mom_succ_s hreg hwf hno hη hΛ hΛ₀ hB h)
        (fun n Ws i => (putLr_lt hB).trans (aZ_mom (net := net.scaleLr (η n)) T Ws (scaleLr_wf hwf _) hi i))
        fun n Ws i => (putLr_lt hB).trans (idealZ_mom (net := net.scaleLr η₀) (Of := net.Of0 T η₀) hi t _ _)

/-- The slot B < K is close once everything below B is and its column is. -/
lemma sgood_succ {B : ℕ} (hB : B < net.K T) (h : net.SGood T η η₀ B) (hcol : net.SC T η η₀ fun u _ => u B) :
    net.SGood T η η₀ (B + 1) := by
  refine ⟨fun b hb => ?_, fun e he => ?_, fun j hj => ?_⟩
  · rcases (show b < B ∨ b = B by omega) with hb | rfl
    · exact h.col b hb
    · exact hcol
  · rcases (show e < B ∨ e = B by omega) with he | rfl
    · exact h.ev e he
    · exact ev_succ_s hreg hwf hno hη hΛ hΛ₀ hB h
  · rcases (show j < B ∨ j = B by omega) with hj | rfl
    · exact h.mom j hj
    · exact mom_succ_s hreg hwf hno hη hΛ hΛ₀ hB h

/-- With the columns below B close, everything below B is close. -/
lemma sgood_of_cols : ∀ B ≤ net.K T, (∀ b < B, net.SC T η η₀ fun u _ => u b) → net.SGood T η η₀ B
  | 0, _, _ => ⟨fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _),
      fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | B + 1, hB, hcols => sgood_succ hreg hwf hno hη hΛ hΛ₀ (by omega)
      (sgood_of_cols B (by omega) fun b hb => hcols b (by omega)) (hcols B (by omega))

/-- Every input of the executed program is close to the frozen one once the earlier G-vars are. -/
lemma input_close_s {k : ℕ} (hk : k < net.K T) (hcols : ∀ b < k, net.SC T η η₀ fun u _ => u b) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z k := by
  have hG := sgood_of_cols hreg hwf hno hη hΛ hΛ₀ k hk.le hcols
  have h1 : (∀ u z, (net.scaleLr (net.rdLr T Λ z)).phiR u z k = 1) →
      net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z k := fun h0 => by
    have : (fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z k) = fun _ _ => 1 :=
      funext fun u => funext fun z => h0 u z
    rw [this]
    exact rowClose_const 1
  rcases hl : net.lab k with _ | ⟨a, t⟩
  · exact h1 fun u z => by simp only [phiR_scaleLr, hl]
  · obtain rfl := slot_of_lab hl
    have ht := le_of_slot_lt_K hk
    have he := hreg.ins a
    have hR := hwf a
    have hs := ins_sites_frz (net := net) (η₀ := η₀) (Λ := Λ) hΛ₀ hno ht a
    rcases hi : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
    · rw [hi] at he hR hs
      have : (fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z (net.slot a t)) =
          fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
        funext fun u => funext fun z => by simp only [phiR_scaleLr, lab_slot, hi]
      rw [this]
      exact SC_sreR_rank hreg hwf hno hη hΛ hΛ₀ hG le_rfl hk.le ht he hR hs
    · rw [hi] at he hR hs
      have : (fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z (net.slot a t)) =
          fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
        funext fun u => funext fun z => by simp only [phiR_scaleLr, lab_slot, hi]
      rw [this]
      exact SC_sreR_rank hreg hwf hno hη hΛ hΛ₀ hG le_rfl hk.le ht he hR hs
    · exact h1 fun u z => by simp only [phiR_scaleLr, lab_slot, hi]
    · exact h1 fun u z => by simp only [phiR_scaleLr, lab_slot, hi]

omit hreg hwf hno hη hΛ hΛ₀ in
/-- The G-vars of the executed program along η are those of the program of `net.scaleLr (η n)` at width n. -/
lemma gvarsT_Xseq {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ) (k : ℕ) :
    GenX.gvarsT (net.pMat T) net.pTr (net.Xseq η) n k Ws =
      GenX.gvarsT (net.pMat T) net.pTr (net.scaleLr (η n)).Xexec n k Ws :=
  StableDeg.gvarsT_congr_X _ _ _ _ n Ws k fun _ _ _ _ => rfl

omit [Fintype Mat] hreg hwf hno hη hΛ hΛ₀ in
/-- So are its inputs (`xin` unfolded first: the two input maps agree at width n only). -/
lemma xin_Xseq {n : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ) :
    GenX.xin (net.Xseq η) G a = GenX.xin (net.scaleLr (η n)).Xexec G a := by
  unfold GenX.xin
  split_ifs
  · rfl
  · rfl

/-- **Every G-var of the executed program along η is close to the frozen one at η₀.** -/
theorem sgvars_close : ∀ b < net.K T, net.SC T η η₀ fun u _ => u b := by
  have hA : GenX.gRows (net.pMat T) net.pTr (net.Xseq η) (net.K T) = net.seqA T η := by
    funext n Ws i
    exact congrArg eg (congrFun (gvarsT_Xseq Ws _) i)
  have h := rows_close (net.pMat T) net.pTr (fun k u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z k)
    (X := net.Xseq η) (X' := (net.scaleLr η₀).idX T (net.Of0 T η₀)) (K := net.K T) (Z := net.seqZ T η)
    (Z' := net.frzZ T η₀)
    (fun {n} Ws {k} hk j => ?_) (fun {n} Ws {k} hk j => ?_) (fun k hk hcols => ?_)
  · rw [hA] at h
    exact h
  · rw [gvarsT_Xseq, gvarsT_Xseq, xin_Xseq]
    exact (xin_Xexec (net := net.scaleLr (η n)) T Ws (scaleLr_wf hwf _) hk.le j).trans
      (phiR_putLr (hΛ n) _ _ hwf hk).symm
  · exact (xin_ideal (net := net.scaleLr η₀) Ws (scaleLr_wf hwf η₀) hk j).trans (phiR_putLr hΛ₀ _ _ hwf hk).symm
  · rw [hA] at hcols ⊢
    exact input_close_s hreg hwf hno hη hΛ hΛ₀ hk hcols

/-- **Everything of the executed program along η is close to the frozen program at η₀.** -/
theorem sgood_all : net.SGood T η η₀ (net.K T) :=
  sgood_of_cols hreg hwf hno hη hΛ hΛ₀ _ le_rfl (sgvars_close hreg hwf hno hη hΛ hΛ₀)

end Ind

/-! ### Limits along the learning rates η n → η₀ -/

section Limits

variable (hreg : net.RegPW) (hwf : net.WF) (hno : (net.scaleLr η₀).NoAtom T (net.Of0 T η₀))
  (hη : Tendsto η atTop (𝓝 η₀)) (hΛ : ∀ n, |η n| ≤ Λ) (hΛ₀ : |η₀| ≤ Λ)
include hreg hwf hno hη hΛ hΛ₀

/-- **The executed moments at learning rates η n converge in probability to the limit moments at η₀.** -/
theorem mE_seq {j : ℕ} (hj : j < net.K T) :
    ToConst (M := net.nMat T) (fun n Ws => (net.scaleLr (η n)).mE T j n Ws)
      ((net.scaleLr η₀).mStar T ((net.scaleLr η₀).Ostar T) j) :=
  ToConst.of_toZero (toConst_const _) ((sgood_all hreg hwf hno hη hΛ hΛ₀).mom j hj)

/-- **Every degree-1 pseudo-Lipschitz average of the row expressions at steps ≤ T along η converges** to its
    expectation over the limit rows at η₀ (the expressions regular: kernels without steps). -/
theorem avg_seq {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ) (hsel : ∀ d, (sel d).1.Reg net.Bdd ∧ (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun d => (net.scaleLr (η n)).reR ((net.scaleLr (η n)).aA T Ws i)
        ((net.scaleLr (η n)).aZ T Ws i) (sel d).2 (sel d).1) / n)
      (∫ ξ, f (fun d => (net.scaleLr η₀).reR ((net.scaleLr η₀).uStar T ((net.scaleLr η₀).Ostar T) ξ)
        ((net.scaleLr η₀).zStar T ((net.scaleLr η₀).Ostar T) ξ) (sel d).2 (sel d).1) ∂(stdPi ((net.scaleLr η₀).K T))) := by
  have hG := sgood_all hreg hwf hno hη hΛ hΛ₀
  have hbr : ∀ c, |c| ≤ Λ → ∀ u z (d : Fin D), (net.scaleLr (net.rdLr T Λ (net.putLr T c z))).reR u
      (net.putLr T c z) (sel d).2 (sel d).1 = (net.scaleLr c).reR u z (sel d).2 (sel d).1 := fun c hc u z d => by
    rw [rdLr_putLr hc, reR_putLr' u z (hsel d).2]
  have h := (rowsLLN_frz hwf hreg hno).avg_transfer
    (q := fun d u z => (net.scaleLr (net.rdLr T Λ z)).reR u z (sel d).2 (sel d).1)
    (fun d => frz_reR hwf hreg hno hΛ₀ (hsel d).2 (hsel d).1.pw (reg_sites_frz (hsel d).1))
    (fun d => SC_sreR_all hreg hwf hno hη hΛ hΛ₀ hG le_rfl (hsel d).2 (fun b => slot_lt_K ((hsel d).2) b)
      (fun v => vslot_lt_K T v) (hsel d).1.pw (reg_sites_frz (hsel d).1)) hf
  simpa only [hbr _ (hΛ _), hbr _ hΛ₀] using h

omit hη hΛ in
/-- The limit of the own-update direction is a Lipschitz function of the outer row. -/
lemma ownLim_pl_frz {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec} (ha : net.ins a = .fwd k e) :
    ∃ L, PseudoLipschitz ((net.scaleLr η₀).ownLim T k e t) L 0 := by
  have he := hreg.ins a
  have hR := hwf a
  have hs := ins_sites_frz (net := net) (η₀ := η₀) (Λ := Λ) hΛ₀ hno (le_of_slot_lt_K (slot_lt_K (net := net) ht a)) a
  rw [ha] at he hR hs
  have hC := fun c => soRow_c (pwClass _ _ _) (frz_ev hwf hreg hno) (rdLr_c hwf hreg hno) hreg k false (t + 1)
    ((prevSites_frz hwf hΛ₀ hno).mono (by omega)) (frz_reR hwf hreg hno hΛ₀ ht he hs) c
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := fun ξ (c : Fin ((t + 1) * net.oP k + (t + 1) * net.oP k + 1)) =>
    (net.scaleLr η₀).oRow k false e (t + 1) ((net.scaleLr η₀).uStar T (net.Of0 T η₀) ξ)
      ((net.scaleLr η₀).zStar T (net.Of0 T η₀) ξ) c) fun c => by
    have hpb := (rowsLLN_frz hwf hreg hno).pb _ (hC c)
    have heq := funext fun ξ => congrFun (oRow_putLr hΛ₀ ((net.scaleLr η₀).uStar T (net.Of0 T η₀) ξ)
      ((net.scaleLr η₀).zStar T (net.Of0 T η₀) ξ) hwf ht k false hR) c
    exact (congrArg PB heq).mp hpb
  obtain ⟨B, L, -, hQ⟩ := (oQL_regular hreg k t).2
  exact ⟨_, Outer.outerLim_pl (stdPi ((net.scaleLr η₀).K T)) _ hmeas.aemeasurable hmom hQ⟩

/-- **The mean square of the own-update direction at learning rates η n converges** to its limit at η₀: matrix k at
    its forward use e (by instruction a), Adam step t + 1, the executed outer average of the kernel `oQL` (the own
    update divided by −lr). -/
theorem own_seq {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec} (ha : net.ins a = .fwd k e) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, (net.mlr k * ((∑ j, net.oQL k t
        ((net.scaleLr (η n)).oRow k false e (t + 1) ((net.scaleLr (η n)).aA T Ws i) ((net.scaleLr (η n)).aZ T Ws i))
        ((net.scaleLr (η n)).oRow k false e (t + 1) ((net.scaleLr (η n)).aA T Ws j)
          ((net.scaleLr (η n)).aZ T Ws j))) / n)) ^ 2) / n)
      (∫ ξ, (net.mlr k * (net.scaleLr η₀).ownLim T k e t ((net.scaleLr η₀).oRow k false e (t + 1)
        ((net.scaleLr η₀).uStar T ((net.scaleLr η₀).Ostar T) ξ)
        ((net.scaleLr η₀).zStar T ((net.scaleLr η₀).Ostar T) ξ))) ^ 2 ∂(stdPi ((net.scaleLr η₀).K T))) := by
  have hG := sgood_all hreg hwf hno hη hΛ hΛ₀
  have he := hreg.ins a
  have hR := hwf a
  have hK : net.slot a (t + 1) < net.K T := slot_lt_K ht a
  have hs := ins_sites_frz (net := net) (η₀ := η₀) (Λ := Λ) hΛ₀ hno (le_of_slot_lt_K hK) a
  rw [ha] at he hR hs
  have hr : ∀ c, |c| ≤ Λ → ∀ u z : ℕ → ℝ, (net.scaleLr (net.rdLr T Λ (net.putLr T c z))).oRow k false e (t + 1) u
      (net.putLr T c z) = (net.scaleLr c).oRow k false e (t + 1) u z :=
    fun c hc u z => oRow_putLr hc u z hwf ht k false hR
  have hC := fun c => soRow_c (pwClass _ _ _) (frz_ev hwf hreg hno) (rdLr_c hwf hreg hno) hreg k false (t + 1)
    ((prevSites_frz hwf hΛ₀ hno).mono (by omega)) (frz_reR hwf hreg hno hΛ₀ ht he hs) c
  have hClose := (rowsLLN_frz hwf hreg hno).outer_close_vec
    (R := fun (d : Fin ((t + 1) * net.oP k + (t + 1) * net.oP k + 1)) u z =>
      (net.scaleLr (net.rdLr T Λ z)).oRow k false e (t + 1) u z d) hC
    (fun d => SC_soRow hreg hwf hno hη hΛ hΛ₀ hG hK.le le_rfl ht k false he hR hs d) (oQL_regular hreg k t).1
    (oQL_regular hreg k t).2
  obtain ⟨L, hL⟩ := pl_coord_sq
  obtain ⟨Lo, hLo⟩ := ownLim_pl_frz hreg hwf hno hΛ₀ ht ha
  have h := (rowsLLN_frz hwf hreg hno).avg_transfer_of_close (D := 1)
    (q := fun _ u z => net.mlr k * (net.scaleLr η₀).ownLim T k e t
      ((net.scaleLr (net.rdLr T Λ z)).oRow k false e (t + 1) u z))
    (fun _ => (pwClass _ _ _).mul ((pwClass _ _ _).const _) ((pwClass _ _ _).vec hC hLo))
    (X := fun n Ws i _ => net.mlr k * ((∑ j, net.oQL k t
      ((net.scaleLr (η n)).oRow k false e (t + 1) ((net.scaleLr (η n)).aA T Ws i) ((net.scaleLr (η n)).aZ T Ws i))
      ((net.scaleLr (η n)).oRow k false e (t + 1) ((net.scaleLr (η n)).aA T Ws j)
        ((net.scaleLr (η n)).aZ T Ws j))) / n))
    (fun _ => close_of_eq ?_ ?_ (close_const_mul hClose (net.mlr k))) hL
  · simpa only [hr _ hΛ₀] using h
  · funext n Ws i
    simp only [hr _ (hΛ n)]
  · funext n Ws i
    simp only [hr _ hΛ₀]
    rfl

/-- The average of a degree-1 pseudo-Lipschitz function of a vector own update direction converges at η₀. -/
theorem vdir_seq {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) {f : (Fin 1 → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun _ =>
        net.vdirQ vs rs t (η n) ((net.scaleLr (η n)).aA T Ws i) ((net.scaleLr (η n)).aZ T Ws i)) / n)
      (∫ ξ, f (fun _ => net.vdirQ vs rs t η₀ ((net.scaleLr η₀).uStar T ((net.scaleLr η₀).Ostar T) ξ)
        ((net.scaleLr η₀).zStar T ((net.scaleLr η₀).Ostar T) ξ)) ∂(stdPi ((net.scaleLr η₀).K T))) := by
  have hG := sgood_all hreg hwf hno hη hΛ hΛ₀
  have hS := prevSites_frz hwf hΛ₀ hno
  have hre : ∀ r ≤ t + 1, ∀ {e : RE Tag Vec}, e.RegPW net.Bdd →
      e.Sites (net.SiteAt (net.FrzK T η₀) (net.rdLr T Λ) r) →
      net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z r e := fun r hr _ he hse =>
    SC_sreR_all hreg hwf hno hη hΛ hΛ₀ hG le_rfl (by omega) (fun b => slot_lt_K (by omega) b)
      (fun v => vslot_lt_K T v) he hse
  have hbr : ∀ c, |c| ≤ Λ → ∀ u z, net.vdirQ vs rs t (net.rdLr T Λ (net.putLr T c z)) u (net.putLr T c z) =
      net.vdirQ vs rs t c u z := fun c hc u z => by
    rw [rdLr_putLr hc, vdirQ_putLr' u z ht]
  have h := (rowsLLN_frz hwf hreg hno).avg_transfer
    (q := fun _ u z => net.vdirQ vs rs t (net.rdLr T Λ z) u z)
    (fun _ => svdirQ_c (pwClass _ _ _) (frz_ev hwf hreg hno) (rdLr_c hwf hreg hno) hreg vs (fun d => (hrs d).pw) t
      (hS.mono (by omega)) fun d => reg_sites_frz (hrs d))
    (fun _ => close_svdirQ (frzCls hwf hreg hno) hreg (rdLr_c hwf hreg hno) vs (fun d => (hrs d).pw) t
      (hS.mono (by omega)) (fun d => reg_sites_frz (hrs d))
      (fun r hr d p => ⟨hre r (by omega) (hreg.vgrad _ p).1 ((hS r (by omega)).2.2 _ p).1,
        hre r (by omega) (hreg.vgrad _ p).2 ((hS r (by omega)).2.2 _ p).2⟩)
      fun d => hre (t + 1) le_rfl (hrs d).pw (reg_sites_frz (hrs d))) hf
  simpa only [hbr _ (hΛ _), hbr _ hΛ₀] using h

end Limits

end Net

end TensorEngine.Programs.AdamNet
