/- The closeness induction: the executed AdamNet program at learning rates η_n → η₀ against the frozen ideal program
   at η₀ (setting: `Close.lean`). At the constant sequence η ≡ 1 it gives the limits at fixed learning rates
   (`Limit.lean`).

   At width n the executed program is that of `net.scaleLr (η n)` (`Xseq`). Its event rows carry η n at slot K, past
   the horizon (`seqZ`), the frozen program's carry η₀ (`frzZ`); the row functionals read the learning rate there
   (`rdLr`, clamped to a bound Λ of the sequence), so both programs share one family of row functionals (calculus:
   `ContRows.lean`) and the learning rate is a pair of close random scalars (`lrScl`). By induction over the slots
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

open GenX InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] (net : Net Tag Mat Vec)

namespace Net

section Entry

variable [net.EntryPlan]

variable (T : ℕ) (Λ : ℝ) (η : ℕ → ℝ) (η₀ : ℝ)

/-- The learning rate read from an event row: its entry at slot K (past the horizon), clamped to [-Λ, Λ] so that the
    constant-init vector parameters stay bounded functionals (`bdd_svparR`). -/
def rdLr (z : ℕ → ℝ) : ℝ := max (-Λ) (min Λ (z (net.K T)))

/-- An event row with the learning rate c written at slot K. -/
def putLr (c : ℝ) (z : ℕ → ℝ) : ℕ → ℝ := Function.update z (net.K T) c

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
  Function.update_of_ne hj.ne _ _

omit [Fintype Mat] in
lemma rdLr_putLr {c : ℝ} (hc : |c| ≤ Λ) (z : ℕ → ℝ) : net.rdLr T Λ (net.putLr T c z) = c := by
  obtain ⟨h1, h2⟩ := abs_le.1 hc
  simp only [rdLr, putLr, Function.update_self, min_eq_right h2, max_eq_right h1]

omit [Fintype Mat] in
lemma genPL_rdLr : GenPL fun _ z => net.rdLr T Λ z := by
  unfold rdLr
  refine genPL_comp (g := fun x => max (-Λ) (min Λ x)) (genPL_ev (net.K T)) ⟨1, zero_le_one, fun x y => ?_⟩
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

end Bridge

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

/-- The frozen program at η₀ obeys the LLN for row functionals. -/
lemma rowsLLN_frz (hreg : net.EntryReg) :
    RowsLLN GenPL (net.frzA T η₀) (net.frzZ T η₀) ((net.scaleLr η₀).uStar T (net.Of0 T η₀)) (net.frzZs T η₀) :=
  (rowsLLN (scaleLr_entry hreg η₀) (outerPL_star T (scaleLr_entry hreg η₀))).update (net.K T) η₀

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

variable (hreg : net.EntryReg) (hwf : net.WF) (hη : Tendsto η atTop (𝓝 η₀)) (hΛ : ∀ n, |η n| ≤ Λ) (hΛ₀ : |η₀| ≤ Λ)

include hη hΛ hΛ₀ in
lemma SC_sfbR (hreg : net.EntryReg) {B : ℕ} (h : net.SGood T η η₀ B) {b : Tag} {t : ℕ} (hb : net.slot b t < B) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).fbR u z t b :=
  close_sfbR (rowsLLN_frz hreg) (lrScl hη hΛ hΛ₀) t b (h.col _ hb) (h.ev _ hb)

lemma SC_initR {B : ℕ} (h : net.SGood T η η₀ B) {v : Vec} (hv : net.vslot v < B) :
    net.SC T η η₀ fun u _ => net.initR u v := by
  unfold initR
  rcases net.vinit v with _ | c
  · exact h.col _ hv
  · exact rowClose_const c

include hreg hwf hη hΛ hΛ₀

/-- Row expressions of a step are close given the outputs, moments and vector parameters below B. -/
lemma SC_sreR_of {B : ℕ} (h : net.SGood T η η₀ B) (hB : B ≤ net.K T) {t ρ : ℕ}
    (hfb : ∀ b, net.N.rk b < ρ → net.slot b t < B)
    (hw : ∀ v, net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).vparR u z v t) {e : RE Tag Vec}
    (he : e.Reg net.Bdd) (hr : e.Reads fun b => net.N.rk b < ρ) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
  close_sreR hreg (rowsLLN_frz hreg) genPL_rdLr hwf (abs_rdLr ((abs_nonneg _).trans hΛ₀)) t
    (fun b hb => SC_sfbR hη hΛ hΛ₀ hreg h (hfb b hb)) (fun b hb => h.scl_momR hwf hB (hfb b hb)) hw he hr

/-- The vector parameters at step t are close, given the slots of the steps below t and the inits. -/
lemma SC_svparR {B : ℕ} (h : net.SGood T η η₀ B) (hB : B ≤ net.K T) {t : ℕ}
    (ht : ∀ b r, r < t → net.slot b r < B) (hv : ∀ v, net.vslot v < B) (v : Vec) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).vparR u z v t := by
  induction t using Nat.strong_induction_on generalizing v with
  | _ t ih =>
  obtain ⟨ρ, hρ⟩ := net.exists_rank_bound
  have hw : ∀ r < t, ∀ v', net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).vparR u z v' r :=
    fun r hr v' => ih r hr (fun b r' hr' => ht b r' (hr'.trans hr)) v'
  exact close_svparR hreg (rowsLLN_frz hreg) genPL_rdLr (lrScl hη hΛ hΛ₀) v t (SC_initR h (hv v))
    fun r hr p => ⟨SC_sreR_of hreg hwf hη hΛ hΛ₀ h hB (fun b _ => ht b r hr) (hw r hr) (hreg.vgrad v p).1
      (RE.reads_of_all hρ _),
      SC_sreR_of hreg hwf hη hΛ hΛ₀ h hB (fun b _ => ht b r hr) (hw r hr) (hreg.vgrad v p).2
        (RE.reads_of_all hρ _)⟩

/-- Every row expression of a step whose slots are below B is close. -/
lemma SC_sreR_all {B : ℕ} (h : net.SGood T η η₀ B) (hB : B ≤ net.K T) {r : ℕ} (hr : ∀ b, net.slot b r < B)
    (hv : ∀ v, net.vslot v < B) {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z r e := by
  obtain ⟨ρ, hρ⟩ := net.exists_rank_bound
  exact SC_sreR_of hreg hwf hη hΛ hΛ₀ h hB (fun b _ => hr b)
    (SC_svparR hreg hwf hη hΛ hΛ₀ h hB (fun b r' hr' => (slot_lt_slot_step hr' b b).trans (hr b)) hv) he
    (RE.reads_of_all hρ _)

/-- Every row expression of step t reading ranks below that of instruction a, with the slots below `slot a t` close,
    is close. -/
lemma SC_sreR_rank {a : Tag} {t B : ℕ} (h : net.SGood T η η₀ B) (hB : net.slot a t ≤ B) (hBK : B ≤ net.K T)
    {e : RE Tag Vec} (he : e.Reg net.Bdd) (hr : e.Reads fun b => net.N.rk b < net.N.rk a) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
  SC_sreR_of hreg hwf hη hΛ hΛ₀ h hBK (fun _ hb => (slot_lt_slot_rk hb t).trans_le hB)
    (SC_svparR hreg hwf hη hΛ hΛ₀ h hBK (fun b _ hr => (slot_lt_slot_step hr a b).trans_le hB)
      fun v => (vslot_lt_slot v a t).trans_le hB) he hr

/-- The rows of every outer row of a use of instruction a at step t are close. -/
lemma SC_soRow {a : Tag} {t B : ℕ} (h : net.SGood T η η₀ B) (hB : net.slot a t ≤ B) (hBK : B ≤ net.K T) (k : Mat)
    (tr : Bool) {e : RE Tag Vec} (he : e.Reg net.Bdd) (hr : e.Reads fun b => net.N.rk b < net.N.rk a)
    (c : Fin (t * net.oP k + t * net.oP k + 1)) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).oRow k tr e t u z c := by
  have hfac : ∀ (left : Bool) (c : Fin (t * net.oP k)), net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR
      u z (finProdFinEquiv.symm c).1 (if left then (net.mgrad k).l (finProdFinEquiv.symm c).2
        else (net.mgrad k).r (finProdFinEquiv.symm c).2) := by
    intro left c
    refine SC_sreR_all hreg hwf hη hΛ hΛ₀ h hBK
      (fun b => (slot_lt_slot_step (finProdFinEquiv.symm c).1.isLt a b).trans_le hB)
      (fun v => (vslot_lt_slot v a t).trans_le hB) ?_
    cases left
    · exact (hreg.mgrad k _).2
    · exact (hreg.mgrad k _).1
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
      exact SC_sreR_rank hreg hwf hη hΛ hΛ₀ h hB hBK he hr


omit hη in
/-- The executed moment converges to the limit moment at η₀ once the two factors of its summand are close. -/
lemma mom_close_s {j : ℕ} (hj : j < net.K T) {q q' : RowFn}
    (he : ∀ u z, (net.scaleLr (net.rdLr T Λ z)).psiR u z j = q u z * q' u z) (hq : net.SC T η η₀ q)
    (hq' : net.SC T η η₀ q') (hqPL : GenPL q) (hqPL' : GenPL q') :
    ToZero (M := net.nMat T) fun n Ws =>
      (net.scaleLr (η n)).mE T j n Ws - (net.scaleLr η₀).mStar T (net.Of0 T η₀) j := by
  have h := (rowsLLN_frz hreg).avg_mul_close hq hq' hqPL hqPL'
  have h2 := toConst_avgI (net := net.scaleLr η₀) (scaleLr_entry hreg η₀) (scaleLr_wf hwf η₀)
    (outerPL_star T (scaleLr_entry hreg η₀)) hj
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
    mom_close_s hreg hwf hΛ hΛ₀ hB (q := fun _ _ => 0) (q' := fun _ _ => 0) (fun u z => by simp [h0 u z])
      (rowClose_const 0) (rowClose_const 0) (genPL_const 0) (genPL_const 0)
  rcases hl : net.lab B with _ | ⟨a, t⟩
  · exact hz fun u z => by simp only [psiR_scaleLr, hl]
  · obtain rfl := slot_of_lab hl
    have he := hreg.ins a
    have hR := hwf a
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · exact hz fun u z => by simp only [psiR_scaleLr, lab_slot, hi]
    · exact hz fun u z => by simp only [psiR_scaleLr, lab_slot, hi]
    · exact hz fun u z => by simp only [psiR_scaleLr, lab_slot, hi]
    · rw [hi] at he hR
      exact mom_close_s hreg hwf hΛ hΛ₀ hB
        (q := fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e)
        (q' := fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e')
        (fun u z => by simp only [psiR_scaleLr, lab_slot, hi])
        (SC_sreR_rank hreg hwf hη hΛ hΛ₀ h le_rfl hB.le he.1 hR.1)
        (SC_sreR_rank hreg hwf hη hΛ hΛ₀ h le_rfl hB.le he.2 hR.2)
        (genPL_sreR hreg genPL_rdLr t he.1) (genPL_sreR hreg genPL_rdLr t he.2)

/-- The event of a use is close once everything below it is: the executed outer average is close to the same
    average over the frozen rows, whose limit is the frozen event (consistency at η₀). -/
lemma ev_use_s {a : Tag} {t : ℕ} {k : Mat} {e : RE Tag Vec} {tr : Bool}
    (hu : net.ins a = .fwd k e ∧ tr = false ∨ net.ins a = .bwd k e ∧ tr = true) (hB : net.slot a t < net.K T)
    (h : net.SGood T η η₀ (net.slot a t)) : net.SC T η η₀ fun _ z => z (net.slot a t) := by
  have ht := le_of_slot_lt_K hB
  have he : e.Reg net.Bdd ∧ e.Reads fun b => net.N.rk b < net.N.rk a := by
    have h1 := hreg.ins a
    have h2 := hwf a
    rcases hu with ⟨hi, -⟩ | ⟨hi, -⟩
    · rw [hi] at h1 h2
      exact ⟨h1, h2⟩
    · rw [hi] at h1 h2
      exact ⟨h1, h2⟩
  have hr : ∀ c, |c| ≤ Λ → ∀ u z : ℕ → ℝ, (net.scaleLr (net.rdLr T Λ (net.putLr T c z))).oRow k tr e t u
      (net.putLr T c z) = (net.scaleLr c).oRow k tr e t u z := fun c hc u z => oRow_putLr hc u z hwf ht k tr he.2
  refine (rowsLLN_frz hreg).outer_close
    (R := fun (d : Fin (t * net.oP k + t * net.oP k + 1)) u z => (net.scaleLr (net.rdLr T Λ z)).oRow k tr e t u z d)
    (fun d => genPL_soRow hreg genPL_rdLr k tr he.1 t d)
    (fun d => SC_soRow hreg hwf hη hΛ hΛ₀ h le_rfl hB.le k tr he.1 he.2 d)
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
    · exact ev_use_s hreg hwf hη hΛ hΛ₀ (Or.inl ⟨hi, rfl⟩) hB h
    · exact ev_use_s hreg hwf hη hΛ hΛ₀ (Or.inr ⟨hi, rfl⟩) hB h
    · exact h0 (fun n Ws i => aZ_row (net := net.scaleLr (η n)) Ws (scaleLr_wf hwf _) hi t i)
        fun n Ws i => idealZ_row (net := net.scaleLr η₀) hi t _ _
    · exact rowClose_ev (mom_succ_s hreg hwf hη hΛ hΛ₀ hB h)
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
    · exact ev_succ_s hreg hwf hη hΛ hΛ₀ hB h
  · rcases (show j < B ∨ j = B by omega) with hj | rfl
    · exact h.mom j hj
    · exact mom_succ_s hreg hwf hη hΛ hΛ₀ hB h

/-- With the columns below B close, everything below B is close. -/
lemma sgood_of_cols : ∀ B ≤ net.K T, (∀ b < B, net.SC T η η₀ fun u _ => u b) → net.SGood T η η₀ B
  | 0, _, _ => ⟨fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _),
      fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | B + 1, hB, hcols => sgood_succ hreg hwf hη hΛ hΛ₀ (by omega)
      (sgood_of_cols B (by omega) fun b hb => hcols b (by omega)) (hcols B (by omega))

/-- Every input of the executed program is close to the frozen one once the earlier G-vars are. -/
lemma input_close_s {k : ℕ} (hk : k < net.K T) (hcols : ∀ b < k, net.SC T η η₀ fun u _ => u b) :
    net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z k := by
  have hG := sgood_of_cols hreg hwf hη hΛ hΛ₀ k hk.le hcols
  have h1 : (∀ u z, (net.scaleLr (net.rdLr T Λ z)).phiR u z k = 1) →
      net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z k := fun h0 => by
    have : (fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z k) = fun _ _ => 1 :=
      funext fun u => funext fun z => h0 u z
    rw [this]
    exact rowClose_const 1
  rcases hl : net.lab k with _ | ⟨a, t⟩
  · exact h1 fun u z => by simp only [phiR_scaleLr, hl]
  · obtain rfl := slot_of_lab hl
    have he := hreg.ins a
    have hR := hwf a
    rcases hi : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
    · rw [hi] at he hR
      have : (fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z (net.slot a t)) =
          fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
        funext fun u => funext fun z => by simp only [phiR_scaleLr, lab_slot, hi]
      rw [this]
      exact SC_sreR_rank hreg hwf hη hΛ hΛ₀ hG le_rfl hk.le he hR
    · rw [hi] at he hR
      have : (fun u z => (net.scaleLr (net.rdLr T Λ z)).phiR u z (net.slot a t)) =
          fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z t e :=
        funext fun u => funext fun z => by simp only [phiR_scaleLr, lab_slot, hi]
      rw [this]
      exact SC_sreR_rank hreg hwf hη hΛ hΛ₀ hG le_rfl hk.le he hR
    · exact h1 fun u z => by simp only [phiR_scaleLr, lab_slot, hi]
    · exact h1 fun u z => by simp only [phiR_scaleLr, lab_slot, hi]

omit hreg hwf hη hΛ hΛ₀ in
/-- The G-vars of the executed program along η are those of the program of `net.scaleLr (η n)` at width n. -/
lemma gvarsT_Xseq {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ) (k : ℕ) :
    GenX.gvarsT (net.pMat T) net.pTr (net.Xseq η) n k Ws =
      GenX.gvarsT (net.pMat T) net.pTr (net.scaleLr (η n)).Xexec n k Ws :=
  StableDeg.gvarsT_congr_X _ _ _ _ n Ws k fun _ _ _ _ => rfl

omit [Fintype Mat] hreg hwf hη hΛ hΛ₀ in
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
    exact input_close_s hreg hwf hη hΛ hΛ₀ hk hcols

/-- **Everything of the executed program along η is close to the frozen program at η₀.** -/
theorem sgood_all : net.SGood T η η₀ (net.K T) :=
  sgood_of_cols hreg hwf hη hΛ hΛ₀ _ le_rfl (sgvars_close hreg hwf hη hΛ hΛ₀)

end Ind

/-! ### Limits along the learning rates η n → η₀ -/

section Limits

variable (hreg : net.EntryReg) (hwf : net.WF) (hη : Tendsto η atTop (𝓝 η₀)) (hΛ : ∀ n, |η n| ≤ Λ) (hΛ₀ : |η₀| ≤ Λ)
include hreg hwf hη hΛ hΛ₀

/-- **The executed moments at learning rates η n converge in probability to the limit moments at η₀.** -/
theorem mE_seq {j : ℕ} (hj : j < net.K T) :
    ToConst (M := net.nMat T) (fun n Ws => (net.scaleLr (η n)).mE T j n Ws)
      ((net.scaleLr η₀).mStar T ((net.scaleLr η₀).Ostar T) j) :=
  ToConst.of_toZero (toConst_const _) ((sgood_all hreg hwf hη hΛ hΛ₀).mom j hj)

/-- Pseudo-Lipschitz averages of a supplied entry-form program along convergent rate multipliers. -/
theorem entry_avg_seq {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ)
    (hsel : ∀ d, (sel d).1.Reg net.Bdd ∧ (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun d =>
        (net.scaleLr (η n)).reR ((net.scaleLr (η n)).aA T Ws i) ((net.scaleLr (η n)).aZ T Ws i)
          (sel d).2 (sel d).1) / n)
      (∫ ξ, f (fun d => (net.scaleLr η₀).reR
        ((net.scaleLr η₀).uStar T (net.Of0 T η₀) ξ) ((net.scaleLr η₀).zStar T (net.Of0 T η₀) ξ)
          (sel d).2 (sel d).1) ∂(stdPi (net.K T))) := by
  let q (j : Fin D) : RowFn := fun u z =>
    (net.scaleLr (net.rdLr T Λ z)).reR u z (sel j).2 (sel j).1
  have hG := sgood_all (T := T) hreg hwf hη hΛ hΛ₀
  have he (c : ℝ) (hc : |c| ≤ Λ) (u z : ℕ → ℝ) (j : Fin D) :
      q j u (net.putLr T c z) = (net.scaleLr c).reR u z (sel j).2 (sel j).1 := by
    unfold q
    rw [rdLr_putLr hc]
    exact reR_putLr' u z (hsel j).2 (sel j).1
  have h := (rowsLLN_frz (T := T) (η₀ := η₀) hreg).avg_transfer (q := q)
    (fun j => genPL_sreR hreg genPL_rdLr _ (hsel j).1)
    (fun j => SC_sreR_all hreg hwf hη hΛ hΛ₀ hG le_rfl (fun b => slot_lt_K (hsel j).2 b)
      (fun v => vslot_lt_K T v) (hsel j).1) hf
  simp only [seqA, he _ (hΛ _), he _ hΛ₀] at h
  exact h

end Limits

end Entry

section Own

variable {net}

variable {T : ℕ} {Λ : ℝ} {η : ℕ → ℝ} {η₀ : ℝ}

omit [Fintype Mat] in
lemma vdirQ_putLr' {c : ℝ} (u z : ℕ → ℝ) {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) :
    net.vdirQ vs rs t c u (net.putLr T c z) = net.vdirQ vs rs t c u z := by
  unfold vdirQ
  refine sum_congr rfl fun d _ => ?_
  have hh : (fun r : Fin (t + 1) => (net.scaleLr c).vOuterR u (net.putLr T c z) (vs d) r) =
      fun r : Fin (t + 1) => (net.scaleLr c).vOuterR u z (vs d) r := funext fun r => by
    have := r.isLt
    simp only [vOuterR_scaleLr, reR_putLr' u z (by omega : (r : ℕ) ≤ T)]
  rw [hh, reR_putLr' u z ht]

omit [Fintype Mat] in
/-- The own update of vector parameters of the scaled net is η times its direction. -/
lemma vownQ_scaleLr {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) (u z : ℕ → ℝ) :
    (net.scaleLr η).vownQ vs rs t u z = η * net.vdirQ vs rs t η u z := by
  unfold vownQ vdirQ
  rw [mul_sum]
  refine sum_congr rfl fun d _ => ?_
  simp only [vparR_scaleLr, vAcc_adam, vCarry_adam, accUpd_succ]
  ring

variable (hreg : net.Reg) (hwf : net.WF) (hη : Tendsto η atTop (𝓝 η₀))
  (hΛ : ∀ n, |η n| ≤ Λ) (hΛ₀ : |η₀| ≤ Λ)
include hreg hwf hη hΛ hΛ₀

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
  have hG := sgood_all (T := T) hreg.entry hwf hη hΛ hΛ₀
  have he := hreg.ins a
  have hR := hwf a
  rw [ha] at he hR
  have hK : net.slot a (t + 1) < net.K T := slot_lt_K ht a
  have hr : ∀ c, |c| ≤ Λ → ∀ u z : ℕ → ℝ, (net.scaleLr (net.rdLr T Λ (net.putLr T c z))).oRow k false e (t + 1) u
      (net.putLr T c z) = (net.scaleLr c).oRow k false e (t + 1) u z :=
    fun c hc u z => oRow_putLr hc u z hwf ht k false hR
  have hr₀ : ∀ u z : ℕ → ℝ, (net.scaleLr η₀).oRow k false e (t + 1) u (net.putLr T η₀ z) =
      (net.scaleLr η₀).oRow k false e (t + 1) u z := fun u z =>
    oRow_congr (scaleLr_wf hwf η₀) k false hR (fun _ _ => rfl) fun i hi => putLr_lt (hi.trans hK)
  have hClose := (rowsLLN_frz (T := T) (η₀ := η₀) hreg.entry).outer_close_vec
    (R := fun (d : Fin ((t + 1) * net.oP k + (t + 1) * net.oP k + 1)) u z =>
      (net.scaleLr (net.rdLr T Λ z)).oRow k false e (t + 1) u z d)
    (fun d => genPL_soRow hreg.entry genPL_rdLr k false he (t + 1) d)
    (fun d => SC_soRow hreg.entry hwf hη hΛ hΛ₀ hG hK.le le_rfl k false he hR d) (oQL_regular hreg k t).1
    (oQL_regular hreg k t).2
  obtain ⟨L, hL⟩ := pl_coord_sq
  have h := (rowsLLN_frz (T := T) (η₀ := η₀) hreg.entry).avg_transfer_of_close (D := 1)
    (q := fun _ u z => net.mlr k * (net.scaleLr η₀).ownLim T k e t ((net.scaleLr η₀).oRow k false e (t + 1) u z))
    (fun _ => genPL_mul (genPL_const _) (genPL_ownLim (scaleLr_reg hreg η₀) k he t))
    (X := fun n Ws i _ => net.mlr k * ((∑ j, net.oQL k t
      ((net.scaleLr (η n)).oRow k false e (t + 1) ((net.scaleLr (η n)).aA T Ws i) ((net.scaleLr (η n)).aZ T Ws i))
      ((net.scaleLr (η n)).oRow k false e (t + 1) ((net.scaleLr (η n)).aA T Ws j)
        ((net.scaleLr (η n)).aZ T Ws j))) / n))
    (fun _ => close_of_eq ?_ ?_ (close_const_mul hClose (net.mlr k))) hL
  · simpa only [hr₀] using h
  · funext n Ws i
    simp only [hr _ (hΛ n)]
  · funext n Ws i
    simp only [hr _ hΛ₀, hr₀]
    rfl

/-- **The own-update direction of vector parameters at learning rates η n converges** (degree-1 pseudo-Lipschitz
    averages): the vector parameters vs d at Adam step t + 1 ≤ T, read at the regular rows rs d. -/
theorem vdir_seq {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) {f : (Fin 1 → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun _ =>
        net.vdirQ vs rs t (η n) ((net.scaleLr (η n)).aA T Ws i) ((net.scaleLr (η n)).aZ T Ws i)) / n)
      (∫ ξ, f (fun _ => net.vdirQ vs rs t η₀ ((net.scaleLr η₀).uStar T ((net.scaleLr η₀).Ostar T) ξ)
        ((net.scaleLr η₀).zStar T ((net.scaleLr η₀).Ostar T) ξ)) ∂(stdPi ((net.scaleLr η₀).K T))) := by
  have hG := sgood_all (T := T) hreg.entry hwf hη hΛ hΛ₀
  have hre : ∀ r ≤ t + 1, ∀ {e : RE Tag Vec}, e.Reg net.Bdd →
      net.SC T η η₀ fun u z => (net.scaleLr (net.rdLr T Λ z)).reR u z r e := fun r hr _ he =>
    SC_sreR_all hreg.entry hwf hη hΛ hΛ₀ hG le_rfl (fun b => slot_lt_K (hr.trans ht) b) (fun v => vslot_lt_K T v) he
  have hbr : ∀ c, |c| ≤ Λ → ∀ u z, net.vdirQ vs rs t (net.rdLr T Λ (net.putLr T c z)) u (net.putLr T c z) =
      net.vdirQ vs rs t c u z := fun c hc u z => by
    rw [rdLr_putLr hc, vdirQ_putLr' u z ht]
  have h := (rowsLLN_frz (T := T) (η₀ := η₀) hreg.entry).avg_transfer
    (q := fun _ u z => net.vdirQ vs rs t (net.rdLr T Λ z) u z) (fun _ => genPL_svdirQ hreg genPL_rdLr vs hrs t)
    (fun _ => close_svdirQ hreg (rowsLLN_frz hreg.entry) genPL_rdLr vs hrs t
      (fun r hr d p => ⟨hre r (by omega) (hreg.vgrad _ p).1, hre r (by omega) (hreg.vgrad _ p).2⟩)
      fun d => hre (t + 1) le_rfl (hrs d)) hf
  simpa only [hbr _ (hΛ _), hbr _ hΛ₀] using h

end Own

end Net

end TensorEngine.Programs.AdamNet
