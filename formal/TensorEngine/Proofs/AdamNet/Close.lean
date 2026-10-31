/- Closeness of the executed and the frozen ideal AdamNet programs: the setting (an instance of `GenX.rows_close`,
   as `AttentionAdam.Close`).

   The frozen ideal program (`idX`: its inputs read the limit moments m* in place of its own) is moment-free, so the
   master theorem holds for it with no rank hypothesis (`ideal_rows_lln`), with the limit rows `uStar`, `zStar` of the
   consistent Lipschitz family `Ostar`. `CQ q`: the row functional q is close on the executed and the ideal rows.
   An executed moment event is the average of its summand (`mE`, `aZ_mom`), the ideal one the limit moment m*
   (`idealZ_mom`); the limit moment is the summand's expectation over the limit rows (`mStar_int`). -/
import TensorEngine.Proofs.AdamNet.Consistent
import TensorEngine.Proofs.AdamNet.ExecEq
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.Programs.Degenerate.FrozenClose

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] (net : Net Tag Mat Vec)

omit [Fintype Tag] [Fintype Vec] in
/-- A row expression reads only tags in P when every tag is in P. -/
lemma RE.reads_of_all {P : Tag → Prop} (h : ∀ b, P b) : ∀ e : RE Tag Vec, e.Reads P
  | .row a => h a
  | .vpar _ => trivial
  | .cst _ => trivial
  | .sum es => fun i => RE.reads_of_all h (es i)
  | .scl _ ms e => ⟨fun j => h (ms j), RE.reads_of_all h e⟩
  | .lip _ e => RE.reads_of_all h e
  | .bmul _ e e' => ⟨RE.reads_of_all h e, RE.reads_of_all h e'⟩
  | .vmul _ e => RE.reads_of_all h e

namespace Net

/-! ### The frozen ideal program -/

section Prog

variable (T : ℕ) (Of : net.OuterFns) {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ)

/-- The frozen inputs: the moments replaced by their limits m*. -/
abbrev idPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T)

/-- The ideal program's input map. -/
abbrev idX : InMap := xM (fun _ => 1) (net.idPhi T Of) (net.idealPsi Of)

/-- Its G-vars, rows and events (the events read m*). -/
abbrev idG : Fin n → Fin (net.K T) → ℝ := GenX.gvarsT (net.pMat T) net.pTr (net.idX T Of) n (net.K T) Ws
abbrev idA (i : Fin n) : ℕ → ℝ := eg (net.idG T Of Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := net.idealZ Of (net.idA T Of Ws i) (net.mStar T Of)

variable {net T Of}

lemma xin_ideal (hwf : net.WF) {k : ℕ} (hk : k < net.K T) (j : Fin n) :
    GenX.xin (net.idX T Of) (GenX.gvarsT (net.pMat T) net.pTr (net.idX T Of) n k Ws) k j =
      net.phiR (net.idA T Of Ws j) (net.idZ T Of Ws j) k :=
  (xin_frozen_rowPhi (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of) (fun k u z => net.phiR u z k)
    (net.idealZ Of) hk (fun _ _ => rfl)
    (fun _ _ _ _ hu hm => phiR_congr hwf hu fun e he => idealZ_congr e (fun i hi => hu i (hi.trans he))
      fun i hi => hm i (by omega)) Ws j).trans (one_mul _)

omit [Fintype Mat] in
/-- The ideal event of a moment instruction is its stored moment. -/
lemma idealZ_mom {a : Tag} {e e' : RE Tag Vec} (h : net.ins a = .mom e e') (t : ℕ) (u m : ℕ → ℝ) :
    net.idealZ Of u m (net.slot a t) = m (net.slot a t) := by
  rw [idealZ_eq]
  unfold evIdeal
  simp only [lab_slot, h]

omit [Fintype Mat] in
/-- The ideal event of a row instruction is 0. -/
lemma idealZ_row {a : Tag} {e : RE Tag Vec} (h : net.ins a = .row e) (t : ℕ) (u m : ℕ → ℝ) :
    net.idealZ Of u m (net.slot a t) = 0 := by
  rw [idealZ_eq]
  unfold evIdeal
  simp only [lab_slot, h]

omit [Fintype Mat] in
lemma idealZ_none {j : ℕ} (h : net.lab j = none) (u m : ℕ → ℝ) : net.idealZ Of u m j = 0 := by
  rw [idealZ_eq]
  unfold evIdeal
  simp only [h]

/-- The executed event of a row instruction is 0. -/
lemma aZ_row (hwf : net.WF) {a : Tag} {e : RE Tag Vec} (h : net.ins a = .row e) (t : ℕ) (i : Fin n) :
    net.aZ T Ws i (net.slot a t) = 0 := by
  show net.execZ _ _ i = _
  rw [execZ_eq hwf]
  simp only [evExec, lab_slot, h, Pi.zero_apply]

lemma aZ_none (hwf : net.WF) {j : ℕ} (h : net.lab j = none) (i : Fin n) : net.aZ T Ws i j = 0 := by
  show net.execZ _ _ i = _
  rw [execZ_eq hwf]
  simp only [evExec, h, Pi.zero_apply]

end Prog

/-! ### The limit moments and the LLN for ideal rows -/

section LLN

variable (hreg : net.Reg) (hwf : net.WF) (T : ℕ) {Of : net.OuterFns} (hO : net.OuterPL Of)
include hreg hwf hO

/-- **The stored limit moment of a slot is its summand's expectation over the limit rows.** -/
lemma mStar_int {j : ℕ} (hj : j < net.K T) :
    net.mStar T Of j = ∫ ξ, net.psiR (net.uStar T Of ξ) (net.zStar T Of ξ) j ∂(stdPi (net.K T)) := by
  have hφ := jointPL_idealPhi hreg hO
  set θ := GenX.thetaStarG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) j
  set R : (Fin j → ℝ) → ℕ → ℝ := fun ζ => eg (GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) j θ ζ)
  have hR : ∀ b, Plx fun ζ => R ζ b := fun b => by
    dsimp only [R, eg]
    by_cases hb : b < j
    · simp only [hb, ↓reduceDIte]
      obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) hφ θ
        (Programs.pseudoLipschitz_coord ⟨b, hb⟩))
      exact LocPL.of_pl hpl
    · simp only [hb, ↓reduceDIte]
      exact plx_const 0
  have hm : ∀ b < j, eg (fun b' : Fin j => GenX.pg θ 4 b' b') b = net.mStar T Of b := fun b hb => by
    rw [AdamMlp.eg_fin (fun x => GenX.pg θ 4 x x) hb]
    exact (GenX.pg_thetaStarGM_stage (net.pMat T) net.pTr _ _ _ hj.le 4 hb hb).symm
  have h1 : net.mStar T Of j = ∫ ζ, net.psiR (R ζ) (net.idealZ Of (R ζ) (net.mStar T Of)) j ∂(stdPi j) := by
    rw [show net.mStar T Of j = GenX.momStar (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of)
      (net.K T) j from GenX.pg_star4_eq _ _ _ _ _ hj, GenX.momStar]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_)
    show net.psiR (R ζ) (net.idealZ Of (R ζ) (eg fun b : Fin j => GenX.pg θ 4 b b)) j = _
    exact psiR_congr hwf (fun _ _ => rfl) fun e he => idealZ_congr e (fun _ _ => rfl) fun i hi => hm i (by omega)
  have hF : Continuous fun ζ => net.psiR (R ζ) (net.idealZ Of (R ζ) (net.mStar T Of)) j := by
    obtain ⟨_, _, hpl⟩ := (net.genPL_psiR hreg j j R _ hR
      (plx_idealZ hreg hO (U := R) (M := fun _ => net.mStar T Of) hR fun _ => plx_const _)).pl
    exact hpl.continuous
  rw [h1, ← integral_restr hj.le hF]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  have hrow : ∀ i < j, R (restrRow hj.le ξ) i = net.uStar T Of ξ i := fun i hi => by
    simp only [R, uStar, eg, hi, (hi.trans hj), ↓reduceDIte]
    exact (zG_stage (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) hj.le ξ ⟨i, hi⟩).symm
  exact psiR_congr hwf hrow fun e he => idealZ_congr e (fun i hi => hrow i (hi.trans he)) fun _ _ => rfl

omit hwf in
/-- **LLN for vectors of ideal row quantities**: for row functionals q_x that are pseudo-Lipschitz through the events
    and pseudo-Lipschitz f, (1/n) Σ_i f(q(row i)) → E f(q(limit row)). No rank hypothesis: the frozen program is
    moment-free. -/
theorem ideal_rows_lln {D : ℕ} (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ x, GenPL (q x))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f (fun x => q x (net.idA T Of Ws i) (net.idZ T Of Ws i))) / n)
      (∫ ξ, f (fun x => q x (net.uStar T Of ξ) (net.zStar T Of ξ)) ∂(stdPi (net.K T))) :=
  GenX.frozen_rows_lln (net.pMat T) net.pTr (fun _ => 1) (jointPL_idealPhi hreg hO) (jointPL_idealPsi hreg hO)
    (fun u => net.idealZ Of u (net.mStar T Of)) (fun _ hU => plx_idealZ hreg hO hU fun _ => plx_const _) q hq f hf

end LLN

/-! ### Closeness of row functionals -/

section Close

variable (T : ℕ) (Of : net.OuterFns)

/-- The executed and the ideal values of q are close in mean square. -/
abbrev CQ (q : RowFn) : Prop :=
  RowClose (fun _ Ws => net.aA T Ws) (fun _ Ws => net.aZ T Ws) (fun _ Ws => net.idA T Of Ws)
    (fun _ Ws => net.idZ T Of Ws) q

/-- The executed moment of slot j (the average of its summand), and the ideal moment (the limit moment m*). -/
def mE (j : ℕ) : RV (net.nMat T) := fun n Ws => (∑ l, net.psiR (net.aA T Ws l) (net.aZ T Ws l) j) / n

def avgI (j : ℕ) : RV (net.nMat T) :=
  fun n Ws => (∑ l, net.psiR (net.idA T Of Ws l) (net.idZ T Of Ws l) j) / n

def mI (j : ℕ) : RV (net.nMat T) := fun _ _ => net.mStar T Of j

/-- The columns and the events below B are close, and so are the moments below B. -/
structure Good (B : ℕ) : Prop where
  col : ∀ b < B, net.CQ T Of fun u _ => u b
  ev : ∀ e < B, net.CQ T Of fun _ z => z e
  mom : ∀ j < B, ToZero fun n Ws => net.mE T j n Ws - net.mI T Of j n Ws

variable {net T Of}

lemma Good.mono {B B' : ℕ} (h : net.Good T Of B) (hB : B' ≤ B) : net.Good T Of B' :=
  ⟨fun b hb => h.col b (by omega), fun e he => h.ev e (by omega), fun j hj => h.mom j (by omega)⟩

/-- The ideal moment converges to m*: it is m*. -/
lemma toConst_mI (j : ℕ) : ToConst (net.mI T Of j) (net.mStar T Of j) := by
  simpa [ToConst, mI] using toZero_zero

/-- The ideal rows obey the LLN for row functionals. -/
lemma rowsLLN (hreg : net.Reg) (hO : net.OuterPL Of) :
    RowsLLN GenPL (fun _ Ws => net.idA T Of Ws) (fun _ Ws => net.idZ T Of Ws) (net.uStar T Of) (net.zStar T Of) :=
  ⟨fun q hq _ _ _ hf => net.ideal_rows_lln hreg T hO q (fun x => hq x) _ hf,
    genPL_pb (plx_uStar hreg T hO) (plx_zStar hreg T hO)⟩

/-- The average of a moment's summand over the ideal rows converges to the limit moment. -/
lemma toConst_avgI (hreg : net.Reg) (hwf : net.WF) (hO : net.OuterPL Of) {j : ℕ} (hj : j < net.K T) :
    ToConst (net.avgI T Of j) (net.mStar T Of j) := by
  rw [net.mStar_int hreg hwf T hO hj]
  exact (rowsLLN hreg hO).toConst_avg (genPL_psiR hreg j)

/-- The executed moment converges to the limit moment once the two factors of its summand are close: it is close to
    the average over the ideal rows, which converges to m*. -/
lemma mom_close (hreg : net.Reg) (hwf : net.WF) (hO : net.OuterPL Of) {j : ℕ} (hj : j < net.K T) {q q' : RowFn}
    (he : ∀ u z, net.psiR u z j = q u z * q' u z) (hq : net.CQ T Of q) (hq' : net.CQ T Of q') (hqPL : GenPL q)
    (hqPL' : GenPL q') : ToZero fun n Ws => net.mE T j n Ws - net.mI T Of j n Ws := by
  have h := (rowsLLN hreg hO).avg_mul_close hq hq' hqPL hqPL'
  have h1 : ToZero fun n Ws => net.mE T j n Ws - net.avgI T Of j n Ws :=
    toZero_of_le (fun n Ws => le_of_eq (by simp only [mE, avgI, he])) h
  refine toZero_of_le (fun n Ws => le_of_eq (congrArg _ ?_)) (toZero_add h1 (toConst_avgI hreg hwf hO hj))
  simp only [mI]
  ring

omit [Fintype Vec] [Fintype Mat] in
/-- The rank of every instruction is below some bound. -/
lemma exists_rank_bound : ∃ ρ, ∀ b, net.N.rk b < ρ :=
  ⟨Finset.univ.sup net.N.rk + 1, fun b => Nat.lt_succ_of_le (Finset.le_sup (f := net.N.rk) (Finset.mem_univ b))⟩

lemma Good.scl {B : ℕ} (h : net.Good T Of B) {j : ℕ} (hj : j < B) : SCl (net.mE T j) (net.mI T Of j) :=
  SCl.of_toConst (h.mom j hj) (toConst_mI j)

/-- The moment of a step-t instruction below B is a close scalar (0 for the instructions that are not moments). -/
lemma Good.scl_momR (hwf : net.WF) {B : ℕ} (h : net.Good T Of B) {b : Tag} {t : ℕ} (hb : net.slot b t < B) :
    ∃ α α' : RV (net.nMat T), SCl α α' ∧ (∀ n Ws i, net.momR (net.aZ T Ws i) t b = α n Ws) ∧
      ∀ n Ws i, net.momR (net.idZ T Of Ws i) t b = α' n Ws := by
  have h0 : (∀ z : ℕ → ℝ, net.momR z t b = 0) → ∃ α α' : RV (net.nMat T), SCl α α' ∧
      (∀ n Ws i, net.momR (net.aZ T Ws i) t b = α n Ws) ∧ ∀ n Ws i, net.momR (net.idZ T Of Ws i) t b = α' n Ws :=
    fun hz => ⟨fun _ _ => 0, fun _ _ => 0, SCl.const 0, fun _ _ _ => hz _, fun _ _ _ => hz _⟩
  rcases hi : net.ins b with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · exact h0 fun z => by simp only [momR, hi]
  · exact h0 fun z => by simp only [momR, hi]
  · exact h0 fun z => by simp only [momR, hi]
  · exact ⟨net.mE T (net.slot b t), net.mI T Of (net.slot b t), h.scl hb,
      fun n Ws i => by
        simp only [momR, hi]
        exact aZ_mom T Ws hwf hi i,
      fun n Ws i => by
        simp only [momR, hi]
        exact idealZ_mom hi t _ _⟩

lemma CQ_fbR {B : ℕ} (h : net.Good T Of B) {b : Tag} {t : ℕ} (hb : net.slot b t < B) :
    net.CQ T Of fun u z => net.fbR u z t b := by
  rcases hi : net.ins b with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · simp only [fbR, hi]
    exact rowClose_sub (h.col _ hb) (rowClose_const_mul (h.ev _ hb) _)
  · simp only [fbR, hi]
    exact rowClose_sub (h.col _ hb) (rowClose_const_mul (h.ev _ hb) _)
  · simp only [fbR, hi]
    exact rowClose_const 0
  · simp only [fbR, hi]
    exact rowClose_const 0

lemma CQ_initR {B : ℕ} (h : net.Good T Of B) {v : Vec} (hv : net.vslot v < B) :
    net.CQ T Of fun u _ => net.initR u v := by
  unfold initR
  rcases net.vinit v with _ | c
  · exact h.col _ hv
  · exact rowClose_const c

/-- The vector parameters at step t are close, given the slots of the steps below t and the inits. -/
lemma CQ_vparR (hreg : net.Reg) (hwf : net.WF) (hO : net.OuterPL Of) {B : ℕ} (h : net.Good T Of B) {t : ℕ}
    (ht : ∀ b r, r < t → net.slot b r < B) (hv : ∀ v, net.vslot v < B) (v : Vec) :
    net.CQ T Of fun u z => net.vparR u z v t := by
  induction t using Nat.strong_induction_on generalizing v with
  | _ t ih =>
  refine net.close_vparR hreg (rowsLLN hreg hO) v t (CQ_initR h (hv v)) fun r hr p => ?_
  obtain ⟨ρ, hρ⟩ := net.exists_rank_bound
  have hw : ∀ v', net.CQ T Of fun u z => net.vparR u z v' r :=
    fun v' => ih r hr (fun b r' hr' => ht b r' (hr'.trans hr)) v'
  exact ⟨net.close_reR hreg hwf (rowsLLN hreg hO) r (r := ρ) (fun b _ => CQ_fbR h (ht b r hr))
      (fun b _ => Good.scl_momR hwf h (ht b r hr)) hw (hreg.vgrad v p).1 (RE.reads_of_all hρ _),
    net.close_reR hreg hwf (rowsLLN hreg hO) r (r := ρ) (fun b _ => CQ_fbR h (ht b r hr))
      (fun b _ => Good.scl_momR hwf h (ht b r hr)) hw (hreg.vgrad v p).2 (RE.reads_of_all hρ _)⟩

/-- Every row expression of a step whose slots are below B is close. -/
lemma CQ_reR_all (hreg : net.Reg) (hwf : net.WF) (hO : net.OuterPL Of) {B : ℕ} (h : net.Good T Of B) {r : ℕ}
    (hr : ∀ b, net.slot b r < B) (hv : ∀ v, net.vslot v < B) {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    net.CQ T Of fun u z => net.reR u z r e := by
  obtain ⟨ρ, hρ⟩ := net.exists_rank_bound
  exact net.close_reR hreg hwf (rowsLLN hreg hO) r (r := ρ) (fun b _ => CQ_fbR h (hr b))
    (fun b _ => Good.scl_momR hwf h (hr b))
    (CQ_vparR hreg hwf hO h (fun b r' hr' => (slot_lt_slot_step hr' b b).trans (hr b)) hv) he (RE.reads_of_all hρ _)

/-- Every row expression of step t reading ranks below that of instruction a, with the slots below `slot a t` close,
    is close. -/
lemma CQ_reR_rank (hreg : net.Reg) (hwf : net.WF) (hO : net.OuterPL Of) {a : Tag} {t B : ℕ}
    (h : net.Good T Of B) (hB : net.slot a t ≤ B) {e : RE Tag Vec} (he : e.Reg net.Bdd)
    (hr : e.Reads fun b => net.N.rk b < net.N.rk a) : net.CQ T Of fun u z => net.reR u z t e :=
  net.close_reR hreg hwf (rowsLLN hreg hO) t (r := net.N.rk a)
    (fun _ hb => CQ_fbR h ((slot_lt_slot_rk hb t).trans_le hB))
    (fun _ hb => Good.scl_momR hwf h ((slot_lt_slot_rk hb t).trans_le hB))
    (CQ_vparR hreg hwf hO h (fun b _ hr => (slot_lt_slot_step hr a b).trans_le hB)
      (fun v => (vslot_lt_slot v a t).trans_le hB)) he hr

/-- The rows of every outer row of a use of instruction a at step t are close. -/
lemma CQ_oRow (hreg : net.Reg) (hwf : net.WF) (hO : net.OuterPL Of) {a : Tag} {t B : ℕ} (h : net.Good T Of B)
    (hB : net.slot a t ≤ B) (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.Reg net.Bdd)
    (hr : e.Reads fun b => net.N.rk b < net.N.rk a) (c : Fin (t * net.oP k + t * net.oP k + 1)) :
    net.CQ T Of fun u z => net.oRow k tr e t u z c := by
  have hfac : ∀ (left : Bool) (c : Fin (t * net.oP k)), net.CQ T Of fun u z => net.reR u z
      (finProdFinEquiv.symm c).1 (if left then (net.mgrad k).l (finProdFinEquiv.symm c).2
        else (net.mgrad k).r (finProdFinEquiv.symm c).2) := by
    intro left c
    refine CQ_reR_all hreg hwf hO h (fun b => (slot_lt_slot_step (finProdFinEquiv.symm c).1.isLt a b).trans_le hB)
      (fun v => (vslot_lt_slot v a t).trans_le hB) ?_
    cases left
    · exact (hreg.mgrad k _).2
    · exact (hreg.mgrad k _).1
  induction c using Fin.addCases with
  | left c =>
      induction c using Fin.addCases with
      | left c =>
          simp only [oRow, Fin.append_left]
          exact hfac _ c
      | right c =>
          simp only [oRow, Fin.append_left, Fin.append_right]
          exact hfac _ c
  | right c =>
      simp only [oRow, Fin.append_right]
      exact CQ_reR_rank hreg hwf hO h hB he hr

end Close

end Net

end TensorEngine.Programs.AdamNet
