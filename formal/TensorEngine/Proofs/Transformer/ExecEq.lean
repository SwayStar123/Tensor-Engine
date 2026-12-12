/- The executed transformer of `Net.lean` is the generated AdamNet network `(tfF c).net` run by `Net.run`: from the
   program's arrays (`readOff`) its weights after t steps are the IR's state (`agree_runW`). Training is the IR run
   (`netState`). At the run's weights every forward field of the executed network, its outputs, scores, attention
   weights and stream ms are the IR's row expressions and moments (proved, `ExecFwd`); the backward fields (`Fld.adj`)
   are the generated adjoint rows (`transformer_adam_executed`); the own updates are the IR's parameter changes
   (`transformer_own_executed`). -/
import TensorEngine.Proofs.AdamNet.Exec
import TensorEngine.Proofs.Transformer.ExecFwd

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet Ops

variable {c : Cfg} {n : ℕ}

local notation "φ" => FNet.fw (tfF c)

/-- The row expression of each network field. -/
def fldRE : Fld c.L c.H c.S c.O → RE (tfF c).GTag (Vec c.L c.d c.O)
  | .x l p => .row (φ (.x l p))
  | .a l p => .row (φ (.a l p))
  | .q l h p => .row (φ (.q l h p))
  | .k l h p => .row (φ (.k l h p))
  | .v l h p => .row (φ (.v l h p))
  | .A l h p => .row (φ (.A l h p))
  | .y l p => .row (φ (.y l p))
  | .b l p => .row (φ (.b l p))
  | .hid l p => .row (φ (.hid l p))
  | .z p => .row (φ (.z p))
  | .gainA l => .vpar (.gA l)
  | .gainM l => .vpar (.gM l)
  | .gainF => .vpar .gF
  | .readout o => .vpar (.rd o)
  | .adj a => .row (.inl (.ad a))

section Fields

variable {W : Mat c.L c.H → Fin n → Fin n → ℝ} {w : Vec c.L c.d c.O → Fin n → ℝ} {V : Weights c n}

local notation "ℛ" => Net.reW (FNet.net (tfF c)) W w

/-- Every field of the network is its row expression. -/
lemma fld_eq (hV : Agree V W w) (hF : Fwd W w V) (F : Fld c.L c.H c.S c.O) (i : Fin n) :
    V.fld F i = ℛ (fldRE F) i := by
  cases F with
  | x l p => exact (hF.x l p i).symm
  | a l p => exact ((hF.block l).a p i).symm
  | q l h p => exact ((hF.block l).q h p i).symm
  | k l h p => exact ((hF.block l).k h p i).symm
  | v l h p => exact ((hF.block l).v h p i).symm
  | A l h p => exact ((hF.block l).A h p i).symm
  | y l p => exact ((hF.block l).y p i).symm
  | b l p => exact ((hF.block l).b p i).symm
  | hid l p => exact ((hF.block l).hid p i).symm
  | z p => exact (hF.z p i).symm
  | gainA l => exact congrFun (hV.gA l) i
  | gainM l => exact congrFun (hV.gM l) i
  | gainF => exact congrFun hV.gF i
  | readout o => exact congrFun (hV.R o) i
  | adj a => exact (congrArg₂ (fun W w => (tfF c).net.reW W w (.row (.inl (.ad a))) i) hV.W hV.vec)

/-- The input row expression of matrix m at position p (`Weights.matIn`). -/
def matInRE : Mat c.L c.H → Fin c.S → RE (tfF c).GTag (Vec c.L c.d c.O)
  | .q l _, p => .row (φ (.a l p))
  | .k l _, p => .row (φ (.a l p))
  | .v l _, p => .row (φ (.a l p))
  | .o l h, p => .row (φ (.A l h p))
  | .up l, p => .row (φ (.b l p))
  | .down l, p => .lip c.act (.row (φ (.hid l p)))

lemma matIn_eq (hF : Fwd W w V) (m : Mat c.L c.H) (p : Fin c.S) (j : Fin n) :
    V.matIn m p j = ℛ (matInRE m p) j := by
  cases m with
  | q l h => exact ((hF.block l).a p j).symm
  | k l h => exact ((hF.block l).a p j).symm
  | v l h => exact ((hF.block l).a p j).symm
  | o l h => exact ((hF.block l).A h p j).symm
  | up l => exact ((hF.block l).b p j).symm
  | down l =>
    show c.act ((V.fwd l).hid p j) = c.act (ℛ (.row (φ (.hid l p))) j)
    rw [(hF.block l).hid]

variable {W₀ : Mat c.L c.H → Fin n → Fin n → ℝ} {w₀ : Vec c.L c.d c.O → Fin n → ℝ} {V₀ : Weights c n}

/-- The own updates of the network are the IR's parameter change applied to the IR's input row expression. -/
theorem own_ir (hV₀ : Agree V₀ W₀ w₀) (hV : Agree V W w) (hF : Fwd W w V) :
    (∀ p (i : Fin n), V₀.own V .embed p i = ∑ a, (w (.emb a) i - w₀ (.emb a) i) * c.x p a) ∧
    (∀ m p (i : Fin n), V₀.own V (.mat m) p i =
      (∑ j, (W m i j - W₀ m i j) * ℛ (matInRE m p) j) * (1 / Real.sqrt n)) ∧
    (∀ l p (i : Fin n), V₀.own V (.gainA l) p i = (w (.gA l) i - w₀ (.gA l) i) *
      ℛ (nrm c.εN (φ (.msx l.castSucc p)) (.row (φ (.x l.castSucc p)))) i) ∧
    (∀ l p (i : Fin n), V₀.own V (.gainM l) p i = (w (.gM l) i - w₀ (.gM l) i) *
      ℛ (nrm c.εN (φ (.msy l p)) (.row (φ (.y l p)))) i) ∧
    (∀ p (i : Fin n), V₀.own V .gainF p i = (w .gF i - w₀ .gF i) *
      ℛ (nrm c.εN (φ (.msx (Fin.last c.L) p)) (.row (φ (.x (Fin.last c.L) p)))) i) ∧
    ∀ p (o : Fin c.O), V₀.own V .readout p o =
      (∑ i, (w (.rd o) i - w₀ (.rd o) i) * ℛ (.row (φ (.z p))) i) * (1 / (n : ℝ)) := by
  refine ⟨fun p i => ?_, fun m p i => ?_, fun l p i => ?_, fun l p i => ?_, fun p i => ?_, fun p o => ?_⟩
  · show linear 1 (V.E - V₀.E) (c.x p) i = _
    simp only [linear_apply, Pi.sub_apply, hV.E, hV₀.E, mul_one]
  · show linear (1 / Real.sqrt n) (V.W m - V₀.W m) (V.matIn m p) i = _
    simp only [linear_apply, Pi.sub_apply, hV.W, hV₀.W, matIn_eq hF]
  · show rmsnormGain c.εN (V.gA l - V₀.gA l) (V.x l.castSucc p) i = _
    rw [rmsnormGain_apply, nrm_eq W w (hF.x _ p) (hF.msx _ p) i, rmsnorm_apply, Pi.sub_apply, hV.gA, hV₀.gA]
    ring
  · show rmsnormGain c.εN (V.gM l - V₀.gM l) ((V.fwd l).y p) i = _
    rw [rmsnormGain_apply, nrm_eq W w ((hF.block l).y p) ((hF.block l).msy p) i, rmsnorm_apply, Pi.sub_apply,
      hV.gM, hV₀.gM]
    ring
  · show rmsnormGain c.εN (V.gF - V₀.gF) (V.x (Fin.last c.L) p) i = _
    rw [rmsnormGain_apply, nrm_eq W w (hF.x _ p) (hF.msx _ p) i, rmsnorm_apply, Pi.sub_apply, hV.gF, hV₀.gF]
    ring
  · show linear (1 / (n : ℝ)) (V.R - V₀.R) (V.z p) o = _
    simp only [linear_apply, Pi.sub_apply, hV.R, hV₀.R, hF.z]

end Fields

/-- The network's entries read from the program's array: embedding columns and readout rows are the IR's Gaussian
    columns, the matrices are blocks. -/
def readOff (c : Cfg) (T n : ℕ) (Ws : Idx ((tfF c).net.nMat T) n → ℝ) : Ent c n → ℝ
  | .inl (i, a) => (tfF c).net.g0 T Ws (.emb a) i
  | .inr (.inl (m, i, j)) => (tfF c).net.W0 T Ws m i j
  | .inr (.inr (o, i)) => (tfF c).net.g0 T Ws (.rd o) i

/-- The network after t steps from the entries read from the program's arrays. -/
def runW (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx ((tfF c).net.nMat T) n → ℝ) (t : ℕ) : Weights c n :=
  netW (readOff c T n Ws) t

/-- The network's Adam run from the entries read from the program's arrays is the IR's executed run. -/
lemma netState_readOff (T : ℕ) (Ws : Idx ((tfF c).net.nMat T) n → ℝ) :
    ∀ t, netState (readOff c T n Ws) t = (tfF c).net.exRun T Ws t
  | 0 => congrArg₂ AdamNet.State.mk (funext fun _ => rfl) (funext fun v => by cases v <;> rfl)
  | t + 1 => by
      show (tfF c).net.step t (netState _ t) = (tfF c).net.step t ((tfF c).net.exRun T Ws t)
      rw [netState_readOff T Ws t]

/-- A row expression of the IR's executed run at step t. -/
def exRow (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx ((tfF c).net.nMat T) n → ℝ) (t : ℕ)
    (e : RE (tfF c).GTag (Vec c.L c.d c.O)) : Fin n → ℝ :=
  (tfF c).net.reW ((tfF c).net.exRun T Ws t).W ((tfF c).net.exRun T Ws t).w e

/-- A moment of the IR's executed run at step t. -/
def exMom (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx ((tfF c).net.nMat T) n → ℝ) (t : ℕ) (a : FTag c.L c.H c.S c.O) : ℝ :=
  (tfF c).net.momW ((tfF c).net.exRun T Ws t).W ((tfF c).net.exRun T Ws t).w ((tfF c).fw a)

/-- The agreement of the network after t steps with the IR's executed run. -/
lemma agree_runW (c : Cfg) (T t : ℕ) {n : ℕ} (Ws : Idx ((tfF c).net.nMat T) n → ℝ) :
    Agree (runW c T Ws t) ((tfF c).net.exRun T Ws t).W ((tfF c).net.exRun T Ws t).w := by
  rw [runW, netW, netState_readOff]
  exact agree_ofIR _ _

/-- **Executed network and IR run.** Training is the IR run (`Net.exRun`, from the entries read from the arrays).
    At the run's weights after t steps (`runW`), every forward field of the executed network, its outputs, scores,
    attention weights and stream ms are the IR's row expressions and moments (proved, `ExecFwd`); the backward fields
    are by definition the IR's backward rows (`fldRE`). -/
theorem transformer_adam_executed (c : Cfg) {T : ℕ} (t : ℕ) {n : ℕ} (Ws : Idx ((tfF c).net.nMat T) n → ℝ) :
    (∀ F i, (runW c T Ws t).fld F i = exRow c T Ws t (fldRE F) i) ∧
    (∀ p o, (runW c T Ws t).f p o = exMom c T Ws t (.f p o)) ∧
    (∀ l h p q, ((runW c T Ws t).fwd l).sc h p q = exMom c T Ws t (.s l h p q)) ∧
    (∀ l h p q, ((runW c T Ws t).fwd l).P h p q =
      causalSoftmaxRow p (fun j => exMom c T Ws t (.s l h p j)) q) ∧
    ∀ l p, Stab.ms ((runW c T Ws t).x l p) = exMom c T Ws t (.msx l p) := by
  have hV := agree_runW c T t Ws
  have hF := fwd hV
  refine ⟨fun F i => ?_, fun p o => (hF.f p o).symm, fun l h p q => ((hF.block l).s h p q).symm,
    fun l h p q => ?_, fun l p => ?_⟩
  · exact fld_eq hV hF F i
  · rw [Weights.fwd_P]
    show causalSoftmaxRow p ((runW c T Ws t).fwd l |>.sc h p) q = _
    simp only [exMom, (hF.block l).s]
  · rw [exMom, hF.msx l p, meanSquare_eq]
    rfl

/-- The own updates of the network at step t + 1 (`Weights.own` from the weights after t to those after t + 1) are
    the IR's parameter change between the steps t and t + 1 applied to the IR's row expression of the group's input
    at step t + 1 (the embedding to the input x_p, a matrix to `matInRE`, a gain to rmsnorm(in), the readout to z_p). -/
theorem transformer_own_executed (c : Cfg) {T : ℕ} (t : ℕ) {n : ℕ} (Ws : Idx ((tfF c).net.nMat T) n → ℝ) :
    let S := (tfF c).net.exRun T Ws t
    let S' := (tfF c).net.exRun T Ws (t + 1)
    (∀ p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) .embed p i =
      ∑ a, (S'.w (.emb a) i - S.w (.emb a) i) * c.x p a) ∧
    (∀ m p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) (.mat m) p i =
      (∑ j, (S'.W m i j - S.W m i j) * exRow c T Ws (t + 1) (matInRE m p) j) * (1 / Real.sqrt n)) ∧
    (∀ l p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) (.gainA l) p i =
      (S'.w (.gA l) i - S.w (.gA l) i) *
        exRow c T Ws (t + 1) (nrm c.εN ((tfF c).fw (.msx l.castSucc p)) (.row ((tfF c).fw (.x l.castSucc p)))) i) ∧
    (∀ l p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) (.gainM l) p i =
      (S'.w (.gM l) i - S.w (.gM l) i) * exRow c T Ws (t + 1) (nrm c.εN ((tfF c).fw (.msy l p)) (.row ((tfF c).fw (.y l
        p)))) i) ∧
    (∀ p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) .gainF p i =
      (S'.w .gF i - S.w .gF i) *
        exRow c T Ws (t + 1) (nrm c.εN ((tfF c).fw (.msx (Fin.last c.L) p)) (.row ((tfF c).fw (.x (Fin.last c.L) p))))
          i) ∧
    ∀ p (o : Fin c.O), (runW c T Ws t).own (runW c T Ws (t + 1)) .readout p o =
      (∑ i, (S'.w (.rd o) i - S.w (.rd o) i) * exRow c T Ws (t + 1) (.row ((tfF c).fw (.z p))) i) * (1 / (n : ℝ)) :=
  own_ir (agree_runW c T t Ws) (agree_runW c T (t + 1) Ws) (fwd (agree_runW c T (t + 1) Ws))

end TensorEngine.Programs.Transformer
