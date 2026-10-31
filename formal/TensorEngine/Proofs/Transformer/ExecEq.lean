/- The executed transformer of `Net.lean`, started from the IR's arrays (`irW`), is the AdamNet network `tfNet c` run
   by `Net.exRun` (plan §4 T3). The network's Adam state is the IR's state (`State.toIR`, embedding columns and
   readout rows as vector parameters), one step maps to one step (`toIR_step`: equal gradients from `ExecFwd` /
   `ExecBwd`, the per-group rates are the gauge lemmas of `Spec.lean`), so every step t agrees (`run_toIR`) and every
   field, moment and own update of the network is the IR's row expression (`transformer_adam_executed`,
   `transformer_own_executed`), hence for t ≤ T the program's (`transformer_fields_program`). -/
import TensorEngine.Proofs.Transformer.ExecBwd
import TensorEngine.Proofs.Transformer.Statement
import TensorEngine.Proofs.AdamNet.ExecEq

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet Ops AttentionAdam

variable {c : Cfg} {n : ℕ}

/-- The network's weights read from the program's arrays: the embedding columns, the matrices and the readout rows
    are the IR's initial vector parameters and matrices, the gains are 1. -/
def irW (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) : Weights c n :=
  ⟨fun i a => (tfNet c).g0 T Ws (.emb a) i, (tfNet c).W0 T Ws, fun _ _ => 1, fun _ _ => 1, fun _ => 1,
    fun o i => (tfNet c).g0 T Ws (.rd o) i⟩

/-- The row expression of each network field. -/
def fldRE : Fld c.L c.H c.S c.O → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)
  | .x l p => .row (.x l p)
  | .a l p => .row (.a l p)
  | .q l h p => .row (.q l h p)
  | .k l h p => .row (.k l h p)
  | .v l h p => .row (.v l h p)
  | .A l h p => .row (.A l h p)
  | .y l p => .row (.y l p)
  | .b l p => .row (.b l p)
  | .hid l p => .row (.hid l p)
  | .z p => .row (.z p)
  | .gainA l => .vpar (.gA l)
  | .gainM l => .vpar (.gM l)
  | .gainF => .vpar .gF
  | .readout o => .vpar (.rd o)
  | .dx l p => .row (.dx l p)
  | .dy l p => .row (.dy l p)
  | .dA l h p => .row (.dA l h p)
  | .dv l h p => .row (.dv l h p)
  | .dq l h p => .row (.dq l h p)
  | .dk l h p => .row (.dk l h p)
  | .da l p => .row (.da l p)
  | .db l p => .row (.db l p)
  | .dh l p => .row (.dh l p)
  | .dz p => .row (.dz p)

/-- Column a of an Adam state (as an n × 1 state). -/
def colState {m k : ℕ} (M : MatrixState m k) (a : Fin k) : MatrixState m 1 :=
  ⟨fun i _ => M.weight i a, fun i _ => M.first i a, fun i _ => M.second i a⟩

/-- Row o of an Adam state (as an n × 1 state). -/
def rowState {m k : ℕ} (M : MatrixState m k) (o : Fin m) : MatrixState k 1 :=
  ⟨fun i _ => M.weight o i, fun i _ => M.first o i, fun i _ => M.second o i⟩

/-- The network's Adam state as the IR's: embedding columns and readout rows are the vector parameters. -/
def State.toIR (M : State c n) : AdamNet.State (Mat c.L c.H) (Vec c.L c.d c.O) n where
  mat := M.W
  vec := fun
    | .emb a => colState M.E a
    | .rd o => rowState M.R o
    | .gA l => M.gA l
    | .gM l => M.gM l
    | .gF => M.gF

lemma State.agree (M : State c n) : Agree M.weights M.toIR.W M.toIR.w :=
  ⟨fun _ _ => rfl, rfl, fun _ => rfl, fun _ => rfl, rfl, fun _ => rfl⟩

lemma matrixStep_cfg {c c' : AdamMlp.Cfg} (h₁ : c.β₁ = c'.β₁) (h₂ : c.β₂ = c'.β₂) (hε : c.ε = c'.ε) {m k : ℕ}
    (lr : ℝ) (s : ℕ) (g : Fin m → Fin k → ℝ) (M : MatrixState m k) :
    matrixStep c lr s g M = matrixStep c' lr s g M := by
  unfold matrixStep
  simp only [h₁, h₂, hε]

lemma matrixStep_col {m k : ℕ} (c : AdamMlp.Cfg) (lr : ℝ) (s : ℕ) (g : Fin m → Fin k → ℝ) (M : MatrixState m k)
    (a : Fin k) : colState (matrixStep c lr s g M) a = matrixStep c lr s (fun i _ => g i a) (colState M a) := rfl

lemma matrixStep_row {m k : ℕ} (c : AdamMlp.Cfg) (lr : ℝ) (s : ℕ) (g : Fin m → Fin k → ℝ) (M : MatrixState m k)
    (o : Fin m) : rowState (matrixStep c lr s g M) o = matrixStep c lr s (fun i _ => g o i) (rowState M o) := rfl

/-- The network's per-group Adam step is the IR's, given equal gradients: the rates are the Lean gauge. -/
lemma matrixStep_mat (k : Mat c.L c.H) (t : ℕ) (g : Fin n → Fin n → ℝ) (M : MatrixState n n) :
    matrixStep (c.adam n (.mat k)) (c.lrN n (.mat k)) t g M =
      matrixStep ((tfNet c).acfg ((tfNet c).meps k / (n * Real.sqrt n))) ((tfNet c).mlr k / Real.sqrt n) t g M := by
  rw [mlr_gauge]
  exact matrixStep_cfg (c := c.adam n (.mat k)) (c' := (tfNet c).acfg _) rfl rfl (meps_gauge n k).symm _ _ _ _

lemma matrixStep_vec (v : Vec c.L c.d c.O) (t : ℕ) {m : ℕ} (g : Fin m → Fin 1 → ℝ) (M : MatrixState m 1) :
    matrixStep (c.adam n (Vec.group c v)) (c.lrN n (Vec.group c v)) t g M =
      matrixStep ((tfNet c).acfg ((tfNet c).veps v / n)) ((tfNet c).vlr v) t g M := by
  rw [vlr_gauge n v]
  exact matrixStep_cfg (c := c.adam n (Vec.group c v)) (c' := (tfNet c).acfg _) rfl rfl (veps_gauge n v).symm _ _ _ _

lemma matrixState_zero {k : ℕ} (A B : MatrixState 0 k) : A = B := by
  cases A
  cases B
  congr <;> funext i <;> exact i.elim0

/-- One step of the network's Adam state is one step of the IR's. -/
theorem toIR_step (M : State c n) (t : ℕ) : (M.step t).toIR = (tfNet c).step t M.toIR := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact congrArg₂ AdamNet.State.mk (funext fun _ => matrixState_zero _ _) (funext fun _ => matrixState_zero _ _)
  have hV := M.agree
  have hF := fwd hV
  have hB := bwd hV hF hn
  refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun v => ?_)
  · show matrixStep (c.adam n (.mat k)) (c.lrN n (.mat k)) t (M.weights.gradW k) (M.W k) = _
    rw [matrixStep_mat]
    exact congrArg (fun g => matrixStep _ _ t g (M.W k))
      (funext fun i => funext fun j => (mgrad_eq hF hB hn k i j).symm)
  · cases v with
    | emb a =>
      show colState (matrixStep (c.adam n .embed) (c.lrN n .embed) t
        (linearWeightVjp 1 (M.weights.gstream 0) c.x) M.E) a = _
      rw [matrixStep_col]
      refine (matrixStep_vec (.emb a) t _ _).trans ?_
      exact congrArg (fun g => matrixStep _ _ t g _)
        (funext fun i => funext fun _ => (vgrad_emb hB hn a i).symm)
    | rd o =>
      show rowState (matrixStep (c.adam n .readout) (c.lrN n .readout) t
        (linearWeightVjp (1 / (n : ℝ)) (fun p => c.dl p (M.weights.f p)) M.weights.z) M.R) o = _
      rw [matrixStep_row]
      refine (matrixStep_vec (.rd o) t _ _).trans ?_
      exact congrArg (fun g => matrixStep _ _ t g _) (funext fun i => funext fun _ => (vgrad_rd hF o i).symm)
    | gA l =>
      show matrixStep (c.adam n (.gainA l)) (c.lrN n (.gainA l)) t (fun i _ => (M.weights.bwd l).gainA i) (M.gA l) = _
      refine (matrixStep_vec (.gA l) t _ _).trans ?_
      exact congrArg (fun g => matrixStep _ _ t g _)
        (funext fun i => funext fun _ => (vgrad_gA hF hB hn l i).symm)
    | gM l =>
      show matrixStep (c.adam n (.gainM l)) (c.lrN n (.gainM l)) t (fun i _ => (M.weights.bwd l).gainM i) (M.gM l) = _
      refine (matrixStep_vec (.gM l) t _ _).trans ?_
      exact congrArg (fun g => matrixStep _ _ t g _)
        (funext fun i => funext fun _ => (vgrad_gM hF hB hn l i).symm)
    | gF =>
      show matrixStep (c.adam n .gainF) (c.lrN n .gainF) t
        (fun i _ => gainVjpW M.weights.gz (fun p => rmsnorm c.εN (M.weights.x (Fin.last c.L) p)) i) M.gF = _
      refine (matrixStep_vec .gF t _ _).trans ?_
      exact congrArg (fun g => matrixStep _ _ t g _)
        (funext fun i => funext fun _ => (vgrad_gF hF hB hn i).symm)

/-- The network trained by Adam from the weights read from the program's arrays is the IR's executed run. -/
theorem run_toIR (T : ℕ) (Ws : Idx ((tfNet c).nMat T) n → ℝ) :
    ∀ t, (run (irW c T Ws) t).toIR = (tfNet c).exRun T Ws t
  | 0 => congrArg₂ AdamNet.State.mk (funext fun _ => rfl) (funext fun v => by cases v <;> rfl)
  | t + 1 => by
      rw [run, toIR_step, run_toIR T Ws t]
      rfl

section Fields

variable {W : Mat c.L c.H → Fin n → Fin n → ℝ} {w : Vec c.L c.d c.O → Fin n → ℝ} {V : Weights c n}

local notation "ℛ" => Net.reW (tfNet c) W w

/-- Every field of the network is its row expression. -/
lemma fld_eq (hV : Agree V W w) (hF : Fwd W w V) (hB : Bwd W w V) (F : Fld c.L c.H c.S c.O) (i : Fin n) :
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
  | dx l p => exact (hB.dx l p i).symm
  | dy l p => exact ((hB.block l).dy p i).symm
  | dA l h p => exact ((hB.block l).dA h p i).symm
  | dv l h p => exact ((hB.block l).dv h p i).symm
  | dq l h p => exact ((hB.block l).dq h p i).symm
  | dk l h p => exact ((hB.block l).dk h p i).symm
  | da l p => exact ((hB.block l).da p i).symm
  | db l p => exact ((hB.block l).db p i).symm
  | dh l p => exact ((hB.block l).dh p i).symm
  | dz p => exact (hB.dz p i).symm

/-- The input row expression of matrix m at position p (`Weights.matIn`). -/
def matInRE : Mat c.L c.H → Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)
  | .q l _, p => .row (.a l p)
  | .k l _, p => .row (.a l p)
  | .v l _, p => .row (.a l p)
  | .o l h, p => .row (.A l h p)
  | .up l, p => .row (.b l p)
  | .down l, p => .lip c.act (.row (.hid l p))

lemma matIn_eq (hF : Fwd W w V) (m : Mat c.L c.H) (p : Fin c.S) (j : Fin n) :
    V.matIn m p j = ℛ (matInRE m p) j := by
  cases m with
  | q l h => exact ((hF.block l).a p j).symm
  | k l h => exact ((hF.block l).a p j).symm
  | v l h => exact ((hF.block l).a p j).symm
  | o l h => exact ((hF.block l).A h p j).symm
  | up l => exact ((hF.block l).b p j).symm
  | down l =>
    show c.act ((V.fwd l).hid p j) = c.act (ℛ (.row (.hid l p)) j)
    rw [(hF.block l).hid]

variable {W₀ : Mat c.L c.H → Fin n → Fin n → ℝ} {w₀ : Vec c.L c.d c.O → Fin n → ℝ} {V₀ : Weights c n}

/-- The own updates of the network are the IR's parameter change applied to the IR's input row expression. -/
theorem own_ir (hV₀ : Agree V₀ W₀ w₀) (hV : Agree V W w) (hF : Fwd W w V) :
    (∀ p (i : Fin n), V₀.own V .embed p i = ∑ a, (w (.emb a) i - w₀ (.emb a) i) * c.x p a) ∧
    (∀ m p (i : Fin n), V₀.own V (.mat m) p i =
      (∑ j, (W m i j - W₀ m i j) * ℛ (matInRE m p) j) * (1 / Real.sqrt n)) ∧
    (∀ l p (i : Fin n), V₀.own V (.gainA l) p i = (w (.gA l) i - w₀ (.gA l) i) *
      ℛ (nrm c.εN (.msx l.castSucc p) (.row (.x l.castSucc p))) i) ∧
    (∀ l p (i : Fin n), V₀.own V (.gainM l) p i = (w (.gM l) i - w₀ (.gM l) i) *
      ℛ (nrm c.εN (.msy l p) (.row (.y l p))) i) ∧
    (∀ p (i : Fin n), V₀.own V .gainF p i = (w .gF i - w₀ .gF i) *
      ℛ (nrm c.εN (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p))) i) ∧
    ∀ p (o : Fin c.O), V₀.own V .readout p o =
      (∑ i, (w (.rd o) i - w₀ (.rd o) i) * ℛ (.row (.z p)) i) * (1 / (n : ℝ)) := by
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

/-- The network after t Adam steps from the weights read from the program's arrays. -/
def runW (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) (t : ℕ) : Weights c n :=
  (run (irW c T Ws) t).weights

/-- A row expression of the IR's executed run at step t. -/
def exRow (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) (t : ℕ)
    (e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)) : Fin n → ℝ :=
  (tfNet c).reW ((tfNet c).exRun T Ws t).W ((tfNet c).exRun T Ws t).w e

/-- A moment of the IR's executed run at step t. -/
def exMom (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) (t : ℕ) (a : Tag c.L c.H c.S c.O) : ℝ :=
  (tfNet c).momW ((tfNet c).exRun T Ws t).W ((tfNet c).exRun T Ws t).w a

/-- The agreement of the network after t steps with the IR's executed run. -/
lemma agree_runW (c : Cfg) (T t : ℕ) {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) :
    Agree (runW c T Ws t) ((tfNet c).exRun T Ws t).W ((tfNet c).exRun T Ws t).w := by
  rw [← run_toIR T Ws t]
  exact (run (irW c T Ws) t).agree

/-- **The executed transformer, started from the IR's arrays, is the AdamNet network `tfNet c` run by `Net.exRun`,
    at every step and every field.** After t steps of the shipped Adam on the weights `irW c T Ws`, every field of
    the network (`Weights.fld`) is the IR's row expression of that field (`fldRE`, the backward fields n times the
    gradients), the outputs, scores and attention weights are the IR's moments, and ms of the stream is the IR's
    mean-square moment. -/
theorem transformer_adam_executed (c : Cfg) {T : ℕ} (t : ℕ) {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) :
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
  · exact fld_eq hV hF (bwd hV hF (Fin.pos i)) F i
  · rw [Weights.fwd_P]
    show causalSoftmaxRow p ((runW c T Ws t).fwd l |>.sc h p) q = _
    simp only [exMom, (hF.block l).s]
  · rw [exMom, hF.msx l p, meanSquare_eq]
    rfl

/-- The own updates of the network at step t + 1 (`Weights.own` from the weights after t to those after t + 1) are
    the IR's parameter change between the steps t and t + 1 applied to the IR's row expression of the group's input
    at step t + 1 (the embedding to the input x_p, a matrix to `matInRE`, a gain to rmsnorm(in), the readout to z_p). -/
theorem transformer_own_executed (c : Cfg) {T : ℕ} (t : ℕ) {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) :
    let S := (tfNet c).exRun T Ws t
    let S' := (tfNet c).exRun T Ws (t + 1)
    (∀ p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) .embed p i =
      ∑ a, (S'.w (.emb a) i - S.w (.emb a) i) * c.x p a) ∧
    (∀ m p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) (.mat m) p i =
      (∑ j, (S'.W m i j - S.W m i j) * exRow c T Ws (t + 1) (matInRE m p) j) * (1 / Real.sqrt n)) ∧
    (∀ l p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) (.gainA l) p i =
      (S'.w (.gA l) i - S.w (.gA l) i) *
        exRow c T Ws (t + 1) (nrm c.εN (.msx l.castSucc p) (.row (.x l.castSucc p))) i) ∧
    (∀ l p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) (.gainM l) p i =
      (S'.w (.gM l) i - S.w (.gM l) i) * exRow c T Ws (t + 1) (nrm c.εN (.msy l p) (.row (.y l p))) i) ∧
    (∀ p (i : Fin n), (runW c T Ws t).own (runW c T Ws (t + 1)) .gainF p i =
      (S'.w .gF i - S.w .gF i) *
        exRow c T Ws (t + 1) (nrm c.εN (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p))) i) ∧
    ∀ p (o : Fin c.O), (runW c T Ws t).own (runW c T Ws (t + 1)) .readout p o =
      (∑ i, (S'.w (.rd o) i - S.w (.rd o) i) * exRow c T Ws (t + 1) (.row (.z p)) i) * (1 / (n : ℝ)) :=
  own_ir (agree_runW c T t Ws) (agree_runW c T (t + 1) Ws) (fwd (agree_runW c T (t + 1) Ws))

/-- The network's fields and moments after t ≤ T steps are the program's rows and events (`Net.exec_eq`). -/
theorem transformer_fields_program (c : Cfg) {T t : ℕ} (ht : t ≤ T) {n : ℕ}
    (Ws : Idx ((tfNet c).nMat T) n → ℝ) :
    (∀ F i, (runW c T Ws t).fld F i =
      (tfNet c).reR ((tfNet c).aA T Ws i) ((tfNet c).aZ T Ws i) t (fldRE F)) ∧
    (∀ p o i, (runW c T Ws t).f p o = (tfNet c).momR ((tfNet c).aZ T Ws i) t (.f p o)) ∧
    (∀ l h p q i, ((runW c T Ws t).fwd l).sc h p q = (tfNet c).momR ((tfNet c).aZ T Ws i) t (.s l h p q)) ∧
    ∀ l p i, Stab.ms ((runW c T Ws t).x l p) = (tfNet c).momR ((tfNet c).aZ T Ws i) t (.msx l p) := by
  obtain ⟨hf, hfo, hsc, -, hms⟩ := transformer_adam_executed c t Ws
  refine ⟨fun F i => ?_, fun p o i => ?_, fun l h p q i => ?_, fun l p i => ?_⟩
  · rw [hf, exRow, AdamNet.Net.reW_exRun tfNet_wf ht Ws]
  · rw [hfo, exMom, (AdamNet.Net.exec_eq tfNet_wf ht Ws i).2.1]
  · rw [hsc, exMom, (AdamNet.Net.exec_eq tfNet_wf ht Ws i).2.1]
  · rw [hms, exMom, (AdamNet.Net.exec_eq tfNet_wf ht Ws i).2.1]

end TensorEngine.Programs.Transformer
