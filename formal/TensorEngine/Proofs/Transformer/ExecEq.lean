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

/-- One step of the network's Adam state is one step of the IR's. -/
theorem toIR_step (hn : 0 < n) (M : State c n) (t : ℕ) : (M.step t).toIR = (tfNet c).step t M.toIR := by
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
      show colState (matrixStep (c.adam n .embed) (c.lrN n .embed) t (linearWeightVjp 1 (M.weights.gstream 0) c.x)
        M.E) a = _
      rw [matrixStep_col]
      sorry
    | rd o => sorry
    | gA l => sorry
    | gM l => sorry
    | gF => sorry

end TensorEngine.Programs.Transformer
