import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Tags
import TensorEngine.Proofs.AttentionLimit.FilterForm

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

variable {S d T : ℕ}

/-- A linear form in the G-vars of the program (the coefficient of the G-var of each tag). -/
abbrev LF (S d T : ℕ) : Type := Tag S d T → ℝ

/-- The step quantities of one block. -/
structure Loc (S d T : ℕ) where
  Q : Fin S → LF S d T
  K : Fin S → LF S d T
  V : Fin S → LF S d T
  A : Fin S → LF S d T
  Y : Fin S → LF S d T
  gy : Fin S → LF S d T
  gA : Fin S → LF S d T
  gQ : Fin S → LF S d T
  gK : Fin S → LF S d T
  gV : Fin S → LF S d T
  v : LF S d T

instance : Inhabited (Loc S d T) :=
  ⟨⟨fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0,
    fun _ => 0, 0⟩⟩

/-- Step r < t as a step index. -/
def stp (t : Fin (T + 1)) (r : Fin t.val) : Fin (T + 1) := ⟨r.val, lt_trans r.isLt t.isLt⟩

variable (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ)

/-- The token representation H_p = Σ_c x_pc u_c. -/
def hF (p : Fin S) : LF S d T := ∑ c : Fin d, x p c • bs (Tag.emb c)

/-- The token Gram G_pp' = Σ_c x_pc x_p'c. -/
def Gx (p p' : Fin S) : ℝ := ∑ c, x p c * x p' c

lemma Gx_comm (p q : Fin S) : Gx x p q = Gx x q p := by
  simp only [Gx, mul_comm]

/-- The causal softmax weight P_tpq of the score moments of block t. -/
def pw (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p q : Fin S) : ℝ :=
  Ops.causalSoftmaxRow p (fun j => m (Tag.sc t p j)) q

/-- The derivative of the softmax: dS_tpq = P (dP − Σ_j dP_j P_j) with dP_tpq = the moment `dp`. -/
def dSF (m : Tag S d T → ℝ) (t : Fin (T + 1)) (p q : Fin S) : ℝ :=
  pw m t p q * (m (Tag.dp t p q) - ∑ j, m (Tag.dp t p j) * pw m t p j)

variable (m : Tag S d T → ℝ) (t : Fin (T + 1)) (h : Fin t.val → Loc S d T)

def qFWith (p : Fin S) : LF S d T :=
  filterForm upd.matrix t.val (bs (Tag.fq p)) fun r => ∑ p', m (Tag.gh p' p) • (h r).gQ p'

def kFWith (p : Fin S) : LF S d T :=
  filterForm upd.matrix t.val (bs (Tag.fk p)) fun r => ∑ p', m (Tag.gh p' p) • (h r).gK p'

def vvFWith (p : Fin S) : LF S d T :=
  filterForm upd.matrix t.val (bs (Tag.fv p)) fun r => ∑ p', m (Tag.gh p' p) • (h r).gV p'

def aFWith (p : Fin S) : LF S d T := ∑ q, pw m t p q • vvFWith upd m t h q

def yFWith (p : Fin S) : LF S d T :=
  filterForm upd.matrix t.val (bs (Tag.fo t p)) fun r => ∑ p', m (Tag.aa t (stp t r) p' p) • (h r).gy p'

def rdFWith : LF S d T :=
  filterForm upd.readout t.val (bs Tag.rd) fun r => ∑ p', dl p' (m (Tag.fm (stp t r) p')) • (h r).Y p'

def gyFWith (p : Fin S) : LF S d T := dl p (m (Tag.fm t p)) • rdFWith upd dl m t h

def gAFWith (p : Fin S) : LF S d T :=
  filterForm upd.matrix t.val (bs (Tag.bo t p)) fun r => ∑ p', m (Tag.yy t (stp t r) p' p) • (h r).A p'

def gVFWith (q : Fin S) : LF S d T := ∑ p, pw m t p q • gAFWith upd m t h p

def gQFWith (p : Fin S) : LF S d T := ∑ q, dSF m t p q • kFWith upd m t h q

def gKFWith (q : Fin S) : LF S d T := ∑ p, dSF m t p q • qFWith upd m t h p

/-- The quantities of block t from the moments and the quantities of the earlier blocks. -/
def locOfWith : Loc S d T where
  Q := qFWith upd m t h
  K := kFWith upd m t h
  V := vvFWith upd m t h
  A := aFWith upd m t h
  Y := yFWith upd m t h
  gy := gyFWith upd dl m t h
  gA := gAFWith upd m t h
  gQ := gQFWith upd m t h
  gK := gKFWith upd m t h
  gV := gVFWith upd m t h
  v := rdFWith upd dl m t h

/-- The quantities of block t (recursion over the earlier blocks). -/
def sdFWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) : Loc S d T :=
  locOfWith upd dl m t (fun r : Fin t.val => sdFWith m (stp t r))
termination_by t.val
decreasing_by exact r.isLt

lemma sdF_eqWith (m : Tag S d T → ℝ) (t : Fin (T + 1)) :
    sdFWith upd dl m t = locOfWith upd dl m t (fun r : Fin t.val => sdFWith upd dl m (stp t r)) := by
  rw [sdFWith]

/-! ### The spec -/

/-- Uses of shared matrices: 0 = W_Q, 1 = W_K, 2 = W_V, 3 = W_O (forward `fo`, transposed `bo`). -/
def attnUse : Tag S d T → Option (Fin 4 × Bool)
  | .fq _ => some (0, false)
  | .fk _ => some (1, false)
  | .fv _ => some (2, false)
  | .fo _ _ => some (3, false)
  | .bo _ _ => some (3, true)
  | _ => none

/-- Placeholders have the constant input 1. -/
def attnCst (a : Tag S d T) : (Tag S d T → ℝ) → ℝ := fun _ => if attnUse a = none then 1 else 0

/-- The input forms of the uses. -/
def attnInpWith : Tag S d T → (Tag S d T → ℝ) → LF S d T
  | .fq p, _ => hF x p
  | .fk p, _ => hF x p
  | .fv p, _ => hF x p
  | .fo t p, m => (sdFWith upd dl m t).A p
  | .bo t p, m => (sdFWith upd dl m t).gy p
  | _, _ => 0

/-- The first form of each moment. -/
def attnPaWith : Tag S d T → (Tag S d T → ℝ) → LF S d T
  | .gh p _, _ => hF x p
  | .sc t p _, m => (sdFWith upd dl m t).Q p
  | .aa t r p' _, m => if r.val < t.val then (sdFWith upd dl m r).A p' else 0
  | .fm t _, m => (sdFWith upd dl m t).v
  | .yy t r p' _, m => if r.val < t.val then (sdFWith upd dl m r).gy p' else 0
  | .dp t p _, m => (sdFWith upd dl m t).gA p
  | _, _ => 0

/-- The second form of each moment. -/
def attnPbWith : Tag S d T → (Tag S d T → ℝ) → LF S d T
  | .gh _ p', _ => hF x p'
  | .sc t _ q, m => (sdFWith upd dl m t).K q
  | .aa t r _ p, m => if r.val < t.val then (sdFWith upd dl m t).A p else 0
  | .fm t p, m => (sdFWith upd dl m t).Y p
  | .yy t r _ p, m => if r.val < t.val then (sdFWith upd dl m t).gy p else 0
  | .dp t _ q, m => (sdFWith upd dl m t).V q
  | _, _ => 0

/-- The attention program as a linear-coefficient program. -/
def attnSpecWith : Spec (Tag S d T) 4 where
  use := attnUse
  cst := attnCst
  inp := attnInpWith x upd dl
  pa := attnPaWith x upd dl
  pb := attnPbWith x upd dl

abbrev sdF (η : ℝ) (dl : Fin S → ℝ → ℝ) := sdFWith (S := S) (d := d) (T := T) (Training.uniform (.sgd η)) dl
abbrev attnSpec (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := attnSpecWith (T := T) x (Training.uniform (.sgd η)) dl

end TensorEngine.Programs.AttnNet
