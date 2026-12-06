import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Tags
import TensorEngine.Proofs.AttentionLimit.Forms
import TensorEngine.Proofs.AttentionLimit.FilterForm

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (bs Gx filterForm)

variable {H S d T : ℕ}

/-- A linear form in the G-vars of the program (the coefficient of the G-var of each tag). -/
abbrev LF (H S d T : ℕ) : Type := Tag H S d T → ℝ

/-- The step quantities of one block. -/
structure Loc (H S d T : ℕ) where
  Hf : Fin S → LF H S d T
  Z : Fin 3 → Fin H → Fin S → LF H S d T
  A : Fin H → Fin S → LF H S d T
  Y : Fin H → Fin S → LF H S d T
  v : LF H S d T
  gy : Fin S → LF H S d T
  gA : Fin H → Fin S → LF H S d T
  gZ : Fin 3 → Fin H → Fin S → LF H S d T
  gH : Fin S → LF H S d T

instance : Inhabited (Loc H S d T) :=
  ⟨⟨fun _ => 0, fun _ _ _ => 0, fun _ _ => 0, fun _ _ => 0, 0, fun _ => 0, fun _ _ => 0, fun _ _ _ => 0, fun _ => 0⟩⟩

/-- Step r < t as a step index. -/
def stp (t : Fin (T + 1)) (r : Fin t.val) : Fin (T + 1) := ⟨r.val, lt_trans r.isLt t.isLt⟩

variable (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ)


/-- The initial embedding output h0_p = Σ_c x_pc u_c. -/
def h0 (p : Fin S) : LF H S d T := ∑ c : Fin d, x p c • bs (Tag.emb c)

/-- The causal softmax weight P^h_tpq of the score moments of head h, block t. -/
def pw (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) : ℝ :=
  Ops.causalSoftmaxRow p (fun j => m (Tag.sc hd t p j)) q

/-- The derivative of the softmax: dS^h_tpq = P (dP − Σ_j dP_j P_j) with dP^h_tpq = the moment `dp`. -/
def dSF (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S) : ℝ :=
  pw m t hd p q * (m (Tag.dp hd t p q) - ∑ j, m (Tag.dp hd t p j) * pw m t hd p j)

variable (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (h : Fin t.val → Loc H S d T)

/-- The embedding output H_tp. -/
def hfFWith (p : Fin S) : LF H S d T :=
  filterForm upd.embedding t.val (h0 x p) fun r => ∑ p', Gx x p p' • (h r).gH p'

/-- Q (k = 0), K (k = 1), V (k = 2) of head hd. -/
def zFWith (k : Fin 3) (hd : Fin H) (p : Fin S) : LF H S d T :=
  filterForm upd.matrix t.val (bs (Tag.fz k hd t p)) fun r => ∑ p', m (Tag.gh t (stp t r) p' p) • (h r).gZ k hd p'

def aFWith (hd : Fin H) (p : Fin S) : LF H S d T := ∑ q, pw m t hd p q • zFWith upd m t h 2 hd q

def yFWith (hd : Fin H) (p : Fin S) : LF H S d T :=
  filterForm upd.matrix t.val (bs (Tag.fo hd t p)) fun r => ∑ p', m (Tag.aa hd t (stp t r) p' p) • (h r).gy p'

/-- The summed head outputs Σ_h Y^h_p of a block. -/
def ytot (L : Loc H S d T) (p : Fin S) : LF H S d T := ∑ hd, L.Y hd p

def rdFWith : LF H S d T :=
  filterForm upd.readout t.val (bs Tag.rd) fun r => ∑ p', dl p' (m (Tag.fm (stp t r) p')) • ytot (h r) p'

def gyFWith (p : Fin S) : LF H S d T := dl p (m (Tag.fm t p)) • rdFWith upd dl m t h

def gAFWith (hd : Fin H) (p : Fin S) : LF H S d T :=
  filterForm upd.matrix t.val (bs (Tag.bo hd t p)) fun r => ∑ p', m (Tag.yy t (stp t r) p' p) • (h r).A hd p'

def gQFWith (hd : Fin H) (p : Fin S) : LF H S d T := ∑ q, dSF m t hd p q • zFWith upd m t h 1 hd q

def gKFWith (hd : Fin H) (q : Fin S) : LF H S d T := ∑ p, dSF m t hd p q • zFWith upd m t h 0 hd p

def gVFWith (hd : Fin H) (q : Fin S) : LF H S d T := ∑ p, pw m t hd p q • gAFWith upd m t h hd p

/-- The scaled backward signal at Q (k = 0), K (k = 1), V (k = 2). -/
def gZFWith (k : Fin 3) (hd : Fin H) (p : Fin S) : LF H S d T :=
  match k with
  | 0 => gQFWith upd m t h hd p
  | 1 => gKFWith upd m t h hd p
  | 2 => gVFWith upd m t h hd p

/-- The scaled gradient at the embedding output, n ∂L/∂H_p. -/
def gHFWith (p : Fin S) : LF H S d T :=
  ∑ hd, ∑ k : Fin 3, filterForm upd.matrix t.val (bs (Tag.bz k hd t p)) fun r =>
    ∑ p', m (Tag.zz k hd t (stp t r) p' p) • (h r).Hf p'

/-- The quantities of block t from the moments and the quantities of the earlier blocks. -/
def locOfWith : Loc H S d T where
  Hf := hfFWith x upd t h
  Z := zFWith upd m t h
  A := aFWith upd m t h
  Y := yFWith upd m t h
  v := rdFWith upd dl m t h
  gy := gyFWith upd dl m t h
  gA := gAFWith upd m t h
  gZ := gZFWith upd m t h
  gH := gHFWith upd m t h

/-- The quantities of block t (recursion over the earlier blocks). -/
def sdFWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) : Loc H S d T :=
  locOfWith x upd dl m t (fun r : Fin t.val => sdFWith m (stp t r))
termination_by t.val
decreasing_by exact r.isLt

lemma sdF_eqWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) :
    sdFWith x upd dl m t = locOfWith x upd dl m t (fun r : Fin t.val => sdFWith x upd dl m (stp t r)) := by
  rw [sdFWith]

lemma sdF_HfWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith x upd dl m t).Hf p = hfFWith x upd t (fun r => sdFWith x upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_ZWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sdFWith x upd dl m t).Z k hd p = zFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) k hd p := by rw [sdF_eqWith]; rfl
lemma sdF_AWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (hd : Fin H) (p : Fin S) :
    (sdFWith x upd dl m t).A hd p = aFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd p := by rw [sdF_eqWith]; rfl
lemma sdF_YWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (hd : Fin H) (p : Fin S) :
    (sdFWith x upd dl m t).Y hd p = yFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd p := by rw [sdF_eqWith]; rfl
lemma sdF_vWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) :
    (sdFWith x upd dl m t).v = rdFWith upd dl m t (fun r => sdFWith x upd dl m (stp t r)) := by rw [sdF_eqWith]; rfl
lemma sdF_gyWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith x upd dl m t).gy p = gyFWith upd dl m t (fun r => sdFWith x upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl
lemma sdF_gAWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (hd : Fin H) (p : Fin S) :
    (sdFWith x upd dl m t).gA hd p = gAFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) hd p := by rw [sdF_eqWith]; rfl
lemma sdF_gZWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sdFWith x upd dl m t).gZ k hd p = gZFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) k hd p := by rw [sdF_eqWith]; rfl
lemma sdF_gHWith (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdFWith x upd dl m t).gH p = gHFWith upd m t (fun r => sdFWith x upd dl m (stp t r)) p := by rw [sdF_eqWith]; rfl

/-! ### The spec -/

/-- The index of the matrix of kind k (0, 1, 2 = Q, K, V; 3 = O) of head hd. -/
def wi (k : Fin 4) (hd : Fin H) : Fin (4 * H) := finProdFinEquiv (k, hd)

/-- Uses of shared matrices: forward `fz` (W_Q, W_K, W_V) and `fo` (W_O), transposed `bz`, `bo`. -/
def attnUse : Tag H S d T → Option (Fin (4 * H) × Bool)
  | .fz k hd _ _ => some (wi k.castSucc hd, false)
  | .fo hd _ _ => some (wi 3 hd, false)
  | .bo hd _ _ => some (wi 3 hd, true)
  | .bz k hd _ _ => some (wi k.castSucc hd, true)
  | _ => none

/-- Placeholders have the constant input 1. -/
def attnCst (a : Tag H S d T) : (Tag H S d T → ℝ) → ℝ := fun _ => if attnUse a = none then 1 else 0

/-- The input forms of the uses. -/
def attnInpWith : Tag H S d T → (Tag H S d T → ℝ) → LF H S d T
  | .fz _ _ t p, m => (sdFWith x upd dl m t).Hf p
  | .fo hd t p, m => (sdFWith x upd dl m t).A hd p
  | .bo _ t p, m => (sdFWith x upd dl m t).gy p
  | .bz k hd t p, m => (sdFWith x upd dl m t).gZ k hd p
  | _, _ => 0

/-- The first form of each moment. -/
def attnPaWith : Tag H S d T → (Tag H S d T → ℝ) → LF H S d T
  | .gh t r p' _, m => if r.val < t.val then (sdFWith x upd dl m r).Hf p' else 0
  | .sc hd t p _, m => (sdFWith x upd dl m t).Z 0 hd p
  | .aa hd t r p' _, m => if r.val < t.val then (sdFWith x upd dl m r).A hd p' else 0
  | .fm t _, m => (sdFWith x upd dl m t).v
  | .yy t r p' _, m => if r.val < t.val then (sdFWith x upd dl m r).gy p' else 0
  | .dp hd t p _, m => (sdFWith x upd dl m t).gA hd p
  | .zz k hd t r p' _, m => if r.val < t.val then (sdFWith x upd dl m r).gZ k hd p' else 0
  | _, _ => 0

/-- The second form of each moment. -/
def attnPbWith : Tag H S d T → (Tag H S d T → ℝ) → LF H S d T
  | .gh t r _ p, m => if r.val < t.val then (sdFWith x upd dl m t).Hf p else 0
  | .sc hd t _ q, m => (sdFWith x upd dl m t).Z 1 hd q
  | .aa hd t r _ p, m => if r.val < t.val then (sdFWith x upd dl m t).A hd p else 0
  | .fm t p, m => ytot (sdFWith x upd dl m t) p
  | .yy t r _ p, m => if r.val < t.val then (sdFWith x upd dl m t).gy p else 0
  | .dp hd t _ q, m => (sdFWith x upd dl m t).Z 2 hd q
  | .zz k hd t r _ p, m => if r.val < t.val then (sdFWith x upd dl m t).gZ k hd p else 0
  | _, _ => 0

/-- The multi-head attention program with a trained embedding, as a linear-coefficient program with 4H shared matrices. -/
def attnSpecWith : Programs.AttnNet.Spec (Tag H S d T) (4 * H) where
  use := attnUse
  cst := attnCst
  inp := attnInpWith x upd dl
  pa := attnPaWith x upd dl
  pb := attnPbWith x upd dl



abbrev sdF (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := sdFWith (H := H) (T := T) x (Training.uniform (.sgd η)) dl
abbrev attnSpec (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := attnSpecWith (H := H) (T := T) x (Training.uniform (.sgd η)) dl

end TensorEngine.Programs.Heads
