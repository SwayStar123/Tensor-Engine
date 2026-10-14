/- The forms of the multi-head attention program with a trained embedding: every vector of the trained network is a
   linear form (a coefficient on the G-var of each tag) with coefficients that are functions of the moments.

   Network (H heads, S positions, inputs x_p ∈ ℝ^d fixed, μP: weights iid N(0,1) with multiplier 1/√n, learning rate η n,
   readout multiplier 1/n, loss Σ_p ℓ_p(f_p), dl p = ℓ_p'), scaled backward signals gy = n ∂L/∂Y (shared by the heads),
   gA^h = n ∂L/∂A^h, gZ^k_h = n ∂L/∂Z^k_h (Z^0 = Q, Z^1 = K, Z^2 = V), gH = n ∂L/∂H (all O(1) entries), and the update of a
   matrix W z/√n = W_0 z/√n − η Σ_e ⟨in_e, z⟩_n g_e (Wᵀ z/√n = W_0ᵀ z/√n − η Σ_e ⟨g_e, z⟩_n in_e):
     H_tp = h0_p − η Σ_(r<t,p') ⟨x_p, x_p'⟩ gH_rp'                       (E_c = emb_c − η Σ x_p'c gH_rp')
     Z^k_tp = fz^k_tp − η Σ_(r<t,p') ⟨H_rp', H_tp⟩ gZ^k_rp'
     P^h_tp = causal softmax of the score moments sc^h_tp·,    A^h_tp = Σ_q P^h_tpq V^h_tq
     Y^h_tp = fo^h_tp − η Σ_(r<t,p') ⟨A^h_rp', A^h_tp⟩ gy_rp',    v_t = rd − η Σ_(r<t,p') ℓ'_p'(f_rp') Σ_h Y^h_rp'
     f_tp = ⟨v_t, Σ_h Y^h_tp⟩_n,                                  gy_tp = ℓ'_p(f_tp) v_t
     gA^h_tp = bo^h_tp − η Σ_(r<t,p') ⟨gy_rp', gy_tp⟩ A^h_rp'
     dS^h_tpq = P (dP − Σ dP P), dP^h_tpq = ⟨gA^h_tp, V^h_tq⟩_n
     gV^h_tq = Σ_p P^h_tpq gA^h_tp,  gQ^h_tp = Σ_q dS^h_tpq K^h_tq,  gK^h_tq = Σ_p dS^h_tpq Q^h_tp
     gH_tp = Σ_h Σ_k (bz^k_h,tp − η Σ_(r<t,p') ⟨gZ^k_rp', gZ^k_tp⟩ H_rp'). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Tags

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

variable {H S d T : ℕ}

/-- A linear form in the G-vars of the program (the coefficient of the G-var of each tag). -/
abbrev LF (H S d T : ℕ) : Type := Tag H S d T → ℝ

/-- The basis form of a tag. -/
def bs (a : Tag H S d T) : LF H S d T := Pi.single a 1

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

variable (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

/-- The Gram matrix of the inputs, ⟨x_p, x_p'⟩ (for one-hot inputs: 1 iff the two positions hold the same token). -/
def Gx (p p' : Fin S) : ℝ := ∑ c, x p c * x p' c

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
def hfF (p : Fin S) : LF H S d T :=
  h0 x p - η • ∑ r : Fin t.val, ∑ p' : Fin S, Gx x p p' • (h r).gH p'

/-- Q (k = 0), K (k = 1), V (k = 2) of head hd. -/
def zF (k : Fin 3) (hd : Fin H) (p : Fin S) : LF H S d T :=
  bs (Tag.fz k hd t p) - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.gh t (stp t r) p' p) • (h r).gZ k hd p'

def aF (hd : Fin H) (p : Fin S) : LF H S d T := ∑ q, pw m t hd p q • zF η m t h 2 hd q

def yF (hd : Fin H) (p : Fin S) : LF H S d T :=
  bs (Tag.fo hd t p) - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.aa hd t (stp t r) p' p) • (h r).gy p'

/-- The summed head outputs Σ_h Y^h_p of a block. -/
def ytot (L : Loc H S d T) (p : Fin S) : LF H S d T := ∑ hd, L.Y hd p

def rdF : LF H S d T :=
  bs Tag.rd - η • ∑ r : Fin t.val, ∑ p' : Fin S, dl p' (m (Tag.fm (stp t r) p')) • ytot (h r) p'

def gyF (p : Fin S) : LF H S d T := dl p (m (Tag.fm t p)) • rdF η dl m t h

def gAF (hd : Fin H) (p : Fin S) : LF H S d T :=
  bs (Tag.bo hd t p) - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.yy t (stp t r) p' p) • (h r).A hd p'

def gQF (hd : Fin H) (p : Fin S) : LF H S d T := ∑ q, dSF m t hd p q • zF η m t h 1 hd q

def gKF (hd : Fin H) (q : Fin S) : LF H S d T := ∑ p, dSF m t hd p q • zF η m t h 0 hd p

def gVF (hd : Fin H) (q : Fin S) : LF H S d T := ∑ p, pw m t hd p q • gAF η m t h hd p

/-- The scaled backward signal at Q (k = 0), K (k = 1), V (k = 2). -/
def gZF (k : Fin 3) (hd : Fin H) (p : Fin S) : LF H S d T :=
  match k with
  | 0 => gQF η m t h hd p
  | 1 => gKF η m t h hd p
  | 2 => gVF η m t h hd p

/-- The scaled gradient at the embedding output, n ∂L/∂H_p. -/
def gHF (p : Fin S) : LF H S d T :=
  ∑ hd, ∑ k : Fin 3, (bs (Tag.bz k hd t p)
    - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.zz k hd t (stp t r) p' p) • (h r).Hf p')

/-- The quantities of block t from the moments and the quantities of the earlier blocks. -/
def locOf : Loc H S d T where
  Hf := hfF x η t h
  Z := zF η m t h
  A := aF η m t h
  Y := yF η m t h
  v := rdF η dl m t h
  gy := gyF η dl m t h
  gA := gAF η m t h
  gZ := gZF η m t h
  gH := gHF η m t h

/-- The quantities of block t (recursion over the earlier blocks). -/
def sdF (m : Tag H S d T → ℝ) (t : Fin (T + 1)) : Loc H S d T :=
  locOf x η dl m t (fun r : Fin t.val => sdF m (stp t r))
termination_by t.val
decreasing_by exact r.isLt

lemma sdF_eq (m : Tag H S d T → ℝ) (t : Fin (T + 1)) :
    sdF x η dl m t = locOf x η dl m t (fun r : Fin t.val => sdF x η dl m (stp t r)) := by
  rw [sdF]

lemma sdF_Hf (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF x η dl m t).Hf p = hfF x η t (fun r => sdF x η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_Z (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).Z k hd p = zF η m t (fun r => sdF x η dl m (stp t r)) k hd p := by rw [sdF_eq]; rfl
lemma sdF_A (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).A hd p = aF η m t (fun r => sdF x η dl m (stp t r)) hd p := by rw [sdF_eq]; rfl
lemma sdF_Y (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).Y hd p = yF η m t (fun r => sdF x η dl m (stp t r)) hd p := by rw [sdF_eq]; rfl
lemma sdF_v (m : Tag H S d T → ℝ) (t : Fin (T + 1)) :
    (sdF x η dl m t).v = rdF η dl m t (fun r => sdF x η dl m (stp t r)) := by rw [sdF_eq]; rfl
lemma sdF_gy (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF x η dl m t).gy p = gyF η dl m t (fun r => sdF x η dl m (stp t r)) p := by rw [sdF_eq]; rfl
lemma sdF_gA (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).gA hd p = gAF η m t (fun r => sdF x η dl m (stp t r)) hd p := by rw [sdF_eq]; rfl
lemma sdF_gZ (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).gZ k hd p = gZF η m t (fun r => sdF x η dl m (stp t r)) k hd p := by rw [sdF_eq]; rfl
lemma sdF_gH (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (p : Fin S) :
    (sdF x η dl m t).gH p = gHF η m t (fun r => sdF x η dl m (stp t r)) p := by rw [sdF_eq]; rfl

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
def attnInp : Tag H S d T → (Tag H S d T → ℝ) → LF H S d T
  | .fz _ _ t p, m => (sdF x η dl m t).Hf p
  | .fo hd t p, m => (sdF x η dl m t).A hd p
  | .bo _ t p, m => (sdF x η dl m t).gy p
  | .bz k hd t p, m => (sdF x η dl m t).gZ k hd p
  | _, _ => 0

/-- The first form of each moment. -/
def attnPa : Tag H S d T → (Tag H S d T → ℝ) → LF H S d T
  | .gh t r p' _, m => if r.val < t.val then (sdF x η dl m r).Hf p' else 0
  | .sc hd t p _, m => (sdF x η dl m t).Z 0 hd p
  | .aa hd t r p' _, m => if r.val < t.val then (sdF x η dl m r).A hd p' else 0
  | .fm t _, m => (sdF x η dl m t).v
  | .yy t r p' _, m => if r.val < t.val then (sdF x η dl m r).gy p' else 0
  | .dp hd t p _, m => (sdF x η dl m t).gA hd p
  | .zz k hd t r p' _, m => if r.val < t.val then (sdF x η dl m r).gZ k hd p' else 0
  | _, _ => 0

/-- The second form of each moment. -/
def attnPb : Tag H S d T → (Tag H S d T → ℝ) → LF H S d T
  | .gh t r _ p, m => if r.val < t.val then (sdF x η dl m t).Hf p else 0
  | .sc hd t _ q, m => (sdF x η dl m t).Z 1 hd q
  | .aa hd t r _ p, m => if r.val < t.val then (sdF x η dl m t).A hd p else 0
  | .fm t p, m => ytot (sdF x η dl m t) p
  | .yy t r _ p, m => if r.val < t.val then (sdF x η dl m t).gy p else 0
  | .dp hd t _ q, m => (sdF x η dl m t).Z 2 hd q
  | .zz k hd t r _ p, m => if r.val < t.val then (sdF x η dl m t).gZ k hd p else 0
  | _, _ => 0

/-- The multi-head attention program with a trained embedding, as a linear-coefficient program with 4H shared matrices. -/
def attnSpec : Programs.AttnNet.Spec (Tag H S d T) (4 * H) where
  use := attnUse
  cst := attnCst
  inp := attnInp x η dl
  pa := attnPa x η dl
  pb := attnPb x η dl

end TensorEngine.Programs.Heads
