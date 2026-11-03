/- The forms of the attention program: every vector of the trained network is a linear form (a coefficient on the
   G-var of each tag) with coefficients that are functions of the moments.

   Network (S positions, tokens H_p = Σ_c x_pc u_c fixed, μP: weights iid N(0,1) with multiplier 1/√n, learning rate
   η n, readout multiplier 1/n, loss Σ_p ℓ_p(f_p), dl p = ℓ_p'): with the scaled backward signals gy = n ∂L/∂Y,
   gA = n ∂L/∂A, gV, gQ, gK (all O(1) entries) and the update of a matrix W_t x/√n = W_0 x/√n − η Σ_e ⟨in_e, x⟩_n g_e:
     Q_tp = fq_p − η Σ_(r<t,p') ⟨H_p', H_p⟩ gQ_rp'          (K, V alike)
     P_tp = causal softmax of the score moments sc_tp·,       A_tp = Σ_q P_tpq V_tq
     Y_tp = fo_tp − η Σ_(r<t,p') ⟨A_rp', A_tp⟩ gy_rp',        v_t = rd − η Σ_(r<t,p') ℓ'_p'(f_rp') Y_rp'
     f_tp = ⟨v_t, Y_tp⟩_n,                                    gy_tp = ℓ'_p(f_tp) v_t
     gA_tp = bo_tp − η Σ_(r<t,p') ⟨gy_rp', gy_tp⟩ A_rp'
     dS_tpq = P_tpq (dP_tpq − Σ_j dP_tpj P_tpj), dP_tpq = ⟨gA_tp, V_tq⟩_n
     gV_tq = Σ_p P_tpq gA_tp,  gQ_tp = Σ_q dS_tpq K_tq,  gK_tq = Σ_p dS_tpq Q_tp. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Tags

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

variable (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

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

def qF (p : Fin S) : LF S d T :=
  bs (Tag.fq p) - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.gh p' p) • (h r).gQ p'

def kF (p : Fin S) : LF S d T :=
  bs (Tag.fk p) - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.gh p' p) • (h r).gK p'

def vvF (p : Fin S) : LF S d T :=
  bs (Tag.fv p) - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.gh p' p) • (h r).gV p'

def aF (p : Fin S) : LF S d T := ∑ q, pw m t p q • vvF η m t h q

def yF (p : Fin S) : LF S d T :=
  bs (Tag.fo t p) - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.aa t (stp t r) p' p) • (h r).gy p'

def rdF : LF S d T :=
  bs Tag.rd - η • ∑ r : Fin t.val, ∑ p' : Fin S, dl p' (m (Tag.fm (stp t r) p')) • (h r).Y p'

def gyF (p : Fin S) : LF S d T := dl p (m (Tag.fm t p)) • rdF η dl m t h

def gAF (p : Fin S) : LF S d T :=
  bs (Tag.bo t p) - η • ∑ r : Fin t.val, ∑ p' : Fin S, m (Tag.yy t (stp t r) p' p) • (h r).A p'

def gVF (q : Fin S) : LF S d T := ∑ p, pw m t p q • gAF η m t h p

def gQF (p : Fin S) : LF S d T := ∑ q, dSF m t p q • kF η m t h q

def gKF (q : Fin S) : LF S d T := ∑ p, dSF m t p q • qF η m t h p

/-- The quantities of block t from the moments and the quantities of the earlier blocks. -/
def locOf : Loc S d T where
  Q := qF η m t h
  K := kF η m t h
  V := vvF η m t h
  A := aF η m t h
  Y := yF η m t h
  gy := gyF η dl m t h
  gA := gAF η m t h
  gQ := gQF η m t h
  gK := gKF η m t h
  gV := gVF η m t h
  v := rdF η dl m t h

/-- The quantities of block t (recursion over the earlier blocks). -/
def sdF (m : Tag S d T → ℝ) (t : Fin (T + 1)) : Loc S d T :=
  locOf η dl m t (fun r : Fin t.val => sdF m (stp t r))
termination_by t.val
decreasing_by exact r.isLt

lemma sdF_eq (m : Tag S d T → ℝ) (t : Fin (T + 1)) :
    sdF η dl m t = locOf η dl m t (fun r : Fin t.val => sdF η dl m (stp t r)) := by
  rw [sdF]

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
def attnInp : Tag S d T → (Tag S d T → ℝ) → LF S d T
  | .fq p, _ => hF x p
  | .fk p, _ => hF x p
  | .fv p, _ => hF x p
  | .fo t p, m => (sdF η dl m t).A p
  | .bo t p, m => (sdF η dl m t).gy p
  | _, _ => 0

/-- The first form of each moment. -/
def attnPa : Tag S d T → (Tag S d T → ℝ) → LF S d T
  | .gh p _, _ => hF x p
  | .sc t p _, m => (sdF η dl m t).Q p
  | .aa t r p' _, m => if r.val < t.val then (sdF η dl m r).A p' else 0
  | .fm t _, m => (sdF η dl m t).v
  | .yy t r p' _, m => if r.val < t.val then (sdF η dl m r).gy p' else 0
  | .dp t p _, m => (sdF η dl m t).gA p
  | _, _ => 0

/-- The second form of each moment. -/
def attnPb : Tag S d T → (Tag S d T → ℝ) → LF S d T
  | .gh _ p', _ => hF x p'
  | .sc t _ q, m => (sdF η dl m t).K q
  | .aa t r _ p, m => if r.val < t.val then (sdF η dl m t).A p else 0
  | .fm t p, m => (sdF η dl m t).Y p
  | .yy t r _ p, m => if r.val < t.val then (sdF η dl m t).gy p else 0
  | .dp t _ q, m => (sdF η dl m t).V q
  | _, _ => 0

/-- The attention program as a linear-coefficient program. -/
def attnSpec : Spec (Tag S d T) 4 where
  use := attnUse
  cst := attnCst
  inp := attnInp x η dl
  pa := attnPa x η dl
  pb := attnPb x η dl

end TensorEngine.Programs.AttnNet
