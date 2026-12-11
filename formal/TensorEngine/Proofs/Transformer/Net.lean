/- The executed L-layer pre-norm transformer and its Adam training run (width n = d_model = head_dim = d_ff;
   S positions):
     x_0p = linear 1 E x_p,
     a_lp = rmsnormGain εN γA_l x_lp,  Q/K/V^{lh}_p = linear (1/√n) W_{Q/K/V}^{lh} a_lp,
     s^{lh} = contract (1/n) Q K,  P^{lh} = causalSoftmax s^{lh},  A^{lh} = attendMap P V,
     y_lp = residualAdd x_lp (Σ_h linear (1/√n) W_O^{lh} A^{lh}_p) (c₀/L),
     b_lp = rmsnormGain εN γM_l y_lp,  h_lp = linear (1/√n) U_l b_lp,
     x_{l+1,p} = residualAdd y_lp (linear (1/√n) D_l (act h_lp)) (c₀/L),
     z_p = rmsnormGain εN γF x_Lp,  f_p = linear (1/n) R z_p ∈ ℝ^O,  loss Σ_p ℓ_p(f_p) of the forward network.
   The head sum is the merged-head W_o (`Heads.merge_linear`). head_dim = d_model = d_ff = n is a fixed-ratio instance
   of the engine graph (W_o fan-in heads·head_dim ∝ width), so the same exponents apply. Training is the run of the
   AdamNet network `tfNet c` (`Spec.lean`) from the init θ (`netState`): embedding columns, gains and readout rows are
   its vector parameters, and `netW` reads the weights from its state. The backward fields (`Fld.dx` …) are the IR's
   backward rows (adjoints) at that state; they are not claimed to be loss derivatives. `Gradient.lean` proves that
   the parameter gradients built from them are the loss gradient of this forward network, under its hypotheses. -/
import TensorEngine.Proofs.Transformer.Spec

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet Ops

variable {c : Cfg} {n : ℕ}

/-- The weights at width n. -/
structure Weights (c : Cfg) (n : ℕ) where
  E : Fin n → Fin c.d → ℝ
  W : Mat c.L c.H → Fin n → Fin n → ℝ
  gA : Fin c.L → Fin n → ℝ
  gM : Fin c.L → Fin n → ℝ
  gF : Fin n → ℝ
  R : Fin c.O → Fin n → ℝ

/-- The forward intermediates of one block: input x, attention norm a, per head q, k, v, scores, weights and output A,
    the mid stream y, MLP norm b, pre-activation hid and the block output. -/
structure Block (c : Cfg) (n : ℕ) where
  x : Fin c.S → Fin n → ℝ
  a : Fin c.S → Fin n → ℝ
  q : Fin c.H → Fin c.S → Fin n → ℝ
  k : Fin c.H → Fin c.S → Fin n → ℝ
  v : Fin c.H → Fin c.S → Fin n → ℝ
  sc : Fin c.H → Fin c.S → Fin c.S → ℝ
  P : Fin c.H → Fin c.S → Fin c.S → ℝ
  A : Fin c.H → Fin c.S → Fin n → ℝ
  y : Fin c.S → Fin n → ℝ
  b : Fin c.S → Fin n → ℝ
  hid : Fin c.S → Fin n → ℝ
  out : Fin c.S → Fin n → ℝ

namespace Weights

variable (W : Weights c n)

/-- Block l on the stream x. -/
def block (l : Fin c.L) (x : Fin c.S → Fin n → ℝ) : Block c n :=
  let a := fun p => rmsnormGain c.εN (W.gA l) (x p)
  let q := fun h p => linear (1 / Real.sqrt n) (W.W (.q l h)) (a p)
  let k := fun h p => linear (1 / Real.sqrt n) (W.W (.k l h)) (a p)
  let v := fun h p => linear (1 / Real.sqrt n) (W.W (.v l h)) (a p)
  let sc := fun h => contract (1 / (n : ℝ)) (q h) (k h)
  let P := fun h => causalSoftmax (sc h)
  let A := fun h => attendMap (P h) (v h)
  let y := fun p i => residualAdd (x p i) (∑ h, linear (1 / Real.sqrt n) (W.W (.o l h)) (A h p) i) c.res
  let b := fun p => rmsnormGain c.εN (W.gM l) (y p)
  let hid := fun p => linear (1 / Real.sqrt n) (W.W (.up l)) (b p)
  let out := fun p i =>
    residualAdd (y p i) (linear (1 / Real.sqrt n) (W.W (.down l)) (fun j => c.act (hid p j)) i) c.res
  ⟨x, a, q, k, v, sc, P, A, y, b, hid, out⟩

/-- The stream x_l (l ≤ L). -/
def stream : (l : ℕ) → l ≤ c.L → Fin c.S → Fin n → ℝ
  | 0, _ => fun p => linear 1 W.E (c.x p)
  | l + 1, hl => (W.block ⟨l, hl⟩ (stream l (Nat.le_of_succ_le hl))).out

/-- The stream x_l. -/
def x (l : Fin (c.L + 1)) : Fin c.S → Fin n → ℝ := W.stream l (Nat.lt_succ_iff.1 l.2)

/-- The forward pass of block l. -/
def fwd (l : Fin c.L) : Block c n := W.block l (W.x l.castSucc)

/-- The final norm's output z_p. -/
def z (p : Fin c.S) : Fin n → ℝ := rmsnormGain c.εN W.gF (W.x (Fin.last c.L) p)

/-- The outputs f_p ∈ ℝ^O. -/
def f (p : Fin c.S) : Fin c.O → ℝ := linear (1 / (n : ℝ)) W.R (W.z p)

/-- The input of matrix m at position p (its forward use). -/
def matIn : Mat c.L c.H → Fin c.S → Fin n → ℝ
  | .q l _ => (W.fwd l).a
  | .k l _ => (W.fwd l).a
  | .v l _ => (W.fwd l).a
  | .o l h => (W.fwd l).A h
  | .up l => (W.fwd l).b
  | .down l => fun p j => c.act ((W.fwd l).hid p j)

end Weights

/-- The output dimension of a group's op: O for the readout, n otherwise. -/
def ownDim (c : Cfg) (n : ℕ) : Group c.L c.H → ℕ
  | .readout => c.O
  | _ => n

/-- The own update of group g at position p from weights W₀ to W: the group's op applied to the parameter change at
    W's input to it (ΔE x_p, ΔW in/√n, Δγ ⊙ rmsnorm(in), ΔR z_p/n). -/
def Weights.own (W₀ W : Weights c n) : (g : Group c.L c.H) → Fin c.S → Fin (ownDim c n g) → ℝ
  | .embed, p => linear 1 (W.E - W₀.E) (c.x p)
  | .mat m, p => linear (1 / Real.sqrt n) (W.W m - W₀.W m) (W.matIn m p)
  | .gainA l, p => rmsnormGain c.εN (W.gA l - W₀.gA l) ((W.fwd l).x p)
  | .gainM l, p => rmsnormGain c.εN (W.gM l - W₀.gM l) ((W.fwd l).y p)
  | .gainF, p => rmsnormGain c.εN (W.gF - W₀.gF) (W.x (Fin.last c.L) p)
  | .readout, p => linear (1 / (n : ℝ)) (W.R - W₀.R) (W.z p)

/-! ### The network's own initialization -/

/-- The randomly initialised entries at width n: the embedding, the matrices, the readout. -/
abbrev Ent (c : Cfg) (n : ℕ) : Type := (Fin n × Fin c.d) ⊕ (Mat c.L c.H × Fin n × Fin n) ⊕ (Fin c.O × Fin n)

/-- The weights with entries θ and every gain 1. -/
def initW (θ : Ent c n → ℝ) : Weights c n :=
  ⟨fun i a => θ (.inl (i, a)), fun m i j => θ (.inr (.inl (m, i, j))), fun _ _ => 1, fun _ _ => 1, fun _ => 1,
    fun o i => θ (.inr (.inr (o, i)))⟩

/-- The IR's vector parameters of the weights: embedding columns, readout rows and gains. -/
def Weights.vec (V : Weights c n) : Vec c.L c.d c.O → Fin n → ℝ
  | .emb a => fun i => V.E i a
  | .rd o => V.R o
  | .gA l => V.gA l
  | .gM l => V.gM l
  | .gF => V.gF

/-- The weights of the IR's matrices W and vector parameters w. -/
def Weights.ofIR (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) : Weights c n :=
  ⟨fun i a => w (.emb a) i, W, fun l => w (.gA l), fun l => w (.gM l), w .gF, fun o => w (.rd o)⟩

/-- The training run: the IR's (`tfNet c`) Adam run from the init θ. -/
def netState (θ : Ent c n → ℝ) : ℕ → State (Mat c.L c.H) (Vec c.L c.d c.O) n :=
  (tfNet c).run (initW θ).W (initW θ).vec

/-- The weights after t steps from the init θ. -/
def netW (θ : Ent c n → ℝ) (t : ℕ) : Weights c n := .ofIR (netState θ t).W (netState θ t).w

/-! ### Width-n fields -/

/-- The width-n fields: streams, block intermediates, final norm output, gains, readout rows and the IR's backward
    rows (adjoints) at x, y, A, v, q, k, a, b, hid and z. -/
inductive Fld (L H S O : ℕ) : Type
  | x (l : Fin (L + 1)) (p : Fin S)
  | a (l : Fin L) (p : Fin S)
  | q (l : Fin L) (h : Fin H) (p : Fin S)
  | k (l : Fin L) (h : Fin H) (p : Fin S)
  | v (l : Fin L) (h : Fin H) (p : Fin S)
  | A (l : Fin L) (h : Fin H) (p : Fin S)
  | y (l : Fin L) (p : Fin S)
  | b (l : Fin L) (p : Fin S)
  | hid (l : Fin L) (p : Fin S)
  | z (p : Fin S)
  | gainA (l : Fin L)
  | gainM (l : Fin L)
  | gainF
  | readout (o : Fin O)
  | dx (l : Fin (L + 1)) (p : Fin S)
  | dy (l : Fin L) (p : Fin S)
  | dA (l : Fin L) (h : Fin H) (p : Fin S)
  | dv (l : Fin L) (h : Fin H) (p : Fin S)
  | dq (l : Fin L) (h : Fin H) (p : Fin S)
  | dk (l : Fin L) (h : Fin H) (p : Fin S)
  | da (l : Fin L) (p : Fin S)
  | db (l : Fin L) (p : Fin S)
  | dh (l : Fin L) (p : Fin S)
  | dz (p : Fin S)

/-- The IR's row of instruction a at the weights W. -/
def Weights.row (W : Weights c n) (a : Tag c.L c.H c.S c.O) : Fin n → ℝ := (tfNet c).reW W.W W.vec (.row a)

/-- A field of the network with weights W. -/
def Weights.fld (W : Weights c n) : Fld c.L c.H c.S c.O → Fin n → ℝ
  | .x l p => W.x l p
  | .a l p => (W.fwd l).a p
  | .q l h p => (W.fwd l).q h p
  | .k l h p => (W.fwd l).k h p
  | .v l h p => (W.fwd l).v h p
  | .A l h p => (W.fwd l).A h p
  | .y l p => (W.fwd l).y p
  | .b l p => (W.fwd l).b p
  | .hid l p => (W.fwd l).hid p
  | .z p => W.z p
  | .gainA l => W.gA l
  | .gainM l => W.gM l
  | .gainF => W.gF
  | .readout o => W.R o
  | .dx l p => W.row (.dx l p)
  | .dy l p => W.row (.dy l p)
  | .dA l h p => W.row (.dA l h p)
  | .dv l h p => W.row (.dv l h p)
  | .dq l h p => W.row (.dq l h p)
  | .dk l h p => W.row (.dk l h p)
  | .da l p => W.row (.da l p)
  | .db l p => W.row (.db l p)
  | .dh l p => W.row (.dh l p)
  | .dz p => W.row (.dz p)

end TensorEngine.Programs.Transformer
