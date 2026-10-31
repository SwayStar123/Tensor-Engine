/- The executed L-layer pre-norm transformer (plan §1.1), its shipped-Adam training run and its observables, all built
   from the executed ops and their executed backward maps (width n = d_model = head_dim = d_ff; S positions):
     x_0p = linear 1 E x_p,
     a_lp = rmsnormGain εN γA_l x_lp,  Q/K/V^{lh}_p = linear (1/√n) W_{Q/K/V}^{lh} a_lp,
     s^{lh} = contract (1/n) Q K,  P^{lh} = causalSoftmax s^{lh},  A^{lh} = attendMap P V,
     y_lp = residualAdd x_lp (Σ_h linear (1/√n) W_O^{lh} A^{lh}_p) (c₀/L),
     b_lp = rmsnormGain εN γM_l y_lp,  h_lp = linear (1/√n) U_l b_lp,
     x_{l+1,p} = residualAdd y_lp (linear (1/√n) D_l (act h_lp)) (c₀/L),
     z_p = rmsnormGain εN γF x_Lp,  f_p = linear (1/n) R z_p ∈ ℝ^O,  loss Σ_p ℓ_p(f_p).
   The head sum is the merged-head W_o (`Heads.merge_linear`). head_dim = d_model = d_ff = n is a fixed-ratio instance
   of the engine graph (W_o fan-in heads·head_dim ∝ width), so the same exponents apply. Backward: `linearT`,
   `rmsnormGainVjp`, `attendBackV` / `attendBackP`, `causalSoftmaxBack`, `contractBackA` / `contractBackB`,
   ∂/∂act = dact; parameter gradients `linearWeightVjp`, `gainVjpW`. That these are the loss gradient is a separate
   claim (plan §4 T4). Every group takes one `AttentionAdam.matrixStep` per step (vectors as n × 1 matrices) with the
   width-n lr / eps of `Cfg.lrN` / `Cfg.epsN`.
   The networks of `AttnNet`, `Heads`, `NormAdam` and `PreNormLimit` fix their input (frozen tokens or E x) and their
   backward head (ℓ' v / n), so they do not compose into blocks; the block here is written from the ops directly. -/
import TensorEngine.Ops.Attention
import TensorEngine.Ops.Elementwise
import TensorEngine.Ops.Norm
import TensorEngine.Proofs.AttentionAdam.MatrixInvariant
import TensorEngine.Proofs.Transformer.Cfg

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open Ops AttentionAdam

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

/-- One block's backward pass: the loss gradients at its input x, mid stream y, per head A, v, q, k, at the norm
    outputs a, b and the pre-activation hid, and of its parameters. -/
structure BlockGrad (c : Cfg) (n : ℕ) where
  dx : Fin c.S → Fin n → ℝ
  dy : Fin c.S → Fin n → ℝ
  dA : Fin c.H → Fin c.S → Fin n → ℝ
  dv : Fin c.H → Fin c.S → Fin n → ℝ
  dq : Fin c.H → Fin c.S → Fin n → ℝ
  dk : Fin c.H → Fin c.S → Fin n → ℝ
  da : Fin c.S → Fin n → ℝ
  db : Fin c.S → Fin n → ℝ
  dh : Fin c.S → Fin n → ℝ
  gq : Fin c.H → Fin n → Fin n → ℝ
  gk : Fin c.H → Fin n → Fin n → ℝ
  gv : Fin c.H → Fin n → Fin n → ℝ
  go : Fin c.H → Fin n → Fin n → ℝ
  gup : Fin n → Fin n → ℝ
  gdown : Fin n → Fin n → ℝ
  gainA : Fin n → ℝ
  gainM : Fin n → ℝ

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

/-- ∂L/∂z_p. -/
def gz (p : Fin c.S) : Fin n → ℝ := linearT (1 / (n : ℝ)) W.R (c.dl p (W.f p))

/-- The backward pass of block l from its forward pass fw and the gradient g at its output. -/
def blockBack (l : Fin c.L) (fw : Block c n) (g : Fin c.S → Fin n → ℝ) : BlockGrad c n :=
  let gD := fun p i => c.res * g p i
  let dh := fun p j => linearT (1 / Real.sqrt n) (W.W (.down l)) (gD p) j * c.dact (fw.hid p j)
  let db := fun p => linearT (1 / Real.sqrt n) (W.W (.up l)) (dh p)
  let dy := fun p i => g p i + rmsnormGainVjp c.εN (W.gM l) (db p) (fw.y p) i
  let gO := fun p i => c.res * dy p i
  let dA := fun h p => linearT (1 / Real.sqrt n) (W.W (.o l h)) (gO p)
  let dv := fun h => attendBackV (fw.P h) (dA h)
  let gS := fun h => causalSoftmaxBack (fw.sc h) (attendBackP (dA h) (fw.v h))
  let dq := fun h => contractBackA (1 / (n : ℝ)) (gS h) (fw.k h)
  let dk := fun h => contractBackB (1 / (n : ℝ)) (gS h) (fw.q h)
  let da := fun p i => ∑ h, (linearT (1 / Real.sqrt n) (W.W (.q l h)) (dq h p) i
    + linearT (1 / Real.sqrt n) (W.W (.k l h)) (dk h p) i + linearT (1 / Real.sqrt n) (W.W (.v l h)) (dv h p) i)
  { dx := fun p i => dy p i + rmsnormGainVjp c.εN (W.gA l) (da p) (fw.x p) i
    dy, dA, dv, dq, dk, da, db, dh
    gq := fun h => linearWeightVjp (1 / Real.sqrt n) (dq h) fw.a
    gk := fun h => linearWeightVjp (1 / Real.sqrt n) (dk h) fw.a
    gv := fun h => linearWeightVjp (1 / Real.sqrt n) (dv h) fw.a
    go := fun h => linearWeightVjp (1 / Real.sqrt n) gO (fw.A h)
    gup := linearWeightVjp (1 / Real.sqrt n) dh fw.b
    gdown := linearWeightVjp (1 / Real.sqrt n) gD fun p j => c.act (fw.hid p j)
    gainA := gainVjpW da fun p => rmsnorm c.εN (fw.x p)
    gainM := gainVjpW db fun p => rmsnorm c.εN (fw.y p) }

/-- ∂L/∂x_l: through block l for l < L, through the final norm otherwise. -/
def gstream (l : ℕ) : Fin c.S → Fin n → ℝ :=
  if h : l < c.L then (W.blockBack ⟨l, h⟩ (W.fwd ⟨l, h⟩) (gstream (l + 1))).dx
  else fun p => rmsnormGainVjp c.εN W.gF (W.gz p) (W.x (Fin.last c.L) p)
termination_by c.L - l

/-- The backward pass of block l. -/
def bwd (l : Fin c.L) : BlockGrad c n := W.blockBack l (W.fwd l) (W.gstream (l + 1))

/-- The gradient of matrix m. -/
def gradW : Mat c.L c.H → Fin n → Fin n → ℝ
  | .q l h => (W.bwd l).gq h
  | .k l h => (W.bwd l).gk h
  | .v l h => (W.bwd l).gv h
  | .o l h => (W.bwd l).go h
  | .up l => (W.bwd l).gup
  | .down l => (W.bwd l).gdown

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

/-! ### Training -/

/-- The Adam state of every group (vectors as n × 1 matrices). -/
structure State (c : Cfg) (n : ℕ) where
  E : MatrixState n c.d
  W : Mat c.L c.H → MatrixState n n
  gA : Fin c.L → MatrixState n 1
  gM : Fin c.L → MatrixState n 1
  gF : MatrixState n 1
  R : MatrixState c.O n

/-- The weights of a state. -/
def State.weights (M : State c n) : Weights c n :=
  ⟨M.E.weight, fun m => (M.W m).weight, fun l i => (M.gA l).weight i 0, fun l i => (M.gM l).weight i 0,
    fun i => M.gF.weight i 0, M.R.weight⟩

/-- Zero Adam moments at the weights W₀. -/
def State.init (W₀ : Weights c n) : State c n :=
  ⟨matrixInit W₀.E, fun m => matrixInit (W₀.W m), fun l => matrixInit fun i _ => W₀.gA l i,
    fun l => matrixInit fun i _ => W₀.gM l i, matrixInit fun i _ => W₀.gF i, matrixInit W₀.R⟩

/-- Step s (0-based): every group takes one shipped Adam step on its gradient at the current weights. -/
def State.step (s : ℕ) (M : State c n) : State c n :=
  let W := M.weights
  { E := matrixStep (c.adam n .embed) (c.lrN n .embed) s (linearWeightVjp 1 (W.gstream 0) c.x) M.E
    W := fun m => matrixStep (c.adam n (.mat m)) (c.lrN n (.mat m)) s (W.gradW m) (M.W m)
    gA := fun l => matrixStep (c.adam n (.gainA l)) (c.lrN n (.gainA l)) s (fun i _ => (W.bwd l).gainA i) (M.gA l)
    gM := fun l => matrixStep (c.adam n (.gainM l)) (c.lrN n (.gainM l)) s (fun i _ => (W.bwd l).gainM i) (M.gM l)
    gF := matrixStep (c.adam n .gainF) (c.lrN n .gainF) s
      (fun i _ => gainVjpW W.gz (fun p => rmsnorm c.εN (W.x (Fin.last c.L) p)) i) M.gF
    R := matrixStep (c.adam n .readout) (c.lrN n .readout) s
      (linearWeightVjp (1 / (n : ℝ)) (fun p => c.dl p (W.f p)) W.z) M.R }

/-- The training run from the weights W₀. -/
def run (W₀ : Weights c n) : ℕ → State c n
  | 0 => State.init W₀
  | t + 1 => (run W₀ t).step t

/-! ### The network's own initialization -/

/-- The randomly initialised entries at width n: the embedding, the matrices, the readout. -/
abbrev Ent (c : Cfg) (n : ℕ) : Type := (Fin n × Fin c.d) ⊕ (Mat c.L c.H × Fin n × Fin n) ⊕ (Fin c.O × Fin n)

/-- The weights with entries θ and every gain 1. -/
def initW (θ : Ent c n → ℝ) : Weights c n :=
  ⟨fun i a => θ (.inl (i, a)), fun m i j => θ (.inr (.inl (m, i, j))), fun _ _ => 1, fun _ _ => 1, fun _ => 1,
    fun o i => θ (.inr (.inr (o, i)))⟩

/-- The weights after t steps from the init θ. -/
def netW (θ : Ent c n → ℝ) (t : ℕ) : Weights c n := (run (initW θ) t).weights

/-! ### Width-n fields -/

/-- The width-n fields: streams, block intermediates, final norm output, gains, readout rows and n times the loss
    gradients at x, y, A, v, q, k, a, b, hid and z. -/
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
  | .dx l p => fun i => n * W.gstream l p i
  | .dy l p => fun i => n * (W.bwd l).dy p i
  | .dA l h p => fun i => n * (W.bwd l).dA h p i
  | .dv l h p => fun i => n * (W.bwd l).dv h p i
  | .dq l h p => fun i => n * (W.bwd l).dq h p i
  | .dk l h p => fun i => n * (W.bwd l).dk h p i
  | .da l p => fun i => n * (W.bwd l).da p i
  | .db l p => fun i => n * (W.bwd l).db p i
  | .dh l p => fun i => n * (W.bwd l).dh p i
  | .dz p => fun i => n * W.gz p i

end TensorEngine.Programs.Transformer
