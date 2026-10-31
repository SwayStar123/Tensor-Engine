/- One realisation of the pre-norm attention block of the rule model's `Attn.ops` / `AttnHd.ops` (tokens → embed → ln →
   W_q, W_k, W_v → scores → probs → attn → merge → W_o → res → ln_f → unembed), with its training state, at fixed sizes:
   a vocabulary of V tokens, d_model = H·D read as H heads of D coordinates, T positions with the representative query
   row `qr` attending every key (the causal row of the last position).

   The hybrid base point (round 4's convention): every matrix at its init W0, every norm gain at a base value Γ (any
   vector; the init gain 1 at initialisation), the activations of that point. A trained matrix carries its grown part G
   (the sum of its earlier steps) and its step ΔW; a gain its step ΔΓ. The changes are the MODEL's channel
   decomposition (shared 0, local 1, prop 2, prop_grown 3): a linear op's as in `linearChange` (Link7.lean: shared
   kΔWx + kΔWdx_S + kGdx_S, local kW0dx_L + kGdx_L + kW0dx_S, prop kW0dx_P + kW0dx_G, prop_grown kGdx_P + kGdx_G; it
   drops ΔWdx_L, ΔWdx_P, ΔWdx_G and Gx); every other op's
   change in channel c is the op executed at its inputs moved by their channel-c changes minus the op at the base point
   (the norms' gains move by their step in the shared channel only). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.Det

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

/-- The one-hot encoding of token t. -/
def onehot {V : ℕ} (t : Fin V) : Fin V → ℝ := fun j => if j = t then 1 else 0

/-- The model's channel decomposition of a linear op's change (`linearChange`, one realisation). -/
noncomputable def lchg {m nn : ℕ} (k : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ) (x : Fin nn → ℝ)
    (dx : Fin 4 → Fin nn → ℝ) : Fin 4 → Fin m → ℝ
  | 0 => fun i => linear k ΔW x i + linear k ΔW (dx 0) i + linear k G (dx 0) i
  | 1 => fun i => linear k W0 (dx 1) i + linear k G (dx 1) i + linear k W0 (dx 0) i
  | 2 => fun i => linear k W0 (dx 2) i + linear k W0 (dx 3) i
  | 3 => fun i => linear k G (dx 2) i + linear k G (dx 3) i

/-- A norm's change in channel c: the input moves by dx_c, the gain by its step in the shared channel. -/
noncomputable def nchg {n : ℕ} (eps : ℝ) (G dG x : Fin n → ℝ) (dx : Fin 4 → Fin n → ℝ) (c : Fin 4) :
    Fin n → ℝ :=
  fun i => rmsnormGain eps (fun j => G j + (if c = 0 then dG j else 0)) (fun j => x j + dx c j) i
    - rmsnormGain eps G x i

/-- The graph input's change: none. -/
def noIn {V : ℕ} : Fin 4 → Fin V → ℝ := fun _ _ => 0

/-- The head of a coordinate of a vector of size H·D. -/
def headOf {H D : ℕ} (i : Fin (H * D)) : Fin H := (finProdFinEquiv.symm i).1

/-- One realisation of the attention block and its training state. -/
structure Inst (V H D T : ℕ) where
  tok : Fin T → Fin V
  qr : Fin T
  ke : ℝ
  We : Fin (H * D) → Fin V → ℝ
  Ge : Fin (H * D) → Fin V → ℝ
  dWe : Fin (H * D) → Fin V → ℝ
  eps : ℝ
  Γ : Fin (H * D) → ℝ
  dΓ : Fin (H * D) → ℝ
  kq : ℝ
  Wq : Fin (H * D) → Fin (H * D) → ℝ
  Gq : Fin (H * D) → Fin (H * D) → ℝ
  dWq : Fin (H * D) → Fin (H * D) → ℝ
  kk : ℝ
  Wk : Fin (H * D) → Fin (H * D) → ℝ
  Gk : Fin (H * D) → Fin (H * D) → ℝ
  dWk : Fin (H * D) → Fin (H * D) → ℝ
  kv : ℝ
  Wv : Fin (H * D) → Fin (H * D) → ℝ
  Gv : Fin (H * D) → Fin (H * D) → ℝ
  dWv : Fin (H * D) → Fin (H * D) → ℝ
  κ : ℝ
  ko : ℝ
  Wo : Fin (H * D) → Fin (H * D) → ℝ
  Go : Fin (H * D) → Fin (H * D) → ℝ
  dWo : Fin (H * D) → Fin (H * D) → ℝ
  epsf : ℝ
  Γf : Fin (H * D) → ℝ
  dΓf : Fin (H * D) → ℝ
  ku : ℝ
  Wu : Fin V → Fin (H * D) → ℝ
  Gu : Fin V → Fin (H * D) → ℝ
  dWu : Fin V → Fin (H * D) → ℝ

namespace Inst

variable {V H D T : ℕ} (I : Inst V H D T)

/-- tokens (one-hot), position s. -/
def x (s : Fin T) : Fin V → ℝ := onehot (I.tok s)

/-- embed, position s, and its change. -/
noncomputable def h (s : Fin T) : Fin (H * D) → ℝ := linear I.ke I.We (I.x s)
noncomputable def dh (c : Fin 4) (s : Fin T) : Fin (H * D) → ℝ := lchg I.ke I.We I.Ge I.dWe (I.x s) noIn c

/-- ln, position s, and its change. -/
noncomputable def xh (s : Fin T) : Fin (H * D) → ℝ := rmsnormGain I.eps I.Γ (I.h s)
noncomputable def dxh (c : Fin 4) (s : Fin T) : Fin (H * D) → ℝ :=
  nchg I.eps I.Γ I.dΓ (I.h s) (fun c => I.dh c s) c

/-- W_q at the query row, W_k and W_v at every position, and their changes. -/
noncomputable def q : Fin (H * D) → ℝ := linear I.kq I.Wq (I.xh I.qr)
noncomputable def dq (c : Fin 4) : Fin (H * D) → ℝ := lchg I.kq I.Wq I.Gq I.dWq (I.xh I.qr) (fun c => I.dxh c I.qr) c
noncomputable def k (s : Fin T) : Fin (H * D) → ℝ := linear I.kk I.Wk (I.xh s)
noncomputable def dk (c : Fin 4) (s : Fin T) : Fin (H * D) → ℝ :=
  lchg I.kk I.Wk I.Gk I.dWk (I.xh s) (fun c => I.dxh c s) c
noncomputable def v (s : Fin T) : Fin (H * D) → ℝ := linear I.kv I.Wv (I.xh s)
noncomputable def dv (c : Fin 4) (s : Fin T) : Fin (H * D) → ℝ :=
  lchg I.kv I.Wv I.Gv I.dWv (I.xh s) (fun c => I.dxh c s) c

/-- scores of the query row: head h, key s (`Ops.contract` per head with the multiplier κ), and their change. -/
noncomputable def S (hd : Fin H) (s : Fin T) : ℝ := I.κ * headDot I.q (I.k s) hd
noncomputable def dS (c : Fin 4) (hd : Fin H) (s : Fin T) : ℝ :=
  I.κ * headDot (fun i => I.q i + I.dq c i) (fun i => I.k s i + I.dk c s i) hd - I.S hd s

/-- probs: the causal softmax row of the query row, per head, and its change. -/
noncomputable def P (hd : Fin H) (s : Fin T) : ℝ := causalSoftmaxRow I.qr (fun s' => I.S hd s') s
noncomputable def dP (c : Fin 4) (hd : Fin H) (s : Fin T) : ℝ :=
  causalSoftmaxRow I.qr (fun s' => I.S hd s' + I.dS c hd s') s - I.P hd s

/-- attn (= merge, the reshape to d_model): Z_(h,o) = Σ_s P_(h,s) v_s(h,o), and its change. -/
noncomputable def Z : Fin (H * D) → ℝ := fun i => ∑ s, I.P (headOf i) s * I.v s i
noncomputable def dZ (c : Fin 4) : Fin (H * D) → ℝ :=
  fun i => ∑ s, (I.P (headOf i) s + I.dP c (headOf i) s) * (I.v s i + I.dv c s i) - I.Z i

/-- W_o, and its change. -/
noncomputable def o : Fin (H * D) → ℝ := linear I.ko I.Wo I.Z
noncomputable def dO (c : Fin 4) : Fin (H * D) → ℝ := lchg I.ko I.Wo I.Go I.dWo I.Z I.dZ c

/-- res = embed (query row) + W_o, and its change. -/
noncomputable def res : Fin (H * D) → ℝ := fun i => I.h I.qr i + I.o i
noncomputable def dres (c : Fin 4) : Fin (H * D) → ℝ := fun i => I.dh c I.qr i + I.dO c i

/-- ln_f, and its change. -/
noncomputable def y : Fin (H * D) → ℝ := rmsnormGain I.epsf I.Γf I.res
noncomputable def dy (c : Fin 4) : Fin (H * D) → ℝ := nchg I.epsf I.Γf I.dΓf I.res I.dres c

/-- unembed (logits), and its change. -/
noncomputable def lg : Fin V → ℝ := linear I.ku I.Wu I.y
noncomputable def dlg (c : Fin 4) : Fin V → ℝ := lchg I.ku I.Wu I.Gu I.dWu I.y I.dy c

end Inst

/-- The mean square of a heads × keys array (scores, probs). -/
noncomputable def msHT {H T : ℕ} (A : Fin H → Fin T → ℝ) : ℝ := (∑ hd, ∑ s, A hd s ^ 2) / ((H : ℝ) * T)

end TensorEngine.Rules.TrainedAttn
