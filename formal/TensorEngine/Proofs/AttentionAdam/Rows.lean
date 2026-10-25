/- Row functions, executed events and the executed GenX program of Adam-trained attention.

   Network (`AttnNet`, trained by `AttentionAdam.run`): frozen tokens H_p = Σ_c x_pc u_c, one causal head, W_Q, W_K,
   W_V, W_O (n × n, forward multiplier 1/√n), scores ⟨Q_p, K_q⟩_n, readout f_p = ⟨v, Y_p⟩_n. The shipped Adam runs
   with lr η/√n, eps ε/(n√n) on the four matrices and lr η, eps ε/n on v (`lrv`, `epsv`; gradient entries Θ(1/(n√n))
   and Θ(1/n)). Every scaled quantity of the run is a row function of the G-vars u and the events z of one row
   (`hR`, `xR`, `aR`, `yR`, `vR`, `gyR`, `gAR`, `gVR`, `gQR`, `gKR`; the signals are n times the true gradients):
     Q/K/V_tp = g^(fw μ p) − η zf_(μ,t,p),  A_tp = Σ_q P_tpq V_tq,  Y_tp = g^(fo t p) − η zf_(3,t,p),
     v_t = v_0 − η Σ_(s<t) adS(Σ_p ℓ_p'(f_rp) Y_rp, r ≤ s),  gy_tp = ℓ_p'(f_tp) v_t,  gA_tp = ℓ_p'(f_tp) (g^(bo t) − η za_t),
     gV_tq = Σ_p P_tpq gA_tp,  gQ_tp = Σ_k dS_tpk K_tk,  gK_tq = Σ_p dS_tpq Q_tp,
   with P_t the causal softmax of the score moments and dS_t its backward on the moments ⟨gA_tp, V_tq⟩_n. The
   events are exact finite-n averages over the rows (`evSlot`): the OUTER events of a matrix μ (left signal `lft`,
   right input `rgt`, Adam update qM_ij(s) = adS(Σ_p lft_rp,i rgt_rp,j, r ≤ s), an entrywise nonlinearity of two
   rows), zf_(μ,t,p),i = (1/n) Σ_j (Σ_(s<t) qM_ij(s)) rgt_tp,j and za_t,j = (1/n) Σ_l (Σ_(s<t) qM_lj(s)) v_t,l
   for W_O transposed (W_Oᵀ gy_tp = ℓ_p'(f_tp) W_Oᵀ v_t), and the moments (1/n) Σ_l psi(row l): the scores, the outputs f_tp and ⟨gA_tp, V_tq⟩_n. -/
import TensorEngine.Proofs.AttentionAdam.Layout
import TensorEngine.Proofs.AttentionAdam.Run

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

/-- The problem: Adam's hyperparameters (only η, β₁, β₂, ε of `AdamMlp.Cfg` are read), the loss derivatives ℓ_p'
    and the token inputs x_p ∈ ℝ^d. -/
structure Cfg (S d : ℕ) where
  adam : AdamMlp.Cfg
  dl : Fin S → ℝ → ℝ
  x : Fin S → Fin d → ℝ

variable {S d : ℕ} (c : Cfg S d)

/-! ### Row functions of a row u (G-vars by index) and its events z (by index) -/

section Row

variable (u z : ℕ → ℝ)

def hR (p : Fin S) : ℝ := ∑ a, c.x p a * u (idx (.emb a : Slot S d))

/-- Q, K, V (μ = 0, 1, 2) at step t. -/
def xR (μ : Fin 3) (t : ℕ) (p : Fin S) : ℝ :=
  u (idx (.fw μ p : Slot S d)) - c.adam.η * z (idx (.zf μ.castSucc t p : Slot S d))

def scR (t : ℕ) (p q : Fin S) : ℝ := z (idx (.sc t p q : Slot S d))

/-- The attention weights. -/
def pR (t : ℕ) (p q : Fin S) : ℝ := causalSoftmaxRow p (fun k => scR (d := d) z t p k) q

def aR (t : ℕ) (p : Fin S) : ℝ := ∑ q, pR (d := d) z t p q * xR c u z 2 t q

def yR (t : ℕ) (p : Fin S) : ℝ := u (idx (.fo t p : Slot S d)) - c.adam.η * z (idx (.zf 3 t p : Slot S d))

/-- The outputs. -/
def fR (t : ℕ) (p : Fin S) : ℝ := z (idx (.fm t p : Slot S d))

/-- n times the readout gradient. -/
def gvR (r : ℕ) : ℝ := ∑ p, c.dl p (fR (d := d) z r p) * yR c u z r p

def vR (t : ℕ) : ℝ :=
  u (idx (.rd : Slot S d)) - c.adam.η * ∑ s : Fin t, AdamMlp.adS c.adam (fun r : Fin (s + 1) => gvR c u z r)

def gyR (t : ℕ) (p : Fin S) : ℝ := c.dl p (fR (d := d) z t p) * vR c u z t

/-- n times ∂L/∂A_tp = ℓ_p'(f_tp) W_O,tᵀ v_t/√n. -/
def gAR (t : ℕ) (p : Fin S) : ℝ :=
  c.dl p (fR (d := d) z t p) * (u (idx (.bo t : Slot S d)) - c.adam.η * z (idx (.za t : Slot S d)))

/-- The score signal: the softmax backward of the moments ⟨gA_tp, V_tk⟩_n. -/
def dSR (t : ℕ) (p q : Fin S) : ℝ :=
  causalSoftmaxBackRow p (fun k => scR (d := d) z t p k) (fun k => z (idx (.dp t p k : Slot S d))) q

def gVR (t : ℕ) (q : Fin S) : ℝ := ∑ p, pR (d := d) z t p q * gAR c u z t p
def gQR (t : ℕ) (p : Fin S) : ℝ := ∑ k, dSR (d := d) z t p k * xR c u z 1 t k
def gKR (t : ℕ) (q : Fin S) : ℝ := ∑ p, dSR (d := d) z t p q * xR c u z 0 t p

/-- The left (output-side) signal of matrix μ's gradient: gQ, gK, gV, gy. -/
def lft (μ : Fin 4) (r : ℕ) (p : Fin S) : ℝ := ![gQR c u z r p, gKR c u z r p, gVR c u z r p, gyR c u z r p] μ

/-- The right (input-side) factor of matrix μ's gradient: H, H, H, A. -/
def rgt (μ : Fin 4) (r : ℕ) (p : Fin S) : ℝ := ![hR c u p, hR c u p, hR c u p, aR c u z r p] μ

lemma lft_zero (r : ℕ) (p : Fin S) : lft c u z 0 r p = gQR c u z r p := rfl
lemma lft_one (r : ℕ) (p : Fin S) : lft c u z 1 r p = gKR c u z r p := rfl
lemma lft_two (r : ℕ) (p : Fin S) : lft c u z 2 r p = gVR c u z r p := rfl
lemma lft_three (r : ℕ) (p : Fin S) : lft c u z 3 r p = gyR c u z r p := rfl
lemma rgt_zero (r : ℕ) (p : Fin S) : rgt c u z 0 r p = hR c u p := rfl
lemma rgt_one (r : ℕ) (p : Fin S) : rgt c u z 1 r p = hR c u p := rfl
lemma rgt_two (r : ℕ) (p : Fin S) : rgt c u z 2 r p = hR c u p := rfl
lemma rgt_three (r : ℕ) (p : Fin S) : rgt c u z 3 r p = aR c u z r p := rfl

end Row

/-- The input of a slot: H_p for the uses of W_Q, W_K, W_V, A_tp and v_t for those of W_O, 1 otherwise. -/
def phiSlot : Slot S d → (ℕ → ℝ) → (ℕ → ℝ) → ℝ
  | .fw _ p, u, _ => hR c u p
  | .fo t p, u, z => aR c u z t p
  | .bo t, u, z => vR c u z t
  | _, _, _ => 1

/-- The summand of a moment slot: the scores, the outputs and ⟨gA_tp, V_tq⟩_n; 0 otherwise. -/
def psiSlot : Slot S d → (ℕ → ℝ) → (ℕ → ℝ) → ℝ
  | .sc t p q, u, z => xR c u z 0 t p * xR c u z 1 t q
  | .fm t p, u, z => vR c u z t * yR c u z t p
  | .dp t p q, u, z => gAR c u z t p * xR c u z 2 t q
  | _, _, _ => 0

def phiRow (k : ℕ) (u z : ℕ → ℝ) : ℝ := match dec (S := S) (d := d) k with
  | some s => phiSlot c s u z
  | none => 1

/-! ### The executed events: exact averages over the n rows -/

section Exec

variable {n : ℕ}

/-- The (scaled) Adam update of entry (i, j) of matrix μ after step s. -/
def qM (μ : Fin 4) (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (s : ℕ) : ℝ :=
  AdamMlp.adS c.adam (fun r : Fin (s + 1) => ∑ p, lft c (A i) (Z i) μ r p * rgt c (A j) (Z j) μ r p)

/-- The value of a slot's event at every row, from the rows A and the events Z. -/
def evSlot (A Z : Fin n → ℕ → ℝ) : Slot S d → Fin n → ℝ
  | .zf μ t p => fun i => (∑ j, (∑ s : Fin t, qM c μ A Z i j s) * rgt c (A j) (Z j) μ t p) / n
  | .za t => fun i => (∑ l, (∑ s : Fin t, qM c 3 A Z l i s) * vR c (A l) (Z l) t) / n
  | s => fun _ => (∑ l, psiSlot c s (A l) (Z l)) / n

def evExec (A Z : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ := match dec (S := S) (d := d) e with
  | some s => evSlot c A Z s
  | none => 0

/-- The executed events (each reads the earlier ones only). -/
def execZ (A : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ :=
  evExec c A (fun i e' => if _h : e' < e then execZ A e' i else 0) e
termination_by e
decreasing_by exact _h

/-- The executed program's input map: instruction a reads the rows of the first a G-vars and their events. -/
def Xexec : InMap := fun {_} a G j => phiRow c a (eg (G j)) (fun e => execZ c (fun i => eg (G i)) e j)

end Exec

/-! ### The executed program and the network read from its arrays -/

section Run

variable (T : ℕ) {n : ℕ}

/-- The executed program's G-vars. -/
abbrev aG (Ws : Idx (K S d T + 4) n → ℝ) : Fin n → Fin (K S d T) → ℝ :=
  GenX.gvarsT (aMat S d T) (aTr S d) (Xexec c) n (K S d T) Ws

abbrev aA (Ws : Idx (K S d T + 4) n → ℝ) : Fin n → ℕ → ℝ := fun i => eg (aG c T Ws i)

abbrev aZ (Ws : Idx (K S d T + 4) n → ℝ) : Fin n → ℕ → ℝ := fun i e => execZ c (aA c T Ws) e i

/-- The tokens H_p,i = Σ_c x_pc u_c,i from the embedding G-vars. -/
def Htok (Ws : Idx (K S d T + 4) n → ℝ) : Fin S → Fin n → ℝ := fun p i => hR c (aA c T Ws i) p

/-- The initial weights: W_Q, W_K, W_V, W_O are matrices 0-3, v_0 is the G-var of `rd`. -/
def W0 (Ws : Idx (K S d T + 4) n → ℝ) : AttnNet.NW n where
  WQ := blk Ws ⟨0, by omega⟩
  WK := blk Ws ⟨1, by omega⟩
  WV := blk Ws ⟨2, by omega⟩
  WO := blk Ws ⟨3, by omega⟩
  v := fun i => aA c T Ws i (idx (.rd : Slot S d))

variable (n) in
/-- The μP learning rates (W_Q, W_K, W_V, W_O, v). -/
def lrv : Fin 5 → ℝ := fun u => if u = 4 then c.adam.η else c.adam.η / Real.sqrt n

variable (n) in
/-- The μP epsilons. -/
def epsv : Fin 5 → ℝ := fun u => if u = 4 then c.adam.ε / n else c.adam.ε / (n * Real.sqrt n)

/-- The executed Adam run from the program's arrays. -/
def exRun (Ws : Idx (K S d T + 4) n → ℝ) (t : ℕ) : State n :=
  run c.adam (lrv c n) (epsv c n) c.dl (Htok c T Ws) (W0 c T Ws) t

end Run

end TensorEngine.Programs.AttentionAdam.Prog
