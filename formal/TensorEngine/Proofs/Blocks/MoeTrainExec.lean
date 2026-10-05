/- The executed one-step SGD run of the top-k MoE layer IS the block-local recursion (round 4, T10).

   The executed network (`mxR`, ...): width m groups, stream x (m ds coordinates), dense router R (m N × m ds),
   up W_up (m N df × m ds), down W_down (m ds × m N df), all with the fused factors of `Ops.linear` / `Ops.linearT`;
   per group j the top-k softmax gate of the logits r_j; gated hidden ĝ = g act(u); output y = W_down ĝ; readout
   f = (1/n) Σ_i y_i (n = m ds); loss (f − y*)²/2; backward ∂L/∂y = (f − y*)/n, ∂L/∂ĝ = W_downᵀ ∂L/∂y (`Ops.linearT`),
   ∂L/∂u = ∂L/∂ĝ g act'(u), ∂L/∂g_(j,e) = Σ_c ∂L/∂ĝ act(u), ∂L/∂r_j = J_jᵀ ∂L/∂g_j (the softmax-on-the-selected-set
   Jacobian, selection held fixed as torch's autograd does); SGD with learning rate η n on R, W_up, W_down.

   Exact identities (every width, every weight value, every stream): the step-1 logits, pre-activations, readout
   adjoint and output are the block-local maps of `MoeTrain.lean` at (c_x, f0) and the step-0 block rows
   (`mx_r1`, `mx_u1`, `mx_a1`, `mx_f1`), using the adjoint identity f = (1/n) <W_downᵀ 1/√(m N df), ĝ>. -/
import TensorEngine.Proofs.Blocks.MoeTrainTie

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth

variable {ds df N m : ℕ} (kk : ℕ) (η ys : ℝ) (act act' : ℝ → ℝ)

/-- The trained weights. -/
structure MW (m ds df N : ℕ) where
  R : Fin (m * N) → Fin (m * ds) → ℝ
  U : Fin (m * (N * df)) → Fin (m * ds) → ℝ
  W : Fin (m * ds) → Fin (m * (N * df)) → ℝ

/-- Fused factors. -/
abbrev cs (m ds : ℕ) : ℝ := 1 / Real.sqrt ((m * ds : ℕ) : ℝ)
abbrev ch (m df N : ℕ) : ℝ := 1 / Real.sqrt ((m * (N * df) : ℕ) : ℝ)

/-- Hidden coordinate (j, e, c). -/
abbrev hix (j : Fin m) (e : Fin N) (c : Fin df) : Fin (m * (N * df)) := finProdFinEquiv (j, finProdFinEquiv (e, c))

variable (x : Fin (m * ds) → ℝ)

def mxR (Wt : MW m ds df N) : Fin (m * N) → ℝ := Ops.linear (cs m ds) Wt.R x
def mxU (Wt : MW m ds df N) : Fin (m * (N * df)) → ℝ := Ops.linear (cs m ds) Wt.U x

/-- The logits of group j. -/
def mxRB (Wt : MW m ds df N) (j : Fin m) : Fin N → ℝ := fun e => mxR x Wt (finProdFinEquiv (j, e))

def mxG (Wt : MW m ds df N) (j : Fin m) (e : Fin N) : ℝ :=
  normGate Real.exp (topSet kk (mxRB x Wt j)) e (mxRB x Wt j)

/-- The gated hidden ĝ. -/
def mxGh (Wt : MW m ds df N) : Fin (m * (N * df)) → ℝ := fun i =>
  mxG kk x Wt (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm (finProdFinEquiv.symm i).2).1 * act (mxU x Wt i)

def mxY (Wt : MW m ds df N) : Fin (m * ds) → ℝ := Ops.linear (ch m df N) Wt.W (mxGh kk act x Wt)

/-- The readout f = (1/n) Σ y. -/
def mxF (Wt : MW m ds df N) : ℝ := (∑ i, mxY kk act x Wt i) / ((m * ds : ℕ) : ℝ)

/-- The readout adjoint a = W_downᵀ 1 / √(m N df). -/
def mxA (Wt : MW m ds df N) : Fin (m * (N * df)) → ℝ := Ops.linearT (ch m df N) Wt.W (fun _ => 1)

def mxDY (Wt : MW m ds df N) : Fin (m * ds) → ℝ := fun _ => (mxF kk act x Wt - ys) / ((m * ds : ℕ) : ℝ)

def mxDGh (Wt : MW m ds df N) : Fin (m * (N * df)) → ℝ := Ops.linearT (ch m df N) Wt.W (mxDY kk ys act x Wt)

def mxDU (Wt : MW m ds df N) : Fin (m * (N * df)) → ℝ := fun i =>
  mxDGh kk ys act x Wt i * mxG kk x Wt (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm (finProdFinEquiv.symm i).2).1
    * act' (mxU x Wt i)

def mxDGate (Wt : MW m ds df N) (j : Fin m) (e : Fin N) : ℝ :=
  ∑ c : Fin df, mxDGh kk ys act x Wt (hix j e c) * act (mxU x Wt (hix j e c))

def mxDR (Wt : MW m ds df N) : Fin (m * N) → ℝ := fun i =>
  ∑ e' : Fin N, jacN (topSet kk (mxRB x Wt (finProdFinEquiv.symm i).1)) e' (finProdFinEquiv.symm i).2
    (mxRB x Wt (finProdFinEquiv.symm i).1) * mxDGate kk ys act x Wt (finProdFinEquiv.symm i).1 e'

/-- One SGD step with learning rate η n on R, W_up, W_down. -/
def mxStep (Wt : MW m ds df N) : MW m ds df N where
  R := fun a i => Wt.R a i - η * ((m * ds : ℕ) : ℝ) * (mxDR kk ys act x Wt a * x i * cs m ds)
  U := fun a i => Wt.U a i - η * ((m * ds : ℕ) : ℝ) * (mxDU kk ys act act' x Wt a * x i * cs m ds)
  W := fun i q => Wt.W i q - η * ((m * ds : ℕ) : ℝ) * (mxDY kk ys act x Wt i * mxGh kk act x Wt q * ch m df N)

/-! ### Algebra of the step -/

/-- c_x = (1/n) Σ x². -/
def mxCx : ℝ := (∑ i, x i * x i) / ((m * ds : ℕ) : ℝ)

lemma cs_sq (hn : 0 < m * ds) : cs m ds * cs m ds = 1 / ((m * ds : ℕ) : ℝ) := by
  have : (0 : ℝ) < ((m * ds : ℕ) : ℝ) := by exact_mod_cast hn
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt this.le]

lemma ch_sq (hn : 0 < m * (N * df)) : ch m df N * ch m df N = 1 / ((m * (N * df) : ℕ) : ℝ) := by
  have : (0 : ℝ) < ((m * (N * df) : ℕ) : ℝ) := by exact_mod_cast hn
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt this.le]

/-- A projection after the step: Z' x = Z x − η n (∂L/∂z) c_x. -/
lemma lin_step_x {M : ℕ} (hn : 0 < m * ds) (Z : Fin M → Fin (m * ds) → ℝ) (B : Fin M → ℝ) (a : Fin M) :
    Ops.linear (cs m ds) (fun a i => Z a i - η * ((m * ds : ℕ) : ℝ) * (B a * x i * cs m ds)) x a
      = Ops.linear (cs m ds) Z x a - η * (((m * ds : ℕ) : ℝ) * B a) * mxCx x := by
  have hn' : ((m * ds : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc := cs_sq (m := m) (ds := ds) hn
  simp only [Ops.linear_apply, mxCx, sub_mul, Finset.sum_sub_distrib]
  congr 1
  have e : ∀ i, η * ((m * ds : ℕ) : ℝ) * (B a * x i * cs m ds) * x i * cs m ds
      = (η * ((m * ds : ℕ) : ℝ) * B a * (cs m ds * cs m ds)) * (x i * x i) := fun i => by ring
  simp_rw [Finset.sum_mul, e, ← Finset.mul_sum, hc]
  field_simp

lemma mxDGh_eq (Wt : MW m ds df N) (i : Fin (m * (N * df))) :
    mxDGh kk ys act x Wt i = (mxF kk act x Wt - ys) / ((m * ds : ℕ) : ℝ) * mxA Wt i := by
  simp only [mxDGh, mxA, mxDY, Ops.linearT_apply]
  rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- The router's backward signal per expert of group j: w = Σ_c a act(u). -/
def mxW (Wt : MW m ds df N) (j : Fin m) (e : Fin N) : ℝ :=
  ∑ c : Fin df, mxA Wt (hix j e c) * act (mxU x Wt (hix j e c))

lemma mxDGate_eq (hn : 0 < m * ds) (Wt : MW m ds df N) (j : Fin m) (e : Fin N) :
    ((m * ds : ℕ) : ℝ) * mxDGate kk ys act x Wt j e = (mxF kk act x Wt - ys) * mxW act x Wt j e := by
  have hn' : ((m * ds : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  unfold mxDGate mxW
  simp only [mxDGh_eq, Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  field_simp

/-- **Executed step-1 logits.** -/
lemma mx_r1 (hn : 0 < m * ds) (Wt : MW m ds df N) (j : Fin m) (e : Fin N) :
    mxR x (mxStep kk η ys act act' x Wt) (finProdFinEquiv (j, e))
      = mxRB x Wt j e - η * (mxF kk act x Wt - ys) * mxCx x
          * ∑ e' : Fin N, jacN (topSet kk (mxRB x Wt j)) e' e (mxRB x Wt j) * mxW act x Wt j e' := by
  unfold mxR
  simp only [mxStep]
  rw [lin_step_x η x hn]
  have hB : ((m * ds : ℕ) : ℝ) * mxDR kk ys act x Wt (finProdFinEquiv (j, e))
      = (mxF kk act x Wt - ys) * ∑ e' : Fin N, jacN (topSet kk (mxRB x Wt j)) e' e (mxRB x Wt j) * mxW act x Wt j e' := by
    simp only [mxDR, Equiv.symm_apply_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun e' _ => ?_
    have := mxDGate_eq kk ys act x hn Wt j e'
    calc ((m * ds : ℕ) : ℝ) * (jacN (topSet kk (mxRB x Wt j)) e' e (mxRB x Wt j) * mxDGate kk ys act x Wt j e')
        = jacN (topSet kk (mxRB x Wt j)) e' e (mxRB x Wt j) * (((m * ds : ℕ) : ℝ) * mxDGate kk ys act x Wt j e') := by ring
      _ = _ := by rw [this]; ring
  rw [hB]
  unfold mxRB mxR
  ring

/-- **Executed step-1 pre-activations.** -/
lemma mx_u1 (hn : 0 < m * ds) (Wt : MW m ds df N) (j : Fin m) (e : Fin N) (c : Fin df) :
    mxU x (mxStep kk η ys act act' x Wt) (hix j e c)
      = mxU x Wt (hix j e c) - η * (mxF kk act x Wt - ys) * mxCx x
          * (mxA Wt (hix j e c) * mxG kk x Wt j e * act' (mxU x Wt (hix j e c))) := by
  have hn' : ((m * ds : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  unfold mxU
  simp only [mxStep]
  rw [lin_step_x η x hn]
  simp only [mxDU, mxDGh_eq, Equiv.symm_apply_apply]
  unfold mxU
  field_simp

/-- **Executed step-1 readout adjoint.** -/
lemma mx_a1 (hm : 0 < m) (hds : 0 < ds) (hN : 0 < N * df) (Wt : MW m ds df N) (q : Fin (m * (N * df))) :
    mxA (mxStep kk η ys act act' x Wt) q
      = mxA Wt q - η * (mxF kk act x Wt - ys) * ((ds : ℝ) / (N * df)) * mxGh kk act x Wt q := by
  have hn : 0 < m * ds := Nat.mul_pos hm hds
  have hn' : ((m * ds : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hh : 0 < m * (N * df) := Nat.mul_pos hm hN
  have hc := ch_sq (m := m) (df := df) (N := N) hh
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hN' : ((N * df : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  have hdy : ∀ i : Fin (m * ds), mxDY kk ys act x Wt i = (mxF kk act x Wt - ys) / ((m * ds : ℕ) : ℝ) := fun i => rfl
  simp only [mxA, mxStep, Ops.linearT_apply, hdy]
  have e : ∀ i : Fin (m * ds), 1 * (Wt.W i q - η * ((m * ds : ℕ) : ℝ) * ((mxF kk act x Wt - ys) / ((m * ds : ℕ) : ℝ)
      * mxGh kk act x Wt q * ch m df N))
      = 1 * Wt.W i q - η * (mxF kk act x Wt - ys) * mxGh kk act x Wt q * ch m df N := by
    intro i
    field_simp
  simp_rw [e, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, sub_mul]
  congr 1
  have e2 : ((m * ds : ℕ) : ℝ) * (η * (mxF kk act x Wt - ys) * mxGh kk act x Wt q * ch m df N) * ch m df N
      = ((m * ds : ℕ) : ℝ) * (η * (mxF kk act x Wt - ys) * mxGh kk act x Wt q) * (ch m df N * ch m df N) := by ring
  rw [e2, hc]
  push_cast at hN' ⊢
  field_simp

/-- **The adjoint identity**: f = (1/n) Σ_q a_q ĝ_q. -/
lemma mx_f (Wt : MW m ds df N) :
    mxF kk act x Wt = (∑ q, mxA Wt q * mxGh kk act x Wt q) / ((m * ds : ℕ) : ℝ) := by
  unfold mxF mxY mxA
  congr 1
  simp only [Ops.linear_apply, Ops.linearT_apply, one_mul, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun i _ => by ring

end TensorEngine.Blocks
