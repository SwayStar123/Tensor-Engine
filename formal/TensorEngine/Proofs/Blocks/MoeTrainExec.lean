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
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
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

/-! ### The executed network of `mtSpec`: the base rows are the executed step-0 quantities -/

section Bridge

variable {ds df N : ℕ} (hds : 0 < ds) {m : ℕ} (Wd : DIdx (mtSpec ds df N hds) m → ℝ)

lemma mt_M : (mtSpec ds df N hds).M = 4 := rfl

/-- The executed initial weights. -/
def mtW0 : MW m ds df N where
  R := wblk Wd ⟨1, by rw [mt_M]; norm_num⟩
  U := wblk Wd ⟨2, by rw [mt_M]; norm_num⟩
  W := wblk Wd ⟨3, by rw [mt_M]; norm_num⟩

/-- The executed (frozen) stream x = W_0 1 / √m. -/
def mtX : Fin (m * ds) → ℝ := Ops.linear (cs m 1) (wblk Wd ⟨0, by rw [mt_M]; norm_num⟩) (fun _ => 1)

lemma mt_binp0 (G : Fin m → Fin 0 → Fin (ds + N * df + N) → ℝ) :
    binp (mtSpec ds df N hds) m G = fun _ _ => 1 := by
  funext j b
  simp [binp, mtSpec, mtPhi]

lemma mt_binp3 (G : Fin m → Fin 3 → Fin (ds + N * df + N) → ℝ) :
    binp (mtSpec ds df N hds) m G = fun _ _ => 1 := by
  funext j b
  simp [binp, mtSpec, mtPhi]

lemma flatIn_one {D : ℕ} (m d : ℕ) (hd : d ≤ D) : flatIn (D := D) m d (fun _ _ => 1) = fun _ => 1 := by
  funext i
  unfold flatIn
  rw [dif_pos (lt_of_lt_of_le (finProdFinEquiv.symm i).2.isLt hd)]

lemma mt_row0 (j : Fin m) (b : ℕ) (hb : b < ds) :
    bvars (mtSpec ds df N hds) m Wd 4 j ⟨0, by norm_num⟩ ⟨b, by omega⟩ = mtX hds Wd (finProdFinEquiv (j, ⟨b, hb⟩)) := by
  rw [bvars_col _ m Wd (by norm_num : 0 < 4) j]
  unfold bnext
  rw [if_neg (by simp [mtSpec])]
  rw [mt_binp0, flatIn_one m _ (by simp [mtSpec, moeMat, mgDI]; omega)]
  unfold readOut
  rw [dif_pos (by simp [mtSpec, moeMat, mgDO]; exact hb)]
  rfl


lemma mt_flat_x {k : ℕ} (hk1 : 1 ≤ k) (hk : k ≤ 4)
    (hbin : ∀ j b, binp (mtSpec ds df N hds) m (bvars (mtSpec ds df N hds) m Wd k) j b
      = rdc (bvars (mtSpec ds df N hds) m Wd k j) 0 b) :
    flatIn m ds (binp (mtSpec ds df N hds) m (bvars (mtSpec ds df N hds) m Wd k)) = mtX hds Wd := by
  funext i
  obtain ⟨⟨j, b⟩, rfl⟩ := finProdFinEquiv.surjective i
  rw [flatIn_flat (by omega), hbin]
  unfold rdc
  rw [dif_pos (by omega), dif_pos (by have := b.isLt; simp; omega)]
  have hr := congrFun (congrFun (bvars_restrict (mtSpec ds df N hds) m Wd hk) j) ⟨0, by omega⟩
  rw [← hr]
  exact mt_row0 hds Wd j b b.isLt

lemma mt_row1 (j : Fin m) (e : ℕ) (he : e < N) :
    bvars (mtSpec ds df N hds) m Wd 4 j ⟨1, by norm_num⟩ ⟨e, by omega⟩
      = mxR (mtX hds Wd) (mtW0 hds Wd) (finProdFinEquiv (j, ⟨e, he⟩)) := by
  rw [bvars_col _ m Wd (by norm_num : 1 < 4) j]
  unfold bnext
  rw [if_neg (by simp [mtSpec])]
  show readOut (D := ds + N * df + N) m N (Ops.linear (cs m ds) (mtW0 hds Wd).R
    (flatIn m ds (binp (mtSpec ds df N hds) m (bvars (mtSpec ds df N hds) m Wd 1)))) j ⟨e, by omega⟩ = _
  rw [mt_flat_x hds Wd le_rfl (by norm_num) fun j b => by simp [binp, mtSpec, mtPhi]]
  unfold readOut
  rw [dif_pos he]
  rfl

lemma mt_row2 (j : Fin m) (q : ℕ) (hq : q < N * df) :
    bvars (mtSpec ds df N hds) m Wd 4 j ⟨2, by norm_num⟩ ⟨q, by omega⟩
      = mxU (mtX hds Wd) (mtW0 hds Wd) (finProdFinEquiv (j, ⟨q, hq⟩)) := by
  rw [bvars_col _ m Wd (by norm_num : 2 < 4) j]
  unfold bnext
  rw [if_neg (by simp [mtSpec])]
  show readOut (D := ds + N * df + N) m (N * df) (Ops.linear (cs m ds) (mtW0 hds Wd).U
    (flatIn m ds (binp (mtSpec ds df N hds) m (bvars (mtSpec ds df N hds) m Wd 2)))) j ⟨q, by omega⟩ = _
  rw [mt_flat_x hds Wd (by norm_num) (by norm_num) fun j b => by simp [binp, mtSpec, mtPhi]]
  unfold readOut
  rw [dif_pos hq]
  rfl

lemma mt_row3 (j : Fin m) (q : ℕ) (hq : q < N * df) :
    bvars (mtSpec ds df N hds) m Wd 4 j ⟨3, by norm_num⟩ ⟨q, by omega⟩
      = mxA (mtW0 hds Wd) (finProdFinEquiv (j, ⟨q, hq⟩)) := by
  rw [bvars_col _ m Wd (by norm_num : 3 < 4) j]
  unfold bnext
  rw [if_pos (by simp [mtSpec])]
  rw [mt_binp3, flatIn_one m _ (by simp [mtSpec, moeMat, mgDO]; omega)]
  unfold readOut
  rw [dif_pos (by simp [mtSpec, moeMat, mgDI]; exact hq)]
  rfl

end Bridge

/-! ### Readings and moments of the executed run -/

section Exec

variable {ds df N : ℕ} (hds : 0 < ds) {m : ℕ} (Wd : DIdx (mtSpec ds df N hds) m → ℝ)

lemma fpf_hc (e : Fin N) (c : Fin df) :
    (finProdFinEquiv (e, c) : Fin (N * df)) = ⟨hc df N e c, by have := e.isLt; have := c.isLt; simp [hc]; nlinarith⟩ := by
  apply Fin.ext
  simp [finProdFinEquiv, hc]

lemma mt_jr1 (μ : Fin 2 → ℝ) (j : Fin m) (e : Fin N) :
    jr (joint μ (bvars (mtSpec ds df N hds) m Wd 4 j)) 1 e = mxRB (mtX hds Wd) (mtW0 hds Wd) j e := by
  rw [jr_joint]
  unfold rdc
  rw [dif_pos (by norm_num), dif_pos (by have := e.isLt; omega)]
  exact mt_row1 hds Wd j e e.isLt

lemma mt_jr2 (μ : Fin 2 → ℝ) (j : Fin m) (e : Fin N) (c : Fin df) :
    jr (joint μ (bvars (mtSpec ds df N hds) m Wd 4 j)) 2 (hc df N e c) = mxU (mtX hds Wd) (mtW0 hds Wd) (hix j e c) := by
  rw [jr_joint]
  have hlt : hc df N e c < N * df := by have := e.isLt; have := c.isLt; simp [hc]; nlinarith
  unfold rdc
  rw [dif_pos (by norm_num), dif_pos (by omega), hix, fpf_hc]
  exact mt_row2 hds Wd j _ hlt

lemma mt_jr3 (μ : Fin 2 → ℝ) (j : Fin m) (e : Fin N) (c : Fin df) :
    jr (joint μ (bvars (mtSpec ds df N hds) m Wd 4 j)) 3 (hc df N e c) = mxA (mtW0 hds Wd) (hix j e c) := by
  rw [jr_joint]
  have hlt : hc df N e c < N * df := by have := e.isLt; have := c.isLt; simp [hc]; nlinarith
  unfold rdc
  rw [dif_pos (by norm_num), dif_pos (by omega), hix, fpf_hc]
  exact mt_row3 hds Wd j _ hlt

lemma mt_jr0 (μ : Fin 2 → ℝ) (j : Fin m) (b : Fin ds) :
    jr (joint μ (bvars (mtSpec ds df N hds) m Wd 4 j)) 0 b = mtX hds Wd (finProdFinEquiv (j, b)) := by
  rw [jr_joint]
  unfold rdc
  rw [dif_pos (by norm_num), dif_pos (by have := b.isLt; omega)]
  exact mt_row0 hds Wd j b b.isLt

lemma mt_r0v (μ : Fin 2 → ℝ) (j : Fin m) :
    r0v N (joint μ (bvars (mtSpec ds df N hds) m Wd 4 j)) = mxRB (mtX hds Wd) (mtW0 hds Wd) j :=
  funext fun e => mt_jr1 hds Wd μ j e

lemma mt_mom0 (hm : 0 < m) :
    mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m (bvars (mtSpec ds df N hds) m Wd 4) 0
      = mxCx (mtX hds Wd) := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hds' : (ds : ℝ) ≠ 0 := by exact_mod_cast hds.ne'
  simp only [mtMom, Matrix.cons_val_zero, cxE, fnE, PExpr.eval, mxCx]
  simp only [mt_jr0]
  rw [sum_flat m ds]
  push_cast
  rw [← Finset.mul_sum]
  field_simp


lemma mxGh_hix (x : Fin (m * ds) → ℝ) (Wt : MW m ds df N) (j : Fin m) (e : Fin N) (c : Fin df) :
    mxGh kk act x Wt (hix j e c) = mxG kk x Wt j e * act (mxU x Wt (hix j e c)) := by
  simp [mxGh, hix]

lemma sum_hix {F : Fin (m * (N * df)) → ℝ} : ∑ q, F q = ∑ j : Fin m, ∑ e : Fin N, ∑ c : Fin df, F (hix j e c) := by
  rw [sum_flat m (N * df)]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [sum_flat N df]

lemma mt_mom1 (hm : 0 < m) :
    mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m (bvars (mtSpec ds df N hds) m Wd 4) 1
      = mxF kk act (mtX hds Wd) (mtW0 hds Wd) := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hds' : (ds : ℝ) ≠ 0 := by exact_mod_cast hds.ne'
  simp only [mtMom, Matrix.cons_val_one, Matrix.head_cons, eval_f0E, f0v, g0v, mt_r0v, mt_jr2, mt_jr3]
  rw [mx_f, sum_hix]
  simp only [mxGh_hix]
  push_cast
  rw [← Finset.mul_sum]
  field_simp
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun e _ => Finset.sum_congr rfl fun c _ => ?_
  unfold mxG
  ring

/-- The executed moments are (c_x, f0). -/
lemma mt_moms (hm : 0 < m) (j : Fin m) :
    jm (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m (bvars (mtSpec ds df N hds) m Wd 4))
        (bvars (mtSpec ds df N hds) m Wd 4 j)) 0 = mxCx (mtX hds Wd) ∧
    jm (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m (bvars (mtSpec ds df N hds) m Wd 4))
        (bvars (mtSpec ds df N hds) m Wd 4 j)) 1 = mxF kk act (mtX hds Wd) (mtW0 hds Wd) := by
  rw [jm_joint, jm_joint]
  exact ⟨mt_mom0 kk act hds Wd hm, mt_mom1 kk act hds Wd hm⟩



/-- **Executed-run equality, logits.** -/
theorem mt_exec_r1 (hm : 0 < m) (j : Fin m) (e : Fin N) :
    mxR (mtX hds Wd) (mxStep kk η ys act act' (mtX hds Wd) (mtW0 hds Wd)) (finProdFinEquiv (j, e))
      = r1v df N kk η ys act (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m
          (bvars (mtSpec ds df N hds) m Wd 4)) (bvars (mtSpec ds df N hds) m Wd 4 j)) e := by
  obtain ⟨h0, h1⟩ := mt_moms kk act hds Wd hm j
  rw [mx_r1 kk η ys act act' _ (Nat.mul_pos hm hds)]
  simp only [r1v, dFv, h0, h1, mt_r0v, j0v, wv, mt_jr2, mt_jr3, mxW]

/-- **Executed-run equality, pre-activations.** -/
theorem mt_exec_u1 (hm : 0 < m) (j : Fin m) (e : Fin N) (c : Fin df) :
    mxU (mtX hds Wd) (mxStep kk η ys act act' (mtX hds Wd) (mtW0 hds Wd)) (hix j e c)
      = u1v df N kk η ys act' (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m
          (bvars (mtSpec ds df N hds) m Wd 4)) (bvars (mtSpec ds df N hds) m Wd 4 j)) e c := by
  obtain ⟨h0, h1⟩ := mt_moms kk act hds Wd hm j
  rw [mx_u1 kk η ys act act' _ (Nat.mul_pos hm hds)]
  simp only [u1v, dFv, h0, h1, g0v, mt_r0v, mt_jr2, mt_jr3, mxG]

/-- **Executed-run equality, readout adjoint.** -/
theorem mt_exec_a1 (hm : 0 < m) (hN : 0 < N * df) (j : Fin m) (e : Fin N) (c : Fin df) :
    mxA (mxStep kk η ys act act' (mtX hds Wd) (mtW0 hds Wd)) (hix j e c)
      = a1v (ds := ds) df N kk η ys act (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m
          (bvars (mtSpec ds df N hds) m Wd 4)) (bvars (mtSpec ds df N hds) m Wd 4 j)) e c := by
  obtain ⟨h0, h1⟩ := mt_moms kk act hds Wd hm j
  rw [mx_a1 kk η ys act act' _ hm hds hN]
  simp only [a1v, h1, g0v, mt_r0v, mt_jr2, mt_jr3, mxGh_hix, mxG]

/-- **Executed-run equality, output**: f1 = (1/m) Σ_j f1v. -/
theorem mt_exec_f1 (hm : 0 < m) (hN : 0 < N * df) :
    mxF kk act (mtX hds Wd) (mxStep kk η ys act act' (mtX hds Wd) (mtW0 hds Wd))
      = (∑ j, f1v (ds := ds) df N kk η ys act act' (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m
          (bvars (mtSpec ds df N hds) m Wd 4)) (bvars (mtSpec ds df N hds) m Wd 4 j))) / m := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hds' : (ds : ℝ) ≠ 0 := by exact_mod_cast hds.ne'
  rw [mx_f, sum_hix]
  have hT : ∀ j e c, mxA (mxStep kk η ys act act' (mtX hds Wd) (mtW0 hds Wd)) (hix j e c)
      * mxGh kk act (mtX hds Wd) (mxStep kk η ys act act' (mtX hds Wd) (mtW0 hds Wd)) (hix j e c)
      = a1v (ds := ds) df N kk η ys act (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m
          (bvars (mtSpec ds df N hds) m Wd 4)) (bvars (mtSpec ds df N hds) m Wd 4 j)) e c
        * g1v df N kk η ys act (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m
          (bvars (mtSpec ds df N hds) m Wd 4)) (bvars (mtSpec ds df N hds) m Wd 4 j)) e
        * act (u1v df N kk η ys act' (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m
          (bvars (mtSpec ds df N hds) m Wd 4)) (bvars (mtSpec ds df N hds) m Wd 4 j)) e c) := by
    intro j e c
    have hr : mxRB (mtX hds Wd) (mxStep kk η ys act act' (mtX hds Wd) (mtW0 hds Wd)) j
        = r1v df N kk η ys act (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m
          (bvars (mtSpec ds df N hds) m Wd 4)) (bvars (mtSpec ds df N hds) m Wd 4 j)) :=
      funext fun e => mt_exec_r1 (kk := kk) (η := η) (ys := ys) (act := act) (act' := act') (hds := hds) (Wd := Wd) hm j e
    rw [mxGh_hix, mt_exec_a1 (kk := kk) (η := η) (ys := ys) (act := act) (act' := act') (hds := hds) (Wd := Wd) hm hN,
      mt_exec_u1 (kk := kk) (η := η) (ys := ys) (act := act) (act' := act') (hds := hds) (Wd := Wd) hm]
    simp only [mxG, g1v, hr]
    ring
  simp only [hT, f1v]
  push_cast
  rw [Finset.sum_div]
  field_simp
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  field_simp

end Exec

/-! ### The executed run converges -/

section ExecLimit

variable {ds df N : ℕ} (kk : ℕ) (η ys : ℝ) {act act' : ℝ → ℝ} (hds : 0 < ds) (hdf : 0 < df) (hN : 0 < N) {Ca Cd : ℝ}
  (hCa : 0 ≤ Ca) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) (hact0 : volume {x : ℝ | act x = 0} = 0)
  (hCd : 0 ≤ Cd) (hd : ∀ x y, |act' x - act' y| ≤ Cd * |x - y|)

include hdf hN hCa ha hact0 hCd hd in
/-- **One executed SGD step of the top-k MoE layer: the step-1 output converges in probability** (dense Gaussian
    weights, width m → ∞, N experts and k fixed, softmax over the selected logits, frozen stream). -/
theorem moe_train_exec_f1 :
    BCvP (mtSpec ds df N hds) (fun m W => mxF kk act (mtX hds W) (mxStep kk η ys act act' (mtX hds W) (mtW0 hds W)))
      (∫ ξ, f1v (ds := ds) df N kk η ys act act' (joint (mtMomLim (hds := hds) (df := df) (N := N) (kk := kk)
        (act := act)) (blockZ (mtSpec ds df N hds) 4 ξ)) ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))) :=
  bcvp_congr_pos (fun m hm W => mt_exec_f1 kk η ys act act' hds W hm (Nat.mul_pos hN hdf))
    (moe_train_f1_limit kk η ys hds hdf hCa ha hact0 hCd hd)

include hdf hCa ha hact0 in
/-- **The executed trained router's selection frequency converges**: the fraction of groups whose step-1 logits
    (after one executed SGD step) put expert e0 in the top k. -/
theorem moe_train_exec_sel (e0 : Fin N) :
    BCvP (mtSpec ds df N hds) (fun m W => (∑ j, selInd kk
        (mxRB (mtX hds W) (mxStep kk η ys act act' (mtX hds W) (mtW0 hds W)) j) e0) / m)
      (∫ ξ, selInd kk (r1v df N kk η ys act (joint (mtMomLim (hds := hds) (df := df) (N := N) (kk := kk)
        (act := act)) (blockZ (mtSpec ds df N hds) 4 ξ))) e0 ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))) := by
  refine bcvp_congr_pos (fun m hm W => ?_) (moe_train_sel_limit kk η ys hds hdf hCa ha hact0 e0)
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  exact funext fun e => mt_exec_r1 (kk := kk) (η := η) (ys := ys) (act := act) (act' := act') (hds := hds) (Wd := W) hm j e

end ExecLimit

end TensorEngine.Blocks
