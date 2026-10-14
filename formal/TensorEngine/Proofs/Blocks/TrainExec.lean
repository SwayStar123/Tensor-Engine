/- The block program of `Train.lean` IS the executed dense SGD run (exact, every width).

   The executed network (`Blocks.eRun`): width n = m dh, the frozen stream x_p = E_p 1/√m (the embedding matrices of
   `trainSpec` on the constant input), dense n x n matrices W_Q, W_K, W_V, W_O (the dense weights of `trainSpec`),
   q_p = `Ops.linear` (1/√n) W_Q x_p (likewise k_p, v_p), per head j (channels j dh .. j dh + dh - 1) the executed causal
   softmax attention `headOut`, y_p = `Ops.linear` (1/√n) W_O o_p, readout f_p = `Ops.linear` (1/n) [r] y_p with the frozen
   readout r = (1, ..., 1), loss Σ_p (f_p − y*_p)²/2. Backward with the executed maps: ∂L/∂y_p = (f_p − y*_p) r/n,
   ∂L/∂o_p = `Ops.linearT` (1/√n) W_O ∂L/∂y_p, per head the executed backward ops (`headDQ`, `headDK`, `headDV`), the
   weight gradients Σ_p (∂L/∂z_p) x_pᵀ/√n and Σ_p (∂L/∂y_p) o_pᵀ/√n, SGD with learning rate η n.

   `train_exec`: for every width m > 0, every weight value and every step t ≤ T + 1, the executed per-head queries,
   keys, values and the readout adjoint W_O,tᵀ r/√n at step t ARE `stateAt` evaluated at the block rows of head j and
   the block program's moments (`momSeq`), and the executed outputs f_t ARE the moments of `momSeq`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.TrainWit

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

/-! ### Heads of a flat vector -/

/-- Head j, channel c of a flat vector of m dh coordinates (coordinate c + dh j). -/
def hv {m dh : ℕ} (v : Fin (m * dh) → ℝ) : Fin m → Fin dh → ℝ := fun j c => v (finProdFinEquiv (j, c))

/-- The flat vector of a per-head array. -/
def mg {m dh : ℕ} (h : Fin m → Fin dh → ℝ) : Fin (m * dh) → ℝ :=
  fun i => h (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2

@[simp] lemma hv_mg {m dh : ℕ} (h : Fin m → Fin dh → ℝ) : hv (mg h) = h := by
  funext j c
  simp [hv, mg]

lemma sum_hv {m dh : ℕ} (F : Fin (m * dh) → ℝ) : ∑ i, F i = ∑ j : Fin m, ∑ c : Fin dh, F (finProdFinEquiv (j, c)) :=
  sum_flat m dh F

/-! ### The executed network -/

/-- The trained weights (n x n): W_Q, W_K, W_V, W_O. -/
structure TW (n : ℕ) where
  Q : Fin n → Fin n → ℝ
  K : Fin n → Fin n → ℝ
  V : Fin n → Fin n → ℝ
  O : Fin n → Fin n → ℝ

section Net

variable (S dh m : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) (x : Fin S → Fin (m * dh) → ℝ)

/-- The fused factor 1/√n of the n x n matrices. -/
abbrev cn : ℝ := 1 / Real.sqrt ((m * dh : ℕ) : ℝ)

def eQ (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.Q (x p)
def eK (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.K (x p)
def eV (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.V (x p)

/-- The per-head attention output at position p (flat). -/
def eOut (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headOut S dh τ (fun p' => hv (eQ S dh m x W p') j) (fun p' => hv (eK S dh m x W p') j)
    (fun p' => hv (eV S dh m x W p') j) p

def eY (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.O (eOut S dh m τ x W p)

/-- The readout f_p = (1/n) <r, y_p> with the frozen readout r = (1, ..., 1). -/
def eF (W : TW (m * dh)) (p : Fin S) : ℝ :=
  Ops.linear (1 / ((m * dh : ℕ) : ℝ)) (fun (_ : Fin 1) (_ : Fin (m * dh)) => (1 : ℝ)) (eY S dh m τ x W p) 0

/-- ∂L/∂y_p = (f_p − y*_p) r / n. -/
def eBY (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ := fun _ => (eF S dh m τ x W p - ys p) / ((m * dh : ℕ) : ℝ)

/-- ∂L/∂o_p = W_Oᵀ ∂L/∂y_p / √n. -/
def eBA (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.O (eBY S dh m τ ys x W p)

/-- ∂L/∂q_p, ∂L/∂k_p, ∂L/∂v_p: the executed per-head backward ops. -/
def eBQ (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDQ S dh τ (fun p' => hv (eQ S dh m x W p') j) (fun p' => hv (eK S dh m x W p') j)
    (fun p' => hv (eV S dh m x W p') j) (fun p' => hv (eBA S dh m τ ys x W p') j) p

def eBK (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDK S dh τ (fun p' => hv (eQ S dh m x W p') j) (fun p' => hv (eK S dh m x W p') j)
    (fun p' => hv (eV S dh m x W p') j) (fun p' => hv (eBA S dh m τ ys x W p') j) p

def eBV (W : TW (m * dh)) (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDV S dh τ (fun p' => hv (eQ S dh m x W p') j) (fun p' => hv (eK S dh m x W p') j)
    (fun p' => hv (eV S dh m x W p') j) (fun p' => hv (eBA S dh m τ ys x W p') j) p

/-- One SGD step with learning rate η n on W_Q, W_K, W_V, W_O (gradients Σ_p (∂L/∂z_p) x_pᵀ/√n, Σ_p (∂L/∂y_p) o_pᵀ/√n). -/
def eStep (W : TW (m * dh)) : TW (m * dh) where
  Q := fun i i' => W.Q i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, eBQ S dh m τ ys x W p i * x p i' * cn dh m
  K := fun i i' => W.K i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, eBK S dh m τ ys x W p i * x p i' * cn dh m
  V := fun i i' => W.V i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, eBV S dh m τ ys x W p i * x p i' * cn dh m
  O := fun i i' => W.O i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, eBY S dh m τ ys x W p i * eOut S dh m τ x W p i' * cn dh m

/-- The executed run: t SGD steps from W0. -/
def eRun (W0 : TW (m * dh)) : ℕ → TW (m * dh)
  | 0 => W0
  | t + 1 => eStep S dh m τ η ys x (eRun W0 t)

/-- The readout adjoint W_Oᵀ r / √n. -/
def eU (W : TW (m * dh)) : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.O (fun _ => 1)

end Net

/-! ### Linearity of the head backward in the incoming gradient -/

section Lin

variable {S dh : ℕ} {τ : ℝ}

lemma headDS_smul (s : ℝ) (q kk vv go : Fin S → Fin dh → ℝ) :
    headDS S dh τ q kk vv (fun p c => s * go p c) = fun p j => s * headDS S dh τ q kk vv go p j := by
  funext p j
  rw [headDS_eq, headDS_eq]
  generalize Ops.causalSoftmaxRow p (fun k' => (∑ c', q p c' * kk k' c') * τ) = P
  simp only [Finset.mul_sum, Finset.sum_mul, mul_sub]
  ring_nf

lemma headDQ_smul (s : ℝ) (q kk vv go : Fin S → Fin dh → ℝ) :
    headDQ S dh τ q kk vv (fun p c => s * go p c) = fun p c => s * headDQ S dh τ q kk vv go p c := by
  funext p c
  unfold headDQ
  rw [headDS_smul]
  simp only [Ops.contractBackA_apply, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

lemma headDK_smul (s : ℝ) (q kk vv go : Fin S → Fin dh → ℝ) :
    headDK S dh τ q kk vv (fun p c => s * go p c) = fun p c => s * headDK S dh τ q kk vv go p c := by
  funext p c
  unfold headDK
  rw [headDS_smul]
  simp only [Ops.contractBackB_apply, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

lemma headDV_smul (s : ℝ) (q kk vv go : Fin S → Fin dh → ℝ) :
    headDV S dh τ q kk vv (fun p c => s * go p c) = fun p c => s * headDV S dh τ q kk vv go p c := by
  funext p c
  unfold headDV
  simp only [Ops.attendBackV_apply, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

end Lin

/-! ### One executed step in block form -/

section StepAlg

variable {S dh m : ℕ} {τ η : ℝ} {ys : Fin S → ℝ} {x : Fin S → Fin (m * dh) → ℝ}

/-- The executed stream Gram G_pp' = <x_p, x_p'>_n. -/
def eGram {S m dh : ℕ} (x : Fin S → Fin (m * dh) → ℝ) (p p' : Fin S) : ℝ :=
  (∑ i, x p i * x p' i) / ((m * dh : ℕ) : ℝ)

lemma cn_sq (hn : 0 < m * dh) : cn dh m * cn dh m = 1 / ((m * dh : ℕ) : ℝ) := by
  have : (0 : ℝ) < ((m * dh : ℕ) : ℝ) := by exact_mod_cast hn
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt this.le]

lemma eBA_eq (W : TW (m * dh)) (p : Fin S) (i : Fin (m * dh)) :
    eBA S dh m τ ys x W p i = (eF S dh m τ x W p - ys p) / ((m * dh : ℕ) : ℝ) * eU dh m W i := by
  simp only [eBA, eU, eBY, Ops.linearT_apply]
  rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- The update of a projection applied to the stream: Z' x_p' = Z x_p' − η Σ_p (n ∂L/∂z_p) G_pp'. -/
lemma lin_step (hn : 0 < m * dh) (A : Fin (m * dh) → Fin (m * dh) → ℝ) (B : Fin S → Fin (m * dh) → ℝ)
    (p' : Fin S) (i : Fin (m * dh)) :
    Ops.linear (cn dh m) (fun i i' => A i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, B p i * x p i' * cn dh m) (x p') i
      = Ops.linear (cn dh m) A (x p') i - η * ∑ p, (((m * dh : ℕ) : ℝ) * B p i) * eGram x p p' := by
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc := cn_sq (dh := dh) hn
  simp only [Ops.linear_apply, eGram, sub_mul, Finset.sum_sub_distrib]
  congr 1
  rw [Finset.sum_mul]
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p _ => ?_
  have e : ∀ i', η * ((m * dh : ℕ) : ℝ) * (B p i * x p i' * cn dh m) * x p' i' * cn dh m
      = (η * ((m * dh : ℕ) : ℝ) * B p i * (cn dh m * cn dh m)) * (x p i' * x p' i') := fun i' => by ring
  simp_rw [e, ← Finset.mul_sum, hc]
  field_simp

/-- The readout adjoint after one step: u' = u − η Σ_p (f_p − y*_p) o_p. -/
lemma eU_step (hn : 0 < m * dh) (W : TW (m * dh)) (i' : Fin (m * dh)) :
    eU dh m (eStep S dh m τ η ys x W) i'
      = eU dh m W i' - η * ∑ p, (eF S dh m τ x W p - ys p) * eOut S dh m τ x W p i' := by
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc := cn_sq (dh := dh) hn
  set X := ∑ p, (eF S dh m τ x W p - ys p) * eOut S dh m τ x W p i' with hX
  have h1 : ∑ p, (eF S dh m τ x W p - ys p) / ((m * dh : ℕ) : ℝ) * eOut S dh m τ x W p i' * cn dh m
      = cn dh m / ((m * dh : ℕ) : ℝ) * X := by
    rw [hX, Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by field_simp
  calc eU dh m (eStep S dh m τ η ys x W) i'
      = (∑ i : Fin (m * dh), (W.O i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, (eF S dh m τ x W p - ys p)
          / ((m * dh : ℕ) : ℝ) * eOut S dh m τ x W p i' * cn dh m)) * cn dh m := by
        simp only [eU, eStep, eBY, Ops.linearT_apply, one_mul]
    _ = (∑ i : Fin (m * dh), W.O i i') * cn dh m
          - ((m * dh : ℕ) : ℝ) * (η * ((m * dh : ℕ) : ℝ) * (cn dh m / ((m * dh : ℕ) : ℝ) * X)) * cn dh m := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, h1, sub_mul]
    _ = eU dh m W i' - η * X * (((m * dh : ℕ) : ℝ) * (cn dh m * cn dh m)) := by
        simp only [eU, Ops.linearT_apply, one_mul]
        field_simp
    _ = eU dh m W i' - η * X := by rw [hc, mul_one_div_cancel hn', mul_one]

/-- The executed output is the block average of <u, o_p> (the adjoint identity f_p = <W_Oᵀ r/√n, o_p>_n). -/
lemma eF_eq (hm : 0 < m) (hdh : 0 < dh) (W : TW (m * dh)) (p : Fin S) :
    eF S dh m τ x W p = (∑ j : Fin m, (1 / (dh : ℝ)) * ∑ c : Fin dh,
      hv (eU dh m W) j c * hv (eOut S dh m τ x W p) j c) / m := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hd' : (dh : ℝ) ≠ 0 := by exact_mod_cast hdh.ne'
  have e1 : ∑ i : Fin (m * dh), (∑ j, W.O i j * eOut S dh m τ x W p j) * cn dh m
      = ∑ k : Fin (m * dh), eU dh m W k * eOut S dh m τ x W p k := by
    simp only [eU, Ops.linearT_apply, one_mul]
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => by ring
  simp only [eF, eY, Ops.linear_apply, one_mul]
  rw [e1, sum_hv]
  simp only [hv]
  rw [← Finset.mul_sum]
  push_cast
  field_simp

end StepAlg

/-! ### The rows of `trainSpec` are the executed initial projections -/

section Rows

variable {S dh : ℕ} (hdh : 0 < dh) {m : ℕ}

lemma ts_dI_ge {w : Fin (S + 4)} (hw : S ≤ w.val) : (trainSpec S dh hdh).dI w = dh := by
  show trDI S dh w = dh
  unfold trDI
  rw [if_neg (not_lt.2 hw)]

lemma ts_dI_lt {w : Fin (S + 4)} (hw : w.val < S) : (trainSpec S dh hdh).dI w = 1 := by
  show trDI S dh w = 1
  unfold trDI
  rw [if_pos hw]

/-- The n x n matrix w (w ≥ S: W_Q, W_K, W_V, W_O) of the dense weights. -/
def sqW (Wd : DIdx (trainSpec S dh hdh) m → ℝ) (w : Fin (S + 4)) (hw : S ≤ w.val) :
    Fin (m * dh) → Fin (m * dh) → ℝ :=
  fun i i' => Wd ⟨w, i, Fin.cast (by rw [ts_dI_ge hdh hw]) i'⟩

lemma sqW_congr (Wd : DIdx (trainSpec S dh hdh) m → ℝ) {w w' : Fin (S + 4)} (h : w = w') (hw : S ≤ w.val)
    (hw' : S ≤ w'.val) : sqW hdh Wd w hw = sqW hdh Wd w' hw' := by
  subst h
  rfl

/-- The embedding matrix E_p ((m dh) x m) of the dense weights. -/
def sqE (Wd : DIdx (trainSpec S dh hdh) m → ℝ) (p : Fin S) : Fin (m * dh) → Fin m → ℝ :=
  fun i j' => Wd ⟨(⟨p, by omega⟩ : Fin (S + 4)), i,
    Fin.cast (by rw [ts_dI_lt hdh (w := (⟨p, by omega⟩ : Fin (S + 4))) p.isLt, mul_one]) j'⟩

/-- The executed stream x_p = E_p 1 / √m. -/
def exX (Wd : DIdx (trainSpec S dh hdh) m → ℝ) (p : Fin S) : Fin (m * dh) → ℝ :=
  Ops.linear (1 / Real.sqrt (m : ℝ)) (sqE hdh Wd p) (fun _ => 1)

/-- The initial executed weights: the dense W_Q, W_K, W_V, W_O of `trainSpec`. -/
def exW0 (Wd : DIdx (trainSpec S dh hdh) m → ℝ) : TW (m * dh) where
  Q := sqW hdh Wd ⟨S, by omega⟩ le_rfl
  K := sqW hdh Wd ⟨S + 1, by omega⟩ (by simp)
  V := sqW hdh Wd ⟨S + 2, by omega⟩ (by simp)
  O := sqW hdh Wd ⟨S + 3, by omega⟩ (by simp)

lemma readOut_lin_cast {D d d' : ℕ} (hd : d = d') (hdD : d' = D) (A : Fin (m * d') → Fin (m * d) → ℝ)
    (f : Fin m → Fin D → ℝ) (j : Fin m) (c : Fin D) :
    readOut (D := D) m d' (Ops.linear (1 / Real.sqrt ((m * d : ℕ) : ℝ)) A (flatIn m d f)) j c
      = Ops.linear (1 / Real.sqrt ((m * d' : ℕ) : ℝ)) (fun i i' => A i (Fin.cast (by rw [hd]) i'))
          (fun i' => f (finProdFinEquiv.symm i').1 (Fin.cast hdD (finProdFinEquiv.symm i').2))
          (finProdFinEquiv (j, Fin.cast hdD.symm c)) := by
  subst hd
  subst hdD
  simp only [readOut, dif_pos c.isLt]
  congr 1
  funext i'
  unfold flatIn
  rw [dif_pos (finProdFinEquiv.symm i').2.isLt]
  rfl

lemma readOut_lin_one {D d : ℕ} (hD : 0 < D) (hd : d = 1) (A : Fin (m * D) → Fin (m * d) → ℝ)
    (f : Fin m → Fin D → ℝ) (hf : ∀ j', f j' ⟨0, hD⟩ = 1) (j : Fin m) (c : Fin D) :
    readOut (D := D) m D (Ops.linear (1 / Real.sqrt ((m * d : ℕ) : ℝ)) A (flatIn m d f)) j c
      = Ops.linear (1 / Real.sqrt (m : ℝ)) (fun i j' => A i (Fin.cast (by rw [hd, mul_one]) j')) (fun _ => 1)
          (finProdFinEquiv (j, c)) := by
  subst hd
  simp only [readOut, dif_pos c.isLt, Ops.linear_apply, Nat.mul_one]
  congr 1
  refine Fintype.sum_equiv (finCongr (mul_one m)) _ _ fun i' => ?_
  have h1 : ((finProdFinEquiv.symm i' : Fin m × Fin 1).2 : ℕ) = 0 := by omega
  have hfl : flatIn m 1 f i' = 1 := by
    unfold flatIn
    rw [dif_pos (by omega)]
    have : (⟨(finProdFinEquiv.symm i').2, by omega⟩ : Fin D) = ⟨0, hD⟩ := Fin.ext h1
    rw [this, hf]
  rw [hfl, mul_one, mul_one]
  rfl

lemma readOut_linT_cast {D d d' : ℕ} (hd : d = d') (A : Fin (m * d') → Fin (m * d) → ℝ) (y : Fin (m * d') → ℝ)
    (j : Fin m) (c : Fin D) (hc : c.val < d') :
    readOut (D := D) m d (Ops.linearT (1 / Real.sqrt ((m * d : ℕ) : ℝ)) A y) j c
      = Ops.linearT (1 / Real.sqrt ((m * d' : ℕ) : ℝ)) (fun i i' => A i (Fin.cast (by rw [hd]) i')) y
          (finProdFinEquiv (j, ⟨c, hc⟩)) := by
  subst hd
  simp only [readOut, dif_pos hc]
  rfl

variable (Wd : DIdx (trainSpec S dh hdh) m → ℝ)

lemma ts_tr (t : ℕ) : (trainSpec S dh hdh).tr t = decide (t = 4 * S) := rfl

lemma ts_mat (t : ℕ) : (trainSpec S dh hdh).mat t = hMat S t := rfl

/-- Row p < S: the executed stream. -/
lemma ts_row_x (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j ⟨p, by omega⟩ c = exX hdh Wd p (finProdFinEquiv (j, c)) := by
  rw [bvars_col _ m Wd (by omega : (p : ℕ) < 4 * S + 1) j]
  unfold bnext
  have htr : (trainSpec S dh hdh).tr p = false := by
    rw [ts_tr]
    simp only [decide_eq_false_iff_not]
    omega
  rw [if_neg (by rw [htr]; exact Bool.false_ne_true)]
  have hm : hMat S p = ⟨p, by omega⟩ := by
    unfold hMat
    rw [dif_pos p.isLt]
  have key : ∀ w : Fin (S + 4), w = ⟨p, by omega⟩ →
      readOut (D := dh) m ((trainSpec S dh hdh).dO w) (Ops.linear
        (1 / Real.sqrt ((m * (trainSpec S dh hdh).dI w : ℕ) : ℝ)) (wblk Wd w)
        (flatIn m ((trainSpec S dh hdh).dI w) (binp (trainSpec S dh hdh) m (bvars (trainSpec S dh hdh) m Wd p)))) j c
      = exX hdh Wd p (finProdFinEquiv (j, c)) := by
    intro w hw
    subst hw
    refine (readOut_lin_one hdh (ts_dI_lt hdh (w := ⟨p, by omega⟩) p.isLt) _ _ (fun j' => ?_) j c).trans ?_
    · show 1 * (if (p : ℕ) < S then (1 : ℝ) else _) = 1
      rw [if_pos p.isLt, one_mul]
    · rfl
  exact key _ hm

/-- Rows (a + 1) S + p (a = 0, 1, 2): the executed projections W_Q x_p, W_K x_p, W_V x_p. -/
lemma ts_row_proj (a : ℕ) (ha : a < 3) (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j ⟨(a + 1) * S + p, by have := p.isLt; interval_cases a <;> omega⟩ c
      = Ops.linear (cn dh m) (sqW hdh Wd ⟨S + a, by omega⟩ (by simp)) (exX hdh Wd p) (finProdFinEquiv (j, c)) := by
  have ht : (a + 1) * S + (p : ℕ) < 4 * S + 1 := by nlinarith [p.isLt]
  rw [bvars_col _ m Wd ht j]
  unfold bnext
  have htr : (trainSpec S dh hdh).tr ((a + 1) * S + p) = false := by
    rw [ts_tr]
    simp only [decide_eq_false_iff_not]
    nlinarith [p.isLt]
  rw [if_neg (by rw [htr]; exact Bool.false_ne_true)]
  have hm : hMat S ((a + 1) * S + p) = ⟨S + a, by omega⟩ := by
    apply Fin.ext
    rw [hMat_val]
    have := p.isLt
    interval_cases a <;> split_ifs <;> simp_all <;> omega
  have hmod : ((a + 1) * S + (p : ℕ)) % S = p := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt p.isLt]
  have key : ∀ w : Fin (S + 4), w = ⟨S + a, by omega⟩ →
      readOut (D := dh) m ((trainSpec S dh hdh).dO w) (Ops.linear
        (1 / Real.sqrt ((m * (trainSpec S dh hdh).dI w : ℕ) : ℝ)) (wblk Wd w)
        (flatIn m ((trainSpec S dh hdh).dI w)
          (binp (trainSpec S dh hdh) m (bvars (trainSpec S dh hdh) m Wd ((a + 1) * S + p))))) j c
      = Ops.linear (cn dh m) (sqW hdh Wd ⟨S + a, by omega⟩ (by simp)) (exX hdh Wd p) (finProdFinEquiv (j, c)) := by
    intro w hw
    subst hw
    refine (readOut_lin_cast (ts_dI_ge hdh (w := ⟨S + a, by omega⟩) (by simp)) rfl _ _ j c).trans ?_
    congr 1
    funext i'
    show 1 * (if (a + 1) * S + (p : ℕ) < S then (1 : ℝ) else if (a + 1) * S + (p : ℕ) < 4 * S then
      rdc (bvars (trainSpec S dh hdh) m Wd ((a + 1) * S + p) (finProdFinEquiv.symm i').1)
        (((a + 1) * S + (p : ℕ)) % S) ((finProdFinEquiv.symm i').2 : ℕ)
      else if (a + 1) * S + (p : ℕ) = 4 * S then 1 else 0) = _
    rw [if_neg (by nlinarith [p.isLt]), if_pos (by nlinarith [p.isLt]), one_mul, hmod]
    unfold rdc
    rw [dif_pos (by nlinarith [p.isLt]), dif_pos (finProdFinEquiv.symm i').2.isLt]
    have hr := congrFun (congrFun (bvars_restrict (trainSpec S dh hdh) m Wd
      (show (a + 1) * S + (p : ℕ) ≤ 4 * S + 1 by omega)) (finProdFinEquiv.symm i').1)
      ⟨p, by nlinarith [p.isLt]⟩
    rw [← hr]
    have := ts_row_x hdh Wd p (finProdFinEquiv.symm i').1 (finProdFinEquiv.symm i').2
    simp only [Prod.mk.eta, Equiv.apply_symm_apply] at this
    exact this
  exact key _ hm

/-- Row 4 S: the executed readout adjoint W_Oᵀ r / √n (r = 1). -/
lemma ts_row_u (j : Fin m) (c : Fin dh) :
    bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j ⟨4 * S, by omega⟩ c
      = eU dh m (exW0 hdh Wd) (finProdFinEquiv (j, c)) := by
  rw [bvars_col _ m Wd (by omega : 4 * S < 4 * S + 1) j]
  unfold bnext
  have htr : (trainSpec S dh hdh).tr (4 * S) = true := by
    rw [ts_tr]
    simp
  rw [if_pos htr]
  have key : ∀ w : Fin (S + 4), w = ⟨S + 3, by omega⟩ →
      readOut (D := dh) m ((trainSpec S dh hdh).dI w) (Ops.linearT
        (1 / Real.sqrt ((m * (trainSpec S dh hdh).dI w : ℕ) : ℝ)) (wblk Wd w)
        (flatIn m ((trainSpec S dh hdh).dO w)
          (binp (trainSpec S dh hdh) m (bvars (trainSpec S dh hdh) m Wd (4 * S))))) j c
      = eU dh m (exW0 hdh Wd) (finProdFinEquiv (j, c)) := by
    intro w hw
    subst hw
    refine (readOut_linT_cast (ts_dI_ge hdh (w := ⟨S + 3, by omega⟩) (by simp)) _ _ j c c.isLt).trans ?_
    unfold eU exW0
    congr 1
    funext i'
    unfold flatIn
    split_ifs with h
    swap
    · exact absurd (finProdFinEquiv.symm i').2.isLt h
    show 1 * (if 4 * S < S then (1 : ℝ) else if 4 * S < 4 * S then _ else if 4 * S = 4 * S then 1 else 0) = 1
    rw [if_neg (by omega), if_neg (lt_irrefl _), if_pos rfl, one_mul]
  exact key _ (hMat_four S)

end Rows

/-! ### The joint vector -/

section Joint

variable {S dh T : ℕ}

lemma rv_joint (μ : Fin (momN S T) → ℝ) (r : Fin (4 * S + 1) → Fin dh → ℝ) (t : ℕ) (ht : t < 4 * S + 1) (c : Fin dh) :
    rv (joint μ r) t c = r ⟨t, ht⟩ c := by
  unfold rv
  rw [dif_pos ⟨ht, c.isLt⟩]
  exact joint_natAdd μ r ⟨t, ht⟩ c

lemma gm_joint (μ : Fin (momN S T) → ℝ) (r : Fin (4 * S + 1) → Fin dh → ℝ) (p p' : Fin S) :
    gm (joint μ r) p p' = μ (idxG p p') :=
  joint_castAdd μ r _

lemma fm_joint (μ : Fin (momN S T) → ℝ) (r : Fin (4 * S + 1) → Fin dh → ℝ) {t : ℕ} (ht : t < T + 1) (p : Fin S) :
    fm (joint μ r) t p = μ (idxF ⟨t, ht⟩ p) := by
  unfold fm
  rw [dif_pos ht]
  exact joint_castAdd μ r _

variable (τ η : ℝ) (ys : Fin S → ℝ)

/-- `stateAt v t` reads the rows, the stream Gram and the outputs f_s for s < t only. -/
lemma stateAt_congr {v v' : JV S dh T} (hr : ∀ t c, rv v t c = rv v' t c) (hg : ∀ p p', gm v p p' = gm v' p p') :
    ∀ t, (∀ s < t, ∀ p, fm v s p = fm v' s p) → stateAt S dh T τ η ys v t = stateAt S dh T τ η ys v' t := by
  intro t
  induction t with
  | zero =>
      intro _
      simp only [stateAt, hr]
  | succ t ih =>
      intro hf
      have h1 := ih (fun s hs => hf s (by omega))
      simp only [stateAt, h1, hg, hf t (Nat.lt_succ_self t)]

end Joint

/-! ### The executed run is the block program -/

section Exec

variable {S dh : ℕ} (hdh : 0 < dh) (T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) {m : ℕ}
  (Wd : DIdx (trainSpec S dh hdh) m → ℝ)

/-- The executed run of the dense weights of `trainSpec`. -/
abbrev exRun (t : ℕ) : TW (m * dh) := eRun S dh m τ η ys (exX hdh Wd) (exW0 hdh Wd) t

/-- The executed per-head state at step t: queries, keys, values at the stream, and W_O,tᵀ r/√n, at head j. -/
def exState (t : ℕ) (j : Fin m) : TState S dh :=
  ⟨fun p => hv (eQ S dh m (exX hdh Wd) (exRun hdh τ η ys Wd t) p) j,
   fun p => hv (eK S dh m (exX hdh Wd) (exRun hdh τ η ys Wd t) p) j,
   fun p => hv (eV S dh m (exX hdh Wd) (exRun hdh τ η ys Wd t) p) j,
   hv (eU dh m (exRun hdh τ η ys Wd t)) j⟩

/-- The executed moments at step t: the stream Gram and the executed outputs f_s (s < t; 0 for s ≥ t). -/
def exMom (t : ℕ) : Fin (momN S T) → ℝ :=
  Fin.addCases (motive := fun _ => ℝ)
    (fun i => eGram (exX hdh Wd) (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2)
    (fun i => if ((finProdFinEquiv.symm i).1 : ℕ) < t then
        eF S dh m τ (exX hdh Wd) (exRun hdh τ η ys Wd (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2 else 0)

lemma exMom_G (t : ℕ) (p p' : Fin S) : exMom hdh T τ η ys Wd t (idxG p p') = eGram (exX hdh Wd) p p' := by
  simp only [exMom, idxG, Fin.addCases_left, Equiv.symm_apply_apply]

lemma exMom_F (t : ℕ) (s : Fin (T + 1)) (p : Fin S) :
    exMom hdh T τ η ys Wd t (idxF s p)
      = if (s : ℕ) < t then eF S dh m τ (exX hdh Wd) (exRun hdh τ η ys Wd s) p else 0 := by
  simp only [exMom, idxF, Fin.addCases_right, Equiv.symm_apply_apply]

lemma ts_row_q (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j ⟨S + p, by omega⟩ c
      = eQ S dh m (exX hdh Wd) (exW0 hdh Wd) p (finProdFinEquiv (j, c)) := by
  have := ts_row_proj hdh Wd 0 (by norm_num) p j c
  simp only [zero_add, one_mul] at this
  exact this

lemma ts_row_k (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j ⟨2 * S + p, by omega⟩ c
      = eK S dh m (exX hdh Wd) (exW0 hdh Wd) p (finProdFinEquiv (j, c)) := by
  have h := ts_row_proj hdh Wd 1 (by norm_num) p j c
  have e : (⟨2 * S + p, by omega⟩ : Fin (4 * S + 1)) = ⟨(1 + 1) * S + p, by omega⟩ := Fin.ext (by simp)
  rw [e]
  exact h

lemma ts_row_v (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j ⟨3 * S + p, by omega⟩ c
      = eV S dh m (exX hdh Wd) (exW0 hdh Wd) p (finProdFinEquiv (j, c)) := by
  have h := ts_row_proj hdh Wd 2 (by norm_num) p j c
  have e : (⟨3 * S + p, by omega⟩ : Fin (4 * S + 1)) = ⟨(2 + 1) * S + p, by omega⟩ := Fin.ext (by simp)
  rw [e]
  exact h

/-- The incoming gradient of the head backward: ∂L/∂o_p at head j is (1/n) (f_p − y*_p) u. -/
lemma head_go (W : TW (m * dh)) (j : Fin m) :
    (fun p' => hv (eBA S dh m τ ys (exX hdh Wd) W p') j)
      = fun p' c => (1 / ((m * dh : ℕ) : ℝ)) * ((eF S dh m τ (exX hdh Wd) W p' - ys p') * hv (eU dh m W) j c) := by
  funext p' c
  simp only [hv]
  rw [eBA_eq]
  ring

/-- **The executed state is `stateAt`** at the executed moments, every step t ≤ T + 1, every head. -/
theorem exec_state (hm : 0 < m) : ∀ t, t ≤ T + 1 → ∀ j : Fin m,
    stateAt S dh T τ η ys (joint (exMom hdh T τ η ys Wd t) (bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j)) t
      = exState hdh τ η ys Wd t j := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  intro t
  induction t with
  | zero =>
      intro _ j
      simp only [stateAt, exState]
      congr 1
      · funext p c
        rw [rv_joint _ _ _ (by omega), ts_row_q]
        rfl
      · funext p c
        rw [rv_joint _ _ _ (by omega), ts_row_k]
        rfl
      · funext p c
        rw [rv_joint _ _ _ (by omega), ts_row_v]
        rfl
      · funext c
        rw [rv_joint _ _ _ (by omega), ts_row_u]
        rfl
  | succ t ih =>
      intro ht j
      set r := bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j with hr
      have hcongr : stateAt S dh T τ η ys (joint (exMom hdh T τ η ys Wd (t + 1)) r) t
          = stateAt S dh T τ η ys (joint (exMom hdh T τ η ys Wd t) r) t := by
        refine stateAt_congr τ η ys (fun t' c => ?_) (fun p p' => ?_) t (fun s hs p => ?_)
        · unfold rv
          split_ifs with h
          · rw [joint_natAdd, joint_natAdd]
          · rfl
        · rw [gm_joint, gm_joint, exMom_G, exMom_G]
        · rw [fm_joint _ _ (by omega), fm_joint _ _ (by omega), exMom_F, exMom_F]
          simp only [if_pos hs, if_pos (show s < t + 1 by omega)]
      have hst := (ih (by omega) j)
      rw [← hcongr] at hst
      have hfm : ∀ p, fm (joint (exMom hdh T τ η ys Wd (t + 1)) r) t p
          = eF S dh m τ (exX hdh Wd) (exRun hdh τ η ys Wd t) p := fun p => by
        rw [fm_joint _ _ (by omega), exMom_F]
        simp
      have hgm : ∀ p p', gm (joint (exMom hdh T τ η ys Wd (t + 1)) r) p p' = eGram (exX hdh Wd) p p' := fun p p' => by
        rw [gm_joint, exMom_G]
      have hgo := head_go hdh τ ys Wd (exRun hdh τ η ys Wd t) j
      show stateAt S dh T τ η ys (joint (exMom hdh T τ η ys Wd (t + 1)) r) (t + 1) = _
      simp only [stateAt]
      rw [hst]
      simp only [hfm, hgm, exState]
      congr 1
      · funext p' c
        symm
        show eQ S dh m (exX hdh Wd) (eStep S dh m τ η ys (exX hdh Wd) (exRun hdh τ η ys Wd t)) p'
          (finProdFinEquiv (j, c)) = _
        unfold eQ eStep
        rw [lin_step hn]
        congr 1
        congr 1
        refine Finset.sum_congr rfl fun p _ => ?_
        congr 1
        simp only [eBQ, mg, Equiv.symm_apply_apply]
        rw [hgo, headDQ_smul]
        field_simp
        rfl
      · funext p' c
        symm
        show eK S dh m (exX hdh Wd) (eStep S dh m τ η ys (exX hdh Wd) (exRun hdh τ η ys Wd t)) p'
          (finProdFinEquiv (j, c)) = _
        unfold eK eStep
        rw [lin_step hn]
        congr 1
        congr 1
        refine Finset.sum_congr rfl fun p _ => ?_
        congr 1
        simp only [eBK, mg, Equiv.symm_apply_apply]
        rw [hgo, headDK_smul]
        field_simp
        rfl
      · funext p' c
        symm
        show eV S dh m (exX hdh Wd) (eStep S dh m τ η ys (exX hdh Wd) (exRun hdh τ η ys Wd t)) p'
          (finProdFinEquiv (j, c)) = _
        unfold eV eStep
        rw [lin_step hn]
        congr 1
        congr 1
        refine Finset.sum_congr rfl fun p _ => ?_
        congr 1
        simp only [eBV, mg, Equiv.symm_apply_apply]
        rw [hgo, headDV_smul]
        field_simp
        rfl
      · funext c
        symm
        show eU dh m (eStep S dh m τ η ys (exX hdh Wd) (exRun hdh τ η ys Wd t)) (finProdFinEquiv (j, c)) = _
        rw [eU_step hn]
        simp only [eOut, mg, Equiv.symm_apply_apply]
        rfl

/-- The stream Gram moment of the block program is the executed stream Gram. -/
lemma ts_gram (hm : 0 < m) (p p' : Fin S) :
    (∑ j, trGram hdh (bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j) p p') / m = eGram (exX hdh Wd) p p' := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hd' : (dh : ℝ) ≠ 0 := by exact_mod_cast hdh.ne'
  unfold trGram eGram
  simp_rw [ts_row_x hdh Wd]
  rw [sum_hv (fun i => exX hdh Wd p i * exX hdh Wd p' i), ← Finset.mul_sum]
  push_cast
  field_simp

/-- The block program's stream-Gram functional (the `Gn` of `train_limit`). -/
def tsGn (m : ℕ) (W : DIdx (trainSpec S dh hdh) m → ℝ) (p p' : Fin S) : ℝ :=
  (∑ j, trGram hdh (bvars (trainSpec S dh hdh) m W (4 * S + 1) j) p p') / m

/-- The moments of the block program (`momSeq`) for the dense weights Wd. -/
abbrev tsMom (t : ℕ) : Fin (momN S T) → ℝ :=
  momSeq (trainSpec S dh hdh) (4 * S + 1) (momN S T) (trPsi S dh T τ η ys) (fun m W => trMom0 S T (tsGn hdh m W)) t m Wd

/-- **The block program's moments are the executed moments**: the stream Gram and the executed outputs. -/
theorem exec_moments (hm : 0 < m) : ∀ t, t ≤ T + 1 → tsMom hdh T τ η ys Wd t = exMom hdh T τ η ys Wd t := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hconst : ∀ c : ℝ, (∑ _j : Fin m, c) / m = c := fun c => by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  intro t
  induction t with
  | zero =>
      intro _
      funext i
      refine Fin.addCases (fun g => ?_) (fun f => ?_) i
      · simp only [tsMom, momSeq, trMom0, exMom, Fin.addCases_left]
        exact ts_gram hdh Wd hm _ _
      · simp only [tsMom, momSeq, trMom0, exMom, Fin.addCases_right]
        rw [if_neg (Nat.not_lt_zero _)]
  | succ t ih =>
      intro ht
      have ih' := ih (by omega)
      funext i
      show (∑ j, trPsi S dh T τ η ys t i (joint (tsMom hdh T τ η ys Wd t)
        (bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j))) / m = _
      rw [ih']
      refine Fin.addCases (fun g => ?_) (fun f => ?_) i
      · simp only [trPsi, Fin.addCases_left, joint_castAdd]
        rw [hconst]
        simp only [exMom, Fin.addCases_left]
      · simp only [trPsi, Fin.addCases_right]
        by_cases h : ((finProdFinEquiv.symm f).1 : ℕ) = t
        · simp only [if_pos h]
          have hs : ∀ j : Fin m, stateAt S dh T τ η ys (joint (exMom hdh T τ η ys Wd t)
              (bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j)) t = exState hdh τ η ys Wd t j :=
            exec_state hdh T τ η ys Wd hm t (by omega)
          simp only [outAt, hs]
          simp only [exMom, Fin.addCases_right, if_pos (show ((finProdFinEquiv.symm f).1 : ℕ) < t + 1 by omega)]
          have e : ∀ x : Fin (T + 1), (x : ℕ) = t → exRun hdh τ η ys Wd x = exRun hdh τ η ys Wd t := by
            intro x hx
            rw [hx]
          rw [e _ h, eF_eq hm hdh]
          simp only [exState, eOut, hv_mg]
        · simp only [if_neg h, joint_castAdd]
          rw [hconst]
          simp only [exMom, Fin.addCases_right]
          by_cases h2 : ((finProdFinEquiv.symm f).1 : ℕ) < t
          · rw [if_pos h2, if_pos (by omega)]
          · rw [if_neg h2, if_neg (by omega)]

/-- **Executed-run equality** (exact, every width m > 0, every weight value, every step t ≤ T + 1): the block
    program's moments are the executed stream Gram and the executed outputs f_s (s < t), and `stateAt` at head j
    (queries, keys, values at the stream and W_O,tᵀ r/√n) is the executed dense SGD run at head j. -/
theorem train_exec (hm : 0 < m) (t : ℕ) (ht : t ≤ T + 1) :
    (∀ p p', tsMom hdh T τ η ys Wd t (idxG p p') = eGram (exX hdh Wd) p p') ∧
    (∀ (s : Fin (T + 1)) (p : Fin S), (s : ℕ) < t →
      tsMom hdh T τ η ys Wd t (idxF s p) = eF S dh m τ (exX hdh Wd) (exRun hdh τ η ys Wd s) p) ∧
    ∀ j : Fin m, stateAt S dh T τ η ys (joint (tsMom hdh T τ η ys Wd t)
        (bvars (trainSpec S dh hdh) m Wd (4 * S + 1) j)) t = exState hdh τ η ys Wd t j := by
  rw [exec_moments hdh T τ η ys Wd hm t ht]
  refine ⟨fun p p' => exMom_G hdh T τ η ys Wd t p p', fun s p hs => ?_, exec_state hdh T τ η ys Wd hm t ht⟩
  rw [exMom_F, if_pos hs]

end Exec

/-! ### The limit of the executed network -/

/-- A pseudo-Lipschitz function of finitely many pseudo-Lipschitz functions is pseudo-Lipschitz. -/
lemma PLx.comp_pl {r n : ℕ} {g : (Fin r → ℝ) → ℝ} (hg : PLx g) {s : Fin r → (Fin n → ℝ) → ℝ}
    (hs : ∀ j, PLx (s j)) : PLx (fun v => g (fun j => s j v)) := by
  obtain ⟨L, p, h⟩ := hg
  have := LocPL.comp_pl (Θ := ℝ) (θ₀ := 0) h (F := fun j _ e => s j e) (fun j => by
    obtain ⟨L', p', h'⟩ := hs j
    exact LocPL.of_pl h')
  exact this.pl_at

lemma bcvp_congr_pos {D : ℕ} {Sp : Spec D} {X Y : ∀ m, (DIdx Sp m → ℝ) → ℝ} {c : ℝ}
    (h : ∀ m, 0 < m → ∀ W, X m W = Y m W) (hY : BCvP Sp Y c) : BCvP Sp X c := by
  intro ε hε
  refine (hY ε hε).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with m hm
  congr 1
  ext W
  simp only [Set.mem_setOf_eq, h m hm W]

/-- The per-head state as one flat vector (queries, keys, values of the S positions, then u). -/
def tsVec {S dh : ℕ} (st : TState S dh) : Fin (S * dh + S * dh + S * dh + dh) → ℝ :=
  Fin.append (Fin.append (Fin.append (rowsFlat st.q) (rowsFlat st.k)) (rowsFlat st.vv)) st.u

lemma plx_tsVec (S dh T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) (t : ℕ) (i : Fin (S * dh + S * dh + S * dh + dh)) :
    PLx (fun v : JV S dh T => tsVec (stateAt S dh T τ η ys v t) i) := by
  obtain ⟨hq, hk, hv, hu⟩ := plx_state S dh T τ η ys t
  refine Fin.addCases (fun i1 => ?_) (fun iu => ?_) i
  · refine Fin.addCases (fun i2 => ?_) (fun iv => ?_) i1
    · refine Fin.addCases (fun iq => ?_) (fun ik => ?_) i2
      · simp only [tsVec, Fin.append_left, rowsFlat]
        exact hq _ _
      · simp only [tsVec, Fin.append_left, Fin.append_right, rowsFlat]
        exact hk _ _
    · simp only [tsVec, Fin.append_left, Fin.append_right, rowsFlat]
      exact hv _ _
  · simp only [tsVec, Fin.append_right]
    exact hu _

section ExecLimit

variable {S dh : ℕ} (hdh : 0 < dh) (T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

/-- The limit stream Gram of `trainSpec`. -/
def tsGs (p p' : Fin S) : ℝ := blockLimit (trainSpec S dh hdh) (4 * S + 1) (fun r => trGram hdh r p p')

/-- The limit moments of the training dynamics at step t. -/
abbrev tsLim (t : ℕ) : Fin (momN S T) → ℝ :=
  momLim (trainSpec S dh hdh) (4 * S + 1) (momN S T) (trPsi S dh T τ η ys) (trMom0 S T (tsGs hdh)) t

/-- **The executed network converges** (fixed head_dim, H = m heads, T SGD steps on W_Q, W_K, W_V, W_O, frozen stream
    and readout): the executed stream Gram, the executed outputs f_t (t ≤ T) and the head average of every
    pseudo-Lipschitz statistic of the executed per-head trained state (q, k, v at the stream and W_O,tᵀ r/√n at head j,
    step t ≤ T + 1) converge in probability to the limit recursion. -/
theorem train_exec_limit :
    (∀ p p', BCvP (trainSpec S dh hdh) (fun m W => eGram (exX hdh W) p p') (tsGs hdh p p')) ∧
    (∀ (t : ℕ) (ht : t < T + 1) (p : Fin S), BCvP (trainSpec S dh hdh)
      (fun m W => eF S dh m τ (exX hdh W) (exRun hdh τ η ys W t) p)
      (tsLim hdh T τ η ys (t + 1) (idxF ⟨t, ht⟩ p))) ∧
    ∀ (g : (Fin (S * dh + S * dh + S * dh + dh) → ℝ) → ℝ), PLx g → ∀ t, t ≤ T + 1 →
      BCvP (trainSpec S dh hdh) (fun m W => (∑ j, g (tsVec (exState hdh τ η ys W t j))) / m)
        (blockLimit (trainSpec S dh hdh) (4 * S + 1)
          (fun r => g (tsVec (stateAt S dh T τ η ys (joint (tsLim hdh T τ η ys t) r) t)))) := by
  obtain ⟨hmom, hstat⟩ := train_limit (S := S) (T := T) (τ := τ) (η := η) (ys := ys) hdh
  refine ⟨fun p p' => ?_, fun t ht p => ?_, fun g hg t ht => ?_⟩
  · refine bcvp_congr_pos (Y := fun m W => (∑ j, trGram hdh (bvars (trainSpec S dh hdh) m W (4 * S + 1) j) p p') / m)
      (fun m hm W => (ts_gram hdh W hm p p').symm) ?_
    intro ε hε
    exact block_master_free (trainSpec S dh hdh) (trainSpec_blockPL S dh hdh) (trainSpec_momentFree S dh hdh)
      (4 * S + 1) (fun r => trGram hdh r p p') (pl_trGram hdh p p') ε hε
  · refine bcvp_congr_pos (fun m hm W => ?_) (hmom (t + 1) (idxF ⟨t, ht⟩ p))
    have := (train_exec hdh T τ η ys W hm (t + 1) (by omega)).2.1 ⟨t, ht⟩ p (Nat.lt_succ_self t)
    exact this.symm
  · have hH : PLx (fun v : JV S dh T => g (tsVec (stateAt S dh T τ η ys v t))) :=
      PLx.comp_pl hg (fun i => plx_tsVec S dh T τ η ys t i)
    refine bcvp_congr_pos (fun m hm W => ?_) (hstat _ hH t)
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← (train_exec hdh T τ η ys W hm t ht).2.2 j]
    rfl

end ExecLimit

end TensorEngine.Blocks
