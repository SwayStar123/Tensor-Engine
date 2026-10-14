/- The backward maps of `Net.lean` are the gradient of the loss: for every direction D the derivative of
   t ↦ loss(W + t D) at 0 is Σ (gradient entries) (direction entries) (`net_hasDerivAt_dir`), by forward-mode
   differentiation through the network (tangents `tQ` ... `tF`) and the adjoint identity `adjoint` (the three
   adjoint pairs: linear / linearT, attendMap / attendBackV, attendBackP, softmax Jacobian (symmetric),
   contract / contractBackA, contractBackB). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Net
import TensorEngine.Proofs.AttentionLimit.Softmax

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open Ops

variable {S n : ℕ}

/-! ### Coordinates of the executed maps -/

section Apply

variable (W : NW n) (H : Fin S → Fin n → ℝ) (dl : Fin S → ℝ → ℝ)

lemma nQ_apply (p : Fin S) (i : Fin n) : nQ W H p i = (∑ j, W.WQ i j * H p j) * (1 / Real.sqrt n) := by
  simp [nQ]
lemma nK_apply (p : Fin S) (i : Fin n) : nK W H p i = (∑ j, W.WK i j * H p j) * (1 / Real.sqrt n) := by
  simp [nK]
lemma nV_apply (p : Fin S) (i : Fin n) : nV W H p i = (∑ j, W.WV i j * H p j) * (1 / Real.sqrt n) := by
  simp [nV]
lemma nSc_apply (p q : Fin S) : nSc W H p q = (∑ c, nQ W H p c * nK W H q c) * (1 / (n : ℝ)) := by
  simp [nSc]
lemma nP_apply (p q : Fin S) : nP W H p q = causalSoftmaxRow p (nSc W H p) q := rfl
lemma nA_apply (p : Fin S) (c : Fin n) : nA W H p c = ∑ q, nP W H p q * nV W H q c := by
  simp [nA, attendMap_apply]
lemma nY_apply (p : Fin S) (i : Fin n) : nY W H p i = (∑ j, W.WO i j * nA W H p j) * (1 / Real.sqrt n) := by
  simp [nY]
lemma nF_apply (p : Fin S) : nF W H p = (∑ i, W.v i * nY W H p i) * (1 / (n : ℝ)) := by
  simp [nF]
lemma bA_apply (p : Fin S) (c : Fin n) :
    bA dl W H p c = (∑ i, bY dl W H p i * W.WO i c) * (1 / Real.sqrt n) := by
  simp [bA]
lemma bV_apply (q : Fin S) (c : Fin n) : bV dl W H q c = ∑ p, bA dl W H p c * nP W H p q := by
  simp [bV]
lemma bPm_apply (p q : Fin S) : bPm dl W H p q = ∑ c, bA dl W H p c * nV W H q c := by
  simp [bPm]
lemma bSc_apply (p q : Fin S) : bSc dl W H p q = causalSoftmaxBackRow p (nSc W H p) (bPm dl W H p) q := rfl
lemma bQ_apply (p : Fin S) (c : Fin n) :
    bQ dl W H p c = ∑ k, bSc dl W H p k * (1 / (n : ℝ)) * nK W H k c := by
  simp [bQ]
lemma bK_apply (q : Fin S) (c : Fin n) :
    bK dl W H q c = ∑ p, bSc dl W H p q * (1 / (n : ℝ)) * nQ W H p c := by
  simp [bK]

end Apply

lemma NW.line_zero (W D : NW n) : W.line D 0 = W := by
  cases W
  simp [NW.line]

/-! ### Tangents -/

section Tangent

variable (W D : NW n) (H : Fin S → Fin n → ℝ)

def tQ (p : Fin S) (i : Fin n) : ℝ := (∑ j, D.WQ i j * H p j) * (1 / Real.sqrt n)
def tK (p : Fin S) (i : Fin n) : ℝ := (∑ j, D.WK i j * H p j) * (1 / Real.sqrt n)
def tV (p : Fin S) (i : Fin n) : ℝ := (∑ j, D.WV i j * H p j) * (1 / Real.sqrt n)
def tSc (p q : Fin S) : ℝ := (∑ c, (tQ D H p c * nK W H q c + nQ W H p c * tK D H q c)) * (1 / (n : ℝ))
def tP (p q : Fin S) : ℝ := causalSoftmaxBackRow p (nSc W H p) (tSc W D H p) q
def tA (p : Fin S) (c : Fin n) : ℝ := ∑ q, (tP W D H p q * nV W H q c + nP W H p q * tV D H q c)
def tY (p : Fin S) (i : Fin n) : ℝ :=
  (∑ j, (D.WO i j * nA W H p j + W.WO i j * tA W D H p j)) * (1 / Real.sqrt n)
def tF (p : Fin S) : ℝ := (∑ i, (D.v i * nY W H p i + W.v i * tY W D H p i)) * (1 / (n : ℝ))

end Tangent

/-! ### Forward-mode derivative -/

section Forward

variable (W D : NW n) (H : Fin S → Fin n → ℝ)

lemma hasDerivAt_affine'' (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a

lemma hd_lin (a b h : Fin n → ℝ) (r : ℝ) :
    HasDerivAt (fun t : ℝ => (∑ j, (a j + t * b j) * h j) * r) ((∑ j, b j * h j) * r) 0 := by
  have := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n)))
    fun j _ => (hasDerivAt_affine'' (a j) (b j)).mul_const (h j))
  exact this.mul_const r

lemma line_nQ (t : ℝ) (p : Fin S) (i : Fin n) :
    nQ (W.line D t) H p i = (∑ j, (W.WQ i j + t * D.WQ i j) * H p j) * (1 / Real.sqrt n) := by
  simp [nQ, NW.line]
lemma line_nK (t : ℝ) (p : Fin S) (i : Fin n) :
    nK (W.line D t) H p i = (∑ j, (W.WK i j + t * D.WK i j) * H p j) * (1 / Real.sqrt n) := by
  simp [nK, NW.line]
lemma line_nV (t : ℝ) (p : Fin S) (i : Fin n) :
    nV (W.line D t) H p i = (∑ j, (W.WV i j + t * D.WV i j) * H p j) * (1 / Real.sqrt n) := by
  simp [nV, NW.line]

lemma dQ (p : Fin S) (i : Fin n) : HasDerivAt (fun t => nQ (W.line D t) H p i) (tQ D H p i) 0 := by
  simp only [line_nQ, tQ]
  exact hd_lin _ _ _ _
lemma dK (p : Fin S) (i : Fin n) : HasDerivAt (fun t => nK (W.line D t) H p i) (tK D H p i) 0 := by
  simp only [line_nK, tK]
  exact hd_lin _ _ _ _
lemma dV (p : Fin S) (i : Fin n) : HasDerivAt (fun t => nV (W.line D t) H p i) (tV D H p i) 0 := by
  simp only [line_nV, tV]
  exact hd_lin _ _ _ _

lemma dSc (p q : Fin S) : HasDerivAt (fun t => nSc (W.line D t) H p q) (tSc W D H p q) 0 := by
  simp only [nSc_apply]
  have h := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun c _ => (dQ W D H p c).mul (dK W D H q c)).mul_const
    (1 / (n : ℝ))
  simp only [NW.line_zero] at h
  convert h using 1
  rfl

lemma dP (p q : Fin S) : HasDerivAt (fun t => nP (W.line D t) H p q) (tP W D H p q) 0 := by
  have h := softmaxRow_hasDerivAt_curve p q (fun j t => nSc (W.line D t) H p j) (tSc W D H p)
    (x₀ := 0) fun j => dSc W D H p j
  simp only [NW.line_zero] at h
  simpa only [nP_apply, tP] using h

lemma dA (p : Fin S) (c : Fin n) : HasDerivAt (fun t => nA (W.line D t) H p c) (tA W D H p c) 0 := by
  simp only [nA_apply]
  have h := HasDerivAt.fun_sum (u := (univ : Finset (Fin S))) fun q _ => (dP W D H p q).mul (dV W D H q c)
  simp only [NW.line_zero] at h
  convert h using 1
  simp [tA, mul_comm]

lemma dY (p : Fin S) (i : Fin n) : HasDerivAt (fun t => nY (W.line D t) H p i) (tY W D H p i) 0 := by
  have hfun : (fun t => nY (W.line D t) H p i) = fun t =>
      (∑ j, (W.WO i j + t * D.WO i j) * nA (W.line D t) H p j) * (1 / Real.sqrt n) := by
    funext t
    simp [nY, NW.line]
  rw [hfun]
  have h := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun j _ =>
    (hasDerivAt_affine'' (W.WO i j) (D.WO i j)).mul (dA W D H p j)).mul_const (1 / Real.sqrt n)
  simp only [NW.line_zero] at h
  convert h using 1
  simp [tY]

lemma dF (p : Fin S) : HasDerivAt (fun t => nF (W.line D t) H p) (tF W D H p) 0 := by
  have hfun : (fun t => nF (W.line D t) H p) = fun t =>
      (∑ i, (W.v i + t * D.v i) * nY (W.line D t) H p i) * (1 / (n : ℝ)) := by
    funext t
    simp [nF, NW.line]
  rw [hfun]
  have h := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun i _ =>
    (hasDerivAt_affine'' (W.v i) (D.v i)).mul (dY W D H p i)).mul_const (1 / (n : ℝ))
  simp only [NW.line_zero] at h
  convert h using 1
  simp [tF]

end Forward

/-! ### The adjoint identity -/

section Adjoint

variable (W D : NW n) (H : Fin S → Fin n → ℝ) (dl : Fin S → ℝ → ℝ)

/-- The softmax Jacobian is symmetric. -/
lemma back_symm (q : Fin S) (s x y : Fin S → ℝ) :
    ∑ k, y k * causalSoftmaxBackRow q s x k = ∑ k, causalSoftmaxBackRow q s y k * x k := by
  simp only [causalSoftmaxBackRow_apply]
  set P := causalSoftmaxRow q s
  have lhs : ∑ k, y k * (P k * (x k - ∑ j, x j * P j))
      = ∑ k, P k * y k * x k - (∑ k, y k * P k) * ∑ j, x j * P j := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  have rhs : ∑ k, P k * (y k - ∑ j, y j * P j) * x k
      = ∑ k, P k * y k * x k - (∑ k, y k * P k) * ∑ j, x j * P j := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [lhs, rhs]

/-- Σ_p Σ_c a_pc ((Σ_j DW_cj H_pj) r) = Σ_c Σ_j (Σ_p a_pc H_pj r) DW_cj. -/
lemma sum_outer (a H : Fin S → Fin n → ℝ) (DW : Fin n → Fin n → ℝ) (r : ℝ) :
    ∑ p, ∑ c, a p c * ((∑ j, DW c j * H p j) * r) = ∑ c, ∑ j, (∑ p, a p c * H p j * r) * DW c j := by
  calc ∑ p, ∑ c, a p c * ((∑ j, DW c j * H p j) * r)
      = ∑ p, ∑ c, ∑ j, a p c * H p j * r * DW c j := by
        refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun c _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ c, ∑ p, ∑ j, a p c * H p j * r * DW c j := Finset.sum_comm
    _ = ∑ c, ∑ j, ∑ p, a p c * H p j * r * DW c j := Finset.sum_congr rfl fun c _ => Finset.sum_comm
    _ = ∑ c, ∑ j, (∑ p, a p c * H p j * r) * DW c j := by
        refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_mul]

/-- The contract adjoint: Σ_pq b_pq S'_pq = ⟨backA, Q'⟩ + ⟨backB, K'⟩. -/
lemma contract_adj (b : Fin S → Fin S → ℝ) (Q K tQ tK : Fin S → Fin n → ℝ) (e : ℝ) :
    ∑ p, ∑ q, b p q * ((∑ c, (tQ p c * K q c + Q p c * tK q c)) * e)
      = (∑ p, ∑ c, (∑ k, b p k * e * K k c) * tQ p c) + ∑ q, ∑ c, (∑ p, b p q * e * Q p c) * tK q c := by
  have e1 : ∑ p, ∑ q, b p q * ((∑ c, (tQ p c * K q c + Q p c * tK q c)) * e)
      = (∑ p, ∑ q, ∑ c, b p q * e * tQ p c * K q c) + ∑ p, ∑ q, ∑ c, b p q * e * Q p c * tK q c := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun c _ => by ring
  have e2 : ∑ p, ∑ c, (∑ k, b p k * e * K k c) * tQ p c = ∑ p, ∑ q, ∑ c, b p q * e * tQ p c * K q c := by
    refine Finset.sum_congr rfl fun p _ => ?_
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun c _ => by ring
  have e3 : ∑ q, ∑ c, (∑ p, b p q * e * Q p c) * tK q c = ∑ p, ∑ q, ∑ c, b p q * e * Q p c * tK q c := by
    simp only [Finset.sum_mul]
    calc ∑ q, ∑ c, ∑ p, b p q * e * Q p c * tK q c = ∑ q, ∑ p, ∑ c, b p q * e * Q p c * tK q c :=
          Finset.sum_congr rfl fun q _ => Finset.sum_comm
      _ = ∑ p, ∑ q, ∑ c, b p q * e * Q p c * tK q c := Finset.sum_comm
  rw [e1, e2, e3]

/-- The attend adjoint: Σ_pc g_pc A'_pc = ⟨backP, P'⟩ + ⟨backV, V'⟩. -/
lemma attend_adj (g : Fin S → Fin n → ℝ) (P tP : Fin S → Fin S → ℝ) (V tV : Fin S → Fin n → ℝ) :
    ∑ p, ∑ c, g p c * (∑ q, (tP p q * V q c + P p q * tV q c))
      = (∑ p, ∑ q, tP p q * (∑ c, g p c * V q c)) + ∑ q, ∑ c, (∑ p, g p c * P p q) * tV q c := by
  have e1 : ∑ p, ∑ c, g p c * (∑ q, (tP p q * V q c + P p q * tV q c))
      = (∑ p, ∑ c, ∑ q, g p c * (tP p q * V q c)) + ∑ p, ∑ c, ∑ q, g p c * (P p q * tV q c) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun q _ => by ring
  have e2 : ∑ p, ∑ q, tP p q * (∑ c, g p c * V q c) = ∑ p, ∑ c, ∑ q, g p c * (tP p q * V q c) := by
    refine Finset.sum_congr rfl fun p _ => ?_
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun q _ => by ring
  have e3 : ∑ q, ∑ c, (∑ p, g p c * P p q) * tV q c = ∑ p, ∑ c, ∑ q, g p c * (P p q * tV q c) := by
    simp only [Finset.sum_mul]
    calc ∑ q, ∑ c, ∑ p, g p c * P p q * tV q c = ∑ q, ∑ p, ∑ c, g p c * P p q * tV q c :=
          Finset.sum_congr rfl fun q _ => Finset.sum_comm
      _ = ∑ p, ∑ q, ∑ c, g p c * P p q * tV q c := Finset.sum_comm
      _ = ∑ p, ∑ c, ∑ q, g p c * P p q * tV q c := Finset.sum_congr rfl fun p _ => Finset.sum_comm
      _ = ∑ p, ∑ c, ∑ q, g p c * (P p q * tV q c) :=
          Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun q _ => by ring
  rw [e1, e2, e3]

/-- The linear adjoint: Σ_i y_i ((Σ_j w_ij x_j) r) = Σ_j ((Σ_i y_i w_ij) r) x_j. -/
lemma lin_adj (y : Fin n → ℝ) (w : Fin n → Fin n → ℝ) (x : Fin n → ℝ) (r : ℝ) :
    ∑ i, y i * ((∑ j, w i j * x j) * r) = ∑ j, ((∑ i, y i * w i j) * r) * x j := by
  calc ∑ i, y i * ((∑ j, w i j * x j) * r) = ∑ i, ∑ j, y i * w i j * x j * r := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ j, ∑ i, y i * w i j * x j * r := Finset.sum_comm
    _ = ∑ j, ((∑ i, y i * w i j) * r) * x j := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_mul, Finset.sum_mul]
        exact Finset.sum_congr rfl fun i _ => by ring

/-- The adjoint identity: Σ_p ℓ_p'(f_p) f'_p is the inner product of the executed gradient with the direction. -/
theorem adjoint : ∑ p, dl p (nF W H p) * tF W D H p = gradDot dl W D H := by
  have hf : ∀ p, dl p (nF W H p) * tF W D H p
      = (∑ i, (dl p (nF W H p) * nY W H p i * (1 / (n : ℝ))) * D.v i) + ∑ i, bY dl W H p i * tY W D H p i := by
    intro p
    unfold tF bY
    rw [← Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  have h1 : ∑ p, ∑ i, (dl p (nF W H p) * nY W H p i * (1 / (n : ℝ))) * D.v i = ∑ i, gv dl W H i * D.v i := by
    unfold gv
    simp only [Finset.sum_mul]
    exact Finset.sum_comm
  have h2 : ∀ p, ∑ i, bY dl W H p i * tY W D H p i
      = (∑ i, bY dl W H p i * ((∑ j, D.WO i j * nA W H p j) * (1 / Real.sqrt n)))
        + ∑ i, bY dl W H p i * ((∑ j, W.WO i j * tA W D H p j) * (1 / Real.sqrt n)) := by
    intro p
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold tY
    rw [Finset.sum_add_distrib]
    ring
  have h3 : ∑ p, ∑ i, bY dl W H p i * ((∑ j, D.WO i j * nA W H p j) * (1 / Real.sqrt n))
      = ∑ i, ∑ j, gWO dl W H i j * D.WO i j := by
    unfold gWO
    exact sum_outer (bY dl W H) (nA W H) D.WO (1 / Real.sqrt n)
  have h4 : ∑ p, ∑ i, bY dl W H p i * ((∑ j, W.WO i j * tA W D H p j) * (1 / Real.sqrt n))
      = ∑ p, ∑ j, bA dl W H p j * tA W D H p j := by
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [lin_adj]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [bA_apply]
  have h5 : ∑ p, ∑ j, bA dl W H p j * tA W D H p j
      = (∑ p, ∑ q, tP W D H p q * bPm dl W H p q) + ∑ q, ∑ c, bV dl W H q c * tV D H q c := by
    simp only [bPm_apply, bV_apply]
    exact attend_adj (bA dl W H) (nP W H) (tP W D H) (nV W H) (tV D H)
  have h6 : ∑ p, ∑ q, tP W D H p q * bPm dl W H p q = ∑ p, ∑ q, bSc dl W H p q * tSc W D H p q := by
    refine Finset.sum_congr rfl fun p _ => ?_
    have := back_symm p (nSc W H p) (tSc W D H p) (bPm dl W H p)
    simp only [bSc_apply, tP]
    rw [← this]
    exact Finset.sum_congr rfl fun q _ => mul_comm _ _
  have h7 : ∑ p, ∑ q, bSc dl W H p q * tSc W D H p q
      = (∑ p, ∑ c, bQ dl W H p c * tQ D H p c) + ∑ q, ∑ c, bK dl W H q c * tK D H q c := by
    simp only [bQ_apply, bK_apply, tSc]
    exact contract_adj (bSc dl W H) (nQ W H) (nK W H) (tQ D H) (tK D H) (1 / (n : ℝ))
  have h8 : ∑ p, ∑ c, bQ dl W H p c * tQ D H p c = ∑ i, ∑ j, gWQ dl W H i j * D.WQ i j := by
    unfold gWQ tQ
    exact sum_outer (bQ dl W H) H D.WQ (1 / Real.sqrt n)
  have h9 : ∑ q, ∑ c, bK dl W H q c * tK D H q c = ∑ i, ∑ j, gWK dl W H i j * D.WK i j := by
    unfold gWK tK
    exact sum_outer (bK dl W H) H D.WK (1 / Real.sqrt n)
  have h10 : ∑ q, ∑ c, bV dl W H q c * tV D H q c = ∑ i, ∑ j, gWV dl W H i j * D.WV i j := by
    unfold gWV tV
    exact sum_outer (bV dl W H) H D.WV (1 / Real.sqrt n)
  unfold gradDot
  calc ∑ p, dl p (nF W H p) * tF W D H p
      = ∑ p, ((∑ i, (dl p (nF W H p) * nY W H p i * (1 / (n : ℝ))) * D.v i)
          + ((∑ i, bY dl W H p i * ((∑ j, D.WO i j * nA W H p j) * (1 / Real.sqrt n)))
          + ∑ i, bY dl W H p i * ((∑ j, W.WO i j * tA W D H p j) * (1 / Real.sqrt n)))) := by
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [hf, h2]
    _ = (∑ p, ∑ i, (dl p (nF W H p) * nY W H p i * (1 / (n : ℝ))) * D.v i)
          + (∑ p, ∑ i, bY dl W H p i * ((∑ j, D.WO i j * nA W H p j) * (1 / Real.sqrt n)))
          + ∑ p, ∑ i, bY dl W H p i * ((∑ j, W.WO i j * tA W D H p j) * (1 / Real.sqrt n)) := by
        simp only [Finset.sum_add_distrib]
        ring
    _ = _ := by
        rw [h1, h3, h4, h5, h6, h7, h8, h9, h10]
        ring

end Adjoint

/-! ### The gradient -/

/-- **The executed backward pass is the gradient**: for every differentiable loss ℓ_p (derivative dl p) and every
    direction D, d/dt loss(W + t D) at 0 is ⟨executed gradient, D⟩. -/
theorem net_hasDerivAt_dir (ℓ dl : Fin S → ℝ → ℝ) (hℓ : ∀ p f, HasDerivAt (ℓ p) (dl p f) f)
    (W D : NW n) (H : Fin S → Fin n → ℝ) :
    HasDerivAt (fun t => lossN ℓ (W.line D t) H) (gradDot dl W D H) 0 := by
  have h := HasDerivAt.fun_sum (u := (univ : Finset (Fin S))) fun p _ =>
    (hℓ p (nF (W.line D 0) H p)).comp_of_eq 0 (dF W D H p) rfl
  simp only [NW.line_zero] at h
  unfold lossN
  rw [← adjoint W D H dl]
  exact h

end TensorEngine.Programs.AttnNet
