/- The backward maps of `Net.lean` (multi-head attention, trained embedding) are the gradient of the loss: for every
   direction D the derivative of t ↦ loss(W + t D) at 0 is Σ (gradient entries) (direction entries)
   (`net_hasDerivAt_dir`), by forward-mode differentiation through the network (tangents `tH` ... `tF`) and the
   adjoint identity `adjoint` (the adjoint pairs: embedding / gE, linear / linearT per head and per Q,K,V, attendMap /
   attendBackV, attendBackP, softmax Jacobian (symmetric), contract / contractBackA, contractBackB, and the sum over
   heads of the output projections). The generic adjoint lemmas are those of round 4
   (`Programs.AttnNet.back_symm`, `sum_outer`, `contract_adj`, `attend_adj`, `lin_adj`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Net
import TensorEngine.Proofs.AttentionLimit.Grad

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Ops

variable {H S d n : ℕ}

/-! ### Tangents -/

section Tangent

variable (W D : NW H d n) (x : Fin S → Fin d → ℝ)

def tH (p : Fin S) (i : Fin n) : ℝ := ∑ c, D.E i c * x p c

def tZ (k : Fin 3) (hd : Fin H) (p : Fin S) (i : Fin n) : ℝ :=
  ((∑ j, D.WZ k hd i j * nH W x p j) + ∑ j, W.WZ k hd i j * tH D x p j) * (1 / Real.sqrt n)

def tSc (hd : Fin H) (p q : Fin S) : ℝ :=
  (∑ c, (tZ W D x 0 hd p c * nZ 1 hd W x q c + nZ 0 hd W x p c * tZ W D x 1 hd q c)) * (1 / (n : ℝ))

def tP (hd : Fin H) (p q : Fin S) : ℝ := causalSoftmaxBackRow p (nSc hd W x p) (tSc W D x hd p) q

def tA (hd : Fin H) (p : Fin S) (c : Fin n) : ℝ :=
  ∑ q, (tP W D x hd p q * nZ 2 hd W x q c + nP hd W x p q * tZ W D x 2 hd q c)

def tYh (hd : Fin H) (p : Fin S) (i : Fin n) : ℝ :=
  (∑ j, (D.WO hd i j * nA hd W x p j + W.WO hd i j * tA W D x hd p j)) * (1 / Real.sqrt n)

def tY (p : Fin S) (i : Fin n) : ℝ := ∑ hd, tYh W D x hd p i

def tF (p : Fin S) : ℝ := (∑ i, (D.v i * nY W x p i + W.v i * tY W D x p i)) * (1 / (n : ℝ))

end Tangent

/-! ### Forward-mode derivative -/

section Forward

variable (W D : NW H d n) (x : Fin S → Fin d → ℝ)

lemma line_nH (t : ℝ) (p : Fin S) (i : Fin n) :
    nH (W.line D t) x p i = ∑ c, (W.E i c + t * D.E i c) * x p c := by
  simp [nH, NW.line]

lemma line_nZ (k : Fin 3) (hd : Fin H) (t : ℝ) (p : Fin S) (i : Fin n) :
    nZ k hd (W.line D t) x p i
      = (∑ j, (W.WZ k hd i j + t * D.WZ k hd i j) * nH (W.line D t) x p j) * (1 / Real.sqrt n) := by
  simp [nZ, NW.line]

lemma dH (p : Fin S) (i : Fin n) : HasDerivAt (fun t => nH (W.line D t) x p i) (tH D x p i) 0 := by
  simp only [line_nH, tH]
  have h := HasDerivAt.fun_sum (u := (univ : Finset (Fin d)))
    fun c _ => (Programs.AttnNet.hasDerivAt_affine'' (W.E i c) (D.E i c)).mul_const (x p c)
  exact h

lemma dZ (k : Fin 3) (hd : Fin H) (p : Fin S) (i : Fin n) :
    HasDerivAt (fun t => nZ k hd (W.line D t) x p i) (tZ W D x k hd p i) 0 := by
  simp only [line_nZ]
  have h := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun j _ =>
    (Programs.AttnNet.hasDerivAt_affine'' (W.WZ k hd i j) (D.WZ k hd i j)).mul (dH W D x p j)).mul_const
    (1 / Real.sqrt n)
  simp only [NW.line_zero] at h
  convert h using 1
  simp [tZ, Finset.sum_add_distrib, nH_apply]

lemma dSc (hd : Fin H) (p q : Fin S) :
    HasDerivAt (fun t => nSc hd (W.line D t) x p q) (tSc W D x hd p q) 0 := by
  simp only [nSc_apply]
  have h := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n)))
    fun c _ => (dZ W D x 0 hd p c).mul (dZ W D x 1 hd q c)).mul_const (1 / (n : ℝ))
  simp only [NW.line_zero] at h
  convert h using 1
  rfl

lemma dP (hd : Fin H) (p q : Fin S) :
    HasDerivAt (fun t => nP hd (W.line D t) x p q) (tP W D x hd p q) 0 := by
  have h := Programs.AttnNet.softmaxRow_hasDerivAt_curve p q (fun j t => nSc hd (W.line D t) x p j)
    (tSc W D x hd p) (x₀ := 0) fun j => dSc W D x hd p j
  simp only [NW.line_zero] at h
  simpa only [nP_apply, tP] using h

lemma dA (hd : Fin H) (p : Fin S) (c : Fin n) :
    HasDerivAt (fun t => nA hd (W.line D t) x p c) (tA W D x hd p c) 0 := by
  simp only [nA_apply]
  have h := HasDerivAt.fun_sum (u := (univ : Finset (Fin S)))
    fun q _ => (dP W D x hd p q).mul (dZ W D x 2 hd q c)
  simp only [NW.line_zero] at h
  convert h using 1
  simp [tA, mul_comm]

lemma dYh (hd : Fin H) (p : Fin S) (i : Fin n) :
    HasDerivAt (fun t => nYh hd (W.line D t) x p i) (tYh W D x hd p i) 0 := by
  have hfun : (fun t => nYh hd (W.line D t) x p i) = fun t =>
      (∑ j, (W.WO hd i j + t * D.WO hd i j) * nA hd (W.line D t) x p j) * (1 / Real.sqrt n) := by
    funext t
    simp [nYh, NW.line]
  rw [hfun]
  have h := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun j _ =>
    (Programs.AttnNet.hasDerivAt_affine'' (W.WO hd i j) (D.WO hd i j)).mul (dA W D x hd p j)).mul_const
    (1 / Real.sqrt n)
  simp only [NW.line_zero] at h
  convert h using 1
  simp [tYh]

lemma dY (p : Fin S) (i : Fin n) :
    HasDerivAt (fun t => nY (W.line D t) x p i) (tY W D x p i) 0 := by
  have h := HasDerivAt.fun_sum (u := (univ : Finset (Fin H))) fun hd _ => dYh W D x hd p i
  exact h

lemma dF (p : Fin S) : HasDerivAt (fun t => nF (W.line D t) x p) (tF W D x p) 0 := by
  have hfun : (fun t => nF (W.line D t) x p) = fun t =>
      (∑ i, (W.v i + t * D.v i) * nY (W.line D t) x p i) * (1 / (n : ℝ)) := by
    funext t
    simp [nF, NW.line]
  rw [hfun]
  have h := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun i _ =>
    (Programs.AttnNet.hasDerivAt_affine'' (W.v i) (D.v i)).mul (dY W D x p i)).mul_const (1 / (n : ℝ))
  simp only [NW.line_zero] at h
  convert h using 1
  simp [tF]

end Forward

/-! ### The adjoint identity -/

section Adjoint

variable (W D : NW H d n) (x : Fin S → Fin d → ℝ) (dl : Fin S → ℝ → ℝ)

lemma bZ_zero (hd : Fin H) : bZ dl 0 hd W x = bQ dl hd W x := rfl
lemma bZ_one (hd : Fin H) : bZ dl 1 hd W x = bK dl hd W x := rfl
lemma bZ_two (hd : Fin H) : bZ dl 2 hd W x = bV dl hd W x := rfl

/-- The adjoint of the per-matrix linear maps: for each k, hd. -/
lemma Z_adj (k : Fin 3) (hd : Fin H) :
    ∑ p, ∑ c, bZ dl k hd W x p c * tZ W D x k hd p c
      = (∑ i, ∑ j, gWZ dl k hd W x i j * D.WZ k hd i j)
        + ∑ p, ∑ j, ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j := by
  have e1 : ∀ p c, bZ dl k hd W x p c * tZ W D x k hd p c
      = bZ dl k hd W x p c * ((∑ j, D.WZ k hd c j * nH W x p j) * (1 / Real.sqrt n))
        + bZ dl k hd W x p c * ((∑ j, W.WZ k hd c j * tH D x p j) * (1 / Real.sqrt n)) := by
    intro p c
    unfold tZ
    ring
  simp only [e1, Finset.sum_add_distrib]
  congr 1
  · unfold gWZ
    exact Programs.AttnNet.sum_outer (bZ dl k hd W x) (nH W x) (D.WZ k hd) (1 / Real.sqrt n)
  · refine Finset.sum_congr rfl fun p _ => ?_
    exact Programs.AttnNet.lin_adj (bZ dl k hd W x p) (W.WZ k hd) (tH D x p) (1 / Real.sqrt n)

/-- The adjoint through one head's attention: the output-projection direction term plus the Q, K, V tangent terms. -/
lemma head_adj (hd : Fin H) :
    ∑ p, ∑ i, bY dl W x p i * tYh W D x hd p i
      = (∑ i, ∑ j, gWO dl hd W x i j * D.WO hd i j)
        + ((∑ p, ∑ c, bZ dl 0 hd W x p c * tZ W D x 0 hd p c)
          + (∑ p, ∑ c, bZ dl 1 hd W x p c * tZ W D x 1 hd p c)
          + ∑ p, ∑ c, bZ dl 2 hd W x p c * tZ W D x 2 hd p c) := by
  have h2 : ∀ p, ∑ i, bY dl W x p i * tYh W D x hd p i
      = (∑ i, bY dl W x p i * ((∑ j, D.WO hd i j * nA hd W x p j) * (1 / Real.sqrt n)))
        + ∑ i, bY dl W x p i * ((∑ j, W.WO hd i j * tA W D x hd p j) * (1 / Real.sqrt n)) := by
    intro p
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold tYh
    rw [Finset.sum_add_distrib]
    ring
  have h3 : ∑ p, ∑ i, bY dl W x p i * ((∑ j, D.WO hd i j * nA hd W x p j) * (1 / Real.sqrt n))
      = ∑ i, ∑ j, gWO dl hd W x i j * D.WO hd i j := by
    unfold gWO
    exact Programs.AttnNet.sum_outer (bY dl W x) (nA hd W x) (D.WO hd) (1 / Real.sqrt n)
  have h4 : ∑ p, ∑ i, bY dl W x p i * ((∑ j, W.WO hd i j * tA W D x hd p j) * (1 / Real.sqrt n))
      = ∑ p, ∑ j, bA dl hd W x p j * tA W D x hd p j := by
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Programs.AttnNet.lin_adj]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [bA_apply]
  have h5 : ∑ p, ∑ j, bA dl hd W x p j * tA W D x hd p j
      = (∑ p, ∑ q, tP W D x hd p q * bPm dl hd W x p q)
        + ∑ q, ∑ c, bV dl hd W x q c * tZ W D x 2 hd q c := by
    simp only [bPm_apply, bV_apply]
    exact Programs.AttnNet.attend_adj (bA dl hd W x) (nP hd W x) (tP W D x hd) (nZ 2 hd W x) (tZ W D x 2 hd)
  have h6 : ∑ p, ∑ q, tP W D x hd p q * bPm dl hd W x p q
      = ∑ p, ∑ q, bSc dl hd W x p q * tSc W D x hd p q := by
    refine Finset.sum_congr rfl fun p _ => ?_
    have := Programs.AttnNet.back_symm p (nSc hd W x p) (tSc W D x hd p) (bPm dl hd W x p)
    simp only [bSc_apply, tP]
    rw [← this]
    exact Finset.sum_congr rfl fun q _ => mul_comm _ _
  have h7 : ∑ p, ∑ q, bSc dl hd W x p q * tSc W D x hd p q
      = (∑ p, ∑ c, bQ dl hd W x p c * tZ W D x 0 hd p c)
        + ∑ q, ∑ c, bK dl hd W x q c * tZ W D x 1 hd q c := by
    simp only [bQ_apply, bK_apply, tSc]
    exact Programs.AttnNet.contract_adj (bSc dl hd W x) (nZ 0 hd W x) (nZ 1 hd W x) (tZ W D x 0 hd)
      (tZ W D x 1 hd) (1 / (n : ℝ))
  simp only [bZ_zero, bZ_one, bZ_two]
  calc ∑ p, ∑ i, bY dl W x p i * tYh W D x hd p i
      = ∑ p, ((∑ i, bY dl W x p i * ((∑ j, D.WO hd i j * nA hd W x p j) * (1 / Real.sqrt n)))
          + ∑ i, bY dl W x p i * ((∑ j, W.WO hd i j * tA W D x hd p j) * (1 / Real.sqrt n))) :=
        Finset.sum_congr rfl fun p _ => h2 p
    _ = (∑ p, ∑ i, bY dl W x p i * ((∑ j, D.WO hd i j * nA hd W x p j) * (1 / Real.sqrt n)))
          + ∑ p, ∑ i, bY dl W x p i * ((∑ j, W.WO hd i j * tA W D x hd p j) * (1 / Real.sqrt n)) :=
        Finset.sum_add_distrib
    _ = _ := by
        rw [h3, h4, h5, h6, h7]

/-- The adjoint identity: Σ_p ℓ_p'(f_p) f'_p is the inner product of the executed gradient with the direction. -/
theorem adjoint : ∑ p, dl p (nF W x p) * tF W D x p = gradDot dl W D x := by
  have hf : ∀ p, dl p (nF W x p) * tF W D x p
      = (∑ i, (dl p (nF W x p) * nY W x p i * (1 / (n : ℝ))) * D.v i) + ∑ i, bY dl W x p i * tY W D x p i := by
    intro p
    unfold tF bY
    rw [← Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  have h1 : ∑ p, ∑ i, (dl p (nF W x p) * nY W x p i * (1 / (n : ℝ))) * D.v i = ∑ i, gv dl W x i * D.v i := by
    unfold gv
    simp only [Finset.sum_mul]
    exact Finset.sum_comm
  -- the output projections: the sum over heads
  have h2 : ∑ p, ∑ i, bY dl W x p i * tY W D x p i = ∑ hd, ∑ p, ∑ i, bY dl W x p i * tYh W D x hd p i := by
    unfold tY
    simp only [Finset.mul_sum]
    calc ∑ p, ∑ i, ∑ hd, bY dl W x p i * tYh W D x hd p i
        = ∑ p, ∑ hd, ∑ i, bY dl W x p i * tYh W D x hd p i :=
          Finset.sum_congr rfl fun p _ => Finset.sum_comm
      _ = ∑ hd, ∑ p, ∑ i, bY dl W x p i * tYh W D x hd p i := Finset.sum_comm
  have h3 : ∀ hd, ∑ p, ∑ i, bY dl W x p i * tYh W D x hd p i
      = (∑ i, ∑ j, gWO dl hd W x i j * D.WO hd i j)
        + ∑ k : Fin 3, ∑ p, ∑ c, bZ dl k hd W x p c * tZ W D x k hd p c := by
    intro hd
    rw [head_adj, Fin.sum_univ_three]
  have h4 : ∀ k hd, ∑ p, ∑ c, bZ dl k hd W x p c * tZ W D x k hd p c
      = (∑ i, ∑ j, gWZ dl k hd W x i j * D.WZ k hd i j)
        + ∑ p, ∑ j, ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j :=
    fun k hd => Z_adj W D x dl k hd
  -- the embedding adjoint
  have h5 : ∑ p, ∑ j, bH dl W x p j * tH D x p j = ∑ i, ∑ c, gE dl W x i c * D.E i c := by
    unfold gE tH
    have e : ∀ p j, bH dl W x p j * (∑ c, D.E j c * x p c) = ∑ c, bH dl W x p j * x p c * D.E j c := by
      intro p j
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun c _ => by ring
    simp only [e, Finset.sum_mul]
    calc ∑ p, ∑ j, ∑ c, bH dl W x p j * x p c * D.E j c
        = ∑ j, ∑ p, ∑ c, bH dl W x p j * x p c * D.E j c := Finset.sum_comm
      _ = ∑ j, ∑ c, ∑ p, bH dl W x p j * x p c * D.E j c :=
          Finset.sum_congr rfl fun j _ => Finset.sum_comm
  have h6 : ∑ hd, ∑ k : Fin 3, ∑ p, ∑ j,
        ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j
      = ∑ p, ∑ j, bH dl W x p j * tH D x p j := by
    have e : ∀ p j, bH dl W x p j * tH D x p j
        = ∑ hd, ∑ k : Fin 3, ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j := by
      intro p j
      rw [bH_apply, Finset.sum_mul]
      refine Finset.sum_congr rfl fun hd _ => ?_
      rw [Finset.sum_mul]
    simp only [e]
    calc ∑ hd, ∑ k : Fin 3, ∑ p, ∑ j,
          ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j
        = ∑ hd, ∑ p, ∑ k : Fin 3, ∑ j,
          ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j :=
          Finset.sum_congr rfl fun hd _ => Finset.sum_comm
      _ = ∑ p, ∑ hd, ∑ k : Fin 3, ∑ j,
          ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j := Finset.sum_comm
      _ = ∑ p, ∑ hd, ∑ j, ∑ k : Fin 3,
          ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j :=
          Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun hd _ => Finset.sum_comm
      _ = ∑ p, ∑ j, ∑ hd, ∑ k : Fin 3,
          ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j :=
          Finset.sum_congr rfl fun p _ => Finset.sum_comm
  unfold gradDot
  have hsum : ∑ p, dl p (nF W x p) * tF W D x p
      = (∑ i, gv dl W x i * D.v i) + ∑ hd, ((∑ i, ∑ j, gWO dl hd W x i j * D.WO hd i j)
        + ∑ k : Fin 3, ((∑ i, ∑ j, gWZ dl k hd W x i j * D.WZ k hd i j)
          + ∑ p, ∑ j, ((∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n)) * tH D x p j)) := by
    calc ∑ p, dl p (nF W x p) * tF W D x p
        = ∑ p, ((∑ i, (dl p (nF W x p) * nY W x p i * (1 / (n : ℝ))) * D.v i)
            + ∑ i, bY dl W x p i * tY W D x p i) := Finset.sum_congr rfl fun p _ => hf p
      _ = (∑ p, ∑ i, (dl p (nF W x p) * nY W x p i * (1 / (n : ℝ))) * D.v i)
            + ∑ p, ∑ i, bY dl W x p i * tY W D x p i := Finset.sum_add_distrib
      _ = _ := by
          rw [h1, h2]
          congr 1
          refine Finset.sum_congr rfl fun hd _ => ?_
          rw [h3]
          congr 1
          exact Finset.sum_congr rfl fun k _ => h4 k hd
  rw [hsum]
  simp only [Finset.sum_add_distrib]
  rw [h6, h5]
  have hz : ∑ k : Fin 3, ∑ hd, ∑ i, ∑ j, gWZ dl k hd W x i j * D.WZ k hd i j
      = ∑ hd, ∑ k : Fin 3, ∑ i, ∑ j, gWZ dl k hd W x i j * D.WZ k hd i j := Finset.sum_comm
  rw [hz]
  ring

end Adjoint

/-! ### The gradient -/

/-- **The executed backward pass is the gradient**: for every differentiable loss ℓ_p (derivative dl p) and every
    direction D, d/dt loss(W + t D) at 0 is ⟨executed gradient, D⟩ (embedding, all heads' Q, K, V, O, and readout). -/
theorem net_hasDerivAt_dir (ℓ dl : Fin S → ℝ → ℝ) (hℓ : ∀ p f, HasDerivAt (ℓ p) (dl p f) f)
    (W D : NW H d n) (x : Fin S → Fin d → ℝ) :
    HasDerivAt (fun t => lossN ℓ (W.line D t) x) (gradDot dl W D x) 0 := by
  have h := HasDerivAt.fun_sum (u := (univ : Finset (Fin S))) fun p _ =>
    (hℓ p (nF (W.line D 0) x p)).comp_of_eq 0 (dF W D x p) rfl
  simp only [NW.line_zero] at h
  unfold lossN
  rw [← adjoint W D x dl]
  exact h

end TensorEngine.Programs.Heads
