/- The executed SGD step of the top-k MoE layer (`MoeTrainExec.mxStep`) is gradient descent on the loss (round 4, T10).

   `mxStep` subtracts η n times `mxGrad`, the backward pass with the selection held fixed (torch's autograd). Where the
   step-0 logits of every group have no ties, the top-k selection is locally constant in the weights (`topSet_eventually`),
   so along every direction D the loss (f − y*)²/2 is differentiable at t = 0 and its derivative is the inner product of
   `mxGrad` with D (`mxStep_grad`): forward-mode tangents through the executed ops (the softmax over the selected set
   differentiated by `normGate_hasDerivAt`, whose derivative is `jacN`) and the adjoint identities. The activation needs
   a derivative act' only at the executed pre-activations (so ReLU is covered wherever no pre-activation is 0). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.MoeTrainExec
import TensorEngine.Proofs.AttentionLimit.Grad

open Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

/-! ### The top-k selection is locally constant at a tie-free point -/

section Local

variable {N : ℕ}

lemma topSet_eventually (k : ℕ) {r : ℝ → Fin N → ℝ} (hr : ∀ e, ContinuousAt (fun t => r t e) 0)
    (hnt : ∀ e e', e ≠ e' → r 0 e ≠ r 0 e') : ∀ᶠ t in 𝓝 (0 : ℝ), topSet k (r t) = topSet k (r 0) := by
  have hpair : ∀ e e', ∀ᶠ t in 𝓝 (0 : ℝ), (r t e < r t e' ↔ r 0 e < r 0 e') := by
    intro e e'
    by_cases h : e = e'
    · subst h
      exact Filter.Eventually.of_forall fun t => by simp
    rcases lt_or_gt_of_ne (hnt e e' h) with hl | hl
    · have hc : ContinuousAt (fun t => r t e' - r t e) 0 := (hr e').sub (hr e)
      have h2 := hc.eventually (lt_mem_nhds (show (0 : ℝ) < r 0 e' - r 0 e by linarith))
      filter_upwards [h2] with t ht
      exact ⟨fun _ => hl, fun _ => by linarith⟩
    · have hc : ContinuousAt (fun t => r t e - r t e') 0 := (hr e).sub (hr e')
      have h2 := hc.eventually (lt_mem_nhds (show (0 : ℝ) < r 0 e - r 0 e' by linarith))
      filter_upwards [h2] with t ht
      exact ⟨fun h3 => by linarith, fun h3 => by linarith⟩
  have hall : ∀ᶠ t in 𝓝 (0 : ℝ), ∀ e e', (r t e < r t e' ↔ r 0 e < r 0 e') := by
    rw [Filter.eventually_all]
    intro e
    rw [Filter.eventually_all]
    exact hpair e
  filter_upwards [hall] with t ht
  have hc : ∀ e, topCnt (r t) e = topCnt (r 0) e := by
    intro e
    unfold topCnt
    congr 1
    ext e'
    simp [ht e e']
  ext e
  simp only [topSet, Finset.mem_filter, Finset.mem_univ, true_and, hc e]

/-- The derivative of the softmax over a fixed selected set is `jacN`. -/
lemma normGate_hasDerivAt (A : Finset (Fin N)) (e : Fin N) {r : ℝ → Fin N → ℝ} {r' : Fin N → ℝ}
    (hr : ∀ a, HasDerivAt (fun t => r t a) (r' a) 0) :
    HasDerivAt (fun t => normGate Real.exp A e (r t)) (∑ e2, jacN A e e2 (r 0) * r' e2) 0 := by
  by_cases he : e ∈ A
  · have hZ : 0 < ∑ a ∈ A, Real.exp (r 0 a) := Finset.sum_pos (fun a _ => Real.exp_pos _) ⟨e, he⟩
    have h := (hr e).exp.div (HasDerivAt.fun_sum (u := A) fun a _ => (hr a).exp) hZ.ne'
    have hfun : (fun t => normGate Real.exp A e (r t)) = fun t => Real.exp (r t e) / ∑ a ∈ A, Real.exp (r t a) := by
      funext t
      simp [normGate, he]
    rw [hfun]
    convert h using 1
    have key : ∀ e2 ∈ A, jacN A e e2 (r 0) * r' e2
        = Real.exp (r 0 e) / (∑ a ∈ A, Real.exp (r 0 a)) * (if e = e2 then 1 else 0) * r' e2
          - Real.exp (r 0 e) / (∑ a ∈ A, Real.exp (r 0 a)) * (Real.exp (r 0 e2) / ∑ a ∈ A, Real.exp (r 0 a)) * r' e2 := by
      intro e2 he2
      simp only [jacN, normGate, if_pos (And.intro he he2), if_pos he, if_pos he2]
      ring
    rw [← Finset.sum_subset (Finset.subset_univ A) (fun e2 _ he2 => by simp [jacN, he2]),
      Finset.sum_congr rfl key, Finset.sum_sub_distrib,
      Finset.sum_eq_single_of_mem e he (fun b _ hb => by simp [Ne.symm hb])]
    rw [if_pos rfl]
    have e1 : ∑ x ∈ A, Real.exp (r 0 e) / (∑ a ∈ A, Real.exp (r 0 a)) * (Real.exp (r 0 x) / ∑ a ∈ A, Real.exp (r 0 a))
        * r' x = Real.exp (r 0 e) * (∑ x ∈ A, Real.exp (r 0 x) * r' x) / (∑ a ∈ A, Real.exp (r 0 a)) ^ 2 := by
      rw [Finset.mul_sum, Finset.sum_div]
      refine Finset.sum_congr rfl fun x _ => ?_
      field_simp
    rw [e1]
    field_simp
  · have hfun : (fun t => normGate Real.exp A e (r t)) = fun _ => 0 := by
      funext t
      simp [normGate, he]
    rw [hfun]
    convert hasDerivAt_const (0 : ℝ) (0 : ℝ) using 1
    exact Finset.sum_eq_zero fun e2 _ => by simp [jacN, he]

end Local

/-! ### The executed backward pass is the gradient -/

section Grad

variable {m ds df N : ℕ} (kk : ℕ) (η ys : ℝ) (act act' : ℝ → ℝ) (x : Fin (m * ds) → ℝ)

/-- The weights moved along a direction D by t. -/
def MW.line (W D : MW m ds df N) (t : ℝ) : MW m ds df N where
  R := fun a i => W.R a i + t * D.R a i
  U := fun a i => W.U a i + t * D.U a i
  W := fun i q => W.W i q + t * D.W i q

lemma MW.line_zero (W D : MW m ds df N) : W.line D 0 = W := by
  cases W
  simp [MW.line]

/-- The Frobenius inner product of two weight triples. -/
def MW.dot (G D : MW m ds df N) : ℝ :=
  (∑ a, ∑ i, G.R a i * D.R a i) + (∑ q, ∑ i, G.U q i * D.U q i) + ∑ i, ∑ q, G.W i q * D.W i q

/-- The backward pass used by `mxStep` (selection held fixed, as torch's autograd). -/
def mxGrad (W : MW m ds df N) : MW m ds df N where
  R := fun a i => mxDR kk ys act x W a * x i * cs m ds
  U := fun q i => mxDU kk ys act act' x W q * x i * cs m ds
  W := fun i q => mxDY kk ys act x W i * mxGh kk act x W q * ch m df N

/-- `mxStep` is SGD with learning rate η n on `mxGrad`. -/
lemma mxStep_eq (W : MW m ds df N) :
    mxStep kk η ys act act' x W = ⟨fun a i => W.R a i - η * ((m * ds : ℕ) : ℝ) * (mxGrad kk ys act act' x W).R a i,
      fun a i => W.U a i - η * ((m * ds : ℕ) : ℝ) * (mxGrad kk ys act act' x W).U a i,
      fun i q => W.W i q - η * ((m * ds : ℕ) : ℝ) * (mxGrad kk ys act act' x W).W i q⟩ :=
  rfl

/-- The loss (f − y*)²/2. -/
def lossM (W : MW m ds df N) : ℝ := (mxF kk act x W - ys) ^ 2 / 2

variable (W D : MW m ds df N)

/-! Tangents along D. -/

def tanR : Fin (m * N) → ℝ := Ops.linear (cs m ds) D.R x
def tanU : Fin (m * (N * df)) → ℝ := Ops.linear (cs m ds) D.U x

def tanG (j : Fin m) (e : Fin N) : ℝ :=
  ∑ e2 : Fin N, jacN (topSet kk (mxRB x W j)) e e2 (mxRB x W j) * tanR x D (finProdFinEquiv (j, e2))

def tanGh : Fin (m * (N * df)) → ℝ := fun q =>
  tanG kk x W D (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm (finProdFinEquiv.symm q).2).1 * act (mxU x W q)
    + mxG kk x W (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm (finProdFinEquiv.symm q).2).1
      * (act' (mxU x W q) * tanU x D q)

def tanY (i : Fin (m * ds)) : ℝ :=
  (∑ q, (D.W i q * mxGh kk act x W q + W.W i q * tanGh kk act act' x W D q)) * ch m df N

def tanF : ℝ := (∑ i, tanY kk act act' x W D i) / ((m * ds : ℕ) : ℝ)

lemma dRm (a : Fin (m * N)) : HasDerivAt (fun t => mxR x (W.line D t) a) (tanR x D a) 0 := by
  have h := AttnNet.hd_lin (fun i => W.R a i) (fun i => D.R a i) x (cs m ds)
  simpa [mxR, tanR, MW.line] using h

lemma dUm (q : Fin (m * (N * df))) : HasDerivAt (fun t => mxU x (W.line D t) q) (tanU x D q) 0 := by
  have h := AttnNet.hd_lin (fun i => W.U q i) (fun i => D.U q i) x (cs m ds)
  simpa [mxU, tanU, MW.line] using h

variable {W}

lemma dGm (hnt : ∀ j e e', e ≠ e' → mxRB x W j e ≠ mxRB x W j e') (j : Fin m) (e : Fin N) :
    HasDerivAt (fun t => mxG kk x (W.line D t) j e) (tanG kk x W D j e) 0 := by
  have hr : ∀ a, HasDerivAt (fun t => mxRB x (W.line D t) j a) (tanR x D (finProdFinEquiv (j, a))) 0 :=
    fun a => dRm x W D _
  have hev := topSet_eventually kk (r := fun t => mxRB x (W.line D t) j) (fun a => (hr a).continuousAt)
    (by simpa only [MW.line_zero] using hnt j)
  simp only [MW.line_zero] at hev
  have h := normGate_hasDerivAt (topSet kk (mxRB x W j)) e hr
  simp only [MW.line_zero] at h
  refine h.congr_of_eventuallyEq ?_
  filter_upwards [hev] with t ht
  simp only [mxG, ht]

lemma dGhm (hnt : ∀ j e e', e ≠ e' → mxRB x W j e ≠ mxRB x W j e')
    (hact : ∀ q, HasDerivAt act (act' (mxU x W q)) (mxU x W q)) (q : Fin (m * (N * df))) :
    HasDerivAt (fun t => mxGh kk act x (W.line D t) q) (tanGh kk act act' x W D q) 0 := by
  have h2 : HasDerivAt act (act' (mxU x W q)) (mxU x (W.line D 0) q) := by
    rw [MW.line_zero]
    exact hact q
  have h := (dGm kk x D hnt (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm (finProdFinEquiv.symm q).2).1).mul
    (h2.comp 0 (dUm x W D q))
  simp only [MW.line_zero] at h
  convert h using 1
  · funext t
    rfl
  · simp [tanGh, MW.line_zero]

lemma dYm (hnt : ∀ j e e', e ≠ e' → mxRB x W j e ≠ mxRB x W j e')
    (hact : ∀ q, HasDerivAt act (act' (mxU x W q)) (mxU x W q)) (i : Fin (m * ds)) :
    HasDerivAt (fun t => mxY kk act x (W.line D t) i) (tanY kk act act' x W D i) 0 := by
  have h := (HasDerivAt.fun_sum (u := univ) fun q _ =>
    (AttnNet.hasDerivAt_affine'' (W.W i q) (D.W i q)).mul (dGhm kk act act' x D hnt hact q)).mul_const (ch m df N)
  simp only [MW.line_zero] at h
  have hfun : (fun t => mxY kk act x (W.line D t) i)
      = fun t => (∑ q, (W.W i q + t * D.W i q) * mxGh kk act x (W.line D t) q) * ch m df N := by
    funext t
    simp [mxY, MW.line]
  rw [hfun]
  convert h using 1
  simp [tanY]

lemma dFm (hnt : ∀ j e e', e ≠ e' → mxRB x W j e ≠ mxRB x W j e')
    (hact : ∀ q, HasDerivAt act (act' (mxU x W q)) (mxU x W q)) :
    HasDerivAt (fun t => mxF kk act x (W.line D t)) (tanF kk act act' x W D) 0 :=
  (HasDerivAt.fun_sum (u := univ) fun i _ => dYm kk act act' x D hnt hact i).div_const _

/-- The adjoint identity: (f − y*) ḟ = ⟨mxGrad, D⟩. -/
theorem adjointM : (mxF kk act x W - ys) * tanF kk act act' x W D = (mxGrad kk ys act act' x W).dot D := by
  have hDY : ∀ i, mxDY kk ys act x W i = (mxF kk act x W - ys) / ((m * ds : ℕ) : ℝ) := fun i => rfl
  -- the readout layer
  have h1 : (mxF kk act x W - ys) * tanF kk act act' x W D
      = (∑ i, ∑ q, (mxDY kk ys act x W i * mxGh kk act x W q * ch m df N) * D.W i q)
        + ∑ q, mxDGh kk ys act x W q * tanGh kk act act' x W D q := by
    have e1 : (mxF kk act x W - ys) * tanF kk act act' x W D = ∑ i, mxDY kk ys act x W i * tanY kk act act' x W D i := by
      simp only [tanF, hDY, mul_div_assoc', div_mul_eq_mul_div, Finset.mul_sum, Finset.sum_div]
    rw [e1]
    simp only [tanY, mul_add, add_mul, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    congr 1
    · refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun q _ => by ring
    · rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun q _ => ?_
      simp only [mxDGh, Ops.linearT_apply, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => by ring
  -- the expert up-projection and the router
  have h2 : ∑ q, mxDGh kk ys act x W q * tanGh kk act act' x W D q
      = (∑ a, ∑ i, (mxDR kk ys act x W a * x i * cs m ds) * D.R a i)
        + ∑ q, ∑ i, (mxDU kk ys act act' x W q * x i * cs m ds) * D.U q i := by
    have eU : ∑ q, mxDGh kk ys act x W q * (mxG kk x W (finProdFinEquiv.symm q).1
        (finProdFinEquiv.symm (finProdFinEquiv.symm q).2).1 * (act' (mxU x W q) * tanU x D q))
        = ∑ q, ∑ i, (mxDU kk ys act act' x W q * x i * cs m ds) * D.U q i := by
      refine Finset.sum_congr rfl fun q _ => ?_
      simp only [tanU, mxDU, Ops.linear_apply, Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => by ring
    have eR : ∑ q, mxDGh kk ys act x W q * (tanG kk x W D (finProdFinEquiv.symm q).1
        (finProdFinEquiv.symm (finProdFinEquiv.symm q).2).1 * act (mxU x W q))
        = ∑ a, ∑ i, (mxDR kk ys act x W a * x i * cs m ds) * D.R a i := by
      rw [sum_hix]
      simp only [hix, Equiv.symm_apply_apply]
      have e3 : ∀ j : Fin m, ∀ e : Fin N, ∑ c : Fin df, mxDGh kk ys act x W (finProdFinEquiv (j, finProdFinEquiv (e, c)))
          * (tanG kk x W D j e * act (mxU x W (finProdFinEquiv (j, finProdFinEquiv (e, c)))))
          = mxDGate kk ys act x W j e * tanG kk x W D j e := by
        intro j e
        simp only [mxDGate, hix, Finset.sum_mul]
        exact Finset.sum_congr rfl fun c _ => by ring
      simp only [e3]
      rw [sum_flat m N]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [tanG, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun e2 _ => ?_
      simp only [mxDR, Equiv.symm_apply_apply, tanR, Ops.linear_apply, Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun e _ => by ring
    simp only [tanGh, mul_add, Finset.sum_add_distrib]
    rw [eR, eU]
  rw [h1, h2, MW.dot]
  simp only [mxGrad]
  ring

/-- **The executed backward pass of the top-k MoE step is the gradient of the loss**: where the step-0 logits of every
    group have no ties and act has derivative act' at the executed pre-activations, for every direction D in
    (R, W_up, W_down), d/dt (f(W + t D) − y*)²/2 at t = 0 is ⟨mxGrad, D⟩ (and `mxStep` = W − η n mxGrad). -/
theorem mxStep_grad (hnt : ∀ j e e', e ≠ e' → mxRB x W j e ≠ mxRB x W j e')
    (hact : ∀ q, HasDerivAt act (act' (mxU x W q)) (mxU x W q)) :
    HasDerivAt (fun t => lossM kk ys act x (W.line D t)) ((mxGrad kk ys act act' x W).dot D) 0 := by
  have h := (((dFm kk act act' x D hnt hact).sub_const ys).pow 2).div_const 2
  simp only [MW.line_zero] at h
  rw [← adjointM]
  unfold lossM
  convert h using 1
  push_cast
  ring

end Grad

end TensorEngine.Blocks
