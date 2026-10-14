/- The program of `TrainAll.lean` IS one executed SGD step with every parameter trained (exact, every width), and the
   limit of the executed network after the step.

   The executed network (`Blocks.aStep`): width n = m dh, H = m heads of head_dim dh, S positions with distinct tokens:
   stream x_p = `Ops.linear` (1/√n) E_p b and readout r = `Ops.linear` (1/√n) R b (E_p, R dense n x n, b the basis input
   √dh e_0 per block), q_p = `Ops.linear` (1/√n) W_Q x_p (likewise k, v), per-head attention o_p (`headOut`),
   y_p = `Ops.linear` (1/√n) W_O o_p, f_p = `Ops.linear` (1/n) [r] y_p, loss Σ_p (f_p − y*_p)²/2; the executed backward
   maps (∂L/∂y_p = (f_p − y*_p) r/n, ∂L/∂r = Σ_p (f_p − y*_p) y_p/n, ∂L/∂o_p = `Ops.linearT` (1/√n) W_O ∂L/∂y_p, the per-head
   backward ops, ∂L/∂x_p = Σ_Z `Ops.linearT` (1/√n) Z ∂L/∂z_p), weight gradients (∂L/∂x_p) bᵀ/√n, (∂L/∂r) bᵀ/√n,
   Σ_p (∂L/∂z_p) x_pᵀ/√n, Σ_p (∂L/∂y_p) o_pᵀ/√n, SGD with learning rate η n on every parameter. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.TrainAll

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

/-- The trained weights: embeddings E_p, readout R, W_Q, W_K, W_V, W_O (n x n). -/
structure TWA (S n : ℕ) where
  E : Fin S → Fin n → Fin n → ℝ
  R : Fin n → Fin n → ℝ
  Q : Fin n → Fin n → ℝ
  K : Fin n → Fin n → ℝ
  V : Fin n → Fin n → ℝ
  O : Fin n → Fin n → ℝ

section Net

variable (S dh m : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

/-- The basis input b: √dh on channel 0 of every block (mean square 1). -/
def bvec : Fin (m * dh) → ℝ := fun i => if ((finProdFinEquiv.symm i).2 : ℕ) = 0 then Real.sqrt dh else 0

variable (W : TWA S (m * dh))

def aX (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) (W.E p) (bvec dh m)
def aRo : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.R (bvec dh m)
def aQ (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.Q (aX S dh m W p)
def aKk (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.K (aX S dh m W p)
def aVv (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.V (aX S dh m W p)

/-- The per-head arrays of head j. -/
def aqj (j : Fin m) : Fin S → Fin dh → ℝ := fun p => hv (aQ S dh m W p) j
def akj (j : Fin m) : Fin S → Fin dh → ℝ := fun p => hv (aKk S dh m W p) j
def avj (j : Fin m) : Fin S → Fin dh → ℝ := fun p => hv (aVv S dh m W p) j

def aOut (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headOut S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j) p

def aY (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.O (aOut S dh m τ W p)

/-- f_p = (1/n) <r, y_p>. -/
def aF (p : Fin S) : ℝ :=
  Ops.linear (1 / ((m * dh : ℕ) : ℝ)) (fun (_ : Fin 1) => aRo S dh m W) (aY S dh m τ W p) 0

/-- ∂L/∂y_p = (f_p − y*_p) r/n and ∂L/∂r = Σ_p (f_p − y*_p) y_p/n. -/
def aBY (p : Fin S) : Fin (m * dh) → ℝ := fun i => (aF S dh m τ W p - ys p) / ((m * dh : ℕ) : ℝ) * aRo S dh m W i
def aBR : Fin (m * dh) → ℝ := fun i => ∑ p, (aF S dh m τ W p - ys p) * aY S dh m τ W p i / ((m * dh : ℕ) : ℝ)

def aBA (p : Fin S) : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.O (aBY S dh m τ ys W p)

def aBQ (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDQ S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j)
    (fun p' => hv (aBA S dh m τ ys W p') j) p
def aBK (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDK S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j)
    (fun p' => hv (aBA S dh m τ ys W p') j) p
def aBV (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDV S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j)
    (fun p' => hv (aBA S dh m τ ys W p') j) p

/-- ∂L/∂x_p = Σ_Z Zᵀ ∂L/∂z_p / √n. -/
def aBX (p : Fin S) : Fin (m * dh) → ℝ := fun i =>
  Ops.linearT (cn dh m) W.Q (aBQ S dh m τ ys W p) i + Ops.linearT (cn dh m) W.K (aBK S dh m τ ys W p) i
    + Ops.linearT (cn dh m) W.V (aBV S dh m τ ys W p) i

/-- One SGD step with learning rate η n on every parameter. -/
def aStep : TWA S (m * dh) where
  E := fun p i i' => W.E p i i' - η * ((m * dh : ℕ) : ℝ) * (aBX S dh m τ ys W p i * bvec dh m i' * cn dh m)
  R := fun i i' => W.R i i' - η * ((m * dh : ℕ) : ℝ) * (aBR S dh m τ ys W i * bvec dh m i' * cn dh m)
  Q := fun i i' => W.Q i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBQ S dh m τ ys W p i * aX S dh m W p i' * cn dh m
  K := fun i i' => W.K i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBK S dh m τ ys W p i * aX S dh m W p i' * cn dh m
  V := fun i i' => W.V i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBV S dh m τ ys W p i * aX S dh m W p i' * cn dh m
  O := fun i i' => W.O i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBY S dh m τ ys W p i * aOut S dh m τ W p i' * cn dh m

/-- The readout adjoint W_Oᵀ r/√n. -/
def aU : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.O (aRo S dh m W)

/-- The executed per-head state of head j. -/
def aState (j : Fin m) : AState S dh :=
  ⟨fun p => hv (aX S dh m W p) j, aqj S dh m W j, akj S dh m W j, avj S dh m W j, hv (aU S dh m W) j⟩

end Net

/-! ### Locality and linearity of the head backward in the incoming gradient -/

section Local

variable {S dh : ℕ} {τ : ℝ} (q kk vv : Fin S → Fin dh → ℝ)

lemma headDS_local {go go' : Fin S → Fin dh → ℝ} (p : Fin S) (h : go p = go' p) (j : Fin S) :
    headDS S dh τ q kk vv go p j = headDS S dh τ q kk vv go' p j := by
  rw [headDS_eq, headDS_eq, h]

lemma headDS_zero {go : Fin S → Fin dh → ℝ} (p : Fin S) (h : go p = fun _ => 0) (j : Fin S) :
    headDS S dh τ q kk vv go p j = 0 := by
  rw [headDS_eq, h]
  simp

/-- The incoming gradient a_p g at position p: the query gradient at p is a_p times that of g. -/
lemma headDQ_unit (a : Fin S → ℝ) (g : Fin dh → ℝ) (p : Fin S) (c : Fin dh) :
    headDQ S dh τ q kk vv (fun p c => a p * g c) p c = a p * headDQ S dh τ q kk vv (fun _ c => g c) p c := by
  unfold headDQ
  simp only [Ops.contractBackA_apply, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [headDS_local q kk vv (go' := fun _ c => a p * g c) p rfl j, headDS_smul (S := S) (dh := dh) (τ := τ) (a p)
    q kk vv (fun _ c => g c)]
  ring

/-- The key gradient of the incoming gradient a_p g is the sum over positions p'' of a_p'' times the key gradient of g
    at position p'' alone. -/
lemma headDK_decomp (a : Fin S → ℝ) (g : Fin dh → ℝ) (p : Fin S) (c : Fin dh) :
    headDK S dh τ q kk vv (fun p c => a p * g c) p c
      = ∑ p'' : Fin S, a p'' * headDK S dh τ q kk vv (fun p' c => if p' = p'' then g c else 0) p c := by
  unfold headDK
  simp only [Ops.contractBackB_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p₁ _ => ?_
  rw [Finset.sum_eq_single p₁]
  · rw [headDS_local q kk vv (go' := fun _ c => a p₁ * g c) p₁ rfl p, headDS_smul (S := S) (dh := dh) (τ := τ) (a p₁)
      q kk vv (fun _ c => g c), headDS_local q kk vv (go := fun p' c => if p' = p₁ then g c else 0)
      (go' := fun _ c => g c) p₁ (by funext c; simp) p]
    ring
  · intro b _ hb
    rw [headDS_zero q kk vv (go := fun p' c => if p' = b then g c else 0) p₁ (by funext c; simp [Ne.symm hb]) p]
    ring
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma headDV_decomp (a : Fin S → ℝ) (g : Fin dh → ℝ) (p : Fin S) (c : Fin dh) :
    headDV S dh τ q kk vv (fun p c => a p * g c) p c
      = ∑ p'' : Fin S, a p'' * headDV S dh τ q kk vv (fun p' c => if p' = p'' then g c else 0) p c := by
  unfold headDV
  simp only [Ops.attendBackV_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p₁ _ => ?_
  rw [Finset.sum_eq_single p₁]
  · simp only [if_pos rfl, if_true]
    ring
  · intro b _ hb
    simp [Ne.symm hb]
  · intro h
    exact absurd (Finset.mem_univ _) h

end Local

/-! ### One executed step, coordinate algebra -/

/-- λ_p = f_p − y*_p. -/
def aL (S dh m : ℕ) (τ : ℝ) (ys : Fin S → ℝ) (W : TWA S (m * dh)) (p : Fin S) : ℝ := aF S dh m τ W p - ys p

section Alg

variable {S dh m : ℕ} {τ η : ℝ} {ys : Fin S → ℝ} (W : TWA S (m * dh))


lemma aBA_eq (p : Fin S) (i : Fin (m * dh)) :
    aBA S dh m τ ys W p i = aL S dh m τ ys W p / ((m * dh : ℕ) : ℝ) * aU S dh m W i := by
  simp only [aBA, aU, aBY, aL, Ops.linearT_apply]
  rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- The moment-free query piece hq_p (flat): the head backward with incoming gradient u at every position. -/
def aHQ (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDQ S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j) (fun _ c => hv (aU S dh m W) j c) p

/-- The key / value pieces hk^(p'')_p, hv^(p'')_p (flat): incoming gradient u at position p'' only. -/
def aHK (p'' p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDK S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j)
    (fun p' c => if p' = p'' then hv (aU S dh m W) j c else 0) p
def aHV (p'' p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDV S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j)
    (fun p' c => if p' = p'' then hv (aU S dh m W) j c else 0) p

lemma aBA_hv (j : Fin m) : (fun p' => hv (aBA S dh m τ ys W p') j)
    = fun p' c => (aL S dh m τ ys W p' / ((m * dh : ℕ) : ℝ)) * hv (aU S dh m W) j c := by
  funext p' c
  simp only [hv]
  rw [aBA_eq]

lemma aBQ_eq (p : Fin S) : aBQ S dh m τ ys W p = fun i => aL S dh m τ ys W p / ((m * dh : ℕ) : ℝ) * aHQ (τ := τ) W p i := by
  funext i
  simp only [aBQ, aHQ, mg]
  rw [aBA_hv, headDQ_unit]

lemma aBK_eq (p : Fin S) : aBK S dh m τ ys W p
    = fun i => ∑ p'' : Fin S, aL S dh m τ ys W p'' / ((m * dh : ℕ) : ℝ) * aHK (τ := τ) W p'' p i := by
  funext i
  simp only [aBK, aHK, mg]
  rw [aBA_hv, headDK_decomp]

lemma aBV_eq (p : Fin S) : aBV S dh m τ ys W p
    = fun i => ∑ p'' : Fin S, aL S dh m τ ys W p'' / ((m * dh : ℕ) : ℝ) * aHV (τ := τ) W p'' p i := by
  funext i
  simp only [aBV, aHV, mg]
  rw [aBA_hv, headDV_decomp]

lemma linearT_smul_vec {r c : ℕ} (k a : ℝ) (A : Fin r → Fin c → ℝ) (y : Fin r → ℝ) (i : Fin c) :
    Ops.linearT k A (fun l => a * y l) i = a * Ops.linearT k A y i := by
  simp only [Ops.linearT_apply, Finset.mul_sum]
  rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun l _ => by ring

lemma linearT_sum_vec {r c : ℕ} {ι : Type*} (s : Finset ι) (k : ℝ) (A : Fin r → Fin c → ℝ) (y : ι → Fin r → ℝ)
    (i : Fin c) : Ops.linearT k A (fun l => ∑ a ∈ s, y a l) i = ∑ a ∈ s, Ops.linearT k A (y a) i := by
  simp only [Ops.linearT_apply, Finset.sum_mul]
  rw [Finset.sum_comm]

lemma linear_smul_vec {r c : ℕ} (k a : ℝ) (A : Fin r → Fin c → ℝ) (y : Fin c → ℝ) (i : Fin r) :
    Ops.linear k A (fun l => a * y l) i = a * Ops.linear k A y i := by
  simp only [Ops.linear_apply, Finset.mul_sum]
  rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun l _ => by ring

lemma linear_sum_vec {r c : ℕ} {ι : Type*} (s : Finset ι) (k : ℝ) (A : Fin r → Fin c → ℝ) (y : ι → Fin c → ℝ)
    (i : Fin r) : Ops.linear k A (fun l => ∑ a ∈ s, y a l) i = ∑ a ∈ s, Ops.linear k A (y a) i := by
  simp only [Ops.linear_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]

lemma linear_sub_vec {r c : ℕ} (k : ℝ) (A : Fin r → Fin c → ℝ) (y z : Fin c → ℝ) (i : Fin r) :
    Ops.linear k A (fun l => y l - z l) i = Ops.linear k A y i - Ops.linear k A z i := by
  simp only [Ops.linear_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]

lemma linear_add_vec {r c : ℕ} (k : ℝ) (A : Fin r → Fin c → ℝ) (y z : Fin c → ℝ) (i : Fin r) :
    Ops.linear k A (fun l => y l + z l) i = Ops.linear k A y i + Ops.linear k A z i := by
  simp only [Ops.linear_apply, mul_add, Finset.sum_add_distrib, add_mul]

lemma linearT_sub_vec {r c : ℕ} (k : ℝ) (A : Fin r → Fin c → ℝ) (y z : Fin r → ℝ) (i : Fin c) :
    Ops.linearT k A (fun l => y l - z l) i = Ops.linearT k A y i - Ops.linearT k A z i := by
  simp only [Ops.linearT_apply, sub_mul, Finset.sum_sub_distrib]

/-- The stream-step sources (flat): A_p = W_Qᵀ hq_p/√n, B^(p'')_p = W_Kᵀ hk^(p'')_p/√n, C^(p'')_p = W_Vᵀ hv^(p'')_p/√n. -/
def aSrcA (p : Fin S) : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.Q (aHQ (τ := τ) W p)
def aSrcB (p'' p : Fin S) : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.K (aHK (τ := τ) W p'' p)
def aSrcC (p'' p : Fin S) : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.V (aHV (τ := τ) W p'' p)

/-- n ∂L/∂x_p as the combination of the sources with the loss-derivative coefficients. -/
lemma aBX_eq (hn : 0 < m * dh) (p : Fin S) (i : Fin (m * dh)) :
    ((m * dh : ℕ) : ℝ) * aBX S dh m τ ys W p i
      = aL S dh m τ ys W p * aSrcA (τ := τ) W p i
        + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (aSrcB (τ := τ) W p'' p i + aSrcC (τ := τ) W p'' p i) := by
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  unfold aBX aSrcA aSrcB aSrcC
  rw [aBQ_eq, aBK_eq, aBV_eq, linearT_smul_vec, linearT_sum_vec, linearT_sum_vec]
  simp only [linearT_smul_vec]
  have h1 : ∀ x y : ℝ, ((m * dh : ℕ) : ℝ) * (x / ((m * dh : ℕ) : ℝ) * y) = x * y := fun x y => by field_simp
  rw [mul_add, mul_add, Finset.mul_sum, Finset.mul_sum]
  simp only [h1]
  rw [add_assoc, ← Finset.sum_add_distrib]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

lemma bvec_sq (hdh : 0 < dh) : ∑ i : Fin (m * dh), bvec dh m i * bvec dh m i = ((m * dh : ℕ) : ℝ) := by
  rw [sum_hv]
  have : ∀ j : Fin m, ∑ c : Fin dh, bvec dh m (finProdFinEquiv (j, c)) * bvec dh m (finProdFinEquiv (j, c)) = dh := by
    intro j
    rw [Finset.sum_eq_single (⟨0, hdh⟩ : Fin dh)]
    · simp only [bvec, Equiv.symm_apply_apply, if_true]
      rw [Real.mul_self_sqrt (Nat.cast_nonneg _)]
    · intro b _ hb
      have : (b : ℕ) ≠ 0 := fun h => hb (Fin.ext h)
      simp [bvec, this]
    · intro h
      exact absurd (Finset.mem_univ _) h
  simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  ring

/-- The stream after the step: x¹_p = x_p − η (n ∂L/∂x_p). -/
lemma aX_step (hm : 0 < m) (hdh : 0 < dh) (p : Fin S) (i : Fin (m * dh)) :
    aX S dh m (aStep S dh m τ η ys W) p i
      = aX S dh m W p i - η * (((m * dh : ℕ) : ℝ) * aBX S dh m τ ys W p i) := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc := cn_sq (dh := dh) hn
  simp only [aX, aStep, Ops.linear_apply, sub_mul, Finset.sum_sub_distrib]
  congr 1
  have e : ∀ i', η * ((m * dh : ℕ) : ℝ) * (aBX S dh m τ ys W p i * bvec dh m i' * cn dh m) * bvec dh m i'
      = (η * ((m * dh : ℕ) : ℝ) * aBX S dh m τ ys W p i * cn dh m) * (bvec dh m i' * bvec dh m i') := fun i' => by ring
  simp_rw [e]
  rw [← Finset.mul_sum, bvec_sq hdh]
  have : η * ((m * dh : ℕ) : ℝ) * aBX S dh m τ ys W p i * cn dh m * ((m * dh : ℕ) : ℝ) * cn dh m
      = η * (((m * dh : ℕ) : ℝ) * aBX S dh m τ ys W p i) * (((m * dh : ℕ) : ℝ) * (cn dh m * cn dh m)) := by ring
  rw [this, hc, mul_one_div_cancel hn', mul_one]

/-- The readout after the step: r¹ = r − η Σ_p λ_p y_p. -/
lemma aRo_step (hm : 0 < m) (hdh : 0 < dh) (i : Fin (m * dh)) :
    aRo S dh m (aStep S dh m τ η ys W) i
      = aRo S dh m W i - η * ∑ p, aL S dh m τ ys W p * aY S dh m τ W p i := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc := cn_sq (dh := dh) hn
  simp only [aRo, aStep, Ops.linear_apply, sub_mul, Finset.sum_sub_distrib]
  congr 1
  have e : ∀ i', η * ((m * dh : ℕ) : ℝ) * (aBR S dh m τ ys W i * bvec dh m i' * cn dh m) * bvec dh m i'
      = (η * ((m * dh : ℕ) : ℝ) * aBR S dh m τ ys W i * cn dh m) * (bvec dh m i' * bvec dh m i') := fun i' => by ring
  simp_rw [e]
  rw [← Finset.mul_sum, bvec_sq hdh]
  have h2 : ((m * dh : ℕ) : ℝ) * aBR S dh m τ ys W i = ∑ p, aL S dh m τ ys W p * aY S dh m τ W p i := by
    simp only [aBR, aL, Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by field_simp
  have : η * ((m * dh : ℕ) : ℝ) * aBR S dh m τ ys W i * cn dh m * ((m * dh : ℕ) : ℝ) * cn dh m
      = η * (((m * dh : ℕ) : ℝ) * aBR S dh m τ ys W i) * (((m * dh : ℕ) : ℝ) * (cn dh m * cn dh m)) := by ring
  rw [this, hc, mul_one_div_cancel hn', mul_one, h2]

/-- The cross Gram G⁰¹_p'p = <x_p', x¹_p>_n of the executed run. -/
def aG01 (p' p : Fin S) : ℝ :=
  (∑ i, aX S dh m W p' i * aX S dh m (aStep S dh m τ η ys W) p i) / ((m * dh : ℕ) : ℝ)

/-- A trained projection applied to a vector y: (Z − η n Σ_p B_p x_pᵀ/√n) y/√n = Z y/√n − η Σ_p (n B_p) <x_p, y>_n. -/
lemma lin_step' (hn : 0 < m * dh) (A : Fin (m * dh) → Fin (m * dh) → ℝ) (B x : Fin S → Fin (m * dh) → ℝ)
    (y : Fin (m * dh) → ℝ) (i : Fin (m * dh)) :
    Ops.linear (cn dh m) (fun i i' => A i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, B p i * x p i' * cn dh m) y i
      = Ops.linear (cn dh m) A y i
        - η * ∑ p, (((m * dh : ℕ) : ℝ) * B p i) * ((∑ i', x p i' * y i') / ((m * dh : ℕ) : ℝ)) := by
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc := cn_sq (dh := dh) hn
  simp only [Ops.linear_apply, sub_mul, Finset.sum_sub_distrib]
  congr 1
  rw [Finset.sum_mul]
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p _ => ?_
  have e : ∀ i', η * ((m * dh : ℕ) : ℝ) * (B p i * x p i' * cn dh m) * y i' * cn dh m
      = (η * ((m * dh : ℕ) : ℝ) * B p i * (cn dh m * cn dh m)) * (x p i' * y i') := fun i' => by ring
  simp_rw [e, ← Finset.mul_sum, hc]
  field_simp

/-- The queries after the step (likewise keys, values): the projections of the stream-step sources and the
    outer-product update read through the cross Gram. -/
lemma aQ_step (hm : 0 < m) (hdh : 0 < dh) (p : Fin S) (i : Fin (m * dh)) :
    aQ S dh m (aStep S dh m τ η ys W) p i
      = aQ S dh m W p i - η * (aL S dh m τ ys W p * Ops.linear (cn dh m) W.Q (aSrcA (τ := τ) W p) i
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (Ops.linear (cn dh m) W.Q (aSrcB (τ := τ) W p'' p) i
            + Ops.linear (cn dh m) W.Q (aSrcC (τ := τ) W p'' p) i))
        - η * ∑ p', (aL S dh m τ ys W p' * aHQ (τ := τ) W p' i) * aG01 (τ := τ) (η := η) (ys := ys) W p' p := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  unfold aQ
  show Ops.linear (cn dh m) (fun i i' => W.Q i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBQ S dh m τ ys W p i
    * aX S dh m W p i' * cn dh m) (aX S dh m (aStep S dh m τ η ys W) p) i = _
  rw [lin_step' hn]
  have hx : aX S dh m (aStep S dh m τ η ys W) p
      = fun i' => aX S dh m W p i' - η * (aL S dh m τ ys W p * aSrcA (τ := τ) W p i'
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (aSrcB (τ := τ) W p'' p i' + aSrcC (τ := τ) W p'' p i')) := by
    funext i'
    rw [aX_step W hm hdh, aBX_eq W hn]
  have hQ : Ops.linear (cn dh m) W.Q (aX S dh m (aStep S dh m τ η ys W) p) i
      = Ops.linear (cn dh m) W.Q (aX S dh m W p) i - η * (aL S dh m τ ys W p
          * Ops.linear (cn dh m) W.Q (aSrcA (τ := τ) W p) i
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (Ops.linear (cn dh m) W.Q (aSrcB (τ := τ) W p'' p) i
            + Ops.linear (cn dh m) W.Q (aSrcC (τ := τ) W p'' p) i)) := by
    rw [hx, linear_sub_vec, linear_smul_vec, linear_add_vec, linear_smul_vec, linear_sum_vec]
    simp only [linear_smul_vec, linear_add_vec]
  rw [hQ]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [aBQ_eq]
  simp only [aG01]
  field_simp

lemma aK_step (hm : 0 < m) (hdh : 0 < dh) (p : Fin S) (i : Fin (m * dh)) :
    aKk S dh m (aStep S dh m τ η ys W) p i
      = aKk S dh m W p i - η * (aL S dh m τ ys W p * Ops.linear (cn dh m) W.K (aSrcA (τ := τ) W p) i
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (Ops.linear (cn dh m) W.K (aSrcB (τ := τ) W p'' p) i
            + Ops.linear (cn dh m) W.K (aSrcC (τ := τ) W p'' p) i))
        - η * ∑ p', (∑ p'' : Fin S, aL S dh m τ ys W p'' * aHK (τ := τ) W p'' p' i)
            * aG01 (τ := τ) (η := η) (ys := ys) W p' p := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  unfold aKk
  show Ops.linear (cn dh m) (fun i i' => W.K i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBK S dh m τ ys W p i
    * aX S dh m W p i' * cn dh m) (aX S dh m (aStep S dh m τ η ys W) p) i = _
  rw [lin_step' hn]
  have hx : aX S dh m (aStep S dh m τ η ys W) p
      = fun i' => aX S dh m W p i' - η * (aL S dh m τ ys W p * aSrcA (τ := τ) W p i'
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (aSrcB (τ := τ) W p'' p i' + aSrcC (τ := τ) W p'' p i')) := by
    funext i'
    rw [aX_step W hm hdh, aBX_eq W hn]
  have hZ : Ops.linear (cn dh m) W.K (aX S dh m (aStep S dh m τ η ys W) p) i
      = Ops.linear (cn dh m) W.K (aX S dh m W p) i - η * (aL S dh m τ ys W p
          * Ops.linear (cn dh m) W.K (aSrcA (τ := τ) W p) i
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (Ops.linear (cn dh m) W.K (aSrcB (τ := τ) W p'' p) i
            + Ops.linear (cn dh m) W.K (aSrcC (τ := τ) W p'' p) i)) := by
    rw [hx, linear_sub_vec, linear_smul_vec, linear_add_vec, linear_smul_vec, linear_sum_vec]
    simp only [linear_smul_vec, linear_add_vec]
  rw [hZ]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [aBK_eq]
  simp only [aG01, Finset.mul_sum]
  rw [Finset.sum_mul, Finset.sum_mul]
  refine Finset.sum_congr rfl fun p'' _ => ?_
  field_simp

lemma aV_step (hm : 0 < m) (hdh : 0 < dh) (p : Fin S) (i : Fin (m * dh)) :
    aVv S dh m (aStep S dh m τ η ys W) p i
      = aVv S dh m W p i - η * (aL S dh m τ ys W p * Ops.linear (cn dh m) W.V (aSrcA (τ := τ) W p) i
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (Ops.linear (cn dh m) W.V (aSrcB (τ := τ) W p'' p) i
            + Ops.linear (cn dh m) W.V (aSrcC (τ := τ) W p'' p) i))
        - η * ∑ p', (∑ p'' : Fin S, aL S dh m τ ys W p'' * aHV (τ := τ) W p'' p' i)
            * aG01 (τ := τ) (η := η) (ys := ys) W p' p := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  unfold aVv
  show Ops.linear (cn dh m) (fun i i' => W.V i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBV S dh m τ ys W p i
    * aX S dh m W p i' * cn dh m) (aX S dh m (aStep S dh m τ η ys W) p) i = _
  rw [lin_step' hn]
  have hx : aX S dh m (aStep S dh m τ η ys W) p
      = fun i' => aX S dh m W p i' - η * (aL S dh m τ ys W p * aSrcA (τ := τ) W p i'
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (aSrcB (τ := τ) W p'' p i' + aSrcC (τ := τ) W p'' p i')) := by
    funext i'
    rw [aX_step W hm hdh, aBX_eq W hn]
  have hZ : Ops.linear (cn dh m) W.V (aX S dh m (aStep S dh m τ η ys W) p) i
      = Ops.linear (cn dh m) W.V (aX S dh m W p) i - η * (aL S dh m τ ys W p
          * Ops.linear (cn dh m) W.V (aSrcA (τ := τ) W p) i
          + ∑ p'' : Fin S, aL S dh m τ ys W p'' * (Ops.linear (cn dh m) W.V (aSrcB (τ := τ) W p'' p) i
            + Ops.linear (cn dh m) W.V (aSrcC (τ := τ) W p'' p) i)) := by
    rw [hx, linear_sub_vec, linear_smul_vec, linear_add_vec, linear_smul_vec, linear_sum_vec]
    simp only [linear_smul_vec, linear_add_vec]
  rw [hZ]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [aBV_eq]
  simp only [aG01, Finset.mul_sum]
  rw [Finset.sum_mul, Finset.sum_mul]
  refine Finset.sum_congr rfl fun p'' _ => ?_
  field_simp

/-- A trained matrix used transposed on a vector y: (Z − η n Σ_p B_p o_pᵀ/√n)ᵀ y/√n = Zᵀ y/√n − η Σ_p <y, B_p> o_p. -/
lemma linT_step (hn : 0 < m * dh) (A : Fin (m * dh) → Fin (m * dh) → ℝ) (B o : Fin S → Fin (m * dh) → ℝ)
    (y : Fin (m * dh) → ℝ) (i' : Fin (m * dh)) :
    Ops.linearT (cn dh m) (fun i i' => A i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, B p i * o p i' * cn dh m) y i'
      = Ops.linearT (cn dh m) A y i' - η * ∑ p, (∑ i, y i * B p i) * o p i' := by
  have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc := cn_sq (dh := dh) hn
  have h1 : ((m * dh : ℕ) : ℝ) * (cn dh m * cn dh m) = 1 := by rw [hc, mul_one_div_cancel hn']
  have hK : η * ((m * dh : ℕ) : ℝ) * (cn dh m * cn dh m) = η := by rw [mul_assoc, h1, mul_one]
  simp only [Ops.linearT_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]
  congr 1
  calc (∑ i, y i * (η * ((m * dh : ℕ) : ℝ) * ∑ p, B p i * o p i' * cn dh m)) * cn dh m
      = ∑ i, ∑ p, (η * ((m * dh : ℕ) : ℝ) * (cn dh m * cn dh m)) * (y i * B p i * o p i') := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
        exact Finset.sum_congr rfl fun p _ => by ring
    _ = ∑ p, ∑ i, η * (y i * B p i * o p i') := by
        rw [Finset.sum_comm, hK]
    _ = η * ∑ p, (∑ i, y i * B p i) * o p i' := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]

lemma aBY_dot (y : Fin (m * dh) → ℝ) (p : Fin S) :
    ∑ i, y i * aBY S dh m τ ys W p i = aL S dh m τ ys W p * ((∑ i, y i * aRo S dh m W i) / ((m * dh : ℕ) : ℝ)) := by
  simp only [aBY, aL, Finset.mul_sum, Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The readout adjoint after the step: u¹ = u − η Σ_p λ_p W_Oᵀ y_p/√n − η <r, r¹>_n Σ_p λ_p o_p, with
    <r, r¹>_n = <r, r>_n − η Σ_p λ_p f_p. -/
lemma aU_step (hm : 0 < m) (hdh : 0 < dh) (i' : Fin (m * dh)) :
    aU S dh m (aStep S dh m τ η ys W) i'
      = aU S dh m W i' - η * ∑ p', aL S dh m τ ys W p' * Ops.linearT (cn dh m) W.O (aY S dh m τ W p') i'
        - η * ((∑ i, aRo S dh m W i * aRo S dh m W i) / ((m * dh : ℕ) : ℝ)
            - η * ∑ p, aL S dh m τ ys W p * aF S dh m τ W p)
          * ∑ p, aL S dh m τ ys W p * aOut S dh m τ W p i' := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hr1 : aRo S dh m (aStep S dh m τ η ys W) = fun i => aRo S dh m W i
      - η * ∑ p, aL S dh m τ ys W p * aY S dh m τ W p i := funext fun i => aRo_step W hm hdh i
  have hrr : (∑ i, aRo S dh m (aStep S dh m τ η ys W) i * aRo S dh m W i) / ((m * dh : ℕ) : ℝ)
      = (∑ i, aRo S dh m W i * aRo S dh m W i) / ((m * dh : ℕ) : ℝ)
        - η * ∑ p, aL S dh m τ ys W p * aF S dh m τ W p := by
    have hn' : ((m * dh : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    rw [hr1]
    simp only [sub_mul, Finset.sum_sub_distrib, sub_div]
    congr 1
    simp only [aF, Ops.linear_apply]
    calc (∑ i, η * (∑ p, aL S dh m τ ys W p * aY S dh m τ W p i) * aRo S dh m W i) / ((m * dh : ℕ) : ℝ)
        = ∑ p, ∑ i, η * aL S dh m τ ys W p * (aRo S dh m W i * aY S dh m τ W p i) / ((m * dh : ℕ) : ℝ) := by
          rw [Finset.sum_div, Finset.sum_comm]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, Finset.sum_mul, Finset.sum_div]
          exact Finset.sum_congr rfl fun p _ => by ring
      _ = η * ∑ p, aL S dh m τ ys W p * ((∑ i, aRo S dh m W i * aY S dh m τ W p i) * (1 / ((m * dh : ℕ) : ℝ))) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.sum_mul, Finset.mul_sum, Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by ring
  unfold aU
  show Ops.linearT (cn dh m) (fun i i' => W.O i i' - η * ((m * dh : ℕ) : ℝ)
    * ∑ p, aBY S dh m τ ys W p i * aOut S dh m τ W p i' * cn dh m) (aRo S dh m (aStep S dh m τ η ys W)) i' = _
  rw [linT_step hn]
  simp_rw [aBY_dot]
  have e : ∑ p, aL S dh m τ ys W p * ((∑ i, aRo S dh m (aStep S dh m τ η ys W) i * aRo S dh m W i)
      / ((m * dh : ℕ) : ℝ)) * aOut S dh m τ W p i'
      = ((∑ i, aRo S dh m (aStep S dh m τ η ys W) i * aRo S dh m W i) / ((m * dh : ℕ) : ℝ))
        * ∑ p, aL S dh m τ ys W p * aOut S dh m τ W p i' := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by ring
  rw [e, hrr, hr1, linearT_sub_vec, linearT_smul_vec, linearT_sum_vec]
  simp only [linearT_smul_vec]
  ring

end Alg

/-! ### The rows of `allSpec` are the executed quantities -/

section Rows

variable {S dh : ℕ} {τ : ℝ} {k : ℕ} (u : Fin k → Fin dh → ℝ) (b : Fin dh)

lemma aPhi_emb (hk : k ≤ S) : aPhi S dh τ u b = if (b : ℕ) = 0 then Real.sqrt dh else 0 := by
  unfold aPhi
  rw [if_pos hk]

lemma aPhi_qkv (h1 : S < k) (h2 : k < 4 * S + 1) : aPhi S dh τ u b = rdc u ((k - (S + 1)) % S) b := by
  unfold aPhi
  rw [if_neg (by omega), if_pos h2]

lemma aPhi_u (h : k = 4 * S + 1) : aPhi S dh τ u b = rdc u S b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_pos h]

lemma aPhi_y (h1 : 4 * S + 1 < k) (h2 : k < 5 * S + 2) : aPhi S dh τ u b = aOutIn S dh τ u (k - (4 * S + 2)) b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aPhi_oty (h1 : 5 * S + 2 ≤ k) (h2 : k < 6 * S + 2) : aPhi S dh τ u b = rdc u (k - S) b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aPhi_A (h1 : 6 * S + 2 ≤ k) (h2 : k < 7 * S + 2) : aPhi S dh τ u b = aHq S dh τ u (k - (6 * S + 2)) b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aPhi_B (h1 : 7 * S + 2 ≤ k) (h2 : k < 7 * S + 2 + S * S) :
    aPhi S dh τ u b = aHk S dh τ u ((k - (7 * S + 2)) / S) ((k - (7 * S + 2)) % S) b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_pos h2]

lemma aPhi_C (h1 : 7 * S + 2 + S * S ≤ k) (h2 : k < 6 * S + 2 + aNZ S) :
    aPhi S dh τ u b = aHv S dh τ u ((k - (7 * S + 2 + S * S)) / S) ((k - (7 * S + 2 + S * S)) % S) b := by
  have hN : aNZ S = S + 2 * (S * S) := rfl
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aPhi_Z (h1 : 6 * S + 2 + aNZ S ≤ k) (h2 : k < aK S) :
    aPhi S dh τ u b = rdc u (6 * S + 2 + (k - aZB S) % aNZ S) b := by
  have hN : aNZ S = S + 2 * (S * S) := rfl
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

variable (S dh) (τ) (hdh : 0 < dh) {m : ℕ} (Wd : DIdx (allSpec S dh τ hdh) m → ℝ)

/-- The initial executed weights: the dense matrices of `allSpec`. -/
def aW0 : TWA S (m * dh) where
  E := fun p => wblk Wd (⟨p, by omega⟩ : Fin (S + 5))
  R := wblk Wd (⟨S, by omega⟩ : Fin (S + 5))
  Q := wblk Wd (⟨S + 1, by omega⟩ : Fin (S + 5))
  K := wblk Wd (⟨S + 2, by omega⟩ : Fin (S + 5))
  V := wblk Wd (⟨S + 3, by omega⟩ : Fin (S + 5))
  O := wblk Wd (⟨S + 4, by omega⟩ : Fin (S + 5))

/-- A row of the program: the executed op of its matrix on the flattened input. -/
lemma as_row {t : ℕ} (ht : t < aK S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨t, ht⟩ c
      = (if aTr S t then Ops.linearT (cn dh m) (wblk Wd (aMat S t))
            (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd t j') b)
          else Ops.linear (cn dh m) (wblk Wd (aMat S t))
            (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd t j') b)) (finProdFinEquiv (j, c)) := by
  rw [bvars_col _ m Wd ht j]
  have hfl : flatIn (D := dh) m dh (binp (allSpec S dh τ hdh) m (bvars (allSpec S dh τ hdh) m Wd t))
      = mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd t j') b := by
    funext i
    unfold flatIn mg
    rw [dif_pos (finProdFinEquiv.symm i).2.isLt]
    show 1 * _ = _
    rw [one_mul]
    rfl
  unfold bnext
  by_cases htr : aTr S t = true
  · have : (allSpec S dh τ hdh).tr t = true := htr
    rw [if_pos this, if_pos htr]
    unfold readOut
    split_ifs with h
    swap
    · exact absurd c.isLt h
    change Ops.linearT (cn dh m) (wblk Wd (aMat S t)) (flatIn (D := dh) m dh
      (binp (allSpec S dh τ hdh) m (bvars (allSpec S dh τ hdh) m Wd t))) _ = _
    rw [hfl]
    rfl
  · have : ¬ (allSpec S dh τ hdh).tr t = true := htr
    rw [if_neg this, if_neg htr]
    unfold readOut
    split_ifs with h
    swap
    · exact absurd c.isLt h
    change Ops.linear (cn dh m) (wblk Wd (aMat S t)) (flatIn (D := dh) m dh
      (binp (allSpec S dh τ hdh) m (bvars (allSpec S dh τ hdh) m Wd t))) _ = _
    rw [hfl]
    rfl

lemma rdc_bv {t r : ℕ} (hr : r < t) (ht : t ≤ aK S) (j' : Fin m) (c : Fin dh) :
    rdc (bvars (allSpec S dh τ hdh) m Wd t j') r c = bvars (allSpec S dh τ hdh) m Wd (aK S) j' ⟨r, by omega⟩ c := by
  unfold rdc
  rw [dif_pos hr, dif_pos c.isLt]
  exact congrFun (congrFun (congrFun (bvars_restrict (allSpec S dh τ hdh) m Wd ht) j') ⟨r, hr⟩).symm c

@[simp] lemma mg_hv {m dh : ℕ} (v : Fin (m * dh) → ℝ) : (mg fun j c => v (finProdFinEquiv (j, c))) = v := by
  funext i
  simp only [mg, Prod.mk.eta, Equiv.apply_symm_apply]

section MatTr

variable {S : ℕ}

lemma aMat_eq {t w : ℕ} (hw : w < S + 5) (h : aMat S t = ⟨w, hw⟩) : aMat S t = ⟨w, hw⟩ := h

lemma aTr_false {t : ℕ} (h1 : t ≠ 4 * S + 1) (h2 : t < 5 * S + 2 ∨ 6 * S + 2 + aNZ S ≤ t) : aTr S t = false := by
  unfold aTr
  simp only [decide_eq_false_iff_not, not_or, not_and, not_lt]
  exact ⟨h1, fun h => by omega⟩

lemma aTr_true {t : ℕ} (h : t = 4 * S + 1 ∨ (5 * S + 2 ≤ t ∧ t < 6 * S + 2 + aNZ S)) : aTr S t = true := by
  unfold aTr
  simpa using h

lemma aMatN_x {t : ℕ} (h : t < S) : aMatN S t = t := by
  unfold aMatN
  rw [if_pos h]

lemma aMatN_r : aMatN S S = S := by
  unfold aMatN
  rw [if_neg (lt_irrefl _), if_pos rfl]

lemma aMatN_q {t : ℕ} (h1 : S < t) (h2 : t < 2 * S + 1) : aMatN S t = S + 1 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_k {t : ℕ} (h1 : 2 * S + 1 ≤ t) (h2 : t < 3 * S + 1) : aMatN S t = S + 2 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_v {t : ℕ} (h1 : 3 * S + 1 ≤ t) (h2 : t < 4 * S + 1) : aMatN S t = S + 3 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_o {t : ℕ} (h1 : 4 * S + 1 ≤ t) (h2 : t < 6 * S + 2) : aMatN S t = S + 4 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_A {t : ℕ} (h1 : 6 * S + 2 ≤ t) (h2 : t < 7 * S + 2) : aMatN S t = S + 1 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_pos h2]

lemma aMatN_B {t : ℕ} (h1 : 7 * S + 2 ≤ t) (h2 : t < 7 * S + 2 + S * S) : aMatN S t = S + 2 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_C {t : ℕ} (h1 : 7 * S + 2 + S * S ≤ t) (h2 : t < 7 * S + 2 + 2 * (S * S)) : aMatN S t = S + 3 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_QZ {t : ℕ} (h1 : 7 * S + 2 + 2 * (S * S) ≤ t) (h2 : t < 8 * S + 2 + 4 * (S * S)) :
    aMatN S t = S + 1 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_KZ {t : ℕ} (h1 : 8 * S + 2 + 4 * (S * S) ≤ t) (h2 : t < 9 * S + 2 + 6 * (S * S)) :
    aMatN S t = S + 2 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_VZ {t : ℕ} (h1 : 9 * S + 2 + 6 * (S * S) ≤ t) : aMatN S t = S + 3 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]

end MatTr

variable {m : ℕ} (Wd : DIdx (allSpec S dh τ hdh) m → ℝ)

lemma ar_x (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aX S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  rw [as_row, if_neg (by rw [aTr_false (by omega) (Or.inl (by omega))]; exact Bool.false_ne_true)]
  have hm : aMat S p = ⟨p, by omega⟩ := Fin.ext (aMatN_x p.isLt)
  rw [hm]
  congr 1
  funext i
  simp only [mg]
  exact aPhi_emb _ _ (by omega)

lemma ar_r (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨S, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aRo S dh m (aW0 S dh τ hdh Wd) (finProdFinEquiv (j, c)) := by
  rw [as_row, if_neg (by rw [aTr_false (by omega) (Or.inl (by omega))]; exact Bool.false_ne_true)]
  have hm : aMat S S = ⟨S, by omega⟩ := Fin.ext aMatN_r
  rw [hm]
  congr 1
  funext i
  simp only [mg]
  exact aPhi_emb _ _ le_rfl

/-- Rows (a + 1) S + 1 + p (a = 0, 1, 2): the executed projections of the stream. -/
lemma ar_proj (a : ℕ) (ha : a < 3) (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨(a + 1) * S + 1 + p, by
        simp only [aK, aZB, aNZ]; have := p.isLt; interval_cases a <;> omega⟩ c
      = Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5))) (aX S dh m (aW0 S dh τ hdh Wd) p)
          (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  have htr : aTr S ((a + 1) * S + 1 + p) = false :=
    aTr_false (by interval_cases a <;> omega) (Or.inl (by interval_cases a <;> omega))
  rw [as_row, if_neg (by rw [htr]; exact Bool.false_ne_true)]
  have hm : aMat S ((a + 1) * S + 1 + p) = ⟨S + 1 + a, by omega⟩ := Fin.ext (by
    show aMatN S ((a + 1) * S + 1 + p) = S + 1 + a
    interval_cases a
    · rw [aMatN_q (by omega) (by omega)]
    · rw [aMatN_k (by omega) (by omega)]
    · rw [aMatN_v (by omega) (by omega)])
  rw [hm]
  congr 1
  have hmod : ((a + 1) * S + 1 + (p : ℕ) - (S + 1)) % S = p := by
    have : (a + 1) * S + 1 + (p : ℕ) - (S + 1) = p + a * S := by
      rw [Nat.add_mul, one_mul]
      omega
    rw [this, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp]
  have hin : ∀ (j' : Fin m) (b : Fin dh), aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd ((a + 1) * S + 1 + p) j') b
      = aX S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j', b)) := by
    intro j' b
    rw [aPhi_qkv _ _ (by nlinarith) (by interval_cases a <;> omega), hmod,
      rdc_bv S dh τ hdh Wd (by nlinarith) (by simp only [aK, aZB, aNZ]; interval_cases a <;> omega)]
    exact ar_x S dh τ hdh Wd p j' b
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd ((a + 1) * S + 1 + p) j') b)
      = aX S dh m (aW0 S dh τ hdh Wd) p := by
    simp_rw [hin]
    exact mg_hv _
  exact hfun

lemma ar_q (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aQ S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have h := ar_proj S dh τ hdh Wd 0 (by norm_num) p j c
  have e : (⟨S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ : Fin (aK S))
      = ⟨(0 + 1) * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ := Fin.ext (by simp)
  rw [e, h]
  rfl

lemma ar_k (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨2 * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aKk S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have h := ar_proj S dh τ hdh Wd 1 (by norm_num) p j c
  have e : (⟨2 * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ : Fin (aK S))
      = ⟨(1 + 1) * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ := Fin.ext (by simp)
  rw [e, h]
  rfl

lemma ar_v (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨3 * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aVv S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have h := ar_proj S dh τ hdh Wd 2 (by norm_num) p j c
  have e : (⟨3 * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ : Fin (aK S))
      = ⟨(2 + 1) * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ := Fin.ext (by simp)
  rw [e, h]
  rfl

lemma ar_u (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨4 * S + 1, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aU S dh m (aW0 S dh τ hdh Wd) (finProdFinEquiv (j, c)) := by
  rw [as_row, if_pos (aTr_true (Or.inl rfl))]
  have hm : aMat S (4 * S + 1) = ⟨S + 4, by omega⟩ := Fin.ext (aMatN_o (by omega) (by omega))
  rw [hm]
  congr 1
  have hin : ∀ (j' : Fin m) (b : Fin dh), aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (4 * S + 1) j') b
      = aRo S dh m (aW0 S dh τ hdh Wd) (finProdFinEquiv (j', b)) := by
    intro j' b
    rw [aPhi_u _ _ rfl, rdc_bv S dh τ hdh Wd (by omega) (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_r S dh τ hdh Wd j' b
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (4 * S + 1) j') b)
      = aRo S dh m (aW0 S dh τ hdh Wd) := by
    simp_rw [hin]
    exact mg_hv _
  exact hfun

/-- The per-head arrays read from the rows are the executed ones. -/
lemma aq_bv {t : ℕ} (ht1 : 4 * S + 1 < t) (ht2 : t ≤ aK S) (j' : Fin m) :
    aq S dh (bvars (allSpec S dh τ hdh) m Wd t j') = aqj S dh m (aW0 S dh τ hdh Wd) j' := by
  funext p c
  unfold aq
  rw [rdc_bv S dh τ hdh Wd (by omega) ht2]
  exact ar_q S dh τ hdh Wd p j' c

lemma ak_bv {t : ℕ} (ht1 : 4 * S + 1 < t) (ht2 : t ≤ aK S) (j' : Fin m) :
    ak S dh (bvars (allSpec S dh τ hdh) m Wd t j') = akj S dh m (aW0 S dh τ hdh Wd) j' := by
  funext p c
  unfold ak
  rw [rdc_bv S dh τ hdh Wd (by omega) ht2]
  exact ar_k S dh τ hdh Wd p j' c

lemma av_bv {t : ℕ} (ht1 : 4 * S + 1 < t) (ht2 : t ≤ aK S) (j' : Fin m) :
    av S dh (bvars (allSpec S dh τ hdh) m Wd t j') = avj S dh m (aW0 S dh τ hdh Wd) j' := by
  funext p c
  unfold av
  rw [rdc_bv S dh τ hdh Wd (by omega) ht2]
  exact ar_v S dh τ hdh Wd p j' c

lemma au_bv {t : ℕ} (ht1 : 4 * S + 1 < t) (ht2 : t ≤ aK S) (j' : Fin m) :
    au S dh (bvars (allSpec S dh τ hdh) m Wd t j') = hv (aU S dh m (aW0 S dh τ hdh Wd)) j' := by
  funext c
  unfold au
  rw [rdc_bv S dh τ hdh Wd (by omega) ht2]
  exact ar_u S dh τ hdh Wd j' c

lemma ar_y (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨4 * S + 2 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aY S dh m τ (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  have htr : aTr S (4 * S + 2 + p) = false := aTr_false (by omega) (Or.inl (by omega))
  rw [as_row, if_neg (by rw [htr]; exact Bool.false_ne_true)]
  have hm : aMat S (4 * S + 2 + p) = ⟨S + 4, by omega⟩ := Fin.ext (aMatN_o (by omega) (by omega))
  rw [hm]
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (4 * S + 2 + p) j') b)
      = aOut S dh m τ (aW0 S dh τ hdh Wd) p := by
    unfold aOut
    congr 1
    funext j' b
    have ht2 : 4 * S + 2 + (p : ℕ) ≤ aK S := by simp only [aK, aZB, aNZ]; omega
    rw [aPhi_y _ _ (by omega) (by omega), show 4 * S + 2 + (p : ℕ) - (4 * S + 2) = p by omega]
    unfold aOutIn
    rw [dif_pos hp, aq_bv S dh τ hdh Wd (by omega) ht2, ak_bv S dh τ hdh Wd (by omega) ht2,
      av_bv S dh τ hdh Wd (by omega) ht2]
  exact hfun

lemma ar_oty (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨5 * S + 2 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = Ops.linearT (cn dh m) (aW0 S dh τ hdh Wd).O (aY S dh m τ (aW0 S dh τ hdh Wd) p) (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  rw [as_row, if_pos (aTr_true (Or.inr ⟨by omega, by simp only [aNZ]; omega⟩))]
  have hm : aMat S (5 * S + 2 + p) = ⟨S + 4, by omega⟩ := Fin.ext (aMatN_o (by omega) (by omega))
  rw [hm]
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (5 * S + 2 + p) j') b)
      = aY S dh m τ (aW0 S dh τ hdh Wd) p := by
    have hin : ∀ (j' : Fin m) (b : Fin dh), aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (5 * S + 2 + p) j') b
        = aY S dh m τ (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j', b)) := by
      intro j' b
      rw [aPhi_oty _ _ (by omega) (by omega), show 5 * S + 2 + (p : ℕ) - S = 4 * S + 2 + p by omega,
        rdc_bv S dh τ hdh Wd (by omega) (by simp only [aK, aZB, aNZ]; omega)]
      exact ar_y S dh τ hdh Wd p j' b
    simp_rw [hin]
    exact mg_hv _
  exact hfun

lemma ar_A (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨6 * S + 2 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aSrcA (τ := τ) (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  rw [as_row, if_pos (aTr_true (Or.inr ⟨by omega, by simp only [aNZ]; omega⟩))]
  have hm : aMat S (6 * S + 2 + p) = ⟨S + 1, by omega⟩ := Fin.ext (aMatN_A (by omega) (by omega))
  rw [hm]
  unfold aSrcA
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (6 * S + 2 + p) j') b)
      = aHQ (τ := τ) (aW0 S dh τ hdh Wd) p := by
    unfold aHQ
    congr 1
    funext j' b
    have ht2 : 6 * S + 2 + (p : ℕ) ≤ aK S := by simp only [aK, aZB, aNZ]; omega
    rw [aPhi_A _ _ (by omega) (by omega), show 6 * S + 2 + (p : ℕ) - (6 * S + 2) = p by omega]
    unfold aHq
    rw [dif_pos hp, aq_bv S dh τ hdh Wd (by omega) ht2, ak_bv S dh τ hdh Wd (by omega) ht2,
      av_bv S dh τ hdh Wd (by omega) ht2, au_bv S dh τ hdh Wd (by omega) ht2]
  exact hfun

lemma go_sel_eq {S dh : ℕ} (g : Fin dh → ℝ) (p'' : Fin S) :
    (fun (p' : Fin S) (c : Fin dh) => if (p' : ℕ) = (p'' : ℕ) then g c else 0)
      = fun p' c => if p' = p'' then g c else 0 := by
  funext p' c
  by_cases h : p' = p''
  · rw [if_pos (congrArg Fin.val h), if_pos h]
  · rw [if_neg (fun h' => h (Fin.ext h')), if_neg h]

lemma zB_div {S p'' p : ℕ} (hp : p < S) : (S * p'' + p) / S = p'' ∧ (S * p'' + p) % S = p := by
  have hS : 0 < S := by omega
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_left _ _ hS, Nat.div_eq_of_lt hp, zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hp]

lemma ar_B (p'' p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨6 * S + 2 + zB S p'' p, by
        simp only [aK, aZB, aNZ, zB]; have := p.isLt; have := p''.isLt; nlinarith⟩ c
      = aSrcB (τ := τ) (aW0 S dh τ hdh Wd) p'' p (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  have hp'' := p''.isLt
  have hb : S * (p'' : ℕ) + p < S * S := by nlinarith
  rw [as_row, if_pos (aTr_true (Or.inr ⟨by simp only [zB]; omega, by simp only [aNZ, zB]; omega⟩))]
  have hm : aMat S (6 * S + 2 + zB S p'' p) = ⟨S + 2, by omega⟩ :=
    Fin.ext (aMatN_B (by simp only [zB]; omega) (by simp only [zB]; omega))
  rw [hm]
  unfold aSrcB
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (6 * S + 2 + zB S p'' p) j') b)
      = aHK (τ := τ) (aW0 S dh τ hdh Wd) p'' p := by
    unfold aHK
    congr 1
    funext j' b
    have ht2 : 6 * S + 2 + zB S p'' p ≤ aK S := by simp only [aK, aZB, aNZ, zB]; omega
    have e1 : 6 * S + 2 + zB S p'' p - (7 * S + 2) = S * p'' + p := by simp only [zB]; omega
    rw [aPhi_B _ _ (by simp only [zB]; omega) (by simp only [zB]; omega), e1, (zB_div hp).1, (zB_div hp).2]
    unfold aHk
    rw [dif_pos hp, aq_bv S dh τ hdh Wd (by simp only [zB]; omega) ht2,
      ak_bv S dh τ hdh Wd (by simp only [zB]; omega) ht2, av_bv S dh τ hdh Wd (by simp only [zB]; omega) ht2,
      au_bv S dh τ hdh Wd (by simp only [zB]; omega) ht2, go_sel_eq]
  exact hfun

lemma ar_C (p'' p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨6 * S + 2 + zC S p'' p, by
        simp only [aK, aZB, aNZ, zC]; have := p.isLt; have := p''.isLt; nlinarith⟩ c
      = aSrcC (τ := τ) (aW0 S dh τ hdh Wd) p'' p (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  have hp'' := p''.isLt
  have hb : S * (p'' : ℕ) + p < S * S := by nlinarith
  rw [as_row, if_pos (aTr_true (Or.inr ⟨by simp only [zC]; omega, by simp only [aNZ, zC]; omega⟩))]
  have hm : aMat S (6 * S + 2 + zC S p'' p) = ⟨S + 3, by omega⟩ :=
    Fin.ext (aMatN_C (by simp only [zC]; omega) (by simp only [zC]; omega))
  rw [hm]
  unfold aSrcC
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (6 * S + 2 + zC S p'' p) j') b)
      = aHV (τ := τ) (aW0 S dh τ hdh Wd) p'' p := by
    unfold aHV
    congr 1
    funext j' b
    have ht2 : 6 * S + 2 + zC S p'' p ≤ aK S := by simp only [aK, aZB, aNZ, zC]; omega
    have e1 : 6 * S + 2 + zC S p'' p - (7 * S + 2 + S * S) = S * p'' + p := by simp only [zC]; omega
    rw [aPhi_C _ _ (by simp only [zC]; omega) (by simp only [zC, aNZ]; omega), e1, (zB_div hp).1, (zB_div hp).2]
    unfold aHv
    rw [dif_pos hp, aq_bv S dh τ hdh Wd (by simp only [zC]; omega) ht2,
      ak_bv S dh τ hdh Wd (by simp only [zC]; omega) ht2, av_bv S dh τ hdh Wd (by simp only [zC]; omega) ht2,
      au_bv S dh τ hdh Wd (by simp only [zC]; omega) ht2, go_sel_eq]
  exact hfun

/-- The forward uses of W_Q (a = 0), W_K (a = 1), W_V (a = 2) on the stream-step source z. -/
lemma ar_Z (a : ℕ) (ha : a < 3) (z : ℕ) (hz : z < aNZ S) (X : Fin (m * dh) → ℝ)
    (hX : ∀ (j' : Fin m) (b : Fin dh), bvars (allSpec S dh τ hdh) m Wd (aK S) j' ⟨6 * S + 2 + z, by
        simp only [aK, aZB]; omega⟩ b = X (finProdFinEquiv (j', b))) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨aZB S + a * aNZ S + z, by
        simp only [aK]; interval_cases a <;> omega⟩ c
      = Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5))) X (finProdFinEquiv (j, c)) := by
  have hN : aNZ S = S + 2 * (S * S) := rfl
  have hZB : aZB S = 6 * S + 2 + aNZ S := rfl
  have htr : aTr S (aZB S + a * aNZ S + z) = false := aTr_false (by omega) (Or.inr (by
    interval_cases a <;> omega))
  rw [as_row, if_neg (by rw [htr]; exact Bool.false_ne_true)]
  have hm : aMat S (aZB S + a * aNZ S + z) = ⟨S + 1 + a, by omega⟩ := Fin.ext (by
    show aMatN S (aZB S + a * aNZ S + z) = S + 1 + a
    interval_cases a
    · rw [aMatN_QZ (by omega) (by omega)]
    · rw [aMatN_KZ (by omega) (by omega)]
    · rw [aMatN_VZ (by omega)])
  rw [hm]
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (aZB S + a * aNZ S + z) j') b) = X := by
    have hin : ∀ (j' : Fin m) (b : Fin dh), aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (aZB S + a * aNZ S + z) j') b
        = X (finProdFinEquiv (j', b)) := by
      intro j' b
      have hmod : (aZB S + a * aNZ S + z - aZB S) % aNZ S = z := by
        rw [show aZB S + a * aNZ S + z - aZB S = z + a * aNZ S by omega, Nat.add_mul_mod_self_right,
          Nat.mod_eq_of_lt hz]
      rw [aPhi_Z _ _ (by omega) (by simp only [aK]; interval_cases a <;> omega), hmod,
        rdc_bv S dh τ hdh Wd (by omega) (by simp only [aK]; interval_cases a <;> omega)]
      exact hX j' b
    simp_rw [hin]
    exact mg_hv _
  exact hfun

end Rows

/-! ### The executed step is the program's state -/

section Exec

variable {S dh : ℕ}

lemma ra_joint (μ : Fin (aN S) → ℝ) (r : Fin (aK S) → Fin dh → ℝ) (t : ℕ) (ht : t < aK S) (c : Fin dh) :
    ra (joint μ r) t c = r ⟨t, ht⟩ c := by
  unfold ra
  rw [dif_pos ⟨ht, c.isLt⟩]
  exact joint_natAdd μ r ⟨t, ht⟩ c

lemma mr_joint (μ : Fin (aN S) → ℝ) (r : Fin (aK S) → Fin dh → ℝ) (i : ℕ) (hi : i < aN S) :
    mr (joint μ r) i = μ ⟨i, hi⟩ := by
  unfold mr
  rw [dif_pos hi]
  exact joint_castAdd μ r _

/-- Block average of channel averages is the flat average. -/
lemma blk_avg {m : ℕ} (hm : 0 < m) (hdh : 0 < dh) (F : Fin (m * dh) → ℝ) :
    (∑ j : Fin m, (1 / (dh : ℝ)) * ∑ c : Fin dh, F (finProdFinEquiv (j, c))) / m
      = (∑ i, F i) / ((m * dh : ℕ) : ℝ) := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hd' : (dh : ℝ) ≠ 0 := by exact_mod_cast hdh.ne'
  rw [sum_hv, ← Finset.mul_sum]
  push_cast
  field_simp

variable (S dh) (τ η : ℝ) (ys : Fin S → ℝ) (hdh : 0 < dh) {m : ℕ} (Wd : DIdx (allSpec S dh τ hdh) m → ℝ)

/-- The executed initial and stepped weights. -/
abbrev aW1 : TWA S (m * dh) := aStep S dh m τ η ys (aW0 S dh τ hdh Wd)

/-- The executed moments: f⁰, the stream Gram, <r, r>_n, and (level 2) the cross Gram G⁰¹. -/
def aExMom (lvl : ℕ) (i : Fin (aN S)) : ℝ :=
  if h : (i : ℕ) < S then aF S dh m τ (aW0 S dh τ hdh Wd) ⟨i, h⟩
  else if h2 : (i : ℕ) < S + S * S then
    (∑ l, aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - S) / S, (aG_lt h h2).1⟩ l
      * aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - S) % S, (aG_lt h h2).2⟩ l) / ((m * dh : ℕ) : ℝ)
  else if h4 : (i : ℕ) = S + S * S then
    (∑ l, aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l) / ((m * dh : ℕ) : ℝ)
  else if h3 : 2 ≤ lvl then
    aG01 (τ := τ) (η := η) (ys := ys) (aW0 S dh τ hdh Wd)
      ⟨((i : ℕ) - (S + S * S + 1)) / S, (aG1_lt (by omega) i.isLt).1⟩
      ⟨((i : ℕ) - (S + S * S + 1)) % S, (aG1_lt (by omega) i.isLt).2⟩
  else 0

lemma aExMom_f (lvl : ℕ) (p : Fin S) : aExMom S dh τ η ys hdh Wd lvl ⟨p, by simp only [aN]; omega⟩
    = aF S dh m τ (aW0 S dh τ hdh Wd) p := by
  unfold aExMom
  rw [dif_pos p.isLt]

lemma aExMom_G1 (p' p : Fin S) : aExMom S dh τ η ys hdh Wd 2 ⟨iG1 S p' p, by
      simp only [aN, iG1]; have := p.isLt; have := p'.isLt; nlinarith⟩
    = aG01 (τ := τ) (η := η) (ys := ys) (aW0 S dh τ hdh Wd) p' p := by
  have hp := p.isLt
  have hp' := p'.isLt
  unfold aExMom
  simp only [iG1]
  rw [dif_neg (by omega), dif_neg (by nlinarith), dif_neg (by nlinarith), dif_pos le_rfl]
  have e : S + S * S + 1 + S * (p' : ℕ) + p - (S + S * S + 1) = S * p' + p := by omega
  congr 1
  · exact Fin.ext (by simp only [e]; exact (zB_div hp).1)
  · exact Fin.ext (by simp only [e]; exact (zB_div hp).2)

lemma aExMom_R (lvl : ℕ) : aExMom S dh τ η ys hdh Wd lvl ⟨iR S, by simp only [aN, iR]; omega⟩
    = (∑ l, aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l) / ((m * dh : ℕ) : ℝ) := by
  unfold aExMom
  simp only [iR]
  rw [dif_neg (by nlinarith [Nat.zero_le (S * S)]), dif_neg (by omega), dif_pos trivial]

/-- The executed adjoint identity with a trained readout: f_p = <W_Oᵀ r/√n, o_p>_n, as a block average. -/
lemma aF_eq (hm : 0 < m) (hd : 0 < dh) (W : TWA S (m * dh)) (p : Fin S) :
    aF S dh m τ W p = (∑ j : Fin m, (1 / (dh : ℝ)) * ∑ c : Fin dh,
      hv (aU S dh m W) j c * hv (aOut S dh m τ W p) j c) / m := by
  have e1 : (∑ i : Fin (m * dh), aRo S dh m W i * ((∑ l, W.O i l * aOut S dh m τ W p l) * cn dh m))
      = ∑ l : Fin (m * dh), aU S dh m W l * aOut S dh m τ W p l := by
    simp only [aU, Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun i _ => by ring
  simp only [hv]
  rw [blk_avg hm hd (fun l => aU S dh m W l * aOut S dh m τ W p l)]
  simp only [aF, aY, Ops.linear_apply]
  rw [e1]
  ring

variable {S dh τ η ys hdh Wd}

lemma a0_eq (μ : Fin (aN S) → ℝ) (j : Fin m) :
    a0 S dh (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) = aState S dh m (aW0 S dh τ hdh Wd) j := by
  unfold a0 aState
  congr 1
  · funext p c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_x S dh τ hdh Wd p j c
  · funext p c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_q S dh τ hdh Wd p j c
  · funext p c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_k S dh τ hdh Wd p j c
  · funext p c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_v S dh τ hdh Wd p j c
  · funext c
    rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_u S dh τ hdh Wd j c

lemma aLam_eq (μ : Fin (aN S) → ℝ) (hμ : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p)
    (j : Fin m) (p : Fin S) :
    aLam S dh ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) p = aL S dh m τ ys (aW0 S dh τ hdh Wd) p := by
  unfold aLam aL
  rw [mr_joint _ _ _ (by simp only [aN]; omega), hμ]

lemma aComb_src (μ : Fin (aN S) → ℝ) (hμ : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p)
    (j : Fin m) (p : Fin S) (c : Fin dh) :
    aComb S dh ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) (6 * S + 2) p c
      = aL S dh m τ ys (aW0 S dh τ hdh Wd) p * aSrcA (τ := τ) (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c))
        + ∑ p'' : Fin S, aL S dh m τ ys (aW0 S dh τ hdh Wd) p''
          * (aSrcB (τ := τ) (aW0 S dh τ hdh Wd) p'' p (finProdFinEquiv (j, c))
            + aSrcC (τ := τ) (aW0 S dh τ hdh Wd) p'' p (finProdFinEquiv (j, c))) := by
  have hp := p.isLt
  unfold aComb
  simp only [aLam_eq μ hμ j]
  rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega), ar_A]
  congr 1
  refine Finset.sum_congr rfl fun p'' _ => ?_
  have hp'' := p''.isLt
  rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ, zB]; nlinarith), ra_joint _ _ _ (by simp only [aK, aZB, aNZ, zC]; nlinarith),
    ar_B, ar_C]

lemma aComb_Z (a : ℕ) (ha : a < 3) (μ : Fin (aN S) → ℝ)
    (hμ : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p)
    (j : Fin m) (p : Fin S) (c : Fin dh) :
    aComb S dh ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) (aZB S + a * aNZ S) p c
      = aL S dh m τ ys (aW0 S dh τ hdh Wd) p * Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5)))
          (aSrcA (τ := τ) (aW0 S dh τ hdh Wd) p) (finProdFinEquiv (j, c))
        + ∑ p'' : Fin S, aL S dh m τ ys (aW0 S dh τ hdh Wd) p''
          * (Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5)))
              (aSrcB (τ := τ) (aW0 S dh τ hdh Wd) p'' p) (finProdFinEquiv (j, c))
            + Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5)))
              (aSrcC (τ := τ) (aW0 S dh τ hdh Wd) p'' p) (finProdFinEquiv (j, c))) := by
  have hp := p.isLt
  have hN : aNZ S = S + 2 * (S * S) := rfl
  unfold aComb
  simp only [aLam_eq μ hμ j]
  rw [ra_joint _ _ _ (by simp only [aK]; interval_cases a <;> omega),
    ar_Z S dh τ hdh Wd a ha p (by omega) _ (fun j' b => ar_A S dh τ hdh Wd p j' b)]
  congr 1
  refine Finset.sum_congr rfl fun p'' _ => ?_
  have hp'' := p''.isLt
  have hb : S * (p'' : ℕ) + p < S * S := by nlinarith
  rw [ra_joint _ _ _ (by simp only [aK, zB]; interval_cases a <;> omega),
    ra_joint _ _ _ (by simp only [aK, zC]; interval_cases a <;> omega),
    ar_Z S dh τ hdh Wd a ha (zB S p'' p) (by simp only [zB]; omega) _ (fun j' b => ar_B S dh τ hdh Wd p'' p j' b),
    ar_Z S dh τ hdh Wd a ha (zC S p'' p) (by simp only [zC]; omega) _ (fun j' b => ar_C S dh τ hdh Wd p'' p j' b)]
  rfl

/-- **The executed step is the program's state after the step** (exact, every width m > 0, every weight value): at the
    executed moments (f⁰, <r, r>_n, the cross Gram G⁰¹), `aSt1` of head j's block rows is the executed stream, queries,
    keys, values and readout adjoint of head j after one SGD step with every parameter trained. -/
theorem all_exec_state (hm : 0 < m) (μ : Fin (aN S) → ℝ)
    (hμF : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p)
    (hμR : μ ⟨iR S, by simp only [aN, iR]; omega⟩
      = (∑ l, aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l) / ((m * dh : ℕ) : ℝ))
    (hμG : ∀ p' p : Fin S, μ ⟨iG1 S p' p, by simp only [aN, iG1]; have := p.isLt; have := p'.isLt; nlinarith⟩
      = aG01 (τ := τ) (η := η) (ys := ys) (aW0 S dh τ hdh Wd) p' p) (j : Fin m) :
    aSt1 S dh τ η ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j))
      = aState S dh m (aW1 S dh τ η ys hdh Wd) j := by
  set v := joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j) with hv
  have hA0 : a0 S dh v = aState S dh m (aW0 S dh τ hdh Wd) j := a0_eq μ j
  have hL : ∀ p, aLam S dh ys v p = aL S dh m τ ys (aW0 S dh τ hdh Wd) p := aLam_eq μ hμF j
  have hG : ∀ p' p : Fin S, mr v (iG1 S p' p) = aG01 (τ := τ) (η := η) (ys := ys) (aW0 S dh τ hdh Wd) p' p := by
    intro p' p
    have := p.isLt
    have := p'.isLt
    rw [hv, mr_joint _ _ _ (by simp only [aN, iG1]; nlinarith), hμG]
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hdq : ∀ p' c, aGq S dh τ ys v p' c
      = aL S dh m τ ys (aW0 S dh τ hdh Wd) p' * aHQ (τ := τ) (aW0 S dh τ hdh Wd) p' (finProdFinEquiv (j, c)) := by
    intro p' c
    unfold aGq
    rw [hL, hA0]
    simp [aHQ, mg, aState]
  have hdk : ∀ p' c, aGk S dh τ ys v p' c
      = ∑ p'' : Fin S, aL S dh m τ ys (aW0 S dh τ hdh Wd) p'' * aHK (τ := τ) (aW0 S dh τ hdh Wd) p'' p' (finProdFinEquiv (j, c)) := by
    intro p' c
    unfold aGk
    simp only [hL, hA0]
    simp [aHK, mg, aState]
  have hdv : ∀ p' c, aGv S dh τ ys v p' c
      = ∑ p'' : Fin S, aL S dh m τ ys (aW0 S dh τ hdh Wd) p'' * aHV (τ := τ) (aW0 S dh τ hdh Wd) p'' p' (finProdFinEquiv (j, c)) := by
    intro p' c
    unfold aGv
    simp only [hL, hA0]
    simp [aHV, mg, aState]
  have hcQ := aComb_Z (ys := ys) 0 (by norm_num) μ hμF j
  have hcK := aComb_Z (ys := ys) 1 (by norm_num) μ hμF j
  have hcV := aComb_Z (ys := ys) 2 (by norm_num) μ hμF j
  simp only [zero_mul, add_zero, one_mul] at hcQ hcK
  unfold aSt1 aState
  congr 1
  · funext p c
    rw [hA0, aComb_src μ hμF j p c]
    show _ = aX S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
    rw [aX_step _ hm hdh, aBX_eq _ hn]
    rfl
  · funext p c
    rw [hA0, hcQ p c]
    show _ = aQ S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
    rw [aQ_step _ hm hdh]
    simp only [hdq, hG]
    rfl
  · funext p c
    rw [hA0, hcK p c]
    show _ = aKk S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
    rw [aK_step _ hm hdh]
    simp only [hdk, hG]
    rfl
  · funext p c
    rw [hA0, hcV p c]
    show _ = aVv S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
    rw [aV_step _ hm hdh]
    simp only [hdv, hG]
    rfl
  · funext c
    show _ = aU S dh m (aW1 S dh τ η ys hdh Wd) (finProdFinEquiv (j, c))
    rw [aU_step _ hm hdh]
    have hrr : aRR1 S dh η ys v = (∑ l, aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l)
        / ((m * dh : ℕ) : ℝ) - η * ∑ p, aL S dh m τ ys (aW0 S dh τ hdh Wd) p * aF S dh m τ (aW0 S dh τ hdh Wd) p := by
      unfold aRR1
      rw [hv, mr_joint _ _ _ (by simp only [aN, iR]; omega), hμR]
      congr 2
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [← hv, hL, hv, mr_joint _ _ _ (by simp only [aN]; omega), hμF]
    have ho : ∀ p, aO0 S dh τ v p c = aOut S dh m τ (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
      intro p
      unfold aO0
      rw [hA0]
      simp [aOut, mg, aState]
    have hy : ∀ p' : Fin S, ra v (5 * S + 2 + p') c
        = Ops.linearT (cn dh m) (aW0 S dh τ hdh Wd).O (aY S dh m τ (aW0 S dh τ hdh Wd) p') (finProdFinEquiv (j, c)) := by
      intro p'
      have := p'.isLt
      rw [hv, ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega), ar_oty]
    simp only [hA0, hL, hrr, ho, hy]
    rfl

/-- The stream part of the state after the step needs only the outputs f⁰. -/
lemma all_exec_x (hm : 0 < m) (μ : Fin (aN S) → ℝ)
    (hμF : ∀ p : Fin S, μ ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p) (j : Fin m) :
    (aSt1 S dh τ η ys (joint μ (bvars (allSpec S dh τ hdh) m Wd (aK S) j))).x
      = fun p => hv (aX S dh m (aW1 S dh τ η ys hdh Wd) p) j := by
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  funext p c
  unfold aSt1
  show (a0 S dh _).x p c - η * aComb S dh ys _ (6 * S + 2) p c = _
  rw [a0_eq μ j, aComb_src μ hμF j p c]
  show _ = aX S dh m (aW1 S dh τ η ys hdh Wd) p (finProdFinEquiv (j, c))
  rw [aX_step _ hm hdh, aBX_eq _ hn]
  rfl

omit hdh in
lemma aPsi_0f (i : Fin (aN S)) (v : JA S dh) (h : (i : ℕ) < S) :
    aPsi S dh τ η ys 0 i v = (1 / (dh : ℝ)) * ∑ c : Fin dh, (a0 S dh v).u c * aO0 S dh τ v ⟨i, h⟩ c := by
  show (if (0 : ℕ) = 0 then _ else _) = _
  rw [if_pos rfl, dif_pos h]

omit hdh in
lemma aPsi_0G (i : Fin (aN S)) (v : JA S dh) (h : ¬ (i : ℕ) < S) (h2 : (i : ℕ) < S + S * S) :
    aPsi S dh τ η ys 0 i v = (1 / (dh : ℝ)) * ∑ c : Fin dh,
      (a0 S dh v).x ⟨((i : ℕ) - S) / S, (aG_lt h h2).1⟩ c * (a0 S dh v).x ⟨((i : ℕ) - S) % S, (aG_lt h h2).2⟩ c := by
  show (if (0 : ℕ) = 0 then _ else _) = _
  rw [if_pos rfl, dif_neg h, dif_pos h2]

omit hdh in
lemma aPsi_0R (i : Fin (aN S)) (v : JA S dh) (h3 : (i : ℕ) = S + S * S) :
    aPsi S dh τ η ys 0 i v = (1 / (dh : ℝ)) * ∑ c : Fin dh, ra v S c * ra v S c := by
  show (if (0 : ℕ) = 0 then _ else _) = _
  rw [if_pos rfl, dif_neg (by omega), dif_neg (by omega), if_pos h3]

omit hdh in
lemma aPsi_0k (i : Fin (aN S)) (v : JA S dh) (h : S + S * S + 1 ≤ (i : ℕ)) : aPsi S dh τ η ys 0 i v = mr v i := by
  show (if (0 : ℕ) = 0 then _ else _) = _
  rw [if_pos rfl, dif_neg (by omega), dif_neg (by omega), if_neg (by omega)]

omit hdh in
lemma aPsi_1G (i : Fin (aN S)) (v : JA S dh) (h : S + S * S + 1 ≤ (i : ℕ)) :
    aPsi S dh τ η ys 1 i v = (1 / (dh : ℝ)) * ∑ c : Fin dh,
      (a0 S dh v).x ⟨((i : ℕ) - (S + S * S + 1)) / S, (aG1_lt h i.isLt).1⟩ c
        * (aSt1 S dh τ η ys v).x ⟨((i : ℕ) - (S + S * S + 1)) % S, (aG1_lt h i.isLt).2⟩ c := by
  show (if (1 : ℕ) = 0 then _ else if (1 : ℕ) = 1 then _ else _) = _
  rw [if_neg (by norm_num), if_pos rfl, dif_pos h]

omit hdh in
lemma aPsi_1k (i : Fin (aN S)) (v : JA S dh) (h : ¬ S + S * S + 1 ≤ (i : ℕ)) : aPsi S dh τ η ys 1 i v = mr v i := by
  show (if (1 : ℕ) = 0 then _ else if (1 : ℕ) = 1 then _ else _) = _
  rw [if_neg (by norm_num), if_pos rfl, dif_neg h]

/-- **The block program's moments are the executed moments**: level 1 (f⁰, the stream Gram, <r, r>_n) and level 2
    (the cross Gram G⁰¹ = <x_p', x¹_p>_n of the executed run). -/
theorem all_exec_moments (hm : 0 < m) :
    aMomSeq S dh τ η ys hdh 1 m Wd = aExMom S dh τ η ys hdh Wd 1 ∧
    aMomSeq S dh τ η ys hdh 2 m Wd = aExMom S dh τ η ys hdh Wd 2 := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hconst : ∀ c : ℝ, (∑ _j : Fin m, c) / m = c := fun c => by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have h1 : aMomSeq S dh τ η ys hdh 1 m Wd = aExMom S dh τ η ys hdh Wd 1 := by
    funext i
    show (∑ j, aPsi S dh τ η ys 0 i (joint ((fun _ _ => (0 : Fin (aN S) → ℝ)) m Wd)
      (bvars (allSpec S dh τ hdh) m Wd (aK S) j))) / m = _
    by_cases h : (i : ℕ) < S
    · simp only [aPsi_0f _ _ h]
      unfold aO0
      simp only [a0_eq]
      unfold aExMom
      rw [dif_pos h, aF_eq S dh τ hm hdh]
      simp [aState, aOut, mg]
    by_cases h2 : (i : ℕ) < S + S * S
    · simp only [aPsi_0G _ _ h h2, a0_eq, aState]
      unfold aExMom
      rw [dif_neg h, dif_pos h2]
      exact blk_avg hm hdh (fun l => aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - S) / S, (aG_lt h h2).1⟩ l
        * aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - S) % S, (aG_lt h h2).2⟩ l)
    by_cases h3 : (i : ℕ) = S + S * S
    · have hr : ∀ (j : Fin m) (c : Fin dh), ra (joint ((fun _ _ => (0 : Fin (aN S) → ℝ)) m Wd)
          (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) S c = aRo S dh m (aW0 S dh τ hdh Wd) (finProdFinEquiv (j, c)) := by
        intro j c
        rw [ra_joint _ _ _ (by simp only [aK, aZB, aNZ]; omega)]
        exact ar_r S dh τ hdh Wd j c
      simp only [aPsi_0R _ _ h3, hr]
      unfold aExMom
      rw [dif_neg h, dif_neg h2, dif_pos h3]
      exact blk_avg hm hdh (fun l => aRo S dh m (aW0 S dh τ hdh Wd) l * aRo S dh m (aW0 S dh τ hdh Wd) l)
    have hk : S + S * S + 1 ≤ (i : ℕ) := by omega
    have : ∀ j, mr (joint ((fun _ _ => (0 : Fin (aN S) → ℝ)) m Wd) (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) i = 0 :=
      fun j => by rw [mr_joint _ _ _ i.isLt]; rfl
    simp only [aPsi_0k _ _ hk, this, hconst]
    unfold aExMom
    rw [dif_neg h, dif_neg h2, dif_neg h3, dif_neg (by norm_num)]
  refine ⟨h1, ?_⟩
  funext i
  show (∑ j, aPsi S dh τ η ys 1 i (joint (aMomSeq S dh τ η ys hdh 1 m Wd)
    (bvars (allSpec S dh τ hdh) m Wd (aK S) j))) / m = _
  rw [h1]
  by_cases hg : S + S * S + 1 ≤ (i : ℕ)
  · have hF : ∀ p : Fin S, aExMom S dh τ η ys hdh Wd 1 ⟨p, by simp only [aN]; omega⟩ = aF S dh m τ (aW0 S dh τ hdh Wd) p :=
      fun p => aExMom_f S dh τ η ys hdh Wd 1 p
    simp only [aPsi_1G _ _ hg, all_exec_x hm _ hF, a0_eq, aState, hv]
    rw [blk_avg hm hdh (fun l => aX S dh m (aW0 S dh τ hdh Wd) ⟨((i : ℕ) - (S + S * S + 1)) / S, (aG1_lt hg i.isLt).1⟩ l
      * aX S dh m (aW1 S dh τ η ys hdh Wd) ⟨((i : ℕ) - (S + S * S + 1)) % S, (aG1_lt hg i.isLt).2⟩ l)]
    unfold aExMom
    rw [dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_pos le_rfl]
    rfl
  · have : ∀ j, mr (joint (aExMom S dh τ η ys hdh Wd 1) (bvars (allSpec S dh τ hdh) m Wd (aK S) j)) i
        = aExMom S dh τ η ys hdh Wd 1 i := fun j => by rw [mr_joint _ _ _ i.isLt]
    simp only [aPsi_1k _ _ hg, this, hconst]
    unfold aExMom
    by_cases h : (i : ℕ) < S
    · simp only [dif_pos h]
    simp only [dif_neg h]
    by_cases h2 : (i : ℕ) < S + S * S
    · simp only [dif_pos h2]
    simp only [dif_neg h2]
    have h3 : (i : ℕ) = S + S * S := by omega
    simp only [dif_pos h3]

end Exec

/-! ### The limit of the executed network after one step with every parameter trained -/

section Limit

variable (S dh : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) (hdh : 0 < dh)

/-- The output statistic of position p of a per-head state: (1/dh) Σ_c u_c o_p,c. -/
def aOutStat (p : Fin S) (st : AState S dh) : ℝ :=
  (1 / (dh : ℝ)) * ∑ c : Fin dh, st.u c * headOut S dh τ st.q st.k st.vv p c

lemma plx_aOutStat (p : Fin S) : PLx (fun v : JA S dh => aOutStat S dh τ p (aSt1 S dh τ η ys v)) := by
  obtain ⟨_, hq, hk, hv, hu⟩ := plx_aSt1 S dh τ η ys
  exact PLx.const_mul _ (PLx.sum _ fun c _ => (hu c).mul (plx_headOut τ (fun v => (aSt1 S dh τ η ys v).q)
    (fun v => (aSt1 S dh τ η ys v).k) (fun v => (aSt1 S dh τ η ys v).vv) hq hk hv p c))

/-- **One SGD step with every parameter trained, executed network, limit** (fixed head_dim, H = m heads): the head
    average of every pseudo-Lipschitz statistic of the executed per-head state after the step (stream, queries, keys,
    values at the stream, W_O,1ᵀ r¹/√n), the executed outputs before the step and the executed outputs after the step
    converge in probability to the master theorem's limits. No rank, pivot or nondegeneracy hypothesis. -/
theorem train_all_exec_limit :
    (∀ (g : (Fin (S * dh + S * dh + S * dh + S * dh + dh) → ℝ) → ℝ), PLx g →
      BCvP (allSpec S dh τ hdh)
        (fun m W => (∑ j, g (aVec S dh (aState S dh m (aW1 S dh τ η ys hdh W) j))) / m)
        (blockLimit (allSpec S dh τ hdh) (aK S)
          (fun r => g (aVec S dh (aSt1 S dh τ η ys (joint (aMomLim S dh τ η ys hdh 2) r)))))) ∧
    (∀ p : Fin S, BCvP (allSpec S dh τ hdh) (fun m W => aF S dh m τ (aW0 S dh τ hdh W) p)
      (aMomLim S dh τ η ys hdh 2 ⟨p, by simp only [aN]; omega⟩)) ∧
    (∀ p : Fin S, BCvP (allSpec S dh τ hdh) (fun m W => aF S dh m τ (aW1 S dh τ η ys hdh W) p)
      (blockLimit (allSpec S dh τ hdh) (aK S)
        (fun r => aOutStat S dh τ p (aSt1 S dh τ η ys (joint (aMomLim S dh τ η ys hdh 2) r))))) := by
  obtain ⟨hmom, hstat⟩ := train_all_program_limit S dh τ η ys hdh
  have hstate : ∀ m, 0 < m → ∀ (W : DIdx (allSpec S dh τ hdh) m → ℝ) (j : Fin m),
      aSt1 S dh τ η ys (joint (aMomSeq S dh τ η ys hdh 2 m W) (bvars (allSpec S dh τ hdh) m W (aK S) j))
        = aState S dh m (aW1 S dh τ η ys hdh W) j := by
    intro m hm W j
    rw [(all_exec_moments hm).2]
    exact all_exec_state hm _ (fun p => aExMom_f S dh τ η ys hdh W 2 p) (aExMom_R S dh τ η ys hdh W 2)
      (fun p' p => aExMom_G1 S dh τ η ys hdh W p' p) j
  refine ⟨fun g hg => ?_, fun p => ?_, fun p => ?_⟩
  · refine bcvp_congr_pos (fun m hm W => ?_) (hstat g hg)
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hstate m hm W j]
  · refine bcvp_congr_pos (fun m hm W => ?_) (hmom 2 ⟨p, by simp only [aN]; omega⟩)
    rw [(all_exec_moments hm).2, aExMom_f]
  · have hH := plx_aOutStat S dh τ η ys p
    refine bcvp_congr_pos (fun m hm W => ?_)
      (block_master_stat (allSpec_blockPL S dh τ hdh) (allSpec_momentFree S dh τ hdh) (aK S) (aN S) hH _ _ (hmom 2))
    simp only [hstate m hm W]
    rw [aF_eq S dh τ hm hdh]
    simp [aOutStat, aState, aOut, mg]

end Limit

end TensorEngine.Blocks
