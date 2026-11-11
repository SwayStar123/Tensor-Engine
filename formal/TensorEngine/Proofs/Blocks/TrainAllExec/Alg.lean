import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.TrainAllExec.Net

/-! One executed step, coordinate algebra. -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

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
  rw [aBQ_eq, aBK_eq, aBV_eq, Ops.linearT_smul, linearT_sum_vec, linearT_sum_vec]
  simp only [Ops.linearT_smul]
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
  rw [e, hrr, hr1, linearT_sub_vec, Ops.linearT_smul, linearT_sum_vec]
  simp only [Ops.linearT_smul]
  ring

end Alg

end TensorEngine.Blocks
