/- Backpropagation and one finite SGD step for the executed depth-two residual stack. -/
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import TensorEngine.Proofs.BlockDepthTwo.Basic

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs

variable {n : ℕ}

def netOut (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) : ℝ :=
  dot v (netX c A B u L)

/-- The coordinate gradients in the normalized matrix coordinates. -/
def gradA (c χ : ℝ) (B : Mat n) (x d : Vec n) : Mat n :=
  rank (c * χ) (mv (trans B) d) x

def gradB (c χ : ℝ) (A : Mat n) (x d : Vec n) : Mat n :=
  rank (c * χ) d (mv A x)

/-- Perturb one whole layer in an arbitrary matrix direction. -/
def vary (A : ℕ → Mat n) (l : ℕ) (V : Mat n) (t : ℝ) : ℕ → Mat n :=
  fun k i j => A k i j + if k = l then t * V i j else 0

lemma dot_mv_adjoint (A : Mat n) (x y : Vec n) :
    dot y (mv A x) = dot (mv (trans A) y) x := by
  unfold dot mv trans
  congr 1
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

lemma dot_block_expand (c : ℝ) (A B : Mat n) (x d : Vec n) :
    dot d (block c A B x) = dot d x + c * dot d (branch A B x) := by
  simp only [block_eq, dot, mul_add, Finset.sum_add_distrib, add_div]
  congr 1
  rw [← mul_div_assoc, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

lemma dot_block_adjoint (c : ℝ) (A B : Mat n) (x y : Vec n) :
    dot y (block c A B x) = dot (block c (trans B) (trans A) y) x := by
  rw [dot_block_expand]
  have h := dot_mv_adjoint A x (mv (trans B) y)
  rw [← dot_mv_adjoint B (mv A x) y] at h
  rw [branch, h]
  simp only [block_eq, dot, branch, add_mul, Finset.sum_add_distrib, add_div]
  congr 1
  rw [← mul_div_assoc, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Moving the readout backward through the actual blocks preserves the pairing. -/
lemma netOut_pairing (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) :
    ∀ k, k ≤ L →
      netOut c L A B u v = dot (netD c L A B v k) (netX c A B u (L - k))
  | 0, _ => by simp [netOut, netD, stack]
  | k + 1, hk => by
      rw [netOut_pairing c L A B u v k (by omega)]
      have hindex : L - k = L - (k + 1) + 1 := by omega
      rw [hindex, netX_succ, dot_block_adjoint, block_eq]
      rfl

lemma vary_zero (A : ℕ → Mat n) (l : ℕ) (V : Mat n) : vary A l V 0 = A := by
  funext k i j
  simp [vary]

lemma netOut_varyA (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (V : Mat n) (t : ℝ) :
    netOut c L (vary A l V t) B u v =
      dot (downstream c L A B v l)
        (block c (fun i j => A l i j + t * V i j) (B l) (netX c A B u l)) := by
  rw [netOut_pairing c L (vary A l V t) B u v (L - (l + 1)) (by omega)]
  have hi : L - (L - (l + 1)) = l + 1 := by omega
  rw [hi, netX_succ]
  have hd : netD c L (vary A l V t) B v (L - (l + 1)) = netD c L A B v (L - (l + 1)) := by
    apply netD_congr c _ _ _ _ v _ (by omega)
    intro j hj hjL
    have hjl : j ≠ l := by omega
    exact ⟨by ext i k; simp [vary, hjl], rfl⟩
  have hx : netX c (vary A l V t) B u l = netX c A B u l := by
    apply netX_congr c _ _ _ _ u
    intro j hj
    exact ⟨by ext i k; simp [vary, Nat.ne_of_lt hj], rfl⟩
  rw [hd, hx]
  have he : vary A l V t l = fun i j => A l i j + t * V i j := by ext i j; simp [vary]
  rw [he]
  rfl

lemma netOut_varyB (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (V : Mat n) (t : ℝ) :
    netOut c L A (vary B l V t) u v =
      dot (downstream c L A B v l)
        (block c (A l) (fun i j => B l i j + t * V i j) (netX c A B u l)) := by
  rw [netOut_pairing c L A (vary B l V t) u v (L - (l + 1)) (by omega)]
  have hi : L - (L - (l + 1)) = l + 1 := by omega
  rw [hi, netX_succ]
  have hd : netD c L A (vary B l V t) v (L - (l + 1)) = netD c L A B v (L - (l + 1)) := by
    apply netD_congr c _ _ _ _ v _ (by omega)
    intro j hj hjL
    have hjl : j ≠ l := by omega
    exact ⟨rfl, by ext i k; simp [vary, hjl]⟩
  have hx : netX c A (vary B l V t) u l = netX c A B u l := by
    apply netX_congr c _ _ _ _ u
    intro j hj
    exact ⟨rfl, by ext i k; simp [vary, Nat.ne_of_lt hj]⟩
  rw [hd, hx]
  have he : vary B l V t l = fun i j => B l i j + t * V i j := by ext i j; simp [vary]
  rw [he]
  rfl

lemma dot_mv_line (t : ℝ) (A V : Mat n) (x d : Vec n) :
    dot d (mv (fun i j => A i j + t * V i j) x) =
      dot d (mv A x) + t * dot d (mv V x) := by
  simp only [dot, mv, add_mul, Finset.sum_add_distrib, mul_add, add_div]
  congr 1
  rw [← mul_div_assoc, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

lemma rank_pairing (c : ℝ) (d x : Vec n) (V : Mat n) :
    (∑ i, ∑ j, rank c d x i j * V i j) = c * dot d (mv V x) := by
  simp only [rank, dot, mv, div_eq_mul_inv, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

lemma block_varyA_affine (c t : ℝ) (A B V : Mat n) (x d : Vec n) :
    dot d (block c (fun i j => A i j + t * V i j) B x) =
      dot d (block c A B x) + t * (∑ i, ∑ j, gradA c 1 B x d i j * V i j) := by
  simp only [dot_block_expand, branch, dot_mv_adjoint B, dot_mv_line, gradA, mul_one, rank_pairing]
  ring

lemma block_varyB_affine (c t : ℝ) (A B V : Mat n) (x d : Vec n) :
    dot d (block c A (fun i j => B i j + t * V i j) x) =
      dot d (block c A B x) + t * (∑ i, ∑ j, gradB c 1 A x d i j * V i j) := by
  simp only [dot_block_expand, branch, dot_mv_line, gradB, mul_one, rank_pairing]
  ring

/-- Both matrices of one block may be changed while every other block is frozen. -/
lemma netOut_varyAB (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (VA VB : Mat n) (t : ℝ) :
    netOut c L (vary A l VA t) (vary B l VB t) u v =
      dot (downstream c L A B v l)
        (block c (fun i j => A l i j + t * VA i j)
          (fun i j => B l i j + t * VB i j) (netX c A B u l)) := by
  rw [netOut_pairing c L (vary A l VA t) (vary B l VB t) u v (L - (l + 1)) (by omega)]
  have hi : L - (L - (l + 1)) = l + 1 := by omega
  rw [hi, netX_succ]
  have hd : netD c L (vary A l VA t) (vary B l VB t) v (L - (l + 1)) =
      netD c L A B v (L - (l + 1)) := by
    apply netD_congr c _ _ _ _ v _ (by omega)
    intro j hj hjL
    have hjl : j ≠ l := by omega
    constructor <;> ext i k <;> simp [vary, hjl]
  have hx : netX c (vary A l VA t) (vary B l VB t) u l = netX c A B u l := by
    apply netX_congr c _ _ _ _ u
    intro j hj
    constructor <;> ext i k <;> simp [vary, Nat.ne_of_lt hj]
  rw [hd, hx]
  have hA : vary A l VA t l = fun i j => A l i j + t * VA i j := by ext i j; simp [vary]
  have hB : vary B l VB t l = fun i j => B l i j + t * VB i j := by ext i j; simp [vary]
  rw [hA, hB]
  rfl

lemma netOut_executed (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) :
    netOut c L A B u v = Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (netX c A B u L) 0 := by
  simp [netOut, dot, Ops.linear_apply, div_eq_mul_inv]

/-- The first-matrix formula is the derivative of the full-network loss in every matrix direction. -/
theorem gradA_hasDerivAt (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (V : Mat n) {ℓ : ℝ → ℝ} {χ : ℝ}
    (hℓ : HasDerivAt ℓ χ (netOut c L A B u v)) :
    HasDerivAt (fun t => ℓ (netOut c L (vary A l V t) B u v))
      (∑ i, ∑ j, gradA c χ (B l) (netX c A B u l) (downstream c L A B v l) i j * V i j) 0 := by
  have hbase := netOut_varyA c L A B u v hl V 0
  simp only [vary_zero, zero_mul, add_zero] at hbase
  have hline : (fun t => netOut c L (vary A l V t) B u v) =
      fun t => netOut c L A B u v + t *
        (∑ i, ∑ j, gradA c 1 (B l) (netX c A B u l) (downstream c L A B v l) i j * V i j) := by
    funext t
    rw [netOut_varyA c L A B u v hl V t, block_varyA_affine, ← hbase]
  have hd : HasDerivAt (fun t => netOut c L (vary A l V t) B u v)
      (∑ i, ∑ j, gradA c 1 (B l) (netX c A B u l) (downstream c L A B v l) i j * V i j) 0 := by
    rw [hline]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const _).const_add (netOut c L A B u v)
  have hc := hℓ.comp_of_eq 0 hd (by rw [vary_zero])
  apply hc.congr_deriv
  simp only [gradA, rank_pairing, mul_one]
  ring

/-- The second-matrix formula is the derivative of the full-network loss in every matrix direction. -/
theorem gradB_hasDerivAt (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (V : Mat n) {ℓ : ℝ → ℝ} {χ : ℝ}
    (hℓ : HasDerivAt ℓ χ (netOut c L A B u v)) :
    HasDerivAt (fun t => ℓ (netOut c L A (vary B l V t) u v))
      (∑ i, ∑ j, gradB c χ (A l) (netX c A B u l) (downstream c L A B v l) i j * V i j) 0 := by
  have hbase := netOut_varyB c L A B u v hl V 0
  simp only [vary_zero, zero_mul, add_zero] at hbase
  have hline : (fun t => netOut c L A (vary B l V t) u v) =
      fun t => netOut c L A B u v + t *
        (∑ i, ∑ j, gradB c 1 (A l) (netX c A B u l) (downstream c L A B v l) i j * V i j) := by
    funext t
    rw [netOut_varyB c L A B u v hl V t, block_varyB_affine, ← hbase]
  have hd : HasDerivAt (fun t => netOut c L A (vary B l V t) u v)
      (∑ i, ∑ j, gradB c 1 (A l) (netX c A B u l) (downstream c L A B v l) i j * V i j) 0 := by
    rw [hline]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const _).const_add (netOut c L A B u v)
  have hc := hℓ.comp_of_eq 0 hd (by rw [vary_zero])
  apply hc.congr_deriv
  simp only [gradB, rank_pairing, mul_one]
  ring

lemma deltaA_eq_grad (η c χ : ℝ) (B : Mat n) (x d : Vec n) (i j : Fin n) :
    deltaA (η * c) χ B x d i j = -(η * gradA c χ B x d i j) := by
  unfold deltaA gradA rank
  ring

lemma deltaB_eq_grad (η c χ : ℝ) (A : Mat n) (x d : Vec n) (i j : Fin n) :
    deltaB (η * c) χ A x d i j = -(η * gradB c χ A x d i j) := by
  unfold deltaB gradB rank
  ring

/-- The finite updated stack is exactly SGD at rate η on both normalized matrix parameters. -/
theorem trained_eq_sgd (c η χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) :
    trained c (η * c) χ L A B u v =
      netX c
        (fun l i j => A l i j - η * gradA c χ (B l) (netX c A B u l) (downstream c L A B v l) i j)
        (fun l i j => B l i j - η * gradB c χ (A l) (netX c A B u l) (downstream c L A B v l) i j) u := by
  unfold trained netX
  apply congrArg (fun F => stack c F u)
  funext l y
  simp only [trainedBranch, deltaA_eq_grad, deltaB_eq_grad, sub_eq_add_neg]

/-- A single matrix-coordinate direction. -/
def basisMatrix (i j : Fin n) : Mat n := fun k m => if k = i ∧ m = j then 1 else 0

lemma pairing_basis (G : Mat n) (i j : Fin n) :
    (∑ k, ∑ m, G k m * basisMatrix i j k m) = G i j := by
  simp [basisMatrix, ite_and]

/-- Actual coordinate derivatives of the full scalar loss, before any gradient formula is used. -/
def coordinateGradA (c : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (l : ℕ) (i j : Fin n) : ℝ :=
  deriv (fun t => ℓ (netOut c L (vary A l (basisMatrix i j) t) B u v)) 0

def coordinateGradB (c : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (l : ℕ) (i j : Fin n) : ℝ :=
  deriv (fun t => ℓ (netOut c L A (vary B l (basisMatrix i j) t) u v)) 0

lemma coordinateGradA_eq (c : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) {l : ℕ} (hl : l < L) (i j : Fin n) :
    coordinateGradA c L ℓ A B u v l i j =
      gradA c (deriv ℓ (netOut c L A B u v)) (B l) (netX c A B u l) (downstream c L A B v l) i j := by
  simpa only [coordinateGradA, pairing_basis] using
    (gradA_hasDerivAt c L A B u v hl (basisMatrix i j) hℓ.hasDerivAt).deriv

lemma coordinateGradB_eq (c : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) {l : ℕ} (hl : l < L) (i j : Fin n) :
    coordinateGradB c L ℓ A B u v l i j =
      gradB c (deriv ℓ (netOut c L A B u v)) (A l) (netX c A B u l) (downstream c L A B v l) i j := by
  simpa only [coordinateGradB, pairing_basis] using
    (gradB_hasDerivAt c L A B u v hl (basisMatrix i j) hℓ.hasDerivAt).deriv

/-- One simultaneous finite SGD step, defined directly by derivatives of the executed network loss. -/
def actualSGD (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n) : Vec n :=
  netX c
    (fun l i j => A l i j - η * coordinateGradA c L ℓ A B u v l i j)
    (fun l i j => B l i j - η * coordinateGradB c L ℓ A B u v l i j) u L

/-- The rank-one update family is the genuine gradient step for every differentiable scalar loss. -/
theorem actualSGD_eq_trained (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) :
    actualSGD c η L ℓ A B u v =
      trained c (η * c) (deriv ℓ (netOut c L A B u v)) L A B u v L := by
  rw [trained_eq_sgd]
  unfold actualSGD
  apply netX_congr c _ _ _ _ u L
  intro l hl
  constructor <;> funext i j
  · rw [coordinateGradA_eq c L ℓ A B u v hℓ hl]
  · rw [coordinateGradB_eq c L ℓ A B u v hℓ hl]

#print axioms gradA_hasDerivAt
#print axioms gradB_hasDerivAt
#print axioms trained_eq_sgd
#print axioms netOut_varyAB
#print axioms actualSGD_eq_trained

end TensorEngine.BlockDepthTwo
