/- The true simultaneous network derivative underlying the second-step relative diagnostic. -/
import TensorEngine.Proofs.BlockDepthTwo.TwoStepNetwork

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

/-- All layer parameters move simultaneously along fixed matrix directions. -/
def matrixLine (A V : ℕ → Mat n) (t : ℝ) : ℕ → Mat n :=
  fun l i j => A l i j + t * V l i j

lemma matrixLine_zero (A V : ℕ → Mat n) : matrixLine A V 0 = A := by
  ext l i j
  simp [matrixLine]

lemma hasDerivAt_mv_matrixLine (A V : Mat n) (x : ℝ → Vec n) (dx : Vec n)
    (hx : ∀ i, HasDerivAt (fun t => x t i) (dx i) 0) (i : Fin n) :
    HasDerivAt (fun t => mv (fun k j => A k j + t * V k j) (x t) i)
      (mv A dx i + mv V (x 0) i) 0 := by
  have h := HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun j _ =>
    (((hasDerivAt_id (0 : ℝ)).mul_const (V i j)).const_add (A i j)).mul (hx j)
  convert h using 1
  · rfl
  · simp only [mv, id_eq, zero_mul, add_zero, one_mul, sum_add_distrib]
    ring

/-- The first variation of the whole forward stack, including propagation of every earlier variation. -/
def netVariation (c : ℝ) (A B VA VB : ℕ → Mat n) (u : Vec n) : ℕ → Vec n :=
  stack c (fun l z => fun i => branch (A l) (B l) z i +
    mv (B l) (mv (VA l) (netX c A B u l)) i + mv (VB l) (mv (A l) (netX c A B u l)) i)
    (fun _ => 0)

lemma netX_matrixLine_hasDerivAt (c : ℝ) (A B VA VB : ℕ → Mat n) (u : Vec n) :
    ∀ l i, HasDerivAt (fun t => netX c (matrixLine A VA t) (matrixLine B VB t) u l i)
      (netVariation c A B VA VB u l i) 0 := by
  intro l
  induction l with
  | zero => intro i; exact hasDerivAt_const 0 (u i)
  | succ l ih =>
    intro i
    let x : ℝ → Vec n := fun t => netX c (matrixLine A VA t) (matrixLine B VB t) u l
    let dx := netVariation c A B VA VB u l
    have hx0 : x 0 = netX c A B u l := by simp [x, matrixLine_zero]
    have hA := fun j => hasDerivAt_mv_matrixLine (A l) (VA l) x dx (fun k => ih k) j
    have hB := hasDerivAt_mv_matrixLine (B l) (VB l)
      (fun t => mv (fun k j => A l k j + t * VA l k j) (x t))
      (fun j => mv (A l) dx j + mv (VA l) (x 0) j) hA i
    have h := (ih i).add (hB.const_mul c)
    convert h using 1
    · rfl
    · simp only [netVariation, stack, branch, mv_add_input, hx0, zero_mul, add_zero]
      rfl

lemma netX_zero_input (c : ℝ) (A B : ℕ → Mat n) :
    ∀ l, netX c A B (fun _ => 0) l = (fun _ => 0)
  | 0 => rfl
  | l + 1 => by
      rw [netX_succ, netX_zero_input, block_eq]
      ext i
      simp [branch, mv]

/-- Backpropagating the first variation gives the sum of all layer contributions. -/
lemma netVariation_readout (c : ℝ) (L : ℕ) (A B VA VB : ℕ → Mat n) (u v : Vec n) :
    dot v (netVariation c A B VA VB u L) =
      ∑ l ∈ range L, c * dot (downstream c L A B v l)
        (fun i => mv (B l) (mv (VA l) (netX c A B u l)) i +
          mv (VB l) (mv (A l) (netX c A B u l)) i) := by
  have h := stack_readout_difference c L A B
    (fun l z => fun i => branch (A l) (B l) z i +
      mv (B l) (mv (VA l) (netX c A B u l)) i + mv (VB l) (mv (A l) (netX c A B u l)) i)
    (fun _ => 0) v
  rw [netX_zero_input] at h
  have hzero : dot v (fun _ => 0) = 0 := by simp [dot]
  rw [hzero, zero_sub] at h
  have hterm : ∀ l, c * dot (downstream c L A B v l)
      (fun i => branch (A l) (B l) (netVariation c A B VA VB u l) i -
        (branch (A l) (B l) (netVariation c A B VA VB u l) i +
          mv (B l) (mv (VA l) (netX c A B u l)) i + mv (VB l) (mv (A l) (netX c A B u l)) i)) =
      -(c * dot (downstream c L A B v l)
        (fun i => mv (B l) (mv (VA l) (netX c A B u l)) i +
          mv (VB l) (mv (A l) (netX c A B u l)) i)) := by
    intro l
    have he : (fun i => branch (A l) (B l) (netVariation c A B VA VB u l) i -
        (branch (A l) (B l) (netVariation c A B VA VB u l) i +
          mv (B l) (mv (VA l) (netX c A B u l)) i + mv (VB l) (mv (A l) (netX c A B u l)) i)) =
        fun i => (-1 : ℝ) * (mv (B l) (mv (VA l) (netX c A B u l)) i +
          mv (VB l) (mv (A l) (netX c A B u l)) i) := by
      ext i
      ring
    rw [he, dot_smul_right]
    ring
  change -dot v (netVariation c A B VA VB u L) =
    ∑ l ∈ range L, c * dot (downstream c L A B v l)
      (fun i => branch (A l) (B l) (netVariation c A B VA VB u l) i -
        (branch (A l) (B l) (netVariation c A B VA VB u l) i +
          mv (B l) (mv (VA l) (netX c A B u l)) i + mv (VB l) (mv (A l) (netX c A B u l)) i)) at h
  simp_rw [hterm] at h
  rw [sum_neg_distrib] at h
  exact neg_injective h

/-- The full directional derivative moves every matrix, and sums their genuine local derivatives. -/
theorem netOut_matrixLine_hasDerivAt (c : ℝ) (L : ℕ) (A B VA VB : ℕ → Mat n) (u v : Vec n) :
    HasDerivAt (fun t => netOut c L (matrixLine A VA t) (matrixLine B VB t) u v)
      (∑ l ∈ range L, c * dot (downstream c L A B v l)
        (fun i => mv (B l) (mv (VA l) (netX c A B u l)) i +
          mv (VB l) (mv (A l) (netX c A B u l)) i)) 0 := by
  have h := (HasDerivAt.fun_sum (u := (univ : Finset (Fin n)))
    fun i _ => (netX_matrixLine_hasDerivAt c A B VA VB u L i).const_mul (v i)).div_const (n : ℝ)
  change HasDerivAt _ (dot v (netVariation c A B VA VB u L)) 0 at h
  rwa [netVariation_readout] at h

/-- The sum of within-block linear changes is the true network Taylor term for simultaneous SGD. -/
theorem netOut_sgdDirection_hasDerivAt (c a χ : ℝ) (L : ℕ)
    (A B : ℕ → Mat n) (u v : Vec n) :
    HasDerivAt (fun t => netOut c L
      (matrixLine A (fun l => deltaA a χ (B l) (netX c A B u l) (downstream c L A B v l)) t)
      (matrixLine B (fun l => deltaB a χ (A l) (netX c A B u l) (downstream c L A B v l)) t) u v)
      (∑ l ∈ range L, c * localSlope a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l)) 0 := by
  have h := netOut_matrixLine_hasDerivAt c L A B
    (fun l => deltaA a χ (B l) (netX c A B u l) (downstream c L A B v l))
    (fun l => deltaB a χ (A l) (netX c A B u l) (downstream c L A B v l)) u v
  apply h.congr_deriv
  apply sum_congr rfl
  intro l hl
  congr 1
  unfold localSlope
  congr 1
  funext i
  unfold tangentBranch
  ring

/-- The same simultaneous Taylor derivative, with the update defined by actual coordinate derivatives. -/
theorem netOut_actualSGDDirection_hasDerivAt (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ)
    (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) :
    HasDerivAt (fun t => netOut c L
      (matrixLine A (fun l i j => -(η * coordinateGradA c L ℓ A B u v l i j)) t)
      (matrixLine B (fun l i j => -(η * coordinateGradB c L ℓ A B u v l i j)) t) u v)
      (∑ l ∈ range L, c * localSlope (η * c) (deriv ℓ (netOut c L A B u v))
        (A l) (B l) (netX c A B u l) (downstream c L A B v l)) 0 := by
  let χ := deriv ℓ (netOut c L A B u v)
  have hp : (fun t => netOut c L
      (matrixLine A (fun l i j => -(η * coordinateGradA c L ℓ A B u v l i j)) t)
      (matrixLine B (fun l i j => -(η * coordinateGradB c L ℓ A B u v l i j)) t) u v) =
      fun t => netOut c L
        (matrixLine A (fun l => deltaA (η * c) χ (B l) (netX c A B u l) (downstream c L A B v l)) t)
        (matrixLine B (fun l => deltaB (η * c) χ (A l) (netX c A B u l) (downstream c L A B v l)) t) u v := by
    funext t
    unfold netOut
    congr 1
    apply netX_congr c _ _ _ _ u L
    intro l hl
    constructor <;> ext i j
    · simp only [matrixLine, coordinateGradA_eq c L ℓ A B u v hℓ hl, deltaA_eq_grad, χ]
    · simp only [matrixLine, coordinateGradB_eq c L ℓ A B u v hℓ hl, deltaB_eq_grad, χ]
  rw [hp]
  exact netOut_sgdDirection_hasDerivAt c (η * c) χ L A B u v

#print axioms netX_matrixLine_hasDerivAt
#print axioms netOut_matrixLine_hasDerivAt
#print axioms netOut_sgdDirection_hasDerivAt
#print axioms netOut_actualSGDDirection_hasDerivAt

end TensorEngine.BlockDepthTwo
