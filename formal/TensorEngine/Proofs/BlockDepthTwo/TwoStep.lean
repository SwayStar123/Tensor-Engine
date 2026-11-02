/- Two simultaneous SGD steps with recomputed signals and their within-block remainder. -/
import TensorEngine.Proofs.BlockDepthTwo.Laziness

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

/-- The first matrix after the simultaneous local rank-one update. -/
def updatedA (a χ : ℝ) (A B : Mat n) (x d : Vec n) : Mat n :=
  fun i j => A i j + deltaA a χ B x d i j

/-- The second matrix after the simultaneous local rank-one update. -/
def updatedB (a χ : ℝ) (A B : Mat n) (x d : Vec n) : Mat n :=
  fun i j => B i j + deltaB a χ A x d i j

/-- One complete parameter update, defined by the executed loss's coordinate derivatives. -/
def sgdMatricesA (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n) : ℕ → Mat n :=
  fun l i j => A l i j - η * coordinateGradA c L ℓ A B u v l i j

def sgdMatricesB (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n) : ℕ → Mat n :=
  fun l i j => B l i j - η * coordinateGradB c L ℓ A B u v l i j

/-- Two genuine simultaneous SGD steps; the second gradient uses the first updated network. -/
def secondSGD (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n) : Vec n :=
  actualSGD c η L ℓ (sgdMatricesA c η L ℓ A B u v) (sgdMatricesB c η L ℓ A B u v) u v

/-- The blockwise linearization of the second step at the first updated network. -/
def secondTangent (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n) : Vec n :=
  let A₁ := sgdMatricesA c η L ℓ A B u v
  let B₁ := sgdMatricesB c η L ℓ A B u v
  tangent c (η * c) (deriv ℓ (netOut c L A₁ B₁ u v)) L A₁ B₁ u v L

lemma sgdMatricesA_eq_updated (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) {l : ℕ} (hl : l < L) :
    sgdMatricesA c η L ℓ A B u v l =
      updatedA (η * c) (deriv ℓ (netOut c L A B u v)) (A l) (B l)
        (netX c A B u l) (downstream c L A B v l) := by
  funext i j
  simp only [sgdMatricesA, updatedA, deltaA_eq_grad, sub_eq_add_neg,
    coordinateGradA_eq c L ℓ A B u v hℓ hl]

lemma sgdMatricesB_eq_updated (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) {l : ℕ} (hl : l < L) :
    sgdMatricesB c η L ℓ A B u v l =
      updatedB (η * c) (deriv ℓ (netOut c L A B u v)) (A l) (B l)
        (netX c A B u l) (downstream c L A B v l) := by
  funext i j
  simp only [sgdMatricesB, updatedB, deltaB_eq_grad, sub_eq_add_neg,
    coordinateGradB_eq c L ℓ A B u v hℓ hl]

/-- The first actual parameter update has an operator bound from the initial signals. -/
lemma opNorm_sgdMatricesA {c η R D : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hD : 0 ≤ D)
    (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) {l : ℕ} (hl : l < L)
    (hA : Stab.OpNormLe (A l) R) (hB : Stab.OpNormLe (B l) R)
    (hx : nrm (netX c A B u l) ≤ D) (hd : nrm (downstream c L A B v l) ≤ D) :
    Stab.OpNormLe (sgdMatricesA c η L ℓ A B u v l)
      (R + |η * c * deriv ℓ (netOut c L A B u v)| * R * D ^ 2) := by
  rw [sgdMatricesA_eq_updated c η L ℓ A B u v hℓ hl]
  exact DepthRay.opNormLe_add hn hA (opNorm_deltaA hn hR hD hB hx hd) hR (by positivity)

lemma opNorm_sgdMatricesB {c η R D : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hD : 0 ≤ D)
    (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) {l : ℕ} (hl : l < L)
    (hA : Stab.OpNormLe (A l) R) (hB : Stab.OpNormLe (B l) R)
    (hx : nrm (netX c A B u l) ≤ D) (hd : nrm (downstream c L A B v l) ≤ D) :
    Stab.OpNormLe (sgdMatricesB c η L ℓ A B u v l)
      (R + |η * c * deriv ℓ (netOut c L A B u v)| * R * D ^ 2) := by
  rw [sgdMatricesB_eq_updated c η L ℓ A B u v hℓ hl]
  exact DepthRay.opNormLe_add hn hB (opNorm_deltaB hn hR hD hA hx hd) hR (by positivity)

lemma firstSGD_eq_netX (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n) :
    actualSGD c η L ℓ A B u v =
      netX c (sgdMatricesA c η L ℓ A B u v) (sgdMatricesB c η L ℓ A B u v) u L := rfl

/-- This equality applies the backpropagation theorem again at the actual first updated matrices. -/
theorem secondSGD_eq_trained (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L (sgdMatricesA c η L ℓ A B u v)
      (sgdMatricesB c η L ℓ A B u v) u v)) :
    let A₁ := sgdMatricesA c η L ℓ A B u v
    let B₁ := sgdMatricesB c η L ℓ A B u v
    secondSGD c η L ℓ A B u v =
      trained c (η * c) (deriv ℓ (netOut c L A₁ B₁ u v)) L A₁ B₁ u v L :=
  actualSGD_eq_trained c η L ℓ _ _ u v hℓ

lemma dot_comm (x y : Vec n) : dot x y = dot y x := by
  unfold dot
  congr 1
  exact sum_congr rfl fun i _ => mul_comm _ _

lemma dot_add_left (x y z : Vec n) :
    dot (fun i => x i + y i) z = dot x z + dot y z := by
  simp [dot, add_mul, sum_add_distrib, add_div]

lemma corr_eq_readout (A B : Mat n) (x d : Vec n) : corr A B x d = dot d (branch A B x) := by
  rw [branch, dot_mv_adjoint, dot_comm]
  rfl

/-- The self-induced correlation of both updated matrices, evaluated at the old signals. -/
theorem corr_updated_frozen (a χ : ℝ) (A B : Mat n) (x d : Vec n) :
    corr (updatedA a χ A B x d) (updatedB a χ A B x d) x d =
      (1 + a ^ 2 * χ ^ 2 * Stab.ms x * Stab.ms d) * corr A B x d
        - a * χ * descentMass A B x d := by
  have hs := localSlope_eq a χ A B x d
  have hr := localRemainder_eq a χ A B x d
  unfold localSlope at hs
  unfold localRemainder at hr
  rw [← dot_sub_right] at hs hr
  rw [corr_eq_readout]
  change dot d (trainedBranch a χ A B x d x) = _
  rw [corr_eq_readout] at hr ⊢
  linarith

/-- Bilinearity isolates the actual changed prefix and adjoint, including their cross term. -/
lemma corr_changed_signals (A B : Mat n) (x d dx dd : Vec n) :
    corr A B (fun i => x i + dx i) (fun i => d i + dd i) =
      corr A B x d + corr A B dx d + corr A B x dd + corr A B dx dd := by
  simp only [corr, mv_add_input, dot_add_left, dot_add_right]
  ring

/-- The learned pairing has three additional terms once the whole first step is executed. -/
theorem corr_updated_actual (a χ : ℝ) (A B : Mat n) (x d x₁ d₁ : Vec n) :
    let A₁ := updatedA a χ A B x d
    let B₁ := updatedB a χ A B x d
    corr A₁ B₁ x₁ d₁ =
      (1 + a ^ 2 * χ ^ 2 * Stab.ms x * Stab.ms d) * corr A B x d
        - a * χ * descentMass A B x d
        + corr A₁ B₁ (fun i => x₁ i - x i) d
        + corr A₁ B₁ x (fun i => d₁ i - d i)
        + corr A₁ B₁ (fun i => x₁ i - x i) (fun i => d₁ i - d i) := by
  dsimp only
  have h := corr_changed_signals (updatedA a χ A B x d) (updatedB a χ A B x d)
    x d (fun i => x₁ i - x i) (fun i => d₁ i - d i)
  simp only [add_sub_cancel] at h
  rw [corr_updated_frozen] at h
  exact h

/-- The pairing used by step two, with both prefix and adjoint recomputed after step one. -/
def learnedCorr (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n) (l : ℕ) : ℝ :=
  let A₁ := sgdMatricesA c η L ℓ A B u v
  let B₁ := sgdMatricesB c η L ℓ A B u v
  corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)

/-- No frozen-signal approximation occurs in this identity for the executed learned pairing. -/
theorem learnedCorr_decomp (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L A B u v)) {l : ℕ} (hl : l < L) :
    let A₁ := sgdMatricesA c η L ℓ A B u v
    let B₁ := sgdMatricesB c η L ℓ A B u v
    let χ := deriv ℓ (netOut c L A B u v)
    let x := netX c A B u l
    let d := downstream c L A B v l
    let dx := fun i => netX c A₁ B₁ u l i - x i
    let dd := fun i => downstream c L A₁ B₁ v l i - d i
    learnedCorr c η L ℓ A B u v l =
      (1 + (η * c) ^ 2 * χ ^ 2 * Stab.ms x * Stab.ms d) * corr (A l) (B l) x d
        - (η * c) * χ * descentMass (A l) (B l) x d
        + corr (A₁ l) (B₁ l) dx d + corr (A₁ l) (B₁ l) x dd + corr (A₁ l) (B₁ l) dx dd := by
  dsimp only [learnedCorr]
  rw [sgdMatricesA_eq_updated c η L ℓ A B u v hℓ hl,
    sgdMatricesB_eq_updated c η L ℓ A B u v hℓ hl]
  exact corr_updated_actual _ _ _ _ _ _ _ _

lemma abs_corr_le {R : ℝ} (hR : 0 ≤ R) {A B : Mat n}
    (hA : Stab.OpNormLe A R) (hB : Stab.OpNormLe B R) (x d : Vec n) :
    |corr A B x d| ≤ R ^ 2 * nrm x * nrm d := by
  have h := abs_avg_le (mv A x) (mv (trans B) d)
  change |corr A B x d| ≤ _ at h
  have hAx := DepthRay.nrm_mv_le hA x
  have hBd := DepthRay.nrm_mv_le (Stab.opNormLe_transpose hB) d
  rw [abs_of_nonneg hR] at hAx hBd
  calc |corr A B x d| ≤ nrm (mv A x) * nrm (mv (trans B) d) := h
    _ ≤ (R * nrm x) * (R * nrm d) := mul_le_mul hAx hBd (nrm_nonneg _) (mul_nonneg hR (nrm_nonneg x))
    _ = _ := by ring

/-- The error in freezing the old signals is controlled by their actual changes. -/
theorem corr_changed_signals_bound {R D E : ℝ} (hR : 0 ≤ R) (hD : 0 ≤ D) (hE : 0 ≤ E)
    {A B : Mat n} (hA : Stab.OpNormLe A R) (hB : Stab.OpNormLe B R)
    (x d x₁ d₁ : Vec n) (hx : nrm x ≤ D) (hd : nrm d ≤ D)
    (hdx : nrm (fun i => x₁ i - x i) ≤ E) (hdd : nrm (fun i => d₁ i - d i) ≤ E) :
    |corr A B x₁ d₁ - corr A B x d| ≤ R ^ 2 * (2 * D * E + E ^ 2) := by
  let dx : Vec n := fun i => x₁ i - x i
  let dd : Vec n := fun i => d₁ i - d i
  have he := corr_changed_signals A B x d dx dd
  have he' : corr A B x₁ d₁ - corr A B x d =
      corr A B dx d + corr A B x dd + corr A B dx dd := by
    simp only [dx, dd, add_sub_cancel] at he
    linarith
  rw [he']
  have h1 : |corr A B dx d| ≤ R ^ 2 * E * D := by
    refine (abs_corr_le hR hA hB dx d).trans ?_
    gcongr
    exact nrm_nonneg d
  have h2 : |corr A B x dd| ≤ R ^ 2 * D * E := by
    refine (abs_corr_le hR hA hB x dd).trans ?_
    gcongr
    exact nrm_nonneg dd
  have h3 : |corr A B dx dd| ≤ R ^ 2 * E * E := by
    refine (abs_corr_le hR hA hB dx dd).trans ?_
    gcongr
    exact nrm_nonneg dd
  calc |corr A B dx d + corr A B x dd + corr A B dx dd|
      ≤ (|corr A B dx d| + |corr A B x dd|) + |corr A B dx dd| :=
        (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
    _ ≤ (R ^ 2 * E * D + R ^ 2 * D * E) + R ^ 2 * E * E := by linarith
    _ = _ := by ring

/-- The whole-network second-step error depends on the learned, recomputed pairings. -/
theorem secondSGD_tangent_bound {c η R K : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hK : 0 ≤ K)
    (L : ℕ) (ℓ : ℝ → ℝ) (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L (sgdMatricesA c η L ℓ A B u v)
      (sgdMatricesB c η L ℓ A B u v) u v))
    (hA : ∀ l < L, Stab.OpNormLe (sgdMatricesA c η L ℓ A B u v l) R)
    (hB : ∀ l < L, Stab.OpNormLe (sgdMatricesB c η L ℓ A B u v l) R)
    (hu : nrm u ≤ K) (hv : nrm v ≤ K) :
    let A₁ := sgdMatricesA c η L ℓ A B u v
    let B₁ := sgdMatricesB c η L ℓ A B u v
    let χ₁ := deriv ℓ (netOut c L A₁ B₁ u v)
    let D := Real.exp (|c| * R ^ 2 * L) * K
    nrm (fun i => secondSGD c η L ℓ A B u v i - secondTangent c η L ℓ A B u v i)
      ≤ Real.exp (2 * (|c| * (R + |η * c * χ₁| * R * D ^ 2) ^ 2 * L))
        * nrm u * |c| * ((η * c) ^ 2 * χ₁ ^ 2 * D ^ 2)
        * ∑ l ∈ range L, |corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)| := by
  dsimp only
  rw [secondSGD_eq_trained c η L ℓ A B u v hℓ]
  exact trained_tangent_bound hn hR hK _ _ u v L hA hB hu hv

#print axioms opNorm_sgdMatricesA
#print axioms opNorm_sgdMatricesB
#print axioms corr_updated_frozen
#print axioms corr_updated_actual
#print axioms learnedCorr_decomp
#print axioms corr_changed_signals_bound
#print axioms secondSGD_eq_trained
#print axioms secondSGD_tangent_bound

end TensorEngine.BlockDepthTwo
