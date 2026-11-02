/- Exact propagation of the within-block second-step remainders to the network readout. -/
import TensorEngine.Proofs.BlockDepthTwo.TwoStep

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

/-- Two signals near a common boundary retain a positive normalized overlap. -/
lemma dot_near_boundary_lower {δ : ℝ} (hδ : 0 ≤ δ) (u x y : Vec n)
    (hx : nrm (fun i => x i - u i) ≤ δ) (hy : nrm (fun i => y i - u i) ≤ δ) :
    Stab.ms u - 2 * nrm u * δ - δ ^ 2 ≤ dot x y := by
  let dx : Vec n := fun i => x i - u i
  let dy : Vec n := fun i => y i - u i
  have hn := nrm_nonneg u
  have hdx := nrm_nonneg dx
  have hdy := nrm_nonneg dy
  have hsum : dot x y = dot u u + dot dx u + dot u dy + dot dx dy := by
    have h : dot (fun i => u i + dx i) (fun i => u i + dy i) =
        dot u u + dot dx u + dot u dy + dot dx dy := by
      rw [dot_add_left, dot_add_right, dot_add_right]
      ring
    simpa only [dx, dy, add_sub_cancel] using h
  have h1 : |dot dx u| ≤ δ * nrm u := by
    refine (abs_avg_le dx u).trans ?_
    exact mul_le_mul_of_nonneg_right hx hn
  have h2 : |dot u dy| ≤ nrm u * δ := by
    refine (abs_avg_le u dy).trans ?_
    exact mul_le_mul_of_nonneg_left hy hn
  have h3 : |dot dx dy| ≤ δ ^ 2 := by
    refine (abs_avg_le dx dy).trans ?_
    calc nrm dx * nrm dy ≤ δ * δ := mul_le_mul hx hy hdy hδ
      _ = _ := by ring
  rw [dot_self] at hsum
  have ha := neg_le_abs (dot dx u)
  have hb := neg_le_abs (dot u dy)
  have hc := neg_le_abs (dot dx dy)
  nlinarith

lemma netD_reverse_succ (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (v : Vec n)
    {l : ℕ} (hl : l < L) :
    netD c L A B v (L - l) =
      block c (trans (B l)) (trans (A l)) (downstream c L A B v l) := by
  have hi : L - l = L - (l + 1) + 1 := by omega
  have hj : L - (L - (l + 1) + 1) = l := by omega
  rw [hi, block_eq]
  change (fun i => netD c L A B v (L - (l + 1)) i + c *
    branch (trans (B (L - (L - (l + 1) + 1)))) (trans (A (L - (L - (l + 1) + 1))))
      (netD c L A B v (L - (l + 1))) i) = _
  rw [hj]
  rfl

/-- A readout telescope keeps the full suffix and the comparison prefix in every summand. -/
theorem stack_readout_difference (c : ℝ) (L : ℕ) (A B : ℕ → Mat n)
    (H : ℕ → Vec n → Vec n) (u v : Vec n) :
    dot v (netX c A B u L) - dot v (stack c H u L) =
      ∑ l ∈ range L, c * dot (downstream c L A B v l)
        (fun i => branch (A l) (B l) (stack c H u l) i - H l (stack c H u l) i) := by
  let p : ℕ → ℝ := fun l => dot (netD c L A B v (L - l)) (stack c H u l)
  have hstep : ∀ l < L, p l - p (l + 1) = c * dot (downstream c L A B v l)
      (fun i => branch (A l) (B l) (stack c H u l) i - H l (stack c H u l) i) := by
    intro l hl
    dsimp only [p]
    rw [netD_reverse_succ c L A B v hl, ← dot_block_adjoint, dot_block_expand]
    change dot (downstream c L A B v l) (stack c H u l) +
      c * dot (downstream c L A B v l) (branch (A l) (B l) (stack c H u l)) -
      dot (downstream c L A B v l) (fun i => stack c H u l i + c * H l (stack c H u l) i) = _
    rw [dot_add_right, dot_smul_right, ← dot_sub_right]
    ring
  have hsum : ∀ k, (∑ l ∈ range k, (p l - p (l + 1))) = p 0 - p k := by
    intro k
    induction k with
    | zero => simp
    | succ k ih => rw [sum_range_succ, ih]; ring
  rw [← show p 0 = dot v (netX c A B u L) from by
    simpa [p, stack, netX, netOut] using (netOut_pairing c L A B u v L le_rfl).symm]
  rw [← show p L = dot v (stack c H u L) from by simp [p, netD, stack]]
  rw [← hsum L]
  exact sum_congr rfl fun l hl => hstep l (mem_range.mp hl)

/-- Exact whole-network remainder after simultaneous rank-one updates of every block. -/
theorem stack_trained_tangent_readout (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n)
    (x d : ℕ → Vec n) (u v : Vec n) :
    let A₂ := fun l => updatedA a χ (A l) (B l) (x l) (d l)
    let B₂ := fun l => updatedB a χ (A l) (B l) (x l) (d l)
    let y := stack c (fun l => tangentBranch a χ (A l) (B l) (x l) (d l)) u
    dot v (stack c (fun l => trainedBranch a χ (A l) (B l) (x l) (d l)) u L) - dot v (y L) =
      ∑ l ∈ range L, c * a ^ 2 * χ ^ 2 * corr (A l) (B l) (x l) (d l) * dot (x l) (y l) *
        dot (downstream c L A₂ B₂ v l) (d l) := by
  dsimp only
  have h := stack_readout_difference c L
    (fun l => updatedA a χ (A l) (B l) (x l) (d l))
    (fun l => updatedB a χ (A l) (B l) (x l) (d l))
    (fun l => tangentBranch a χ (A l) (B l) (x l) (d l)) u v
  change dot v (stack c (fun l => trainedBranch a χ (A l) (B l) (x l) (d l)) u L) - _ = _ at h
  rw [h]
  apply sum_congr rfl
  intro l hl
  change c * dot _ (fun i => trainedBranch a χ (A l) (B l) (x l) (d l) _ i -
    tangentBranch a χ (A l) (B l) (x l) (d l) _ i) = _
  rw [trained_sub_tangent, dot_smul_right]
  ring

/-- Negative learned pairings add coherently when both propagated overlaps stay positive. -/
theorem stack_trained_tangent_readout_le (c a χ p q : ℝ) (L : ℕ) (A B : ℕ → Mat n)
    (x d : ℕ → Vec n) (u v : Vec n) (hc : 0 ≤ c) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hcorr : ∀ l < L, corr (A l) (B l) (x l) (d l) ≤ -q)
    (hx : ∀ l < L, p ≤ dot (x l)
      (stack c (fun k => tangentBranch a χ (A k) (B k) (x k) (d k)) u l))
    (hd : ∀ l < L, p ≤ dot (downstream c L
      (fun k => updatedA a χ (A k) (B k) (x k) (d k))
      (fun k => updatedB a χ (A k) (B k) (x k) (d k)) v l) (d l)) :
    dot v (stack c (fun l => trainedBranch a χ (A l) (B l) (x l) (d l)) u L) -
      dot v (stack c (fun l => tangentBranch a χ (A l) (B l) (x l) (d l)) u L)
      ≤ -(L : ℝ) * c * a ^ 2 * χ ^ 2 * q * p ^ 2 := by
  rw [stack_trained_tangent_readout]
  calc ∑ l ∈ range L, c * a ^ 2 * χ ^ 2 * corr (A l) (B l) (x l) (d l) *
      dot (x l) (stack c (fun k => tangentBranch a χ (A k) (B k) (x k) (d k)) u l) *
      dot (downstream c L (fun k => updatedA a χ (A k) (B k) (x k) (d k))
        (fun k => updatedB a χ (A k) (B k) (x k) (d k)) v l) (d l)
      ≤ ∑ _l ∈ range L, -(c * a ^ 2 * χ ^ 2 * q * p ^ 2) := by
        apply sum_le_sum
        intro l hl
        have hl' := mem_range.mp hl
        have hq' : q ≤ -corr (A l) (B l) (x l) (d l) := by linarith [hcorr l hl']
        have hq0 := hq.trans hq'
        have hx' := hx l hl'
        have hd' := hd l hl'
        have hx0 := hp.trans hx'
        have hd0 := hp.trans hd'
        have hprod : c * a ^ 2 * χ ^ 2 * q * p * p ≤
            c * a ^ 2 * χ ^ 2 * (-corr (A l) (B l) (x l) (d l)) *
            dot (x l) (stack c (fun k => tangentBranch a χ (A k) (B k) (x k) (d k)) u l) *
            dot (downstream c L (fun k => updatedA a χ (A k) (B k) (x k) (d k))
              (fun k => updatedB a χ (A k) (B k) (x k) (d k)) v l) (d l) := by
          gcongr
        nlinarith only [hprod]
    _ = _ := by simp only [sum_const, card_range, nsmul_eq_mul]; ring

/-- Specialization of the telescope to step two of the executed coordinate-gradient training. -/
theorem secondSGD_tangent_readout (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ)
    (A B : ℕ → Mat n) (u v : Vec n)
    (hℓ : DifferentiableAt ℝ ℓ (netOut c L (sgdMatricesA c η L ℓ A B u v)
      (sgdMatricesB c η L ℓ A B u v) u v)) :
    let A₁ := sgdMatricesA c η L ℓ A B u v
    let B₁ := sgdMatricesB c η L ℓ A B u v
    let χ₁ := deriv ℓ (netOut c L A₁ B₁ u v)
    let x₁ := netX c A₁ B₁ u
    let d₁ := downstream c L A₁ B₁ v
    let A₂ := fun l => updatedA (η * c) χ₁ (A₁ l) (B₁ l) (x₁ l) (d₁ l)
    let B₂ := fun l => updatedB (η * c) χ₁ (A₁ l) (B₁ l) (x₁ l) (d₁ l)
    let y := tangent c (η * c) χ₁ L A₁ B₁ u v
    dot v (secondSGD c η L ℓ A B u v) - dot v (secondTangent c η L ℓ A B u v) =
      ∑ l ∈ range L, c * (η * c) ^ 2 * χ₁ ^ 2 * learnedCorr c η L ℓ A B u v l *
        dot (x₁ l) (y l) * dot (downstream c L A₂ B₂ v l) (d₁ l) := by
  dsimp only
  rw [secondSGD_eq_trained c η L ℓ A B u v hℓ]
  exact stack_trained_tangent_readout c (η * c) _ L _ _ _ _ u v

#print axioms dot_near_boundary_lower
#print axioms stack_readout_difference
#print axioms stack_trained_tangent_readout
#print axioms stack_trained_tangent_readout_le
#print axioms secondSGD_tangent_readout

end TensorEngine.BlockDepthTwo
