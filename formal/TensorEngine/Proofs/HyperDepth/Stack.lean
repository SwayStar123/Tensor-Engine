

import TensorEngine.OpsReal.HyperResidual
import TensorEngine.Proofs.HyperDepth.Consensus
import Mathlib.Analysis.Matrix.Normed

/-!
# Disagreement and feedback bounds for an abstract doubly stochastic stack

`X_{l+1} = Ops.hyperUpdate σ X_l M_l c_l b_l` with *assumed* exactly doubly stochastic mixings that contract
zero-sum vectors; the executed `Ops.sinkhorn` with `eps > 0` is never exactly doubly stochastic
(`sinkhorn_column_sum_le`), so these are abstract-mixer lemmas, not statements about the shipped mixer.
-/



namespace TensorEngine.HyperDepth

open Finset

variable {n d : ℕ}

/-- The streams' deviation from their mean over streams. -/
noncomputable def dev (X : Fin n → Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun k r => X k r - (n : ℝ)⁻¹ * ∑ j, X j r

/-- Frobenius norm of a stream array. -/
noncomputable def frob (Y : Fin n → Fin d → ℝ) : ℝ :=
  Real.sqrt (∑ k, ∑ r, Y k r ^ 2)

private lemma frob_add_le (Y Z : Fin n → Fin d → ℝ) :
    frob (Y + Z) ≤ frob Y + frob Z := by
  let N : Matrix (Fin n) (Fin d) ℝ → ℝ := fun T =>
    @Norm.norm _ Matrix.frobeniusSeminormedAddCommGroup.toNorm T
  unfold frob
  simp_rw [Real.sqrt_eq_rpow]
  have habs (T : Fin n → Fin d → ℝ) :
      ∑ k, ∑ r, T k r ^ 2 = ∑ k, ∑ r, |T k r| ^ 2 := by simp
  rw [habs (Y + Z), habs Y, habs Z]
  have hnorm (T : Fin n → Fin d → ℝ) :
      (∑ k, ∑ r, |T k r| ^ 2) ^ (1 / 2 : ℝ) = N T := by
    simpa only [N, Real.norm_eq_abs, Real.rpow_two] using (Matrix.frobenius_norm_def T).symm
  calc
    _ = N (Y + Z) := hnorm (Y + Z)
    _ ≤ N Y + N Z := @norm_add_le _ Matrix.frobeniusSeminormedAddCommGroup.toSeminormedAddGroup Y Z
    _ = _ := congrArg₂ (.+.) (hnorm Y).symm (hnorm Z).symm

private lemma sum_dev (X : Fin n → Fin d → ℝ) (r : Fin d) : ∑ k, dev X k r = 0 := by
  unfold dev
  rw [sum_sub_distrib]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  by_cases hn : n = 0
  · subst n
    simp
  · have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    field_simp
    ring

/-- One executed block: doubly stochastic mixing that contracts zero-sum vectors by `ρ` and a write of
Frobenius size at most `w` move the disagreement by at most `ρ · frob (dev X) + w`. -/
theorem dev_step_le (σ ρ w : ℝ) (X : Fin n → Fin d → ℝ) (M : Fin n → Fin n → ℝ) (c : Fin n → ℝ)
    (b : Fin d → ℝ) (hρ : 0 ≤ ρ) (hrow : ∀ j, ∑ k, M j k = 1) (hcol : ∀ k, ∑ j, M j k = 1)
    (hcontr : ∀ v : Fin n → ℝ, ∑ j, v j = 0 →
      ∑ k, (∑ j, M j k * v j) ^ 2 ≤ ρ ^ 2 * ∑ j, v j ^ 2)
    (hw : |σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2) ≤ w) :
    frob (dev (Ops.hyperUpdate σ X M c b)) ≤ ρ * frob (dev X) + w := by
  let A : Fin n → Fin d → ℝ := fun k r => ∑ j, M j k * dev X j r
  let B : Fin n → Fin d → ℝ :=
    fun k r => σ * ((c k - (n : ℝ)⁻¹ * ∑ j, c j) * b r)
  have hdev : dev (Ops.hyperUpdate σ X M c b) = A + B := by
    funext k r
    have hmixmean : ∑ k, ∑ j, M j k * X j r = ∑ j, X j r := by
      rw [sum_comm]
      apply sum_congr rfl
      intro j _
      calc
        ∑ x, M j x * X j r = (∑ x, M j x) * X j r := by rw [Finset.sum_mul]
        _ = X j r := by rw [hrow, one_mul]
    have hwritemean : ∑ x, σ * (c x * b r) = σ * ((∑ x, c x) * b r) := by
      rw [← Finset.mul_sum]
      congr 1
      rw [Finset.sum_mul]
    simp only [dev, Ops.hyperUpdate_apply, Pi.add_apply, A, B]
    rw [sum_add_distrib, hmixmean]
    rw [hwritemean]
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib]
    have hmconst : ∑ x, M x k * ((n : ℝ)⁻¹ * ∑ j, X j r) =
        (n : ℝ)⁻¹ * ∑ j, X j r := by
      calc
        _ = (∑ x, M x k) * ((n : ℝ)⁻¹ * ∑ j, X j r) := by rw [Finset.sum_mul]
        _ = _ := by rw [hcol, one_mul]
    rw [hmconst]
    ring
  have hA_sq : ∑ k, ∑ r, A k r ^ 2 ≤ ρ ^ 2 * ∑ k, ∑ r, dev X k r ^ 2 := by
    rw [sum_comm]
    calc
      _ ≤ ∑ r, ρ ^ 2 * ∑ k, dev X k r ^ 2 := by
        apply sum_le_sum
        intro r _
        exact hcontr (fun k => dev X k r) (sum_dev X r)
      _ = _ := by
        rw [← Finset.mul_sum, sum_comm]
  have hA : frob A ≤ ρ * frob (dev X) := by
    apply (Real.sqrt_le_iff).2
    constructor
    · exact mul_nonneg hρ (Real.sqrt_nonneg _)
    rw [mul_pow]
    rw [frob, Real.sq_sqrt (sum_nonneg fun k _ => sum_nonneg fun r _ => sq_nonneg (dev X k r))]
    exact hA_sq
  have hB_sq : ∑ k, ∑ r, B k r ^ 2 ≤
      (|σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2)) ^ 2 := by
    simp_rw [B, mul_pow]
    simp_rw [← Finset.mul_sum]
    rw [← Finset.sum_mul]
    rw [Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
    rw [Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
    rw [sq_abs]
    exact le_of_eq (by ring)
  have hB : frob B ≤
      |σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2) := by
    apply (Real.sqrt_le_iff).2
    constructor
    · positivity
    exact hB_sq
  rw [hdev]
  calc
    frob (A + B) ≤ frob A + frob B := frob_add_le A B
    _ ≤ ρ * frob (dev X) +
        |σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2) :=
      add_le_add hA hB
    _ ≤ ρ * frob (dev X) + w := add_le_add_right hw _

/-- The executed update hypotheses imply the scalar disagreement recurrence. -/
lemma stack_recurrence (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 : ℝ)
    (hgβ : g * hβ ≤ 1)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) :
    ∀ l, frob (dev (X (l + 1))) ≤ (1 - g * hβ) * frob (dev (X l)) + W0 * hγ := by
  intro l
  rw [hX]
  have hs := dev_step_le σ (1 - g * hβ) (hγ * W0) (X l) (M l) (c l) (b l)
    (sub_nonneg.mpr hgβ) (hrow l) (hcol l) (hcontr l) (hw l)
  rw [mul_comm hγ W0] at hs
  exact hs

/-- Contraction and bounded writes control pointwise and accumulated disagreement. -/
theorem stack_disagreement (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) :
    (∀ l ≤ L, frob (dev (X l)) ≤ (1 - g * hβ) ^ l * frob (dev (X 0)) + (W0 / g) * (hγ / hβ)) ∧
      hβ * ∑ l ∈ range L, frob (dev (X l)) ≤ (frob (dev (X 0)) + W0 * L * hγ) / g := by
  let y : ℕ → ℝ := fun l => frob (dev (X l))
  have hq : 0 ≤ 1 - g * hβ := sub_nonneg.mpr hgβ
  have hy0 : ∀ l, 0 ≤ y l := fun l => Real.sqrt_nonneg _
  have hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + W0 * hγ :=
    fun l _ => stack_recurrence X M c b σ g hβ hγ W0 hgβ hX hrow hcol hcontr hw l
  constructor
  · exact consensus_fast_mixing y (y 0) W0 g hβ hγ hg hβpos hW0 hγ0 hq hrec le_rfl
  · exact consensus_integrated y (y 0) W0 g hβ hγ hg (hy0 L) le_rfl hrec

/-- A zero-column-sum mixer derivative acts only through stream disagreement. -/
theorem feedback_le (X : Fin n → Fin d → ℝ) (Dm : Fin n → Fin n → ℝ) (δ : ℝ)
    (hzero : ∀ k, ∑ j, Dm j k = 0)
    (hop : ∀ v : Fin n → ℝ, ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm j k * v j) ^ 2 ≤ δ ^ 2 * ∑ j, v j ^ 2) (hδ : 0 ≤ δ) :
    frob (fun k r => ∑ j, Dm j k * X j r) ≤ δ * frob (dev X) := by
  have heq : (fun k r => ∑ j, Dm j k * X j r) =
      (fun k r => ∑ j, Dm j k * dev X j r) := by
    funext k r
    unfold dev
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib]
    have hm : ∑ j, Dm j k * ((n : ℝ)⁻¹ * ∑ i, X i r) = 0 := by
      calc
        _ = (∑ j, Dm j k) * ((n : ℝ)⁻¹ * ∑ i, X i r) := by rw [Finset.sum_mul]
        _ = 0 := by rw [hzero, zero_mul]
    rw [hm, sub_zero]
  rw [heq]
  have hs : ∑ k, ∑ r, (∑ j, Dm j k * dev X j r) ^ 2 ≤
      δ ^ 2 * ∑ k, ∑ r, dev X k r ^ 2 := by
    rw [sum_comm]
    calc
      _ ≤ ∑ r, δ ^ 2 * ∑ k, dev X k r ^ 2 := by
        apply sum_le_sum
        intro r _
        exact hop (fun k => dev X k r) (sum_dev X r)
      _ = _ := by rw [← Finset.mul_sum, sum_comm]
  apply (Real.sqrt_le_iff).2
  constructor
  · exact mul_nonneg hδ (Real.sqrt_nonneg _)
  rw [mul_pow, frob, Real.sq_sqrt
    (sum_nonneg fun k _ => sum_nonneg fun r _ => sq_nonneg (dev X k r))]
  exact hs

/-- Derivative feedback accumulated over the stack is controlled by accumulated disagreement. -/
theorem stack_feedback (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M Dm : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 DM α : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hDM : 0 ≤ DM * α)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2) :
    ∑ l ∈ range L, frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (frob (dev (X 0)) + W0 * L * hγ) := by
  let y : ℕ → ℝ := fun l => frob (dev (X l))
  let t : ℕ → ℝ := fun l => frob (fun k r => ∑ j, Dm l j k * X l j r)
  have hq : 0 ≤ 1 - g * hβ := sub_nonneg.mpr hgβ
  have hy0 : ∀ l, 0 ≤ y l := fun l => Real.sqrt_nonneg _
  have hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + W0 * hγ :=
    fun l _ => stack_recurrence X M c b σ g hβ hγ W0 hgβ hX hrow hcol hcontr hw l
  have ht : ∀ l < L, t l ≤ DM * α * hβ * y l := by
    intro l _
    exact feedback_le (X l) (Dm l) (DM * α * hβ) (hzero l) (hop l)
      (mul_nonneg hDM hβpos.le)
  exact consensus_feedback y t (y 0) W0 g hβ hγ DM α hg (hy0 L) le_rfl hrec hDM ht


/-- At step size `1/L`, accumulated disagreement and feedback have the claimed depth scaling. -/
theorem stack_depth_bounds (L : ℕ) (hL : 1 ≤ L) (X : ℕ → Fin n → Fin d → ℝ)
    (M Dm : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (σ g W0 DM α β γ : ℝ) (hg : 0 < g) (hgβ : g * (1 / (L : ℝ)) ^ β ≤ 1) (hW0 : 0 ≤ W0)
    (hDM : 0 ≤ DM * α)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤
        (1 - g * (1 / (L : ℝ)) ^ β) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ (1 / (L : ℝ)) ^ γ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤
        (DM * α * (1 / (L : ℝ)) ^ β) ^ 2 * ∑ j, v j ^ 2) :
    ((1 / (L : ℝ)) ^ β) * ∑ l ∈ range L, frob (dev (X l)) ≤
        (frob (dev (X 0)) + W0 * (L : ℝ) ^ (1 - γ)) / g ∧
      ∑ l ∈ range L, frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
        (DM * α / g) * (frob (dev (X 0)) + W0 * (L : ℝ) ^ (1 - γ)) := by
  have hLp : (0 : ℝ) < L := by exact_mod_cast hL
  have hh : 0 < 1 / (L : ℝ) := by positivity
  have hscaleW : W0 * (L : ℝ) * (1 / (L : ℝ)) ^ γ = W0 * (L : ℝ) ^ (1 - γ) := by
    rw [mul_assoc, one_div, Real.inv_rpow hLp.le, ← Real.rpow_neg hLp.le]
    rw [Real.rpow_sub hLp, Real.rpow_one, Real.rpow_neg hLp.le, div_eq_mul_inv]
  have hd := (stack_disagreement L X M c b σ g ((1 / (L : ℝ)) ^ β) ((1 / (L : ℝ)) ^ γ) W0 hg
    (Real.rpow_pos_of_pos hh β) hgβ hW0 (Real.rpow_pos_of_pos hh γ).le hX hrow hcol hcontr hw).2
  have hf := stack_feedback L X M Dm c b σ g ((1 / (L : ℝ)) ^ β) ((1 / (L : ℝ)) ^ γ) W0 DM α hg
    (Real.rpow_pos_of_pos hh β) hgβ hDM hX hrow hcol hcontr hw hzero hop
  rw [hscaleW] at hd hf
  exact ⟨hd, hf⟩

/-- Lazy uniform mixing `(1 - h) I + (h/2) J` of two streams. -/
private noncomputable def lazyMix (h : ℝ) : Fin 2 → Fin 2 → ℝ := fun i j => (1 - h) * (if i = j then 1 else 0) + h / 2

/-- The zero-column-sum mixer derivative `h [[1, -1], [-1, 1]]`. -/
private def swapDeriv (h : ℝ) : Fin 2 → Fin 2 → ℝ := fun i j => h * (if i = j then 1 else -1)

/-- Two streams with an alternating (centred, nonzero) write, depth-scaled mixing `h = L^-β`, write factor
`L^-γ` and derivative `swapDeriv h` realize the hypotheses of `stack_disagreement`, `stack_feedback` and
`stack_depth_bounds`, and the bounded feedback is positive. -/
theorem depth_scaled_stack_witness (L : ℕ) (hL : 1 ≤ L) (β γ : ℝ) (hβ : 0 ≤ β)
    (X : ℕ → Fin 2 → Fin 1 → ℝ) (hX0 : X 0 = fun i _ => if i = 0 then 1 else 0)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate ((1 / (L : ℝ)) ^ γ) (X l) (lazyMix ((1 / (L : ℝ)) ^ β))
      (fun k => if k = 0 then 1 else -1) (fun _ => 1)) :
    (∀ l ≤ L, frob (dev (X l)) ≤ (1 - 1 * (1 / (L : ℝ)) ^ β) ^ l * frob (dev (X 0)) +
        (Real.sqrt 2 / 1) * ((1 / (L : ℝ)) ^ γ / (1 / (L : ℝ)) ^ β)) ∧
      ∑ l ∈ range L, frob (fun k r => ∑ j, swapDeriv ((1 / (L : ℝ)) ^ β) j k * X l j r) ≤
        (2 * 1 / 1) * (frob (dev (X 0)) + Real.sqrt 2 * L * (1 / (L : ℝ)) ^ γ) ∧
      ((1 / (L : ℝ)) ^ β * ∑ l ∈ range L, frob (dev (X l)) ≤
          (frob (dev (X 0)) + Real.sqrt 2 * (L : ℝ) ^ (1 - γ)) / 1 ∧
        ∑ l ∈ range L, frob (fun k r => ∑ j, swapDeriv ((1 / (L : ℝ)) ^ β) j k * X l j r) ≤
          (2 * 1 / 1) * (frob (dev (X 0)) + Real.sqrt 2 * (L : ℝ) ^ (1 - γ))) ∧
      0 < ∑ l ∈ range L, frob (fun k r => ∑ j, swapDeriv ((1 / (L : ℝ)) ^ β) j k * X l j r) := by
  have hLp : (0 : ℝ) < L := by exact_mod_cast hL
  have hi : 0 < 1 / (L : ℝ) := by positivity
  set h := (1 / (L : ℝ)) ^ β with hdef
  set w := (1 / (L : ℝ)) ^ γ with wdef
  have hpos : 0 < h := Real.rpow_pos_of_pos hi β
  have hwpos : 0 < w := Real.rpow_pos_of_pos hi γ
  have hle : 1 * h ≤ 1 := by
    rw [one_mul]
    exact Real.rpow_le_one hi.le (by rw [div_le_one hLp]; exact_mod_cast hL) hβ
  have hrow : ∀ (_ : ℕ) (j : Fin 2), ∑ k, lazyMix h j k = 1 := by
    intro _ j
    fin_cases j <;> simp [lazyMix, Fin.sum_univ_two] <;> ring
  have hcol : ∀ (_ : ℕ) (k : Fin 2), ∑ j, lazyMix h j k = 1 := by
    intro _ k
    fin_cases k <;> simp [lazyMix, Fin.sum_univ_two] <;> ring
  have hcontr : ∀ (_ : ℕ) (v : Fin 2 → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, lazyMix h j k * v j) ^ 2 ≤ (1 - 1 * h) ^ 2 * ∑ j, v j ^ 2 := by
    intro _ v hv
    have hv1 : v 1 = -v 0 := by simp only [Fin.sum_univ_two] at hv; linarith
    simp only [Fin.sum_univ_two, lazyMix, hv1]
    norm_num
    exact le_of_eq (by ring)
  have hw : ∀ (_ : ℕ), |w| * Real.sqrt (∑ k : Fin 2, ((if k = 0 then (1 : ℝ) else -1) -
      ((2 : ℕ) : ℝ)⁻¹ * ∑ j : Fin 2, if j = 0 then (1 : ℝ) else -1) ^ 2) *
      Real.sqrt (∑ _r : Fin 1, (1 : ℝ) ^ 2) ≤ w * Real.sqrt 2 := by
    intro _
    simp only [Fin.sum_univ_two, Fin.sum_univ_one, abs_of_pos hwpos]
    norm_num
  have hzero : ∀ (_ : ℕ) (k : Fin 2), ∑ j, swapDeriv h j k = 0 := by
    intro _ k
    fin_cases k <;> simp [swapDeriv, Fin.sum_univ_two]
  have hop : ∀ (_ : ℕ) (v : Fin 2 → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, swapDeriv h j k * v j) ^ 2 ≤ (2 * 1 * h) ^ 2 * ∑ j, v j ^ 2 := by
    intro _ v hv
    have hv1 : v 1 = -v 0 := by simp only [Fin.sum_univ_two] at hv; linarith
    simp only [Fin.sum_univ_two, swapDeriv, hv1]
    norm_num
    exact le_of_eq (by ring)
  have hDM : (0 : ℝ) ≤ 2 * 1 := by norm_num
  have hW0 : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg 2
  have hfb : 0 < frob (fun k r => ∑ j, swapDeriv h j k * X 0 j r) := by
    rw [hX0]
    apply Real.sqrt_pos.2
    simp [swapDeriv]
    positivity
  refine ⟨(stack_disagreement L X (fun _ => lazyMix h) _ _ _ 1 h w (Real.sqrt 2) one_pos hpos hle hW0
      hwpos.le hX hrow hcol hcontr hw).1,
    stack_feedback L X (fun _ => lazyMix h) (fun _ => swapDeriv h) _ _ _ 1 h w (Real.sqrt 2) 2 1 one_pos
      hpos hle hDM hX hrow hcol hcontr hw hzero hop,
    stack_depth_bounds L hL X (fun _ => lazyMix h) (fun _ => swapDeriv h) _ _ _ 1 (Real.sqrt 2) 2 1 β γ
      one_pos hle hW0 hDM hX hrow hcol hcontr hw hzero hop,
    lt_of_lt_of_le hfb (single_le_sum (f := fun l => frob (fun k r => ∑ j, swapDeriv h j k * X l j r))
      (fun l _ => Real.sqrt_nonneg _) (mem_range.2 hL))⟩

end TensorEngine.HyperDepth
