

import TensorEngine.OpsReal.HyperResidual
import TensorEngine.Proofs.HyperDepth.Consensus
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul

/-!
# Disagreement and feedback bounds for an approximately doubly stochastic stack

`X_{l+1} = Ops.hyperUpdate σ X_l M_l c_l b_l` with mixings whose transpose contracts zero-sum vectors and whose
column sums are within a defect of one (no row-sum condition); `sinkhorn_column_defect_le` supplies the defect for
the executed `Ops.sinkhorn`.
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

/-- Centring over streams does not increase the sum of squares about any point `t`. -/
private lemma sum_sq_centred_le (a : Fin n → ℝ) (t : ℝ) :
    ∑ k, (a k - (n : ℝ)⁻¹ * ∑ j, a j) ^ 2 ≤ ∑ k, (a k - t) ^ 2 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  set m := (n : ℝ)⁻¹ * ∑ j, a j with hm
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hsum : ∑ j, a j = n * m := by rw [hm]; field_simp
  have hdiff : ∑ k, (a k - t) ^ 2 - ∑ k, (a k - m) ^ 2 = n * (m - t) ^ 2 := by
    rw [← sum_sub_distrib]
    have hk : ∀ k, (a k - t) ^ 2 - (a k - m) ^ 2 = 2 * (m - t) * a k + (t ^ 2 - m ^ 2) := fun k => by ring
    simp_rw [hk]
    rw [sum_add_distrib, ← mul_sum, hsum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  nlinarith [mul_nonneg hn'.le (sq_nonneg (m - t))]

/-- One executed block: a mixing whose transpose contracts zero-sum vectors by `ρ`, whose column-sum defect times
the stream's sup norm is at most `δ`, and a write of Frobenius size at most `w` move the disagreement by at most
`ρ · frob (dev X) + w + √n √d δ`. No row-sum condition is needed. -/
theorem dev_step_le (σ ρ w δ : ℝ) (X : Fin n → Fin d → ℝ) (M : Fin n → Fin n → ℝ) (c : Fin n → ℝ)
    (b : Fin d → ℝ) (hρ : 0 ≤ ρ) (hδ : 0 ≤ δ) (hcol : ∀ k, |∑ j, M j k - 1| * ‖X‖ ≤ δ)
    (hcontr : ∀ v : Fin n → ℝ, ∑ j, v j = 0 →
      ∑ k, (∑ j, M j k * v j) ^ 2 ≤ ρ ^ 2 * ∑ j, v j ^ 2)
    (hw : |σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2) ≤ w) :
    frob (dev (Ops.hyperUpdate σ X M c b)) ≤ ρ * frob (dev X) + w + Real.sqrt n * Real.sqrt d * δ := by
  let C : Fin n → ℝ := fun k => ∑ j, M j k
  let xbar : Fin d → ℝ := fun r => (n : ℝ)⁻¹ * ∑ j, X j r
  let A : Fin n → Fin d → ℝ := fun k r => ∑ j, M j k * X j r - C k * xbar r
  let A' : Fin n → Fin d → ℝ := fun k r => A k r - (n : ℝ)⁻¹ * ∑ i, A i r
  let D : Fin n → Fin d → ℝ := fun k r => (C k - (n : ℝ)⁻¹ * ∑ i, C i) * xbar r
  let B : Fin n → Fin d → ℝ :=
    fun k r => σ * ((c k - (n : ℝ)⁻¹ * ∑ j, c j) * b r)
  have hAdev : ∀ k r, A k r = ∑ j, M j k * dev X j r := by
    intro k r
    simp only [A, C, xbar, dev, mul_sub, sum_sub_distrib, sum_mul]
  have hdev : dev (Ops.hyperUpdate σ X M c b) = A' + D + B := by
    funext k r
    have hY : ∀ k, Ops.hyperUpdate σ X M c b k r = A k r + C k * xbar r + σ * (c k * b r) := fun k => by
      simp only [Ops.hyperUpdate_apply, A]
      ring
    have hsum : ∑ k, Ops.hyperUpdate σ X M c b k r =
        ∑ i, A i r + (∑ i, C i) * xbar r + σ * ((∑ i, c i) * b r) := by
      simp_rw [hY]
      rw [sum_add_distrib, sum_add_distrib, ← sum_mul, ← mul_sum, ← sum_mul]
    simp only [dev, Pi.add_apply, A', D, B]
    rw [hsum, hY]
    ring
  have hA_sq : ∑ k, ∑ r, A k r ^ 2 ≤ ρ ^ 2 * ∑ k, ∑ r, dev X k r ^ 2 := by
    simp_rw [hAdev]
    rw [sum_comm]
    calc
      _ ≤ ∑ r, ρ ^ 2 * ∑ k, dev X k r ^ 2 := by
        apply sum_le_sum
        intro r _
        exact hcontr (fun k => dev X k r) (sum_dev X r)
      _ = _ := by
        rw [← Finset.mul_sum, sum_comm]
  have hA' : frob A' ≤ ρ * frob (dev X) := by
    apply (Real.sqrt_le_iff).2
    constructor
    · exact mul_nonneg hρ (Real.sqrt_nonneg _)
    rw [mul_pow, frob, Real.sq_sqrt (sum_nonneg fun k _ => sum_nonneg fun r _ => sq_nonneg (dev X k r))]
    refine le_trans ?_ hA_sq
    rw [sum_comm, sum_comm (f := fun k r => A k r ^ 2)]
    exact sum_le_sum fun r _ => by simpa using sum_sq_centred_le (fun k => A k r) 0
  have hxbar : ∀ r, xbar r ^ 2 ≤ ‖X‖ ^ 2 := by
    intro r
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn
      simp [xbar]
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have habs : |∑ j, X j r| ≤ n * ‖X‖ :=
      calc |∑ j, X j r| ≤ ∑ j, |X j r| := abs_sum_le_sum_abs _ _
        _ ≤ ∑ _j : Fin n, ‖X‖ := sum_le_sum fun j _ =>
          (Real.norm_eq_abs (X j r)).symm.le.trans ((norm_le_pi_norm (X j) r).trans (norm_le_pi_norm X j))
        _ = n * ‖X‖ := by simp
    have hx : |xbar r| ≤ ‖X‖ := by
      simp only [xbar, abs_mul, abs_inv, Nat.abs_cast]
      rw [inv_mul_le_iff₀ hn']
      exact habs
    exact sq_le_sq' (abs_le.mp hx).1 (abs_le.mp hx).2
  have hD_sq : ∑ k, ∑ r, D k r ^ 2 ≤ (Real.sqrt n * Real.sqrt d * δ) ^ 2 := by
    have hfac : ∑ k, ∑ r, D k r ^ 2 = (∑ k, (C k - (n : ℝ)⁻¹ * ∑ i, C i) ^ 2) * ∑ r, xbar r ^ 2 := by
      rw [sum_mul]
      exact sum_congr rfl fun k _ => by rw [mul_sum]; exact sum_congr rfl fun r _ => by simp only [D]; ring
    have hC : ∑ k, (C k - (n : ℝ)⁻¹ * ∑ i, C i) ^ 2 * ‖X‖ ^ 2 ≤ n * δ ^ 2 := by
      calc
        _ ≤ ∑ k, (C k - 1) ^ 2 * ‖X‖ ^ 2 := by
          rw [← sum_mul, ← sum_mul]
          exact mul_le_mul_of_nonneg_right (sum_sq_centred_le C 1) (sq_nonneg _)
        _ ≤ ∑ _k : Fin n, δ ^ 2 := sum_le_sum fun k _ => by
          rw [← mul_pow, ← sq_abs, abs_mul, abs_norm]
          exact pow_le_pow_left₀ (by positivity) (hcol k) 2
        _ = n * δ ^ 2 := by simp
    have hx : ∑ r, xbar r ^ 2 ≤ d * ‖X‖ ^ 2 :=
      (sum_le_sum fun r _ => hxbar r).trans (by simp)
    rw [hfac, mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n), Real.sq_sqrt (Nat.cast_nonneg d)]
    calc
      _ ≤ (∑ k, (C k - (n : ℝ)⁻¹ * ∑ i, C i) ^ 2) * (d * ‖X‖ ^ 2) :=
        mul_le_mul_of_nonneg_left hx (sum_nonneg fun _ _ => sq_nonneg _)
      _ = d * ∑ k, (C k - (n : ℝ)⁻¹ * ∑ i, C i) ^ 2 * ‖X‖ ^ 2 := by
        rw [← sum_mul]
        ring
      _ ≤ d * (n * δ ^ 2) := mul_le_mul_of_nonneg_left hC (Nat.cast_nonneg d)
      _ = _ := by ring
  have hD : frob D ≤ Real.sqrt n * Real.sqrt d * δ :=
    (Real.sqrt_le_iff).2 ⟨by positivity, hD_sq⟩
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
    frob (A' + D + B) ≤ frob A' + frob D + frob B :=
      (frob_add_le (A' + D) B).trans (add_le_add (frob_add_le A' D) le_rfl)
    _ ≤ ρ * frob (dev X) + Real.sqrt n * Real.sqrt d * δ +
        |σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2) :=
      add_le_add (add_le_add hA' hD) hB
    _ ≤ ρ * frob (dev X) + w + Real.sqrt n * Real.sqrt d * δ := by
      rw [add_right_comm]
      exact add_le_add (add_le_add le_rfl hw) le_rfl

/-- The executed update hypotheses imply the scalar disagreement recurrence. -/
lemma stack_recurrence (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 δ : ℝ)
    (hgβ : g * hβ ≤ 1) (hδ : 0 ≤ δ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hcol : ∀ l k, |∑ j, M l j k - 1| * ‖X l‖ ≤ δ)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) :
    ∀ l, frob (dev (X (l + 1))) ≤
      (1 - g * hβ) * frob (dev (X l)) + (hγ * W0 + Real.sqrt n * Real.sqrt d * δ) := by
  intro l
  rw [hX, ← add_assoc]
  exact dev_step_le σ (1 - g * hβ) (hγ * W0) δ (X l) (M l) (c l) (b l)
    (sub_nonneg.mpr hgβ) hδ (hcol l) (hcontr l) (hw l)

/-- Contraction, a bounded column defect and bounded writes control pointwise and accumulated disagreement. -/
theorem stack_disagreement (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 δ : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ) (hδ : 0 ≤ δ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hcol : ∀ l k, |∑ j, M l j k - 1| * ‖X l‖ ≤ δ)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) :
    (∀ l ≤ L, frob (dev (X l)) ≤ (1 - g * hβ) ^ l * frob (dev (X 0)) +
        (hγ * W0 + Real.sqrt n * Real.sqrt d * δ) / (g * hβ)) ∧
      hβ * ∑ l ∈ range L, frob (dev (X l)) ≤
        (frob (dev (X 0)) + L * (hγ * W0 + Real.sqrt n * Real.sqrt d * δ)) / g := by
  let y : ℕ → ℝ := fun l => frob (dev (X l))
  have hy0 : ∀ l, 0 ≤ y l := fun l => Real.sqrt_nonneg _
  have hE : 0 ≤ hγ * W0 + Real.sqrt n * Real.sqrt d * δ := by positivity
  have hrec := fun l (_ : l < L) => stack_recurrence X M c b σ g hβ hγ W0 δ hgβ hδ hX hcol hcontr hw l
  exact ⟨consensus_fast_mixing y (y 0) _ g hβ hg hβpos hE (sub_nonneg.mpr hgβ) hrec le_rfl,
    consensus_integrated y (y 0) _ g hβ hg (hy0 L) le_rfl hrec⟩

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

/-- Given the derivative bound `hop`, feedback accumulated over the stack is controlled by accumulated
disagreement. -/
theorem stack_feedback (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M Dm : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 δ DM α : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hδ : 0 ≤ δ) (hDM : 0 ≤ DM * α)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hcol : ∀ l k, |∑ j, M l j k - 1| * ‖X l‖ ≤ δ)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2) :
    ∑ l ∈ range L, frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (frob (dev (X 0)) + L * (hγ * W0 + Real.sqrt n * Real.sqrt d * δ)) := by
  let y : ℕ → ℝ := fun l => frob (dev (X l))
  let t : ℕ → ℝ := fun l => frob (fun k r => ∑ j, Dm l j k * X l j r)
  have hy0 : ∀ l, 0 ≤ y l := fun l => Real.sqrt_nonneg _
  have hrec := fun l (_ : l < L) => stack_recurrence X M c b σ g hβ hγ W0 δ hgβ hδ hX hcol hcontr hw l
  have ht : ∀ l < L, t l ≤ DM * α * hβ * y l := fun l _ =>
    feedback_le (X l) (Dm l) (DM * α * hβ) (hzero l) (hop l) (mul_nonneg hDM hβpos.le)
  exact consensus_feedback y t (y 0) _ g hβ DM α hg (hy0 L) le_rfl hrec hDM ht

/-- Lazy uniform mixing `(1 - h) I + (h/2) J` of two streams. -/
private noncomputable def lazyMix (h : ℝ) : Fin 2 → Fin 2 → ℝ := fun i j => (1 - h) * (if i = j then 1 else 0) + h / 2

/-- `-(h/2) [[1, -1], [-1, 1]]`, the derivative of `θ ↦ lazyMix (θ h)` at `θ = 1`. -/
private noncomputable def lazyMixDeriv (h : ℝ) : Fin 2 → Fin 2 → ℝ := fun i j => -(h / 2) * (if i = j then 1 else -1)

/-- Two streams with an alternating (centred, nonzero) write, depth-scaled lazy mixing `h = L^-β` and write factor
`L^-γ` realize the hypotheses of `stack_disagreement` and `stack_feedback`, with `Dm` the actual derivative of the
mixer in its scale (`hop` derived, not assumed), and the bounded feedback is positive. -/
theorem depth_scaled_stack_witness (L : ℕ) (hL : 1 ≤ L) (β γ : ℝ) (hβ : 0 ≤ β)
    (X : ℕ → Fin 2 → Fin 1 → ℝ) (hX0 : X 0 = fun i _ => if i = 0 then 1 else 0)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate ((1 / (L : ℝ)) ^ γ) (X l) (lazyMix ((1 / (L : ℝ)) ^ β))
      (fun k => if k = 0 then 1 else -1) (fun _ => 1)) :
    (∀ i j, HasDerivAt (fun θ => lazyMix (θ * (1 / (L : ℝ)) ^ β) i j)
      (lazyMixDeriv ((1 / (L : ℝ)) ^ β) i j) 1) ∧
      (∀ l ≤ L, frob (dev (X l)) ≤ (1 - 1 * (1 / (L : ℝ)) ^ β) ^ l * frob (dev (X 0)) +
        ((1 / (L : ℝ)) ^ γ * Real.sqrt 2 + Real.sqrt (2 : ℕ) * Real.sqrt (1 : ℕ) * 0) /
          (1 * (1 / (L : ℝ)) ^ β)) ∧
      ∑ l ∈ range L, frob (fun k r => ∑ j, lazyMixDeriv ((1 / (L : ℝ)) ^ β) j k * X l j r) ≤
        (1 * 1 / 1) * (frob (dev (X 0)) +
          L * ((1 / (L : ℝ)) ^ γ * Real.sqrt 2 + Real.sqrt (2 : ℕ) * Real.sqrt (1 : ℕ) * 0)) ∧
      0 < ∑ l ∈ range L, frob (fun k r => ∑ j, lazyMixDeriv ((1 / (L : ℝ)) ^ β) j k * X l j r) := by
  have hLp : (0 : ℝ) < L := by exact_mod_cast hL
  have hi : 0 < 1 / (L : ℝ) := by positivity
  set h := (1 / (L : ℝ)) ^ β with hdef
  set w := (1 / (L : ℝ)) ^ γ with wdef
  have hpos : 0 < h := Real.rpow_pos_of_pos hi β
  have hwpos : 0 < w := Real.rpow_pos_of_pos hi γ
  have hle : 1 * h ≤ 1 := by
    rw [one_mul]
    exact Real.rpow_le_one hi.le (by rw [div_le_one hLp]; exact_mod_cast hL) hβ
  have hderiv : ∀ i j, HasDerivAt (fun θ => lazyMix (θ * h) i j) (lazyMixDeriv h i j) 1 := by
    intro i j
    have hfun : (fun θ => lazyMix (θ * h) i j) =
        fun θ => θ * lazyMixDeriv h i j + (if i = j then 1 else 0) := by
      funext θ
      by_cases hij : i = j <;> simp [lazyMix, lazyMixDeriv, hij] <;> ring
    rw [hfun]
    exact (hasDerivAt_add_const_iff _).2 (hasDerivAt_mul_const _)
  have hcol : ∀ (l : ℕ) (k : Fin 2), |∑ j, lazyMix h j k - 1| * ‖X l‖ ≤ 0 := by
    intro _ k
    have : ∑ j, lazyMix h j k = 1 := by
      fin_cases k <;> simp [lazyMix, Fin.sum_univ_two] <;> ring
    simp [this]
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
  have hzero : ∀ (_ : ℕ) (k : Fin 2), ∑ j, lazyMixDeriv h j k = 0 := by
    intro _ k
    fin_cases k <;> simp [lazyMixDeriv, Fin.sum_univ_two]
  have hop : ∀ (_ : ℕ) (v : Fin 2 → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, lazyMixDeriv h j k * v j) ^ 2 ≤ (1 * 1 * h) ^ 2 * ∑ j, v j ^ 2 := by
    intro _ v hv
    have hv1 : v 1 = -v 0 := by simp only [Fin.sum_univ_two] at hv; linarith
    simp only [Fin.sum_univ_two, lazyMixDeriv, hv1]
    norm_num
    exact le_of_eq (by ring)
  have hW0 : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg 2
  have hfb : 0 < frob (fun k r => ∑ j, lazyMixDeriv h j k * X 0 j r) := by
    rw [hX0]
    apply Real.sqrt_pos.2
    simp [lazyMixDeriv]
    positivity
  refine ⟨hderiv,
    (stack_disagreement L X (fun _ => lazyMix h) _ _ _ 1 h w (Real.sqrt 2) 0 one_pos hpos hle hW0
      hwpos.le le_rfl hX hcol hcontr hw).1,
    stack_feedback L X (fun _ => lazyMix h) (fun _ => lazyMixDeriv h) _ _ _ 1 h w (Real.sqrt 2) 0 1 1
      one_pos hpos hle le_rfl (by norm_num) hX hcol hcontr hw hzero hop,
    lt_of_lt_of_le hfb (single_le_sum (f := fun l => frob (fun k r => ∑ j, lazyMixDeriv h j k * X l j r))
      (fun l _ => Real.sqrt_nonneg _) (mem_range.2 hL))⟩

end TensorEngine.HyperDepth
