import TensorEngine.OpsReal.HyperResidual
import TensorEngine.Proofs.HyperDepth.Consensus
import Mathlib.Analysis.Matrix.Normed

/-!
# R1 on the executed stack: disagreement contracts, mixer feedback stays bounded (p21 Theorem 7)

The executed multi-stream residual `X_{l+1} = Ops.hyperUpdate σ X_l M_l c_l b_l` with doubly
stochastic mixings that contract the streams' disagreement (`y = X − mean over streams`) by
`ρ = 1 − g h^β` and writes of size at most `w = h^γ W0` satisfies the scalar recurrence of
`Consensus.lean`, so its disagreement obeys (5.3)–(5.4), and a mixer derivative (abstracted as a
zero-column-sum matrix of operator norm `≤ δ`) acts on the stream only through the disagreement (5.6).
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

private lemma centered_sq_le (c : Fin n → ℝ) :
    ∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2 ≤ ∑ k, c k ^ 2 := by
  by_cases hn : n = 0
  · subst n
    simp
  · have hnpos : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
    have hid : ∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2 =
        ∑ k, c k ^ 2 - (n : ℝ)⁻¹ * (∑ j, c j) ^ 2 := by
      simp_rw [sub_sq]
      simp only [sum_sub_distrib, sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      have hs : ∑ x, 2 * c x * ((n : ℝ)⁻¹ * ∑ j, c j) =
          2 * (∑ x, c x) * ((n : ℝ)⁻¹ * ∑ j, c j) := by
        rw [← Finset.sum_mul, ← Finset.mul_sum]
      rw [hs]
      field_simp
      ring
    rw [hid]
    have : 0 ≤ (n : ℝ)⁻¹ * (∑ j, c j) ^ 2 := mul_nonneg (inv_nonneg.mpr hnpos.le) (sq_nonneg _)
    linarith

/-- One executed block: doubly stochastic mixing that contracts zero-sum vectors by `ρ` and a write of
Frobenius size at most `w` move the disagreement by at most `ρ · frob (dev X) + w`. -/
theorem dev_step_le (σ ρ w : ℝ) (X : Fin n → Fin d → ℝ) (M : Fin n → Fin n → ℝ) (c : Fin n → ℝ)
    (b : Fin d → ℝ) (hρ : 0 ≤ ρ) (hrow : ∀ j, ∑ k, M j k = 1) (hcol : ∀ k, ∑ j, M j k = 1)
    (hcontr : ∀ v : Fin n → ℝ, ∑ j, v j = 0 →
      ∑ k, (∑ j, M j k * v j) ^ 2 ≤ ρ ^ 2 * ∑ j, v j ^ 2)
    (hw : |σ| * Real.sqrt (∑ k, c k ^ 2) * Real.sqrt (∑ r, b r ^ 2) ≤ w) :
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
      (|σ| * Real.sqrt (∑ k, c k ^ 2) * Real.sqrt (∑ r, b r ^ 2)) ^ 2 := by
    simp_rw [B, mul_pow]
    simp_rw [← Finset.mul_sum]
    rw [← Finset.sum_mul]
    rw [Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
    rw [Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
    have hc := centered_sq_le c
    have hb : 0 ≤ ∑ r, b r ^ 2 := sum_nonneg fun r _ => sq_nonneg (b r)
    rw [sq_abs]
    simpa only [mul_assoc] using
      (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hc (sq_nonneg σ)) hb)
  have hB : frob B ≤ |σ| * Real.sqrt (∑ k, c k ^ 2) * Real.sqrt (∑ r, b r ^ 2) := by
    apply (Real.sqrt_le_iff).2
    constructor
    · positivity
    exact hB_sq
  rw [hdev]
  calc
    frob (A + B) ≤ frob A + frob B := frob_add_le A B
    _ ≤ ρ * frob (dev X) + (|σ| * Real.sqrt (∑ k, c k ^ 2) * Real.sqrt (∑ r, b r ^ 2)) := add_le_add hA hB
    _ ≤ ρ * frob (dev X) + w := add_le_add_right hw _

/-- (5.3)–(5.4) on the executed stack. -/
theorem stack_disagreement (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, c l k ^ 2) * Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) :
    (∀ l ≤ L, frob (dev (X l)) ≤ (1 - g * hβ) ^ l * frob (dev (X 0)) + (W0 / g) * (hγ / hβ)) ∧
      hβ * ∑ l ∈ range L, frob (dev (X l)) ≤ (frob (dev (X 0)) + W0 * L * hγ) / g := by
  let y : ℕ → ℝ := fun l => frob (dev (X l))
  have hq : 0 ≤ 1 - g * hβ := sub_nonneg.mpr hgβ
  have hy0 : ∀ l, 0 ≤ y l := fun l => Real.sqrt_nonneg _
  have hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + W0 * hγ := by
    intro l _
    change frob (dev (X (l + 1))) ≤ _
    rw [hX]
    have hs := dev_step_le σ (1 - g * hβ) (hγ * W0) (X l) (M l) (c l) (b l) hq
      (hrow l) (hcol l) (hcontr l) (hw l)
    rw [mul_comm hγ W0] at hs
    exact hs
  constructor
  · exact consensus_fast_mixing y (y 0) W0 g hβ hγ hy0 hg hβpos hW0 hγ0 hq hrec le_rfl
  · exact consensus_integrated y (y 0) W0 g hβ hγ hg (hy0 L) le_rfl hrec

/-- (5.6): a zero-column-sum mixer derivative `Dm` (the derivative of a column-stochastic family)
acts on the stream only through its disagreement. -/
theorem feedback_le (X : Fin n → Fin d → ℝ) (Dm : Fin n → Fin n → ℝ) (δ : ℝ)
    (hzero : ∀ k, ∑ j, Dm j k = 0)
    (hop : ∀ v : Fin n → ℝ, ∑ k, (∑ j, Dm j k * v j) ^ 2 ≤ δ ^ 2 * ∑ j, v j ^ 2) (hδ : 0 ≤ δ) :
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
        exact hop (fun k => dev X k r)
      _ = _ := by rw [← Finset.mul_sum, sum_comm]
  apply (Real.sqrt_le_iff).2
  constructor
  · exact mul_nonneg hδ (Real.sqrt_nonneg _)
  rw [mul_pow, frob, Real.sq_sqrt
    (sum_nonneg fun k _ => sum_nonneg fun r _ => sq_nonneg (dev X k r))]
  exact hs

/-- (5.6) summed over the stack: with `δ_l ≤ D_M α h^β`, the total feedback is at most
`(D_M α / g)(Y + W0 L h^γ)`; at `γ = 1` (`L h^γ = 1`) this is depth-free. -/
theorem stack_feedback (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M Dm : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 DM α : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ) (hDM : 0 ≤ DM * α)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, c l k ^ 2) * Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2) :
    ∑ l ∈ range L, frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (frob (dev (X 0)) + W0 * L * hγ) := by
  let y : ℕ → ℝ := fun l => frob (dev (X l))
  let t : ℕ → ℝ := fun l => frob (fun k r => ∑ j, Dm l j k * X l j r)
  have hq : 0 ≤ 1 - g * hβ := sub_nonneg.mpr hgβ
  have hy0 : ∀ l, 0 ≤ y l := fun l => Real.sqrt_nonneg _
  have hrec : ∀ l < L, y (l + 1) ≤ (1 - g * hβ) * y l + W0 * hγ := by
    intro l _
    change frob (dev (X (l + 1))) ≤ _
    rw [hX]
    have hs := dev_step_le σ (1 - g * hβ) (hγ * W0) (X l) (M l) (c l) (b l) hq
      (hrow l) (hcol l) (hcontr l) (hw l)
    rw [mul_comm hγ W0] at hs
    exact hs
  have ht : ∀ l < L, t l ≤ DM * α * hβ * y l := by
    intro l _
    exact feedback_le (X l) (Dm l) (DM * α * hβ) (hzero l) (hop l)
      (mul_nonneg hDM hβpos.le)
  exact consensus_feedback y t (y 0) W0 g hβ hγ DM α hg (hy0 L) le_rfl hrec hDM ht

/-- Witness: the uniform mixing `J` (all entries `1/n`) satisfies the hypotheses with `ρ = 0`
(`g h^β = 1`): it sends every zero-sum vector to zero. -/
theorem uniform_contracts (hn : 0 < n) (v : Fin n → ℝ) (hv : ∑ j, v j = 0) :
    ∑ k : Fin n, (∑ j, (1 / (n : ℝ)) * v j) ^ 2 ≤ 0 ^ 2 * ∑ j, v j ^ 2 := by
  simp_rw [← Finset.mul_sum, hv, mul_zero]
  simp

end TensorEngine.HyperDepth
