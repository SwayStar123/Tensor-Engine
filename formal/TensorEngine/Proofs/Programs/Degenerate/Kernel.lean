/- Yang's kernel for NETSOR programs with matrix reuse, zero pivots allowed (round 3): the limit Z = L* ξ
   (L* = `limStage`, the Cholesky factor of the limit Gram matrix read with 0⁻¹ = 0) has covariance
   [mat a = mat b] E x̃^a x̃^b with NO nondegeneracy hypothesis (`limit_kernel_free`): the limit Gram matrix is the
   Gram matrix of L² functions, so its pivot radicands are ≥ 0 and a zero pivot b forces Γ_ab = Σ_(t<b) L_bt L_at
   (`gram_offdiag_of_pivot_zero`, Gram-Schmidt for a positive semidefinite form). The second moments of the
   G-vars converge (`netsor_reuse_second_moments_free`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Special

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

section PSD

variable {E : Type*} [AddCommGroup E] [Module ℝ E] (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) {N : ℕ} (c : ℕ → Fin N) (X : ℕ → E)

/-- The pivot radicands of a Gram matrix of a positive semidefinite form are ≥ 0. -/
lemma gram_radicand_nonneg (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) (s : ℕ) :
    0 ≤ gramB B X s s - ∑ t : Fin s, if c t = c s then cholRec c (gramB B X) s t ^ 2 else 0 := by
  have h := (gs_bilin0 B c X (u := s) hB hpos (gsVec B c X (c s))
    (fun r _ _ => gsVec_eq B c X (c s) r)).2.2.2 s le_rfl rfl
  rw [← h]
  exact hpos _

/-- A zero pivot b of a Gram matrix of a positive semidefinite form: Γ_ab = Σ_(t<b, class) L_bt L_at (b < a). -/
lemma gram_offdiag_of_pivot_zero (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {a b : ℕ} (hba : b < a)
    (hm : c b = c a) (h0 : cholRec c (gramB B X) b b = 0) :
    gramB B X a b = ∑ t : Fin b, if c t = c a then cholRec c (gramB B X) b t * cholRec c (gramB B X) a t else 0 := by
  set D := gsVec B c X (c a)
  obtain ⟨hA, -, hR, -⟩ := gs_bilin0 B c X (u := a) hB hpos D (fun r _ _ => gsVec_eq B c X (c a) r)
  have hRb := hR b hba.le hm
  rw [h0] at hRb
  have hnull : B (X b - ∑ t : Fin b, if c t = c a then cholRec c (gramB B X) b t • D t else 0)
      (X b - ∑ t : Fin b, if c t = c a then cholRec c (gramB B X) b t • D t else 0) = 0 := by
    rw [hRb]
    ring
  have horth := psd_orth B hB hpos hnull (X a)
  rw [map_sub, bil_sum_ite_r] at horth
  have : (∑ t : Fin b, if c t = c a then cholRec c (gramB B X) b t * B (X a) (D t) else 0)
      = ∑ t : Fin b, if c t = c a then cholRec c (gramB B X) b t * cholRec c (gramB B X) a t else 0 :=
    Finset.sum_congr rfl fun t _ => by
      split_ifs with htc
      · rw [hA t (t.isLt.trans hba) htc a le_rfl rfl (t.isLt.trans hba)]
      · rfl
  rw [this] at horth
  show B (X a) (X b) = _
  linarith

end PSD

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- Σ_t L_at L_bt = Γ_ab for b < a of the same matrix, any pivot (Gram matrix of a positive semidefinite form). -/
lemma cholRec_inner_offdiag0 {E : Type*} [AddCommGroup E] [Module ℝ E] (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (X : ℕ → E)
    (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {a b K : ℕ} (hba : b < a) (haK : a < K)
    (hm : mat b = mat a) :
    ∑ t : Fin K, cholRec mat (gramB B X) a t * cholRec mat (gramB B X) b t = gramB B X a b := by
  by_cases h0 : cholRec mat (gramB B X) b b = 0
  · set Γ := gramB B X
    rw [sum_fin_eq_range (fun t => cholRec mat Γ a t * cholRec mat Γ b t),
      ← sum_range_add_sum_Ico _ (show b + 1 ≤ K by omega), sum_range_succ]
    have hIco : ∑ t ∈ Ico (b + 1) K, cholRec mat Γ a t * cholRec mat Γ b t = 0 :=
      sum_eq_zero fun t ht => by rw [cholRec_gt mat Γ (show b < t by simp at ht; omega), mul_zero]
    have hlow : ∑ t ∈ range b, cholRec mat Γ a t * cholRec mat Γ b t
        = ∑ t : Fin b, if mat t = mat a then cholRec mat Γ b t * cholRec mat Γ a t else 0 := by
      rw [← sum_range (fun t => if mat t = mat a then cholRec mat Γ b t * cholRec mat Γ a t else 0)]
      refine sum_congr rfl fun t _ => ?_
      by_cases ht : mat t = mat a
      · rw [if_pos ht, mul_comm]
      · rw [if_neg ht, cholRec_eq_zero_of_ne mat Γ ht, zero_mul]
    rw [hIco, add_zero, hlow, h0, mul_zero, add_zero]
    exact (gram_offdiag_of_pivot_zero B mat X hB hpos hba hm h0).symm
  · exact cholRec_inner_offdiag mat (gramB B X) hba haK hm h0

/-- Σ_t L_at L_bt = [mat a = mat b] Γ_ab for the Cholesky factor of a Gram matrix of a positive semidefinite form. -/
lemma cholRec_gram_sum {E : Type*} [AddCommGroup E] [Module ℝ E] (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (X : ℕ → E)
    (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {a b K : ℕ} (ha : a < K) (hb : b < K) :
    ∑ t : Fin K, cholRec mat (gramB B X) a t * cholRec mat (gramB B X) b t =
      if mat a = mat b then gramB B X a b else 0 := by
  split_ifs with hm
  · rcases lt_trichotomy b a with h | rfl | h
    · exact cholRec_inner_offdiag0 mat B X hB hpos h ha hm.symm
    · exact cholRec_inner_diag mat _ ha (gram_radicand_nonneg B mat X hB hpos b)
    · rw [show gramB B X a b = gramB B X b a from hB _ _, ← cholRec_inner_offdiag0 mat B X hB hpos h hb hm]
      exact sum_congr rfl fun t _ => mul_comm _ _
  · exact cholRec_inner_ne mat _ hm

include φ in
/-- **The limit is Yang's kernel, no nondegeneracy hypothesis.** -/
theorem limit_kernel_free (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) (k : ℕ) (a b : Fin k) :
    ∫ ξ, mv (limStage mat σ φ k) ξ a * mv (limStage mat σ φ k) ξ b ∂(stdPi k)
      = if mat a = mat b then limGram σ φ (limStage mat σ φ k) a b else 0 := by
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  set Γs := limGram σ φ (limStage mat σ φ k)
  -- the limit Gram matrix is a Gram matrix of L² functions
  have hXpl : ∀ c, GenX.Plx fun ξ => inp σ φ k c (mv (limStage mat σ φ k) ξ) := fun c => by
    obtain ⟨L, p, h⟩ := pseudoLipschitz_inp (σ := σ) hφ k c
    exact LocPL.of_pl (PseudoLipschitz.comp_mv h (limStage mat σ φ k))
  let X : ℕ → GenX.plSub k := fun c => ⟨fun ξ => inp σ φ k c (mv (limStage mat σ φ k) ξ), hXpl c⟩
  have hΓ : gramB (GenX.l2Form k) X = Γs := rfl
  have hsymm : ∀ f g, GenX.l2Form k f g = GenX.l2Form k g f := fun f g => by
    simp only [GenX.l2Form_apply]
    congr 1
    funext ξ
    ring
  have hpos : ∀ f, 0 ≤ GenX.l2Form k f f := fun f => by
    rw [GenX.l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  rw [integral_mv_mul]
  simp_rw [limStage_eq_cholRec mat σ φ hφc k]
  exact cholRec_gram_sum mat (GenX.l2Form k) X hsymm hpos a.isLt b.isLt

include φ in
/-- **Second moments of the G-vars, no nondegeneracy hypothesis.** -/
theorem netsor_reuse_second_moments_free (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
    (k : ℕ) (a b : Fin k) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, gvarsR mat σ φ n k Ws i a * gvarsR mat σ φ n k Ws i b) / n
        - (if mat a = mat b then limGram σ φ (limStage mat σ φ k) a b else 0)|}) atTop (𝓝 0) := by
  have h := netsor_master_reuse_free mat σ φ hφ k (fun u => u a * u b) _ _
    (PseudoLipschitz.mul' (pseudoLipschitz_coord a) (pseudoLipschitz_coord b)) ε hε
  simpa only [limit_kernel_free mat σ φ hφ k a b] using h

end TensorEngine.Programs
