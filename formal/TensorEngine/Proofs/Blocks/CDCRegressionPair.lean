/- Adjoint regression from inputs and a proportional-Gram family on another probability space. -/
import TensorEngine.Proofs.Blocks.CDCRegression
import TensorEngine.Proofs.Blocks.CDCRegressionDefs

open Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
  {N : ℕ} (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (C : F →ₗ[ℝ] F →ₗ[ℝ] ℝ)
  (c : ℕ → Fin N) (X : ℕ → E) (H : ℕ → F)

private def fstForm : (E × F) →ₗ[ℝ] (E × F) →ₗ[ℝ] ℝ :=
  B.compl₁₂ (LinearMap.fst ℝ E F) (LinearMap.fst ℝ E F)

private def sndForm : (E × F) →ₗ[ℝ] (E × F) →ₗ[ℝ] ℝ :=
  C.compl₁₂ (LinearMap.snd ℝ E F) (LinearMap.snd ℝ E F)

/-- Inputs and hats use the same total triangular substitution. -/
def adjointRegression (K : ℕ) (Y : F) : E :=
  let L := cholRec c (gramB B X)
  ∑ t : Fin K, if c t = c K then
    C (cholSolve c L H (c K) t) Y • cholSolve c L X (c K) t else 0

private lemma gsVec_pair_fst (w : Fin N) (t : ℕ) :
    (gsVec (fstForm (F := F) B) c (fun s => (X s, H s)) w t).1 =
      cholSolve c (cholRec c (gramB B X)) X w t := by
  rw [← cholSolve_gram]
  exact cholSolve_map (LinearMap.fst ℝ E F) c _ (fun s => (X s, H s)) w t

private lemma gsVec_pair_snd (w : Fin N) (t : ℕ) :
    (gsVec (fstForm (F := F) B) c (fun s => (X s, H s)) w t).2 =
      cholSolve c (cholRec c (gramB B X)) H w t := by
  rw [← cholSolve_gram]
  exact cholSolve_map (LinearMap.snd ℝ E F) c _ (fun s => (X s, H s)) w t

private lemma pair_regression_fst (K : ℕ) (Y : F) :
    (gsRegression (fstForm (F := F) B) c (fun s => (X s, H s)) K
      ((sndForm (E := E) C).flip (0, Y))).1 = adjointRegression B C c X H K Y := by
  change (LinearMap.fst ℝ E F) (gsRegression _ _ _ _ _) = _
  rw [gsRegression, map_sum]
  unfold adjointRegression
  apply sum_congr rfl
  intro t _
  split_ifs
  · rw [map_smul]
    change C (gsVec (fstForm (F := F) B) c (fun s => (X s, H s)) (c K) t).2 Y •
      (gsVec (fstForm (F := F) B) c (fun s => (X s, H s)) (c K) t).1 = _
    rw [gsVec_pair_fst, gsVec_pair_snd]
  · rw [map_zero]

lemma adjointRegression_mem_span (K : ℕ) (Y : F) :
    adjointRegression B C c X H K Y ∈ classSpan c X K := by
  unfold adjointRegression
  apply Submodule.sum_mem
  intro t _
  split_ifs with hc
  · apply Submodule.smul_mem
    rw [cholSolve_gram]
    exact gsDirection_mem_span B c X t.isLt hc
  · exact Submodule.zero_mem _

/-- The adjoint regression solves the normal equations even when any or all pivots vanish.
    A proportional Gram identity supplies the range condition; Gaussianity is unnecessary. -/
theorem adjointRegression_spec
    (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x)
    (hC : ∀ x y, C x y = C y x) (hposC : ∀ x, 0 ≤ C x x)
    (q : ℝ) (K : ℕ)
    (hGram : ∀ a < K, c a = c K → ∀ b < K, c b = c K →
      C (H a) (H b) = q * B (X a) (X b))
    (Y : F) (a : ℕ) (ha : a < K) (hc : c a = c K) :
    B (X a) (adjointRegression B C c X H K Y) = C (H a) Y := by
  have h := gsRegression_of_gram (fstForm (F := F) B) c (fun s => (X s, H s))
    (fun x y => hB x.1 y.1) (fun x => hpos x.1)
    (sndForm (E := E) C) (fun x y => hC x.2 y.2) (fun x => hposC x.2)
    q K hGram (0, Y) a ha hc
  change B (X a) (gsRegression (fstForm (F := F) B) c (fun s => (X s, H s)) K
    ((sndForm (E := E) C).flip (0, Y))).1 = C (H a) Y at h
  rw [pair_regression_fst] at h
  exact h

theorem scaled_adjointRegression_spec
    (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x)
    (hC : ∀ x y, C x y = C y x) (hposC : ∀ x, 0 ≤ C x x)
    (q r : ℝ) (K : ℕ)
    (hGram : ∀ a < K, c a = c K → ∀ b < K, c b = c K →
      C (H a) (H b) = q * B (X a) (X b))
    (Y : F) (a : ℕ) (ha : a < K) (hc : c a = c K) :
    B (X a) (r • adjointRegression B C c X H K Y) = r * C (H a) Y := by
  rw [map_smul, smul_eq_mul, adjointRegression_spec B C c X H hB hpos hC hposC q K hGram Y a ha hc]

end TensorEngine.Blocks.CDC
