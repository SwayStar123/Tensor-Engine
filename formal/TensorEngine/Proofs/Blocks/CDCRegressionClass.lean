/- Canonical adjoint regression for any selected matrix-use class, independent of the horizon's class. -/
import TensorEngine.Proofs.Blocks.CDCRegressionPair

open Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs

lemma cholRec_congr_labels_prefix {N : ℕ} (c d : ℕ → Fin N) (Γ : ℕ → ℕ → ℝ) (K : ℕ)
    (hc : ∀ a < K, c a = d a) :
    ∀ a < K, ∀ b, cholRec c Γ a b = cholRec d Γ a b := by
  intro a
  induction a using Nat.strong_induction_on with
  | h a iha =>
    intro ha b
    induction b using Nat.strong_induction_on with
    | h b ihb =>
      rcases lt_trichotomy b a with hba | hba | hab
      · by_cases hclass : c b = c a
        · have hd : d b = d a := by rw [← hc b (hba.trans ha), ← hc a ha]; exact hclass
          rw [cholRec_lt_same c Γ hba hclass, cholRec_lt_same d Γ hba hd,
            iha b hba (hba.trans ha) b]
          congr 2
          apply sum_congr rfl
          intro t _
          rw [hc t (t.isLt.trans (hba.trans ha)), hc a ha,
            iha b hba (hba.trans ha) t, ihb t t.isLt]
        · have hd : d b ≠ d a := by rw [← hc b (hba.trans ha), ← hc a ha]; exact hclass
          rw [cholRec_lt_ne c Γ hba hclass, cholRec_lt_ne d Γ hba hd]
      · subst b
        rw [cholRec_diag, cholRec_diag]
        congr 2
        apply sum_congr rfl
        intro t _
        rw [hc t (t.isLt.trans ha), hc a ha, ihb t t.isLt]
      · rw [cholRec_gt c Γ hab, cholRec_gt d Γ hab]

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
  {N : ℕ} (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (C : F →ₗ[ℝ] F →ₗ[ℝ] ℝ)
  (c : ℕ → Fin N) (X : ℕ → E) (H : ℕ → F)

def selectedSpan (K : ℕ) (w : Fin N) : Submodule ℝ E :=
  Submodule.span ℝ (Set.range fun t : Fin K => if c t = w then X t else 0)

def adjointRegressionAt (K : ℕ) (w : Fin N) (Y : F) : E :=
  let L := cholRec c (gramB B X)
  ∑ t : Fin K, if c t = w then
    C (cholSolve c L H w t) Y • cholSolve c L X w t else 0

lemma classSpan_update (K : ℕ) (w : Fin N) :
    classSpan (Function.update c K w) X K = selectedSpan c X K w := by
  have he : (fun t : Fin K => if Function.update c K w t = Function.update c K w K then X t else 0) =
      fun t : Fin K => if c t = w then X t else 0 := by
    funext t
    simp only [Function.update_self, Function.update_of_ne (Nat.ne_of_lt t.isLt)]
  exact congrArg (fun f : Fin K → E => Submodule.span ℝ (Set.range f)) he

lemma adjointRegression_update (K : ℕ) (w : Fin N) (Y : F) :
    adjointRegression B C (Function.update c K w) X H K Y = adjointRegressionAt B C c X H K w Y := by
  have hd : ∀ t < K, Function.update c K w t = c t := fun t ht =>
    Function.update_of_ne (Nat.ne_of_lt ht) _ _
  have hL := cholRec_congr_labels_prefix (Function.update c K w) c (gramB B X) K hd
  have hX := cholSolve_congr_prefix (Function.update c K w) c
    (cholRec (Function.update c K w) (gramB B X)) (cholRec c (gramB B X)) X w K hd
    (fun s hs t _ => hL s hs t)
  have hH := cholSolve_congr_prefix (Function.update c K w) c
    (cholRec (Function.update c K w) (gramB B X)) (cholRec c (gramB B X)) H w K hd
    (fun s hs t _ => hL s hs t)
  unfold adjointRegression adjointRegressionAt
  simp only [Function.update_self]
  apply sum_congr rfl
  intro t _
  rw [hd t t.isLt, hX t t.isLt, hH t t.isLt]

lemma adjointRegressionAt_mem_span (K : ℕ) (w : Fin N) (Y : F) :
    adjointRegressionAt B C c X H K w Y ∈ selectedSpan c X K w := by
  rw [← adjointRegression_update, ← classSpan_update]
  exact adjointRegression_mem_span B C _ X H K Y

/-- Zero-pivot-safe regression on an arbitrary oriented matrix class. -/
theorem adjointRegressionAt_spec
    (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x)
    (hC : ∀ x y, C x y = C y x) (hposC : ∀ x, 0 ≤ C x x)
    (q : ℝ) (K : ℕ) (w : Fin N)
    (hGram : ∀ a < K, c a = w → ∀ b < K, c b = w → C (H a) (H b) = q * B (X a) (X b))
    (Y : F) (a : ℕ) (ha : a < K) (hc : c a = w) :
    B (X a) (adjointRegressionAt B C c X H K w Y) = C (H a) Y := by
  have hd : ∀ t < K, Function.update c K w t = c t := fun t ht =>
    Function.update_of_ne (Nat.ne_of_lt ht) _ _
  have h := adjointRegression_spec B C (Function.update c K w) X H hB hpos hC hposC q K
    (fun i hi hci j hj hcj => hGram i hi (by simpa only [hd i hi, Function.update_self] using hci)
      j hj (by simpa only [hd j hj, Function.update_self] using hcj)) Y a ha
    (by simpa only [hd a ha, Function.update_self] using hc)
  rw [adjointRegression_update] at h
  exact h

theorem scaled_adjointRegressionAt_spec
    (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x)
    (hC : ∀ x y, C x y = C y x) (hposC : ∀ x, 0 ≤ C x x)
    (q r : ℝ) (K : ℕ) (w : Fin N)
    (hGram : ∀ a < K, c a = w → ∀ b < K, c b = w → C (H a) (H b) = q * B (X a) (X b))
    (Y : F) (a : ℕ) (ha : a < K) (hc : c a = w) :
    B (X a) (r • adjointRegressionAt B C c X H K w Y) = r * C (H a) Y := by
  rw [map_smul, smul_eq_mul, adjointRegressionAt_spec B C c X H hB hpos hC hposC q K w hGram Y a ha hc]

lemma selectedSpan_null_of_normal_eq (K : ℕ) (w : Fin N) {u v : E}
    (hu : u ∈ selectedSpan c X K w) (hv : v ∈ selectedSpan c X K w)
    (heq : ∀ a < K, c a = w → B (X a) u = B (X a) v) : B (u - v) (u - v) = 0 := by
  rw [← classSpan_update] at hu hv
  apply classSpan_null_of_normal_eq B _ X K hu hv
  intro a ha hc
  apply heq a ha
  simpa only [Function.update_self, Function.update_of_ne (Nat.ne_of_lt ha)] using hc

end TensorEngine.Blocks.CDC
