import Mathlib.LinearAlgebra.Matrix.Permutation
import TensorEngine.Generated.MuonSusceptibility

open Matrix Finset
open TensorEngine.MuonSusceptibility

namespace TensorEngine.MuonSusceptibility

theorem signs_mul {m n : ℕ} (s : Fin m → ℝ) (t : Fin n → ℝ) (X : Matrix (Fin m) (Fin n) ℝ) :
    signs s t X = diagonal s * X * diagonal t := by
  ext i j
  simp [signs, mul_diagonal, diagonal_mul]

theorem permute_mul {m n : ℕ} (π : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n))
    (X : Matrix (Fin m) (Fin n) ℝ) :
    permute π τ X = π.permMatrix ℝ * X * (τ⁻¹).permMatrix ℝ := by
  ext i j
  change X (π i) (τ j) = (((π.permMatrix ℝ * X) i) ᵥ* (τ⁻¹).permMatrix ℝ) j
  rw [vecMul_permMatrix]
  change X (π i) (τ j) = (π.permMatrix ℝ *ᵥ (fun l => X l (τ j))) i
  rw [permMatrix_mulVec]
  rfl

theorem sign_sq {n : ℕ} {s : Fin n → ℝ} (hs : IsSign s) (i : Fin n) : s i * s i = 1 := by
  rcases hs i with h | h <;> simp [h]

theorem sign_orthogonal {n : ℕ} {s : Fin n → ℝ} (hs : IsSign s) :
    diagonal s * diagonal s = 1 := by
  rw [diagonal_mul_diagonal]
  simp_rw [sign_sq hs]
  exact diagonal_one

theorem perm_orthogonal {n : ℕ} (π : Equiv.Perm (Fin n)) :
    (π.permMatrix ℝ)ᵀ * π.permMatrix ℝ = 1 := by
  rw [transpose_permMatrix, ← permMatrix_mul, mul_inv_cancel, permMatrix_one]

private noncomputable def signFlip {n : ℕ} (i : Fin n) (r : Fin n) : ℝ := if r = i then -1 else 1

private theorem isSign_flip {n : ℕ} (i : Fin n) : IsSign (signFlip i) := by
  intro r
  unfold signFlip
  split_ifs <;> simp

private theorem permute_single {m n : ℕ} (π : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n))
    (i : Fin m) (j : Fin n) :
    permute π τ (single i j (1 : ℝ)) = single (π.symm i) (τ.symm j) 1 := by
  ext r c
  simp only [permute, of_apply, single, Equiv.symm_apply_eq]


end TensorEngine.MuonSusceptibility

namespace TensorEngine

theorem signed_permutation_commutant_identity_holds : signed_permutation_commutant_identity := by
  intro m n J hs hp
  have hdiag : ∀ (i : Fin m) (j : Fin n),
      J (single i j 1) = J (single i j 1) i j • single i j 1 := by
    intro i j
    let E := single i j (1 : ℝ)
    have hrow : signs (signFlip i) (fun _ => 1) E = -E := by
      ext r c
      by_cases h : r = i
      · simp [signs, signFlip, h]
      · simp [signs, E, single_apply_of_row_ne (Ne.symm h)]
    have hcol : signs (fun _ => 1) (signFlip j) E = -E := by
      ext r c
      by_cases h : c = j
      · simp [signs, signFlip, h]
      · simp [signs, E, single_apply_of_col_ne i r (Ne.symm h)]
    have hr := hs (signFlip i) (fun _ => 1) (isSign_flip i) (fun _ => Or.inl rfl) E
    have hc := hs (fun _ => 1) (signFlip j) (fun _ => Or.inl rfl) (isSign_flip j) E
    rw [hrow, map_neg] at hr
    rw [hcol, map_neg] at hc
    change J E = J E i j • E
    ext r c
    by_cases hri : r = i
    · by_cases hcj : c = j
      · subst r
        subst c
        simp [E]
      · have h := congrArg (fun M : Matrix (Fin m) (Fin n) ℝ => M r c) hc
        simp [signs, signFlip, hcj] at h
        simp [E, single_apply_of_col_ne i r (Ne.symm hcj)]
        linarith
    · have h := congrArg (fun M : Matrix (Fin m) (Fin n) ℝ => M r c) hr
      simp [signs, signFlip, hri] at h
      simp [E, single_apply_of_row_ne (Ne.symm hri)]
      linarith
  by_cases hm : Nonempty (Fin m)
  · by_cases hn : Nonempty (Fin n)
    · obtain ⟨i₀⟩ := hm
      obtain ⟨j₀⟩ := hn
      let c := J (single i₀ j₀ 1) i₀ j₀
      refine ⟨c, fun X => ?_⟩
      have hb : ∀ i j, J (single i j 1) = c • single i j 1 := by
        intro i j
        have h := hp (Equiv.swap i₀ i) (Equiv.swap j₀ j) (single i₀ j₀ 1)
        rw [permute_single, Equiv.symm_swap, Equiv.symm_swap, Equiv.swap_apply_left, Equiv.swap_apply_left,
          hdiag i₀ j₀] at h
        have hscale : permute (Equiv.swap i₀ i) (Equiv.swap j₀ j) (c • single i₀ j₀ 1) =
            c • permute (Equiv.swap i₀ i) (Equiv.swap j₀ j) (single i₀ j₀ 1) := rfl
        rw [h, show J (single i₀ j₀ 1) i₀ j₀ = c from rfl, hscale, permute_single,
          Equiv.symm_swap, Equiv.symm_swap, Equiv.swap_apply_left, Equiv.swap_apply_left]
      have hX : X = ∑ i, ∑ j, X i j • single i j 1 := by
        simpa only [smul_single, smul_eq_mul, mul_one] using matrix_eq_sum_single X
      calc
        J X = ∑ i, ∑ j, X i j • J (single i j 1) := by
          conv_lhs => rw [hX]
          simp only [map_sum, map_smul]
        _ = c • X := by
          conv_rhs => rw [hX]
          simp only [hb, smul_sum, smul_comm c]
    · have : IsEmpty (Fin n) := not_nonempty_iff.mp hn
      exact ⟨0, fun _ => Subsingleton.elim _ _⟩
  · have : IsEmpty (Fin m) := not_nonempty_iff.mp hm
    exact ⟨0, fun _ => Subsingleton.elim _ _⟩

end TensorEngine
