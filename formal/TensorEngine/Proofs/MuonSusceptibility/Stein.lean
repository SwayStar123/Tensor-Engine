import TensorEngine.Proofs.MuonSusceptibility.Gram
import TensorEngine.Proofs.MuonSusceptibility.Symmetry

open Matrix MeasureTheory Finset

namespace TensorEngine.MuonSusceptibility

variable {m n : ℕ}

private abbrev Mat (m n : ℕ) := Matrix (Fin m) (Fin n) ℝ

private theorem frobPair_single (X : Mat m n) (i : Fin m) (j : Fin n) :
    frobPair X (single i j 1) = X i j := by
  rw [frobPair_eq_sum, ← Fintype.sum_prod_type']
  simp [single, mul_ite, ← Prod.mk_inj, -Prod.mk.injEq]

private theorem score_integrable {μ : Measure (Mat m n)} {T : Mat m n → Mat m n}
    (hi : ∀ i j r c, Integrable (fun X => T X i j * X r c) μ) (H : Mat m n) (i : Fin m) (j : Fin n) :
    Integrable (fun X => T X i j * frobPair X H) μ := by
  simp only [frobPair_eq_sum, mul_sum, ← mul_assoc]
  exact integrable_finsetSum _ fun r _ =>
    integrable_finsetSum _ fun c _ => (hi i j r c).mul_const (H r c)

private theorem score_change_variables {μ : Measure (Mat m n)} {T : Mat m n → Mat m n}
    (hi : ∀ i j r c, Integrable (fun X => T X i j * X r c) μ)
    (A : Mat m n → Mat m n) (hm : Measurable A) (hμ : Measure.map A μ = μ)
    (hpair : ∀ X H, frobPair (A X) (A H) = frobPair X H) (H : Mat m n) (i : Fin m) (j : Fin n) :
    (∫ X, T X i j * frobPair X (A H) ∂μ) = ∫ X, T (A X) i j * frobPair X H ∂μ := by
  conv_lhs => rw [← hμ]
  rw [integral_map hm.aemeasurable (by
    rw [hμ]
    exact (score_integrable hi (A H) i j).1)]
  simp_rw [hpair]

private theorem stein_scalar {μ : Measure (Mat m n)} (hμ : SignedInvariant μ)
    (k : ℕ) (ε σ : ℝ) (J : Mat m n →ₗ[ℝ] Mat m n)
    (hi : ∀ i j r c, Integrable (fun X => readout k ε X i j * X r c) μ)
    (hstein : SteinIdentity μ (readout k ε) σ J) :
    ∃ c : ℝ, ∀ H, J H = c • H := by
  apply signed_permutation_commutant_identity_holds m n J
  · intro s t hs ht H
    have hm : Measurable (signs s t : Mat m n → Mat m n) := by
      apply Matrix.measurable_iff.mpr
      intro i j
      exact (measurable_const.mul Matrix.measurable_apply).mul_const _
    have hP : (diagonal s)ᵀ * diagonal s = 1 := by simpa using sign_orthogonal hs
    have hQ : diagonal t * (diagonal t)ᵀ = 1 := by simpa using sign_orthogonal ht
    have hread (X : Mat m n) : readout k ε (signs s t X) = signs s t (readout k ε X) := by
      rw [signs_mul, signs_mul, readout_equivariant _ _ _ _ _ hP hQ]
    ext i j
    rw [hstein, score_change_variables hi _ hm (hμ.1 s t hs ht)
      (by
        intro X H'
        simpa only [signs_mul] using frobPair_ortho X H' _ _ hP hQ)]
    have hentry (X : Mat m n) : readout k ε (signs s t X) i j = s i * readout k ε X i j * t j :=
      congrArg (fun M : Mat m n => M i j) (hread X)
    simp_rw [hentry]
    change _ = s i * J H i j * t j
    rw [hstein H i j]
    simp_rw [show ∀ X : Mat m n, s i * readout k ε X i j * t j * frobPair X H =
      (s i * t j) * (readout k ε X i j * frobPair X H) by
        intro X
        ring]
    rw [integral_const_mul]
    ring
  · intro π τ H
    have hm : Measurable (permute π τ : Mat m n → Mat m n) :=
      Matrix.measurable_iff.mpr fun _ _ => Matrix.measurable_apply
    have hP := perm_orthogonal π
    have hQ := mul_eq_one_comm.mp (perm_orthogonal (τ⁻¹))
    have hread (X : Mat m n) : readout k ε (permute π τ X) = permute π τ (readout k ε X) := by
      rw [permute_mul, permute_mul, readout_equivariant _ _ _ _ _ hP hQ]
    ext i j
    rw [hstein, score_change_variables hi _ hm (hμ.2 π τ)
      (by
        intro X H'
        simpa only [permute_mul] using frobPair_ortho X H' _ _ hP hQ)]
    have hentry (X : Mat m n) : readout k ε (permute π τ X) i j = readout k ε X (π i) (τ j) :=
      congrArg (fun M : Mat m n => M i j) (hread X)
    simp_rw [hentry]
    exact (hstein H (π i) (τ j)).symm

end TensorEngine.MuonSusceptibility

namespace TensorEngine
open MuonSusceptibility

theorem ns_isotropic_stein_identity_holds : ns_isotropic_stein_identity := by
  intro m n k ε σ μ _ J hε hσ hμ hnz hi hstein
  obtain ⟨c, hc⟩ := stein_scalar hμ k ε σ J hi hstein
  refine ⟨c, ?_, hc⟩
  have hint : Integrable (fun X : Mat m n => frobPair (readout k ε X) X) μ := by
    simp only [frobPair_eq_sum]
    exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hi i j i j
  have hnonneg (X : Mat m n) : 0 ≤ frobPair (readout k ε X) X := by
    by_cases h : X = 0
    · simp [h, frobPair]
    · exact (readout_alignment k ε X hε h).le
  have hp := (integral_pos_iff_support_of_nonneg hnonneg hint).2
    (lt_of_lt_of_le hnz (measure_mono fun X hX => (readout_alignment k ε X hε hX).ne'))
  by_contra! h
  have hdiag (i : Fin m) (j : Fin n) : (∫ X, readout k ε X i j * X i j ∂μ) ≤ 0 := by
    have he := hstein (single i j 1) i j
    rw [hc, Matrix.smul_apply, smul_eq_mul, single_apply_same, mul_one] at he
    simp_rw [frobPair_single] at he
    rw [eq_div_iff (pow_ne_zero _ hσ.ne')] at he
    rw [← he]
    exact mul_nonpos_of_nonpos_of_nonneg h (sq_nonneg _)
  have he : (∫ X, frobPair (readout k ε X) X ∂μ) = ∑ i, ∑ j, ∫ X, readout k ε X i j * X i j ∂μ := by
    simp only [frobPair_eq_sum]
    rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ fun j _ => hi i j i j)]
    exact sum_congr rfl fun i _ => integral_finsetSum _ fun j _ => hi i j i j
  rw [he] at hp
  exact hp.not_ge (sum_nonpos fun i _ => sum_nonpos fun j _ => hdiag i j)

end TensorEngine
