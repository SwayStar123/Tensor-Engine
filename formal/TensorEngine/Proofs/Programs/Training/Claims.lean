/- The stage-4 (one training step) results bundled in the exact form of the claims in
   `tensor_engine/claims/programs.py` (`training_step_exact`, `training_step_mup_limit`,
   `training_step_ntk_contrast`), so that `Proofs/Programs.lean` proves each `<claim>_identity` in one line. -/
import TensorEngine.Proofs.Programs.Training.Law

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- Exact finite-width algebra of one SGD step (every width, every weight value). -/
theorem training_step_exact :
    (∀ {n d : ℕ} (φ φ' ℓ dloss : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (ξ : Fin d → ℝ),
      HasDerivAt ℓ (dloss (out φ m U v ξ)) (out φ m U v ξ) →
      (∀ i, HasDerivAt (fun t => ℓ (out φ m U (fun k => v k + if k = i then t else 0) ξ))
          (gradV φ m (chi φ dloss m U v ξ) U ξ i) 0) ∧
      ((∀ x, HasDerivAt φ (φ' x) x) → ∀ i j,
        HasDerivAt (fun t => ℓ (out φ m (fun k l => U k l + if k = i ∧ l = j then t else 0) v ξ))
          (gradU φ' m (chi φ dloss m U v ξ) U v ξ i j) 0)) ∧
    (∀ {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (m lrU lrV : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
        (ξ ξ' : Fin d → ℝ),
      (∀ i, hidAfter φ φ' dloss m lrU U v ξ ξ' i
          = hid U ξ' i - lrU * chi φ dloss m U v ξ * m * gram ξ ξ' * (v i * φ' (hid U ξ i))) ∧
      outAfter φ φ' dloss m lrU lrV U v ξ ξ'
        = (∑ i, (v i - lrV * chi φ dloss m U v ξ * m * φ (hid U ξ i))
            * φ (hid U ξ' i - lrU * chi φ dloss m U v ξ * m * gram ξ ξ' * (v i * φ' (hid U ξ i)))) * m) ∧
    (∀ {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (η : ℝ) (E : Fin n → Fin (d + 1) → ℝ) (ξ ξ' : Fin d → ℝ),
      outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Ue E) (ve E) ξ ξ'
          = (∑ i, stepMap φ φ' η (chi φ dloss (1 / n) (Ue E) (ve E) ξ) ξ ξ' (E i)) / n ∧
      ∀ i, hidAfter φ φ' dloss (1 / n) (η * n) (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i
          = -(η * chi φ dloss (1 / n) (Ue E) (ve E) ξ * gram ξ ξ') * (vrow (E i) * φ' (hrow ξ (E i)))) := by
  refine ⟨fun φ φ' ℓ dloss m U v ξ hℓ => ⟨fun i => gradV_hasDerivAt φ ℓ dloss m U v ξ hℓ i,
      fun hφ i j => gradU_hasDerivAt φ φ' hφ ℓ dloss m U v ξ hℓ i j⟩,
    fun φ φ' dloss m lrU lrV U v ξ ξ' => ⟨fun i => hidAfter_eq φ φ' dloss m lrU U v ξ ξ' i,
      outAfter_eq φ φ' dloss m lrU lrV U v ξ ξ'⟩,
    fun φ φ' dloss η E ξ ξ' => ⟨outAfter_mup φ φ' dloss η E ξ ξ', fun i => featureChange_mup φ φ' dloss η E ξ ξ' i⟩⟩

/-- The μP limit of one SGD step (TP4), in probability as n → ∞. -/
theorem training_step_mup_limit :
    ∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ M η : ℝ) (ξ ξ' : Fin d → ℝ),
      (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → Measurable φ' → (∀ x, |φ' x| ≤ M) → ContinuousAt dloss 0 →
      CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => chi φ dloss (1 / n) (Ue E) (ve E) ξ) (dloss 0) ∧
      CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Ue E) (ve E) ξ ξ')
          (outLimit φ φ' η (dloss 0) ξ ξ') ∧
      CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => Ops.meanSquare n
            (fun i => hidAfter φ φ' dloss (1 / n) (η * n) (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i))
          ((η * dloss 0 * gram ξ ξ') ^ 2 * ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d)) ∧
      ((∀ x, φ' x ≠ 0) → η * dloss 0 * gram ξ ξ' ≠ 0 →
        0 < (η * dloss 0 * gram ξ ξ') ^ 2 * ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d)) ∧
      outLimit φ φ' η (dloss 0) ξ ξ'
        = ∫ z, limF φ φ' η (dloss 0) (gram ξ ξ') z ∂((stdPi (d + 1)).map (rowZ ξ ξ')) ∧
      HasGaussianLaw (rowZ ξ ξ') (stdPi (d + 1)) ∧
      (∀ a, ∫ r, rowZ ξ ξ' r a ∂(stdPi (d + 1)) = 0) ∧
      (∀ a b, cov[fun r => rowZ ξ ξ' r a, fun r => rowZ ξ ξ' r b; stdPi (d + 1)] = zCov ξ ξ' a b) := by
  intro d φ φ' dloss Lφ M η ξ ξ' hφ hφ' hM hℓ
  exact ⟨chi_limit hφ hℓ ξ, outAfter_limit hφ hφ' hM hℓ η ξ ξ', featureChange_limit hφ hφ' hM hℓ η ξ ξ',
    fun hne hc => featureChange_limit_pos hφ' hM hne hc ξ, outLimit_eq_map (continuous_of_lip hφ) hφ' η _ ξ ξ',
    rowZ_hasGaussianLaw ξ ξ', rowZ_integral ξ ξ', rowZ_cov ξ ξ'⟩

/-- NTK contrast: readout 1/√n, learning rate η: the feature change carries n^(-1/2) and its mean square
    vanishes in probability (bounded loss derivative). -/
theorem training_step_ntk_contrast :
    ∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (M B η : ℝ) (ξ ξ' : Fin d → ℝ),
      Measurable φ' → (∀ x, |φ' x| ≤ M) → (∀ x, |dloss x| ≤ B) →
      (∀ (n : ℕ) (E : Fin n → Fin (d + 1) → ℝ) (i : Fin n),
        hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i
          = -(η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') * (1 / Real.sqrt n)
              * (vrow (E i) * φ' (hrow ξ (E i)))) ∧
      CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => Ops.meanSquare n
            (fun i => hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i))
          0 := by
  intro d φ φ' dloss M B η ξ ξ' hφ' hM hB
  exact ⟨fun n E i => featureChange_ntk φ φ' dloss η E ξ ξ' i,
    featureChange_ntk_limit hφ' hM hB η ξ ξ'⟩

end TensorEngine.Programs.Training
