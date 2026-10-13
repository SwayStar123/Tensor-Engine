/- The stage-4 (one training step) results bundled in the exact form of the claims in
   `tensor_engine/claims/programs.py` (`training_step_exact`, `training_step_mup_limit`,
   `training_step_ntk_contrast`, `training_multistep_mup_limit`,
   `training_adam_step_limit`), so that `Proofs/Programs.lean` proves each `<claim>_identity` in one line. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Law
import TensorEngine.Proofs.Programs.Training.Adam
import TensorEngine.Proofs.Programs.Training.NTK
import TensorEngine.Proofs.Programs.Training.AdamT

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
      (0 < ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d) → η * dloss 0 * gram ξ ξ' ≠ 0 →
        0 < (η * dloss 0 * gram ξ ξ') ^ 2 * ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d)) ∧
      (∀ c, ξ ≠ 0 → c ≠ 0 →
        0 < c ^ 2 * ∫ u, Ops.reluVjp 1 (hinit ξ u) ^ 2 ∂(stdPi d)) ∧
      (∀ c, c ≠ 0 → 0 < c ^ 2 * ∫ u, Ops.siluVjp 1 (hinit ξ u) ^ 2 ∂(stdPi d)) ∧
      (∀ c, c ≠ 0 → 0 < c ^ 2 * ∫ u, Gelu.geluD (hinit ξ u) ^ 2 ∂(stdPi d)) ∧
      outLimit φ φ' η (dloss 0) ξ ξ'
        = ∫ z, limF φ φ' η (dloss 0) (gram ξ ξ') z ∂((stdPi (d + 1)).map (rowZ ξ ξ')) ∧
      HasGaussianLaw (rowZ ξ ξ') (stdPi (d + 1)) ∧
      (∀ a, ∫ r, rowZ ξ ξ' r a ∂(stdPi (d + 1)) = 0) ∧
      (∀ a b, cov[fun r => rowZ ξ ξ' r a, fun r => rowZ ξ ξ' r b; stdPi (d + 1)] = zCov ξ ξ' a b) ∧
      (∀ ν : Measure (Fin 3 → ℝ), IsGaussian ν → (∀ a, ∫ z, z a ∂ν = 0) →
        (∀ a b, cov[fun z => z a, fun z => z b; ν] = zCov ξ ξ' a b) →
        outLimit φ φ' η (dloss 0) ξ ξ' = ∫ z, limF φ φ' η (dloss 0) (gram ξ ξ') z ∂ν) := by
  intro d φ φ' dloss Lφ M η ξ ξ' hφ hφ' hM hℓ
  exact ⟨chi_limit hφ hℓ ξ, outAfter_limit hφ hφ' hM hℓ η ξ ξ', featureChange_limit hφ hφ' hM hℓ η ξ ξ',
    fun hpos hc => mul_pos (by positivity) hpos, fun c hξ hc => relu_featureChange_limit_pos ξ hξ hc,
    fun c hc => silu_featureChange_limit_pos ξ hc, fun c hc => gelu_featureChange_limit_pos ξ hc,
    outLimit_eq_map (continuous_of_lip hφ) hφ' η _ ξ ξ',
    rowZ_hasGaussianLaw ξ ξ', rowZ_integral ξ ξ', rowZ_cov ξ ξ',
    fun ν hν hm hc => outLimit_eq_gaussian (continuous_of_lip hφ) hφ' η _ ξ ξ' ν hm hc⟩

/-- NTK contrast: readout 1/√n, learning rate η: the feature change carries n^(-1/2) and its mean square
    vanishes in probability (any continuous loss derivative: the NTK output at init is tight). -/
theorem training_step_ntk_contrast :
    ∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ M η : ℝ) (ξ ξ' : Fin d → ℝ),
      (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → Measurable φ' → (∀ x, |φ' x| ≤ M) → Continuous dloss →
      (∀ (n : ℕ) (E : Fin n → Fin (d + 1) → ℝ) (i : Fin n),
        hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i
          = -(η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') * (1 / Real.sqrt n)
              * (vrow (E i) * φ' (hrow ξ (E i)))) ∧
      CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => Ops.meanSquare n
            (fun i => hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i))
          0 := by
  intro d φ φ' dloss Lφ M η ξ ξ' hφ hφ' hM hℓ
  exact ⟨fun n E i => featureChange_ntk φ φ' dloss η E ξ ξ' i,
    featureChange_ntk_limit_cont hφ hφ' hM hℓ η ξ ξ'⟩

/-- T μP SGD steps on one training input (TP4), in probability. -/
theorem training_multistep_mup_limit :
    ∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ Lφ' η : ℝ) (ξ ξ' : Fin d → ℝ),
      (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → (∀ x y, |φ' x - φ' y| ≤ Lφ' * |x - y|) → Continuous dloss →
      (∀ t, thetaStar φ φ' dloss η ξ t
          = dloss (∫ r, fRow φ φ' η ξ t (thetaStar φ φ' dloss η ξ) r ∂(stdPi (d + 1)))) ∧
      thetaStar φ φ' dloss η ξ 0 = dloss 0 ∧
      (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) (i : Fin n),
        hid (traj φ φ' dloss η ξ E t).1 ξ i = (rs φ φ' η ξ ξ' t (chiHat φ φ' dloss η ξ E) (E i)).1 ∧
        hid (traj φ φ' dloss η ξ E t).1 ξ' i = (rs φ φ' η ξ ξ' t (chiHat φ φ' dloss η ξ E) (E i)).2.1 ∧
        (traj φ φ' dloss η ξ E t).2 i = (rs φ φ' η ξ ξ' t (chiHat φ φ' dloss η ξ E) (E i)).2.2) ∧
      (∀ t, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHat φ φ' dloss η ξ E t)
          (thetaStar φ φ' dloss η ξ t)) ∧
      (∀ t, CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => out φ (1 / n) (traj φ φ' dloss η ξ E t).1 (traj φ φ' dloss η ξ E t).2 ξ')
          (∫ r, (rs φ φ' η ξ ξ' t (thetaStar φ φ' dloss η ξ) r).2.2
              * φ (rs φ φ' η ξ ξ' t (thetaStar φ φ' dloss η ξ) r).2.1 ∂(stdPi (d + 1)))) ∧
      (∀ t, CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => Ops.meanSquare n (fun i => hid (traj φ φ' dloss η ξ E t).1 ξ' i - hid (Ue E) ξ' i))
          (∫ r, ((rs φ φ' η ξ ξ' t (thetaStar φ φ' dloss η ξ) r).2.1 - hrow ξ' r) ^ 2 ∂(stdPi (d + 1)))) ∧
      ∫ r, (rs φ φ' η ξ ξ' 1 (thetaStar φ φ' dloss η ξ) r).2.2
          * φ (rs φ φ' η ξ ξ' 1 (thetaStar φ φ' dloss η ξ) r).2.1 ∂(stdPi (d + 1))
        = outLimit φ φ' η (dloss 0) ξ ξ' := by
  intro d φ φ' dloss Lφ Lφ' η ξ ξ' hφ hφ' hℓ
  exact ⟨thetaStar_eq φ φ' dloss η ξ, thetaStar_zero hφ η ξ,
    fun E t i => traj_rows φ φ' dloss η ξ ξ' E t i, chiHat_limit hφ hφ' hℓ η ξ,
    out_traj_limit hφ hφ' hℓ η ξ ξ', feature_traj_limit hφ hφ' hℓ η ξ ξ', out_one_step_limit_eq hφ η ξ ξ'⟩

/-- One μP Adam step (first step: u = g / (|g| + ε)), in probability. -/
theorem training_adam_step_limit :
    ∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ M β₁ β₂ ε η : ℝ) (ξ ξ' : Fin d → ℝ),
      (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → Measurable φ' → (∀ x, |φ' x| ≤ M) → ContinuousAt dloss 0 →
      β₁ ≠ 1 → β₂ ≠ 1 → 0 < ε →
      (∀ g, adamFirst β₁ β₂ ε g = adamDir ε g) ∧
      (∀ x y, |adamDir ε x - adamDir ε y| ≤ 1 / ε * |x - y|) ∧
      (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ),
        out φ (1 / n) (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ)
            (adamV φ dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ'
          = (∑ i, adamMap φ φ' η ε (chi φ dloss (1 / n) (Ue E) (ve E) ξ) ξ ξ' (E i)) / n ∧
        ∀ i, hid (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ' i
          = hrow ξ' (E i) + adamFeat φ' η ε (chi φ dloss (1 / n) (Ue E) (ve E) ξ) ξ ξ' (E i)) ∧
      CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => out φ (1 / n) (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ)
            (adamV φ dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ')
          (∫ r, adamMap φ φ' η ε (dloss 0) ξ ξ' r ∂(stdPi (d + 1))) ∧
      CvP (fun n => Limits.weightLaw n (d + 1))
          (fun n E => Ops.meanSquare n
            (fun i => hid (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ' i - hid (Ue E) ξ' i))
          (∫ r, adamFeat φ' η ε (dloss 0) ξ ξ' r ^ 2 ∂(stdPi (d + 1))) := by
  intro d φ φ' dloss Lφ M β₁ β₂ ε η ξ ξ' hφ hφ' hM hℓ hβ₁ hβ₂ hε
  exact ⟨adamFirst_eq hβ₁ hβ₂ ε, adamDir_lip hε,
    fun E => ⟨adam_out_eq φ φ' dloss hβ₁ hβ₂ η ε E ξ ξ', fun i => adamU_hid φ φ' dloss hβ₁ hβ₂ η ε E ξ ξ' i⟩,
    adam_out_limit hφ hφ' hM hℓ hβ₁ hβ₂ hε η ξ ξ', adam_feature_limit hφ hφ' hM hℓ hβ₁ hβ₂ hε η ξ ξ'⟩

/-- T μP SGD steps on a fixed batch (one loss gradient per (step, sample)), φ' Lipschitz or relu-type. -/
theorem training_batch_sgd_limit :
    ∀ {d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (Lφ η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ),
      (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → (∀ b, Continuous (dloss b)) →
      (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) (i : Fin n),
        (trajB φ φ' dloss η B ξs E t).1 i = (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).1 ∧
        (trajB φ φ' dloss η B ξs E t).2 i = (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).2) ∧
      (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (p : ℕ), chiHatB φ φ' dloss η B ξs E p
        = dloss (p % B) ((∑ i, fRowB φ φ' η B ξs p (chiHatB φ φ' dloss η B ξs E) (E i)) / n)) ∧
      (∀ p, thetaStarB φ φ' dloss η B ξs p
        = dloss (p % B) (∫ r, fRowB φ φ' η B ξs p (thetaStarB φ φ' dloss η B ξs) r ∂(stdPi (d + 1)))) ∧
      (∀ x : Fin d → ℝ, x ≠ 0 → stdPi (d + 1) {r | hu (Fin.init r) x = 0} = 0) ∧
      ((∃ L', ∀ x y, |φ' x - φ' y| ≤ L' * |x - y|) ∨
        (Measurable φ' ∧ ∃ M L', (∀ x, |φ' x| ≤ M) ∧ 0 ≤ L' ∧
          (∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|) ∧
          (∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|) ∧
          (∀ s b, b < B →
            stdPi (d + 1) {r | hu (rsB φ φ' η B ξs s (thetaStarB φ φ' dloss η B ξs) r).1 (ξs b) = 0} = 0)) →
        (∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p)
            (thetaStarB φ φ' dloss η B ξs p)) ∧
        (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
            (fun n E => out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2 x)
            (∫ r, (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).2
              * φ (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
        (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
            (fun n E => Ops.meanSquare n (fun i => hid (trajB φ φ' dloss η B ξs E t).1 x i - hid (Ue E) x i))
            (∫ r, (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
              ∂(stdPi (d + 1))))) := by
  intro d φ φ' dloss Lφ η B ξs hφ hℓ
  refine ⟨fun E t i => trajB_rows φ φ' dloss η ξs E t i, fun E p => chiHatB_eq φ φ' dloss η ξs E p,
    progStar_eq _ _ (fRowB_congr φ φ' η B ξs), noAtom_zero, fun h => ?_⟩
  rcases h with ⟨L', hφ'⟩ | ⟨hm, M, L', hM, hL', hpos, hneg, hatom⟩
  · exact batchSGD_limit hφ hφ' hℓ η ξs
  · exact batchSGD_limit_jump hφ hm hM hL' hpos hneg hℓ η ξs hatom

/-- T μP Adam steps on a fixed batch (bias-corrected EMA moments, ε > 0), φ' Lipschitz or relu-type. -/
theorem training_adam_multistep_limit :
    ∀ {d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (Lφ η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ),
      (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → (∀ b, Continuous (dloss b)) →
      0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < ε →
      (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) (i : Fin n),
        (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U i
          = (rsA φ φ' η ε β₁ β₂ B ξs t (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)).u ∧
        (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v i
          = (rsA φ φ' η ε β₁ β₂ B ξs t (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)).v ∧
        (∀ j, (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).mU i j
          = (rsA φ φ' η ε β₁ β₂ B ξs t (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)).m j / n) ∧
        (∀ j, (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).wU i j
          = (rsA φ φ' η ε β₁ β₂ B ξs t (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)).N j ^ 2 / n ^ 2)) ∧
      (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (p : ℕ), chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p
        = dloss (p % B) ((∑ i, fRowA φ φ' η ε β₁ β₂ B ξs p (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)) / n)) ∧
      (∀ p, thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p = dloss (p % B)
        (∫ r, fRowA φ φ' η ε β₁ β₂ B ξs p (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r ∂(stdPi (d + 1)))) ∧
      (∀ (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) (j : Fin d),
        |(rsA φ φ' η ε β₁ β₂ B ξs t θ r).m j| ≤ momK β₁ β₂ t * (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j) ∧
      ((∃ L', ∀ x y, |φ' x - φ' y| ≤ L' * |x - y|) ∨
        (Measurable φ' ∧ ∃ M L', (∀ x, |φ' x| ≤ M) ∧ 0 ≤ L' ∧
          (∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|) ∧
          (∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|) ∧
          (∀ s b, b < B → stdPi (d + 1)
            {r | hu (rsA φ φ' η ε β₁ β₂ B ξs s (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u (ξs b) = 0} = 0)) →
        (∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
            (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p)) ∧
        (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
            (fun n E => out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U
              (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x)
            (∫ r, (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).v
              * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x)
              ∂(stdPi (d + 1)))) ∧
        (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
            (fun n E => Ops.meanSquare n
              (fun i => hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i - hid (Ue E) x i))
            (∫ r, (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x
              - hu (Fin.init r) x) ^ 2 ∂(stdPi (d + 1))))) := by
  intro d φ φ' dloss Lφ η ε β₁ β₂ B ξs hφ hℓ hβ₁ hβ₁lt hβ₂ hβ₂' hε
  have hβ₁' : β₁ ≤ 1 := hβ₁lt.le
  refine ⟨fun E t i => ?_, fun E p => chiHatA_eq φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E p,
    progStar_eq _ _ (fRowA_congr φ φ' η ε β₁ β₂ B ξs),
    fun t θ r j => ((rsA_moment_bound φ φ' (η := η) (ε := ε) hβ₁ hβ₁' hβ₂ hβ₂' B ξs t θ r).1 j).2,
    fun h => ?_⟩
  · obtain ⟨h1, h2, h3, -, h5, -⟩ := trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E t i
    exact ⟨h1, h5, h2, h3⟩
  rcases h with ⟨L', hφ'⟩ | ⟨hm, M, L', hM, hL', hpos, hneg, hatom⟩
  · exact adamT_limit hφ hφ' hℓ hβ₁ hβ₁' hβ₂ hβ₂' hε ξs
  · exact adamT_limit_jump hφ hm hM hL' hpos hneg hℓ hβ₁ hβ₁' hβ₂ hβ₂' hε ξs hatom

end TensorEngine.Programs.Training
