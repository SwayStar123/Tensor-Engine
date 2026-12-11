import TensorEngine.Proofs.BorelFeedback.VarDim.Model
import Mathlib.Probability.Distributions.Gaussian.Basic

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {C : Type} [DecidableEq C] {M L : ℕ} (P : Program C M L)

private def pastCoord (k j : ℕ) : (Row k × ℝ) →L[ℝ] ℝ :=
  if h : j < k then
    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin k => ℝ) ⟨j,h⟩).comp
      (ContinuousLinearMap.fst ℝ (Row k) ℝ)
  else 0

private lemma pastCoord_apply (k j : ℕ) (z : Row k × ℝ) :
    pastCoord k j z = eg z.1 j := by
  by_cases h : j < k <;> simp [pastCoord, eg, h]

/-- With no opposite-class input, the conditional population kernel is a linear Gaussian append. -/
lemma forward_pop_step_linear (p : Scales) (k : ℕ)
    (h : ∀ j < k, cls P.mat P.tr j ≠ oppClass P.mat P.tr k) :
    ∃ A : (Row k × ℝ) →L[ℝ] Row (k+1),
      (P.pop p (k+1)).law = ((P.pop p k).law.prod (gaussianReal 0 1)).map A := by
  let φ := (P.pop p (k+1)).frozen
  let μ := (P.pop p k).law
  let R := retained P.mat P.tr p.σ φ μ (cls P.mat P.tr k)
  let c := cStar P.mat P.tr p.σ φ μ
  let s := √(qStar P.mat P.tr p.σ φ μ)
  let last : (Row k × ℝ) →L[ℝ] ℝ :=
    (∑ j ∈ R, c j • pastCoord k j) + s • ContinuousLinearMap.snd ℝ (Row k) ℝ
  let A : (Row k × ℝ) →L[ℝ] Row (k+1) :=
    ContinuousLinearMap.pi (Fin.lastCases last (fun j => pastCoord k j))
  have hp : retained P.mat P.tr p.σ φ μ (oppClass P.mat P.tr k) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro j hj
    obtain ⟨hj,hcls,_⟩ := mem_retained_iff.1 hj
    exact h j hj hcls
  refine ⟨A, ?_⟩
  change (μ.prod (gaussianReal 0 1)).map (stepRow P.mat P.tr p.σ φ p.γ μ) = _
  congr 1
  funext z j
  refine Fin.lastCases ?_ (fun i => ?_) j
  · simp only [A, ContinuousLinearMap.pi_apply, Fin.lastCases_last, stepRow, Fin.snoc_last,
      meanStar, hp, Finset.sum_empty, add_zero, last, add_apply,
      _root_.sum_apply, smul_apply, smul_eq_mul, pastCoord_apply,
      R,c,s]
    rfl
  · simp [A, stepRow, pastCoord_apply, eg, i.isLt]

/-- Gaussianity and centering are population facts; no empirical-rank input is needed. -/
lemma forward_pop_gaussian_centered (p : Scales) (K : ℕ)
    (h : ∀ k < K, ∀ j < k, cls P.mat P.tr j ≠ oppClass P.mat P.tr k) :
    ∀ k ≤ K, IsGaussian (P.pop p k).law ∧ ∫ u, u ∂(P.pop p k).law = 0 := by
  intro k
  induction k with
  | zero =>
    intro _
    have he : (P.pop p 0).law = Measure.dirac (0 : Row 0) := by
      change Measure.dirac (Fin.elim0 : Row 0) = _
      rw [Subsingleton.elim (Fin.elim0 : Row 0) 0]
    rw [he, integral_dirac]
    exact ⟨inferInstance, rfl⟩
  | succ k ih =>
    intro hk
    have hk' : k < K := hk
    obtain ⟨hg,hmean⟩ := ih hk'.le
    let _ : IsGaussian (P.pop p k).law := hg
    obtain ⟨A,hA⟩ := forward_pop_step_linear P p k (h k hk')
    have hi : Integrable id (P.pop p k).law := IsGaussian.integrable_id
    have hz : Integrable id (gaussianReal 0 1) := IsGaussian.integrable_id
    rw [hA]
    refine ⟨inferInstance, ?_⟩
    change (∫ u, id u ∂Measure.map A _) = 0
    rw [integral_map A.measurable.aemeasurable continuous_id.aestronglyMeasurable]
    change (∫ x, A x ∂((P.pop p k).law.prod (gaussianReal 0 1))) = 0
    rw [integral_continuousLinearMap_prod hi hz]
    rw [ContinuousLinearMap.integral_comp_id_comm hi,
      ContinuousLinearMap.integral_comp_id_comm hz]
    simp [hmean, integral_id_gaussianReal]
    change A (0 : Row k × ℝ) + A 0 = 0
    rw [map_zero, add_zero]

/-- The finite-dimensional norm convention used by the VarDim Gaussian result. -/
lemma forward_pop_euclidean_centered (p : Scales) (K : ℕ)
    (h : ∀ k < K, ∀ j < k, cls P.mat P.tr j ≠ oppClass P.mat P.tr k) :
    ∀ k ≤ K, IsGaussian (Measure.map (WithLp.toLp 2) (P.pop p k).law) ∧
      ∀ j : Fin k, ∫ u, u j ∂(P.pop p k).law = 0 := by
  intro k hk
  obtain ⟨hG,hm⟩ := forward_pop_gaussian_centered P p K h k hk
  let _ : IsGaussian (P.pop p k).law := hG
  constructor
  · let e := (PiLp.continuousLinearEquiv 2 ℝ (fun _ : Fin k => ℝ)).symm
    change IsGaussian ((P.pop p k).law.map e)
    infer_instance
  · intro j
    let L := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin k => ℝ) j
    change (∫ u, L u ∂(P.pop p k).law) = 0
    rw [ContinuousLinearMap.integral_comp_id_comm IsGaussian.integrable_id L, hm, map_zero]

end TensorEngine.BorelFeedback.VarDim
