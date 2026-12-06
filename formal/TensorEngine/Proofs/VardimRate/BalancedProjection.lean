import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import TensorEngine.Proofs.VardimReal.UniformNet

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} (S : Spec C) (n : C → ℕ)

/-- Raw weights whose normalized blocks lie in the spectral ball, in the product Frobenius metric. -/
def spectralSeedBall (R : ℝ) : Set (EuclideanSpace ℝ (WIdx S n)) :=
  {x | WithLp.ofLp x ∈ operatorEvent S n (Kstar R ((S.M : ℝ) + 1))}

/-- Frobenius projection onto all the normalized block constraints of P72 Lemma 9. -/
def spectralProjection (R : ℝ) (x : EuclideanSpace ℝ (WIdx S n)) : EuclideanSpace ℝ (WIdx S n) :=
  Classical.epsilon fun y => y ∈ spectralSeedBall S n R ∧
    ‖x - y‖ = ⨅ z : spectralSeedBall S n R, ‖x - z.val‖

/-- Each block constraint is closed and convex and contains the zero matrix. -/
theorem spectralSeedBall_geometry (R : ℝ) :
    (spectralSeedBall S n R).Nonempty ∧ IsClosed (spectralSeedBall S n R) ∧
      Convex ℝ (spectralSeedBall S n R) := by
  let K := Kstar R ((S.M : ℝ) + 1)
  -- At a fixed input, the normalized block output is linear in the raw seed.
  let block (w : Fin S.M) (v : Vec (n (S.source w))) :
      EuclideanSpace ℝ (WIdx S n) →ₗ[ℝ] Vec (n (S.target w)) :=
    { toFun := fun x => linearE (factor S n w) (matrix S x.ofLp w) v
      map_add' := by
        intro x y
        ext i
        simp only [linearE_apply, matrix, WithLp.ofLp_add, Pi.add_apply, PiLp.add_apply,
          add_mul, Finset.sum_add_distrib]
      map_smul' := by
        intro a x
        ext i
        simp only [RingHom.id_apply, linearE_apply, matrix, WithLp.ofLp_smul, Pi.smul_apply,
          PiLp.smul_apply, smul_eq_mul, mul_assoc, ← Finset.mul_sum] }
  -- Each operator bound is the preimage of an output ball of radius K times the input norm.
  have hball : spectralSeedBall S n R = ⋂ (w : Fin S.M) (v : Vec (n (S.source w))),
      (block w v) ⁻¹' Metric.closedBall 0 (K * ‖v‖) := by
    ext x
    change (∀ w v, ‖block w v x‖ ≤ K * ‖v‖) ↔ _
    simp only [Set.mem_iInter, Set.mem_preimage, mem_closedBall_zero_iff]
  refine ⟨⟨0, ?_⟩, ?_, ?_⟩
  · change ∀ w v, ‖block w v 0‖ ≤ K * ‖v‖
    intro w v
    rw [map_zero, norm_zero]
    exact mul_nonneg (Kstar_nonneg R _) (norm_nonneg v)
  · rw [hball]
    exact isClosed_iInter fun w => isClosed_iInter fun v =>
      Metric.isClosed_closedBall.preimage (block w v).continuous_of_finiteDimensional
  · rw [hball]
    exact convex_iInter₂ fun w v => (convex_closedBall 0 _).linear_preimage (block w v)

/-- The nearest-point selector attains the Frobenius distance to the spectral ball. -/
theorem spectralProjection_minimizes (R : ℝ) (x : EuclideanSpace ℝ (WIdx S n)) :
    spectralProjection S n R x ∈ spectralSeedBall S n R ∧
      ‖x - spectralProjection S n R x‖ = ⨅ z : spectralSeedBall S n R, ‖x - z.val‖ := by
  obtain ⟨hne, hclosed, hconv⟩ := spectralSeedBall_geometry S n R
  exact Classical.epsilon_spec (exists_norm_eq_iInf_of_complete_convex hne hclosed.isComplete hconv x)

/-- P72 Lemma 9 uses the same nonexpansive projection for every use of a raw matrix. -/
theorem spectralProjection_retraction (R : ℝ) :
    LipschitzWith 1 (spectralProjection S n R) ∧
      Set.EqOn (spectralProjection S n R) id (spectralSeedBall S n R) := by
  let P := spectralProjection S n R
  have hnormal (x : EuclideanSpace ℝ (WIdx S n)) :
      ∀ z ∈ spectralSeedBall S n R, inner ℝ (x - P x) (z - P x) ≤ 0 := by
    obtain ⟨hx, hmin⟩ := spectralProjection_minimizes S n R x
    exact (norm_eq_iInf_iff_real_inner_le_zero (spectralSeedBall_geometry S n R).2.2 hx).mp hmin
  change LipschitzWith 1 P ∧ Set.EqOn P id (spectralSeedBall S n R)
  constructor
  · apply LipschitzWith.mk_one
    intro x y
    simp only [dist_eq_norm]
    by_cases h : P x = P y
    · rw [h, sub_self, norm_zero]
      exact norm_nonneg _
    -- Test each minimizer against the other and orient both inequalities along P x - P y.
    have hx := hnormal x (P y) (spectralProjection_minimizes S n R y).1
    have hy := hnormal y (P x) (spectralProjection_minimizes S n R x).1
    rw [← neg_sub (P x) (P y), inner_neg_right] at hx
    have hfirm : inner ℝ (P x - P y) (P x - P y) ≤ inner ℝ (x - y) (P x - P y) := by
      simp only [inner_sub_left] at hx hy ⊢
      linarith only [hx, hy]
    -- Cauchy–Schwarz bounds the right side, and the projected displacement has positive norm.
    rw [real_inner_self_eq_norm_mul_norm] at hfirm
    exact (mul_le_mul_iff_left₀ (norm_pos_iff.mpr (sub_ne_zero.mpr h))).mp
      (hfirm.trans (real_inner_le_norm _ _))
  · intro x hx
    -- Testing against the feasible point x forces its projection residual to vanish.
    exact (sub_eq_zero.mp (real_inner_self_nonpos.mp (hnormal x x hx))).symm

/-- One projected seed supplies every instruction, including repeated and transposed uses. -/
def projectedWeights (R : ℝ) (W : WIdx S n → ℝ) : WIdx S n → ℝ :=
  WithLp.ofLp (spectralProjection S n R (WithLp.toLp 2 W))

/-- The projected seed satisfies the operator bound. -/
theorem projectedWeights_mem (R : ℝ) (W : WIdx S n → ℝ) :
    projectedWeights S n R W ∈ operatorEvent S n (Kstar R ((S.M : ℝ) + 1)) :=
  (spectralProjection_minimizes S n R (WithLp.toLp 2 W)).1

/-- The projection fixes seeds that already satisfy the operator bound. -/
theorem projectedWeights_eq {R : ℝ} {W : WIdx S n → ℝ}
    (hW : W ∈ operatorEvent S n (Kstar R ((S.M : ℝ) + 1))) :
    projectedWeights S n R W = W :=
  congrArg (fun x : EuclideanSpace ℝ (WIdx S n) => WithLp.ofLp x) ((spectralProjection_retraction S n R).2 hW)

/-- The projection contracts the raw Euclidean distance of seeds. -/
theorem projectedWeights_dist_le (R : ℝ) (W W' : WIdx S n → ℝ) :
    Real.sqrt (∑ i, (projectedWeights S n R W i - projectedWeights S n R W' i) ^ 2) ≤
      Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
  have h := (spectralProjection_retraction S n R).1.dist_le_mul (WithLp.toLp 2 W) (WithLp.toLp 2 W')
  rw [NNReal.coe_one, one_mul, EuclideanSpace.dist_eq, EuclideanSpace.dist_eq] at h
  simpa only [projectedWeights, Real.dist_eq, sq_abs] using h

end TensorEngine.VardimRate
