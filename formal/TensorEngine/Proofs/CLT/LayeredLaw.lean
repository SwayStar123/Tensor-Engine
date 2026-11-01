/- A fresh Gaussian layer retains its random input energy in the exact joint law. -/
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- A Gaussian layer can be represented using one fresh standard Gaussian vector. -/
theorem linear_std_law {n d : ℕ} (σ : ℝ) (a : Fin d → ℝ) :
    (weightLaw n d).map (fun W => Ops.linear (σ / Real.sqrt d) W a) =
      (stdPi n).map (fun z i => σ * Real.sqrt (Ops.meanSquare d a) * z i) := by
  have hc : (σ * Real.sqrt (Ops.meanSquare d a)) ^ 2 = σ ^ 2 * Ops.meanSquare d a := by
    rw [mul_pow, Real.sq_sqrt (Ops.meanSquare_nonneg _ _)]
  have hp := Measure.pi_map_pi (μ := fun _ : Fin n => gaussianReal 0 1)
    (f := fun _ z => σ * Real.sqrt (Ops.meanSquare d a) * z)
    (fun _ => (measurable_const_mul _).aemeasurable)
  simp_rw [gaussianReal_map_const_mul] at hp
  simp only [mul_zero, mul_one] at hp
  rw [map_linear_gaussian, factor_sq_sum]
  change _ = (Measure.pi fun _ : Fin n => gaussianReal 0 1).map _
  rw [hp]
  congr 2
  funext i
  congr 1
  ext
  simp only [Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) (Ops.meanSquare_nonneg _ _)), hc]
  rfl

lemma measurable_linear_weights {n d : ℕ} (σ : ℝ) (a : Fin d → ℝ) :
    Measurable (fun W : Fin n → Fin d → ℝ => Ops.linear (σ / Real.sqrt d) W a) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _).mul_const _

lemma measurable_meanSquare_comp {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    {h : Ω → Fin n → ℝ} (hh : Measurable h) :
    Measurable (fun ω => Ops.meanSquare n (h ω)) := by
  have he : (fun ω => Ops.meanSquare n (h ω)) = fun ω => (∑ i, h ω i ^ 2) / n :=
    funext fun ω => Ops.meanSquare_eq _ _
  rw [he]
  exact (Finset.measurable_sum _ fun i _ =>
    ((measurable_pi_apply i).comp hh).pow_const 2).div_const _

lemma measurable_linear_step {Ω : Type*} [MeasurableSpace Ω] {n d : ℕ}
    {a : Ω → Fin d → ℝ} (ha : Measurable a) (σ : ℝ) :
    Measurable (fun p : Ω × (Fin n → Fin d → ℝ) =>
      Ops.linear (σ / Real.sqrt d) p.2 (a p.1)) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
      ((measurable_pi_apply j).comp (ha.comp measurable_fst))).mul_const _

/-- The actual layer and its input energy equal a fresh standard Gaussian vector scaled by that
    same random energy, jointly. No width limit, rank, or positivity is assumed. -/
theorem layer_joint_law {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {n d : ℕ}
    (a : Ω → Fin d → ℝ) (ha : Measurable a) (σ : ℝ) :
    (μ.prod (weightLaw n d)).map (fun p =>
      (Ops.meanSquare d (a p.1), Ops.linear (σ / Real.sqrt d) p.2 (a p.1))) =
      (μ.prod (stdPi n)).map (fun p =>
        (Ops.meanSquare d (a p.1), fun i => σ * Real.sqrt (Ops.meanSquare d (a p.1)) * p.2 i)) := by
  have hQ := measurable_meanSquare_comp ha
  apply map_prod_congr
  · exact (hQ.comp measurable_fst).prodMk (measurable_linear_step ha σ)
  · exact (hQ.comp measurable_fst).prodMk (measurable_pi_iff.2 fun i =>
      ((hQ.comp measurable_fst).sqrt.const_mul σ).mul ((measurable_pi_apply i).comp measurable_snd))
  · intro ω
    let q := Ops.meanSquare d (a ω)
    have hp : Measurable (fun y : Fin n → ℝ => (q, y)) := measurable_const.prodMk measurable_id
    have hs : Measurable (fun z : Fin n → ℝ => fun i => σ * Real.sqrt q * z i) :=
      measurable_pi_iff.2 fun i => (measurable_pi_apply i).const_mul _
    have h := congrArg (fun ν : Measure (Fin n → ℝ) => ν.map (fun y => (q, y)))
      (linear_std_law σ (a ω))
    exact (Measure.map_map hp (measurable_linear_weights σ (a ω))).symm.trans
      (h.trans (Measure.map_map hp hs))

/-- The fresh standard-Gaussian representation computes the existing variance-kernel mean. -/
lemma scaledGaussian_mean_eq_kernel {ψ : ℝ → ℝ} (hψ : Measurable ψ)
    (σ : ℝ) {q : ℝ} (hq : 0 ≤ q) :
    (∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1) = gaussAvg ψ (σ ^ 2 * q).toNNReal := by
  have hlaw : (gaussianReal 0 1).map (fun z => σ * Real.sqrt q * z) =
      gaussianReal 0 (σ ^ 2 * q).toNNReal := by
    rw [gaussianReal_map_const_mul]
    simp only [mul_zero, mul_one]
    congr 1
    ext
    simp only [NNReal.coe_mk, Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hq),
      mul_pow, Real.sq_sqrt hq]
  have hi := integral_map (μ := gaussianReal 0 1) (φ := fun z => σ * Real.sqrt q * z) (f := ψ)
    (measurable_const_mul _).aemeasurable hψ.aestronglyMeasurable
  rw [hlaw] at hi
  exact hi.symm

#print axioms linear_std_law
#print axioms layer_joint_law

end TensorEngine.CLT
