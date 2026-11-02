/- Centered energy fluctuations of an executed homogeneous Gaussian MLP at arbitrary fixed depth. -/
import TensorEngine.Proofs.CLT.ProductDelta
import TensorEngine.Proofs.CLT.HomogeneousLaw
import TensorEngine.Proofs.CLT.HomCovariance

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs Rates

/-- The deterministic energy recursion for a positively homogeneous activation. -/
lemma postKernel_homogeneous {φ : ℝ → ℝ}
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
    (σ q0 : ℝ) (hq0 : 0 ≤ q0) (l : ℕ) :
    postKernel σ φ q0 l = q0 * σ ^ (2 * l) * homG φ ^ l := by
  induction l with
  | zero => simp [postKernel]
  | succ l ih =>
      rw [postKernel_succ_hom hh σ q0 l (postKernel_nonneg σ φ hq0 l) rfl, ih]
      rw [Nat.mul_add, pow_add, Nat.mul_one, pow_succ]
      ring

/-- The propagated fluctuation variance: one independent layer contribution at each depth. -/
def homEnergyVariance (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (l : ℕ) : ℝ :=
  (q0 * σ ^ (2 * l) * homG φ ^ (l - 1)) ^ 2 * l * homKappa φ

/-- Variance propagates through the homogeneous gain and adds the fresh layer's contribution. -/
lemma homEnergyVariance_succ (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (l : ℕ) :
    homEnergyVariance σ φ q0 (l + 1) =
      (σ ^ 2 * homG φ) ^ 2 * homEnergyVariance σ φ q0 l +
        σ ^ 4 * homKappa φ * (q0 * σ ^ (2 * l) * homG φ ^ l) ^ 2 := by
  cases l with
  | zero =>
      simp [homEnergyVariance]
      ring
  | succ l =>
      simp only [homEnergyVariance, Nat.add_sub_cancel, Nat.mul_add, Nat.mul_one,
        pow_succ, Nat.cast_add, Nat.cast_one]
      ring

/-- Centered empirical energy obeys a genuine CLT at every fixed depth, for the actual executed
    homogeneous Gaussian network. No empirical convergence or rank hypothesis is assumed. -/
theorem homogeneous_energy_clt {φ : ℝ → ℝ}
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => Real.sqrt n *
        (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) -
          postKernel σ φ (Ops.meanSquare d0 x) l))
      atTop id (fun n => law d0 n l)
      (gaussianReal 0 (homEnergyVariance σ φ (Ops.meanSquare d0 x) l).toNNReal) := by
  let q0 := Ops.meanSquare d0 x
  let a := q0 * σ ^ (2 * l)
  have hφ : Measurable φ := (lip_continuous (hom_lip hh)).measurable
  have hm : ∀ i : Fin l, Measurable (fun z : Fin l → ℝ => φ (z i) ^ 2) :=
    fun i => (hφ.comp (measurable_pi_apply i)).pow_const 2
  have hdelta := iid_product_clt (stdPi l) hm (hom_stat_memLp hh l) (homG φ) (hom_stat_mean hh l)
  have hscaled := hdelta.continuous_comp (g := fun z : ℝ => a * z) (by fun_prop)
  have hcenter : postKernel σ φ q0 l = a * homG φ ^ l :=
    postKernel_homogeneous hh σ q0 (Ops.meanSquare_nonneg _ _) l
  have hactual : TendstoInDistribution
      (fun n (ω : Space d0 n l) => Real.sqrt n *
        (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - postKernel σ φ q0 l))
      atTop (fun z : EuclideanSpace ℝ (Fin l) => a * (homG φ ^ (l - 1) * ∑ i, z i))
      (fun n => law d0 n l)
      (multivariateGaussian 0 (testCov (stdPi l) (fun i (z : Fin l → ℝ) => φ (z i) ^ 2))) := by
    refine tendstoInDistribution_of_map_eq hscaled (fun n =>
      (((measurable_ms_post d0 n σ hφ x l).sub_const _).const_mul _).aemeasurable) ?_
    intro n
    let N : ℝ → ℝ := fun r => Real.sqrt n * (r - postKernel σ φ q0 l)
    have hN : Measurable N := (measurable_id.sub_const _).const_mul _
    change (law d0 n l).map (N ∘ fun ω =>
      Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)) = _
    rw [← Measure.map_map hN (measurable_ms_post d0 n σ hφ x l),
      homogeneous_energy_law hh d0 n σ x l,
      Measure.map_map hN (measurable_homEnergy hφ σ q0 n l)]
    congr 1
    funext E
    change Real.sqrt n * (q0 * σ ^ (2 * l) *
      (∏ i, homFactor φ (fun j => E j i)) - postKernel σ φ q0 l) =
      a * (Real.sqrt n * ((∏ i, (∑ j, φ (E j i) ^ 2) / n) - homG φ ^ l))
    rw [hcenter]
    simp only [homFactor, a]
    ring
  have hlimit :
      (multivariateGaussian 0 (testCov (stdPi l) (fun i (z : Fin l → ℝ) => φ (z i) ^ 2))).map
        (fun z : EuclideanSpace ℝ (Fin l) => a * (homG φ ^ (l - 1) * ∑ i, z i)) =
      gaussianReal 0 (homEnergyVariance σ φ q0 l).toNNReal := by
    have h := hom_sum_gaussian_law hh l (a * homG φ ^ (l - 1))
    simpa only [homEnergyVariance, a, mul_assoc] using h
  refine ⟨hactual.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := hactual.tendsto
  simpa only [hlimit, Measure.map_id] using ht

/-- The identity-activation chain has nonzero variance `2 l q0²` at unit scale. -/
lemma homEnergyVariance_linear (q0 : ℝ) (l : ℕ) :
    homEnergyVariance 1 id q0 l = 2 * l * q0 ^ 2 := by
  have hm : homG id = 1 := gaussAvg_sq 1
  have hk : homKappa id = 2 := by
    unfold homKappa
    rw [hm]
    change gaussAvg (fun z : ℝ => z ^ 4) 1 - 1 ^ 2 = 2
    rw [gaussAvg, integral_pow_four_gaussianReal]
    norm_num
  simp only [homEnergyVariance, one_pow, mul_one, hm, hk]
  ring

/-- A nondegenerate depth-l witness: unit input and scale, identity activation, variance 2l. -/
theorem linear_chain_energy_clt (l : ℕ) :
    TendstoInDistribution
      (fun n (ω : Space 1 n l) => Real.sqrt n *
        (Ops.meanSquare (fanIn 1 n l) (post 1 n 1 id (fun _ => 1) l ω) - 1))
      atTop id (fun n => law 1 n l) (gaussianReal 0 (2 * (l : ℝ)).toNNReal) := by
  have hq : Ops.meanSquare 1 (fun _ : Fin 1 => (1 : ℝ)) = 1 := by
    simp [Ops.meanSquare_eq]
  have hm : homG id = 1 := gaussAvg_sq 1
  have hk : postKernel 1 id 1 l = 1 := by
    rw [postKernel_homogeneous (φ := id) (fun _ _ _ => rfl) 1 1 zero_le_one l, hm]
    simp
  simpa only [hq, hk, homEnergyVariance_linear, one_pow, mul_one] using
    homogeneous_energy_clt (φ := id) (fun _ _ _ => rfl) 1 1 (fun _ => 1) l

#print axioms homogeneous_energy_clt
#print axioms homEnergyVariance_succ
#print axioms homEnergyVariance_linear
#print axioms linear_chain_energy_clt

end TensorEngine.CLT
