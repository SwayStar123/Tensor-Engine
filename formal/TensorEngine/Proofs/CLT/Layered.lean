/- Hidden-statistic and energy fluctuations through arbitrary fixed-depth Gaussian MLPs. -/
import TensorEngine.Proofs.CLT.LayeredLaw
import TensorEngine.Proofs.CLT.GaussianStep

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- Fresh sampling variance plus the propagated fluctuation of the previous feature energy. -/
def layerStatisticVariance (σ : ℝ) (ψ : ℝ → ℝ) (q v : ℝ) : ℝ :=
  Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1] + scaledGaussianSlope ψ σ q ^ 2 * v

/-- The energy fluctuation variance propagated through the actual Gaussian MLP kernel recursion. -/
def layerEnergyVariance (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) : ℕ → ℝ
  | 0 => 0
  | l + 1 => layerStatisticVariance σ (fun z => φ z ^ 2) (postKernel σ φ q0 l)
      (layerEnergyVariance σ φ q0 l)

lemma layerStatisticVariance_nonneg (σ : ℝ) (ψ : ℝ → ℝ) (q : ℝ) {v : ℝ} (hv : 0 ≤ v) :
    0 ≤ layerStatisticVariance σ ψ q v :=
  add_nonneg (variance_nonneg _ _) (mul_nonneg (sq_nonneg _) hv)

lemma layerEnergyVariance_nonneg (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (l : ℕ) :
    0 ≤ layerEnergyVariance σ φ q0 l := by
  induction l with
  | zero => rfl
  | succ l ih => exact layerStatisticVariance_nonneg σ _ _ ih

/-- The executed network starts with deterministic input energy and zero fluctuation variance. -/
lemma initial_energy_clt (d0 : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x : Fin d0 → ℝ) :
    TendstoInDistribution
      (fun n (ω : Space d0 n 0) => Real.sqrt n *
        (Ops.meanSquare (fanIn d0 n 0) (post d0 n σ φ x 0 ω) -
          postKernel σ φ (Ops.meanSquare d0 x) 0))
      atTop id (fun n => law d0 n 0) (gaussianReal 0 0) := by
  refine ⟨fun n => ?_, aemeasurable_id, ?_⟩
  · simp only [fanIn, post, postKernel, sub_self, mul_zero]
    exact aemeasurable_const
  simp only [fanIn, post, postKernel, sub_self, mul_zero,
    Measure.map_const, measure_univ, one_smul, gaussianReal_zero_var, Measure.map_id]
  exact tendsto_const_nhds

/-- The input energy of the actual linear layer and a statistic of its output fluctuate jointly:
    fresh sampling noise plus the input-energy fluctuation through the Gaussian-mean derivative. -/
theorem gaussian_layer_joint_clt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    (d : ℕ → ℕ) (a : ∀ n, Ω n → Fin (d n) → ℝ) (ha : ∀ n, Measurable (a n))
    (σ q κ : ℝ) (hq : 0 < q) (hκ : 0 ≤ κ)
    (hQclt : TendstoInDistribution
      (fun (n : ℕ) ω => Real.sqrt n * (Ops.meanSquare (d n) (a n ω) - q)) atTop id μ
      (gaussianReal 0 κ.toNNReal))
    {ψ : ℝ → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ z, |ψ z| ≤ C * (1 + |z| ^ p)) :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → Fin (d n) → ℝ)) => WithLp.toLp 2
        ![Real.sqrt n * (Ops.meanSquare (d n) (a n ω.1) - q),
          Real.sqrt n * ((∑ i, ψ (Ops.linear (σ / Real.sqrt (d n)) ω.2 (a n ω.1) i)) / n -
            ∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1)])
      atTop id (fun n => (μ n).prod (weightLaw n (d n)))
      (multivariateGaussian 0 (twoStageCovariance κ
        Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1] (scaledGaussianSlope ψ σ q))) := by
  let Q := fun n ω => Ops.meanSquare (d n) (a n ω)
  have hQm : ∀ n, Measurable (Q n) := fun n => measurable_meanSquare_comp (ha n)
  have hraw := gaussian_step_joint_clt μ Q hQm q hq κ hQclt ψ hψc hψ σ hκ
  let J := fun n (ω : Ω n × (Fin n → Fin (d n) → ℝ)) =>
    (Q n ω.1, Ops.linear (σ / Real.sqrt (d n)) ω.2 (a n ω.1))
  let S := fun n (ω : Ω n × (Fin n → ℝ)) =>
    (Q n ω.1, fun i => σ * Real.sqrt (Q n ω.1) * ω.2 i)
  let T := fun n (p : ℝ × (Fin n → ℝ)) => (WithLp.toLp 2 ![Real.sqrt n * (p.1 - q), Real.sqrt n *
    ((∑ i, ψ (p.2 i)) / n - ∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1)] :
      EuclideanSpace ℝ (Fin 2))
  have hJ (n : ℕ) : Measurable (J n) :=
    ((hQm n).comp measurable_fst).prodMk (measurable_linear_step (ha n) σ)
  have hS (n : ℕ) : Measurable (S n) :=
    ((hQm n).comp measurable_fst).prodMk (measurable_pi_iff.2 fun i =>
      (((hQm n).comp measurable_fst).sqrt.const_mul σ).mul ((measurable_pi_apply i).comp measurable_snd))
  have hT (n : ℕ) : Measurable (T n) := by
    have hs : Measurable (fun p : ℝ × (Fin n → ℝ) => ∑ i, ψ (p.2 i)) :=
      Finset.measurable_sum _ fun i _ => hψc.measurable.comp ((measurable_pi_apply i).comp measurable_snd)
    unfold T
    fun_prop
  refine tendstoInDistribution_of_map_eq hraw (fun n => ((hT n).comp (hJ n)).aemeasurable) ?_
  intro n
  change ((μ n).prod (weightLaw n (d n))).map (T n ∘ J n) =
    ((μ n).prod (stdPi n)).map (T n ∘ S n)
  rw [← Measure.map_map (hT n) (hJ n), layer_joint_law (μ n) (a n) (ha n) σ,
    Measure.map_map (hT n) (hS n)]

/-- The statistic alone: fresh sampling variance plus the propagated input-energy variance. -/
theorem gaussian_layer_statistic_clt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    (d : ℕ → ℕ) (a : ∀ n, Ω n → Fin (d n) → ℝ) (ha : ∀ n, Measurable (a n))
    (σ q κ : ℝ) (hq : 0 < q) (hκ : 0 ≤ κ)
    (hQclt : TendstoInDistribution
      (fun (n : ℕ) ω => Real.sqrt n * (Ops.meanSquare (d n) (a n ω) - q)) atTop id μ
      (gaussianReal 0 κ.toNNReal))
    {ψ : ℝ → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ z, |ψ z| ≤ C * (1 + |z| ^ p)) :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → Fin (d n) → ℝ)) => Real.sqrt n *
        ((∑ i, ψ (Ops.linear (σ / Real.sqrt (d n)) ω.2 (a n ω.1) i)) / n -
          ∫ z, ψ (σ * Real.sqrt q * z) ∂gaussianReal 0 1))
      atTop id (fun n => (μ n).prod (weightLaw n (d n)))
      (gaussianReal 0 (layerStatisticVariance σ ψ q κ).toNNReal) := by
  have h := (gaussian_layer_joint_clt μ d a ha σ q κ hq hκ hQclt hψc hψ).continuous_comp
    (g := fun z : EuclideanSpace ℝ (Fin 2) => z 1) (by fun_prop)
  have hlimit := (measurePreserving_eval_multivariateGaussian (μ := (0 : EuclideanSpace ℝ (Fin 2)))
    (twoStageCovariance_posSemidef hκ
      (variance_nonneg (fun z => ψ (σ * Real.sqrt q * z)) (gaussianReal 0 1)) (scaledGaussianSlope ψ σ q))
    (i := (1 : Fin 2))).map_eq
  refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := h.tendsto
  simp only [Function.comp_def, id_eq, hlimit] at ht
  simpa only [WithLp.ofLp_toLp, Matrix.cons_val_one, Matrix.cons_val_zero, Measure.map_id,
    twoStageCovariance, layerStatisticVariance, WithLp.ofLp_zero, Pi.zero_apply] using ht

set_option backward.isDefEq.respectTransparency false in
set_option backward.isDefEq.respectTransparency.types false in
/-- The centered empirical energy of an arbitrary fixed-depth Gaussian MLP obeys the explicit
    fluctuation recursion. Activations need only be continuous with polynomial growth. -/
theorem layered_energy_clt {φ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ)
    (hpos : ∀ k < l, 0 < postKernel σ φ (Ops.meanSquare d0 x) k) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => Real.sqrt n *
        (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) -
          postKernel σ φ (Ops.meanSquare d0 x) l))
      atTop id (fun n => law d0 n l)
      (gaussianReal 0 (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l).toNNReal) := by
  induction l with
  | zero => simpa only [layerEnergyVariance, Real.toNNReal_zero] using initial_energy_clt d0 σ φ x
  | succ l ih =>
      have hprev := ih (fun k hk => hpos k (Nat.lt_succ_of_lt hk))
      have hm : ∀ n, Measurable (post d0 n σ φ x l) :=
        fun n => measurable_post d0 n σ hφc.measurable x l
      have h := gaussian_layer_statistic_clt (fun n => law d0 n l) (fun n => fanIn d0 n l)
        (fun n => post d0 n σ φ x l) hm σ (postKernel σ φ (Ops.meanSquare d0 x) l)
        (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l) (hpos l (Nat.lt_succ_self l))
        (layerEnergyVariance_nonneg σ φ (Ops.meanSquare d0 x) l) hprev
        (ψ := fun z => φ z ^ 2) (hφc.pow 2) (growth_sq hφ)
      have hmean : (∫ z, φ (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z) ^ 2
          ∂gaussianReal 0 1) = postKernel σ φ (Ops.meanSquare d0 x) (l + 1) := by
        rw [scaledGaussian_mean_eq_kernel (hφc.measurable.pow_const 2) σ (hpos l (Nat.lt_succ_self l)).le,
          postKernel_succ]
      rw [hmean] at h
      convert h using 1
      all_goals
        first
        | rfl
        | funext n ω
          rw [Ops.meanSquare_eq]
          rfl

/-- General hidden statistics at every fixed depth, including the propagated random-kernel term.
    The input, scales, activation and test are fixed as width tends to infinity. -/
theorem layered_statistic_clt {φ ψ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hψc : Continuous ψ) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ z, |ψ z| ≤ Cψ * (1 + |z| ^ pψ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ)
    (hpos : ∀ k ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) k) :
    TendstoInDistribution
      (fun n (ω : Space d0 n (l + 1)) => Real.sqrt n *
        ((∑ i, ψ (pre d0 n σ φ x l ω i)) / n -
          gaussAvg ψ (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal))
      atTop id (fun n => law d0 n (l + 1))
      (gaussianReal 0 (layerStatisticVariance σ ψ (postKernel σ φ (Ops.meanSquare d0 x) l)
        (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)).toNNReal) := by
  have henergy := layered_energy_clt hφc hφ d0 σ x l (fun k hk => hpos k hk.le)
  have h := gaussian_layer_statistic_clt (fun n => law d0 n l) (fun n => fanIn d0 n l)
    (fun n => post d0 n σ φ x l) (fun n => measurable_post d0 n σ hφc.measurable x l)
    σ (postKernel σ φ (Ops.meanSquare d0 x) l) (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
    (hpos l le_rfl) (layerEnergyVariance_nonneg σ φ (Ops.meanSquare d0 x) l)
    henergy hψc hψ
  rw [scaledGaussian_mean_eq_kernel hψc.measurable σ (hpos l le_rfl).le,
    ← kernel_eq_postKernel] at h
  exact h

/-- The energy entering hidden layer l + 1 and a statistic of its preactivations, √n-centred. -/
def layeredJointStatistic {d0 : ℕ} (σ : ℝ) (φ ψ : ℝ → ℝ) (x : Fin d0 → ℝ) (l n : ℕ)
    (ω : Space d0 n (l + 1)) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 ![Real.sqrt n * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω.1) -
      postKernel σ φ (Ops.meanSquare d0 x) l),
    Real.sqrt n * ((∑ i, ψ (pre d0 n σ φ x l ω i)) / n -
      gaussAvg ψ (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal)]

/-- Joint energy and hidden-statistic fluctuations at every fixed depth: the cross covariance is the
    propagated energy variance times the Gaussian-mean derivative of the statistic. -/
theorem layered_joint_energy_statistic_clt {φ ψ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hψc : Continuous ψ) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ z, |ψ z| ≤ Cψ * (1 + |z| ^ pψ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ)
    (hpos : ∀ k ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) k) :
    TendstoInDistribution (layeredJointStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (twoStageCovariance (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
        Var[fun z => ψ (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z); gaussianReal 0 1]
        (scaledGaussianSlope ψ σ (postKernel σ φ (Ops.meanSquare d0 x) l)))) := by
  have h := gaussian_layer_joint_clt (fun n => law d0 n l) (fun n => fanIn d0 n l)
    (fun n => post d0 n σ φ x l) (fun n => measurable_post d0 n σ hφc.measurable x l)
    σ (postKernel σ φ (Ops.meanSquare d0 x) l) (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
    (hpos l le_rfl) (layerEnergyVariance_nonneg σ φ (Ops.meanSquare d0 x) l)
    (layered_energy_clt hφc hφ d0 σ x l (fun k hk => hpos k hk.le)) hψc hψ
  rw [scaledGaussian_mean_eq_kernel hψc.measurable σ (hpos l le_rfl).le,
    ← kernel_eq_postKernel] at h
  exact h

/-- The l = 1 instance: first-layer energy and a second-layer statistic. -/
theorem two_layer_joint_statistic_clt {φ ψ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hψc : Continuous ψ) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ z, |ψ z| ≤ Cψ * (1 + |z| ^ pψ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (hx : 0 < Ops.meanSquare d0 x)
    (hq : 0 < postKernel σ φ (Ops.meanSquare d0 x) 1) :
    TendstoInDistribution (layeredJointStatistic σ φ ψ x 1) atTop id (fun n => law d0 n 2)
      (multivariateGaussian 0 (twoStageCovariance
        Var[fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2; gaussianReal 0 1]
        Var[fun z => ψ (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) 1) * z); gaussianReal 0 1]
        (scaledGaussianSlope ψ σ (postKernel σ φ (Ops.meanSquare d0 x) 1)))) := by
  have h := layered_joint_energy_statistic_clt hφc hφ hψc hψ d0 σ x 1 fun k hk => by
    interval_cases k
    exacts [hx, hq]
  simpa only [layerEnergyVariance, layerStatisticVariance, postKernel, mul_zero, add_zero] using h

#print axioms layered_energy_clt
#print axioms layered_statistic_clt
#print axioms layered_joint_energy_statistic_clt
#print axioms two_layer_joint_statistic_clt

end TensorEngine.CLT
