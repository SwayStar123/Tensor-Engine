/- Hidden-statistic and energy fluctuations through arbitrary fixed-depth Gaussian MLPs: projections of
   the single-input case of the Gram CLT (`GramSingle`). -/
import TensorEngine.Proofs.CLT.GaussianPair
import TensorEngine.Proofs.CLT.GramSingle

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

lemma layerStatisticVariance_nonneg (σ : ℝ) (ψ : ℝ → ℝ) (q : ℝ) {v : ℝ} (hv : 0 ≤ v) :
    0 ≤ layerStatisticVariance σ ψ q v :=
  add_nonneg (variance_nonneg _ _) (mul_nonneg (sq_nonneg _) hv)

lemma layerEnergyVariance_nonneg (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (l : ℕ) :
    0 ≤ layerEnergyVariance σ φ q0 l := by
  induction l with
  | zero => rfl
  | succ l ih => exact layerStatisticVariance_nonneg σ _ _ ih

/-! ### Without weights (σ = 0) every preactivation is 0 and all statistics are deterministic -/

/-- A sequence that is eventually 0 converges in distribution to the point mass at 0. -/
lemma tendstoInDistribution_dirac_zero {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {E : Type*} [Zero E]
    [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E] {Y : ∀ n, Ω n → E}
    (hY : ∀ n, AEMeasurable (Y n) (μ n)) (h : ∀ᶠ n in atTop, ∀ ω, Y n ω = 0) :
    TendstoInDistribution Y atTop id μ (Measure.dirac 0) := by
  refine ⟨hY, aemeasurable_id, ?_⟩
  simp only [Measure.map_id]
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [h] with n hn
  refine Subtype.ext ?_
  show Measure.dirac 0 = Measure.map (Y n) (μ n)
  rw [show Y n = fun _ => 0 from funext hn, Measure.map_const, measure_univ, one_smul]

lemma pre_zero (d0 n : ℕ) (φ : ℝ → ℝ) (x : Fin d0 → ℝ) (l : ℕ) (ω : Space d0 n (l + 1)) :
    pre d0 n 0 φ x l ω = fun _ => 0 := by
  funext i
  simp [pre, Ops.linear_apply]

lemma post_succ_zero (d0 n : ℕ) (φ : ℝ → ℝ) (x : Fin d0 → ℝ) (l : ℕ) (ω : Space d0 n (l + 1)) :
    post d0 n 0 φ x (l + 1) ω = fun _ => φ 0 := by
  funext (i : Fin n)
  change φ (Ops.linear (0 / Real.sqrt (fanIn d0 n l)) ω.2 (post d0 n 0 φ x l ω.1) i) = φ 0
  simp [Ops.linear_apply]

lemma meanSquare_post_zero {n : ℕ} (hn : n ≠ 0) (d0 : ℕ) (φ : ℝ → ℝ) (x : Fin d0 → ℝ) (l : ℕ)
    (ω : Space d0 n l) :
    Ops.meanSquare (fanIn d0 n l) (post d0 n 0 φ x l ω) = postKernel 0 φ (Ops.meanSquare d0 x) l := by
  cases l with
  | zero => rfl
  | succ l =>
      rw [postKernel_succ]
      simp [post_succ_zero, Ops.meanSquare_eq, fanIn, hn, gaussAvg]

lemma statistic_zero {n : ℕ} (hn : n ≠ 0) (d0 : ℕ) (φ ψ : ℝ → ℝ) (x : Fin d0 → ℝ) (l : ℕ)
    (ω : Space d0 n (l + 1)) :
    (∑ j, ψ (pre d0 n 0 φ x l ω j)) / n =
      gaussAvg ψ (kernel 0 φ (Ops.meanSquare d0 x) l).toNNReal := by
  rw [pre_zero, kernel_eq_postKernel]
  simp [gaussAvg, hn]

lemma measurable_energy {σ : ℝ} {φ : ℝ → ℝ} (hφ : Measurable φ) (d0 n l : ℕ) (x : Fin d0 → ℝ)
    (c : ℝ) :
    Measurable (fun ω : Space d0 n l =>
      Real.sqrt n * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - c)) :=
  ((measurable_meanSquare_comp (measurable_post d0 n σ hφ x l)).sub_const _).const_mul _

lemma measurable_layeredGramStatistic_single {σ : ℝ} {φ : ℝ → ℝ} (hφ : Measurable φ) {d0 : ℕ} {ι : Type*}
    [Fintype ι] {ψ : ι → ℝ → ℝ} (hψ : ∀ i, Measurable (ψ i)) (x : Fin d0 → ℝ) (l n : ℕ)
    (hP : 0 ≤ postKernel σ φ (Ops.meanSquare d0 x) l) :
    Measurable (layeredGramStatistic σ (mlpLayers φ) (fun i u => ψ i (u 0)) (fun _ : Fin 1 => x) l n) := by
  have hpre : Measurable (pre d0 n σ φ x l) := measurable_linear_step (measurable_post d0 n σ hφ x l) σ
  have he : layeredGramStatistic σ (mlpLayers φ) (fun i u => ψ i (u 0)) (fun _ : Fin 1 => x) l n =
      fun ω => (WithLp.toLp 2 fun j => layeredGramStatistic σ (mlpLayers φ) (fun i u => ψ i (u 0))
        (fun _ : Fin 1 => x) l n ω j : EuclideanSpace ℝ ((Fin 1 × Fin 1) ⊕ ι)) := rfl
  rw [he]
  refine (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 fun j => ?_)
  rcases j with ab | i
  · simp only [layeredGramStatistic_inl hφ]
    exact measurable_energy hφ d0 n l x _ |>.comp measurable_fst
  · simp only [layeredGramStatistic_inr hφ hψ x l n _ hP]
    exact (((Finset.measurable_sum _ fun j _ =>
      (hψ i).comp ((measurable_pi_apply j).comp hpre)).div_const _).sub_const _).const_mul _

/-- The joint single-input CLT for every σ: the energy entering layer l + 1 and finitely many
    statistics of its preactivations. -/
theorem single_joint_clt {σ : ℝ} {φ : ℝ → ℝ} (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) {ι : Type*} [Fintype ι] [DecidableEq ι] {ψ : ι → ℝ → ℝ}
    (hψc : ∀ i, Continuous (ψ i)) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ i z, |ψ i z| ≤ Cψ * (1 + |z| ^ pψ))
    {d0 : ℕ} (x : Fin d0 → ℝ) (l : ℕ) (hpos : ∀ m ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) m) :
    TendstoInDistribution
      (layeredGramStatistic σ (mlpLayers φ) (fun i u => ψ i (u 0)) (fun _ : Fin 1 => x) l)
      atTop id (fun n => law d0 n (l + 1)) (multivariateGaussian 0 (singleLimit σ φ ψ x l)) := by
  by_cases hσ : σ = 0
  · subst hσ
    have hmg : multivariateGaussian (0 : EuclideanSpace ℝ ((Fin 1 × Fin 1) ⊕ ι))
        (singleLimit 0 φ ψ x l) = Measure.dirac 0 := by
      simp [singleLimit_zero, multivariateGaussian, Measure.map_const]
    suffices h : TendstoInDistribution
        (layeredGramStatistic 0 (mlpLayers φ) (fun i u => ψ i (u 0)) (fun _ : Fin 1 => x) l)
        atTop id (fun n => law d0 n (l + 1)) (Measure.dirac 0) by
      convert h using 2
    refine tendstoInDistribution_dirac_zero
      (fun n => (measurable_layeredGramStatistic_single hφc.measurable (fun i => (hψc i).measurable) x l n
        (hpos l le_rfl).le).aemeasurable) ?_
    filter_upwards [eventually_ne_atTop 0] with n hn ω
    ext (p | i)
    · simp [layeredGramStatistic_inl hφc.measurable, meanSquare_post_zero hn]
    · simp [layeredGramStatistic_inr hφc.measurable (fun i => (hψc i).measurable) x l n ω (hpos l le_rfl).le,
        statistic_zero hn]
  · exact single_statistic_joint_clt hσ hφc hφ hψc hψ hpos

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
  by_cases hσ : σ = 0
  · subst hσ
    have hg : gaussianReal 0 (layerEnergyVariance 0 φ (Ops.meanSquare d0 x) l).toNNReal =
        Measure.dirac 0 := by
      rw [layerEnergyVariance_zero, Real.toNNReal_zero, gaussianReal_zero_var]
    suffices h : TendstoInDistribution
        (fun n (ω : Space d0 n l) => Real.sqrt n * (Ops.meanSquare (fanIn d0 n l) (post d0 n 0 φ x l ω) -
          postKernel 0 φ (Ops.meanSquare d0 x) l))
        atTop id (fun n => law d0 n l) (Measure.dirac 0) by
      convert h using 2
    refine tendstoInDistribution_dirac_zero
      (fun n => (measurable_energy hφc.measurable d0 n l x _).aemeasurable) ?_
    filter_upwards [eventually_ne_atTop 0] with n hn ω
    simp [meanSquare_post_zero hn]
  · exact single_energy_clt hσ hφc hφ hpos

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
  have hP := (hpos l le_rfl).le
  have hψm : ∀ _ : Unit, Measurable ψ := fun _ => hψc.measurable
  have h := single_joint_clt hφc hφ (ψ := fun _ : Unit => ψ) (fun _ => hψc) (fun _ _ => hψ _) x l hpos
  have hc := tendstoInDistribution_eval (singleLimit_posSemidef hφc hφ (fun _ : Unit => hψc)
    (fun _ => hψ) hpos) h (Sum.inr ())
  have hv : singleLimit σ φ (fun _ : Unit => ψ) x l (Sum.inr ()) (Sum.inr ()) =
      layerStatisticVariance σ ψ (postKernel σ φ (Ops.meanSquare d0 x) l)
        (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l) := by
    simp only [singleLimit, Matrix.fromBlocks_apply₂₂, layerTestCovariance, testCov, layerStatisticVariance]
    rw [covariance_self (by fun_prop : Measurable fun z : ℝ =>
      ψ (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z)).aemeasurable]
    ring
  simpa only [layeredGramStatistic_inr hφc.measurable hψm x l _ _ hP, hv] using hc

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
  have hP := (hpos l le_rfl).le
  have hψm : ∀ _ : Unit, Measurable ψ := fun _ => hψc.measurable
  have h := single_joint_clt hφc hφ (ψ := fun _ : Unit => ψ) (fun _ => hψc) (fun _ _ => hψ _) x l hpos
  have hS := singleLimit_posSemidef hφc hφ (fun _ : Unit => hψc) (fun _ _ => hψ _) hpos
  let f : Fin 2 → (Fin 1 × Fin 1) ⊕ Unit := ![Sum.inl (0, 0), Sum.inr ()]
  have hf : Function.Injective f := by
    intro a b hab
    fin_cases a <;> fin_cases b <;> simp_all [f]
  have hc := tendstoInDistribution_select hS h hf
  have hM : (singleLimit σ φ (fun _ : Unit => ψ) x l).submatrix f f = twoStageCovariance
      (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
      Var[fun z => ψ (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z); gaussianReal 0 1]
      (scaledGaussianSlope ψ σ (postKernel σ φ (Ops.meanSquare d0 x) l)) := by
    rw [← covariance_self (by fun_prop : Measurable fun z : ℝ =>
      ψ (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z)).aemeasurable]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [f, singleLimit, twoStageCovariance, layerTestCovariance, testCov] <;> ring
  have hseq : (fun n ω => (WithLp.toLp 2 fun j => layeredGramStatistic σ (mlpLayers φ)
      (fun _ (u : Fin 1 → ℝ) => ψ (u 0)) (fun _ : Fin 1 => x) l n ω (f j) : EuclideanSpace ℝ (Fin 2))) =
      layeredJointStatistic σ φ ψ x l := by
    funext n ω
    ext j
    fin_cases j <;>
      simp [f, layeredJointStatistic, layeredGramStatistic_inl hφc.measurable,
        layeredGramStatistic_inr hφc.measurable hψm x l n ω hP]
  simpa only [hseq, hM] using hc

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
