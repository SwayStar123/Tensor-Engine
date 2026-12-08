/- The Gaussian rank-one step of the S7 swap chain (plan §2.3 (i), with referee fix F1). For G ~ N(0, V), V ≻ 0,
   w ~ ν independent and u ≠ 0, set x = uᵀV⁻¹u, σ² = 1/x and c = V⁻¹u/x. Then ζ = cᵀG ~ N(0, σ²) is uncorrelated
   with, hence independent of, G − ζu; so replacing ζ by any Q(ζ + w) ~ N(0, σ² + 1) gives N(0, V + uuᵀ).
   Zhai 2018 (Lemma 1.6) and Fang–Koike–Su (arXiv:2609.11557, Thm 2.1) swap the same Gaussian-smoothed summand; the
   explicit 1-D map Q is this chain's. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Programs.OuterNG.Swap.Quantile

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Swap

variable {k : ℕ}

/-- `N(0, V)` on `Fin k → ℝ` (meaningful for positive semidefinite V). -/
def gaussCov (V : Matrix (Fin k) (Fin k) ℝ) : Measure (Fin k → ℝ) :=
  (multivariateGaussian 0 V).map WithLp.ofLp

instance (V : Matrix (Fin k) (Fin k) ℝ) : IsProbabilityMeasure (gaussCov V) := by
  unfold gaussCov
  infer_instance

/-- Cramér–Wold: finite measures with the same law under every continuous linear functional agree. -/
theorem ext_of_map_dual {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E] [MeasurableSpace E]
    [BorelSpace E] [SecondCountableTopology E] {μ ν : Measure E} [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (h : ∀ L : StrongDual ℝ E, μ.map L = ν.map L) : μ = ν :=
  Measure.ext_of_charFunDual (funext fun L => by rw [charFunDual_eq_charFun_map_one,
    charFunDual_eq_charFun_map_one, h])

theorem measurable_dot (c : Fin k → ℝ) : Measurable (c ⬝ᵥ · : (Fin k → ℝ) → ℝ) :=
  (continuous_const.dotProduct continuous_id).measurable

theorem gaussCov_map_dot {V : Matrix (Fin k) (Fin k) ℝ} (hV : V.PosSemidef) (c : Fin k → ℝ) :
    (gaussCov V).map (c ⬝ᵥ ·) = gaussianReal 0 (c ⬝ᵥ V *ᵥ c).toNNReal := by
  set L : StrongDual ℝ (EuclideanSpace ℝ (Fin k)) := innerSL ℝ (WithLp.toLp 2 c)
  have hL : (fun x : EuclideanSpace ℝ (Fin k) => c ⬝ᵥ WithLp.ofLp x) = L := by
    ext x
    simp [L, PiLp.inner_apply, dotProduct, mul_comm]
  rw [gaussCov, Measure.map_map (measurable_dot c) (by fun_prop), Function.comp_def, hL,
    IsGaussian.map_eq_gaussianReal L]
  congr
  · rw [ContinuousLinearMap.integral_comp_id_comm IsGaussian.integrable_id]
    simp
  · rw [show (⇑L) = fun u => inner ℝ (WithLp.toLp 2 c) u from rfl, ← covarianceBilin_self IsGaussian.memLp_two_id,
      covarianceBilin_multivariateGaussian hV]

/-- A finite measure on `Fin k → ℝ` is `N(0, V)` once each `cᵀ·` has law `N(0, cᵀVc)`. -/
theorem eq_gaussCov {V : Matrix (Fin k) (Fin k) ℝ} (hV : V.PosSemidef) {μ : Measure (Fin k → ℝ)} [IsFiniteMeasure μ]
    (h : ∀ c, μ.map (c ⬝ᵥ ·) = gaussianReal 0 (c ⬝ᵥ V *ᵥ c).toNNReal) : μ = gaussCov V := by
  refine ext_of_map_dual fun L => ?_
  have hL : ⇑L = ((fun i => L (Pi.single i 1)) ⬝ᵥ ·) := by
    ext x
    conv_lhs => rw [pi_eq_sum_univ x]
    simp only [map_sum, map_smul, smul_eq_mul, dotProduct, mul_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 2
    ext j
    simp [Pi.single_apply, eq_comm]
  rw [hL, h, gaussCov_map_dot hV]

/-- Independent summands: `(μ ⊗ ν).map (f ∘ fst + g ∘ snd) = μ.map f ∗ ν.map g`. -/
theorem map_add_prod {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] (μ : Measure α) (ν : Measure β)
    [SFinite μ] [SFinite ν] {f : α → ℝ} {g : β → ℝ} (hf : Measurable f) (hg : Measurable g) :
    (μ.prod ν).map (fun p => f p.1 + g p.2) = μ.map f ∗ ν.map g := by
  rw [Measure.conv, Measure.map_prod_map _ _ hf hg, Measure.map_map measurable_add (hf.prodMap hg)]
  rfl

/-- Uncorrelated coordinates of a Gaussian vector are independent: aᵀVc = 0 gives (aᵀG, cᵀG) ~ N(0,aᵀVa) ⊗ N(0,cᵀVc). -/
theorem gaussCov_map_pair {V : Matrix (Fin k) (Fin k) ℝ} (hV : V.PosSemidef) {a c : Fin k → ℝ}
    (hac : a ⬝ᵥ V *ᵥ c = 0) :
    (gaussCov V).map (fun g => (a ⬝ᵥ g, c ⬝ᵥ g)) =
      (gaussianReal 0 (a ⬝ᵥ V *ᵥ a).toNNReal).prod (gaussianReal 0 (c ⬝ᵥ V *ᵥ c).toNNReal) := by
  have hm : Measurable fun g : Fin k → ℝ => (a ⬝ᵥ g, c ⬝ᵥ g) := (measurable_dot a).prodMk (measurable_dot c)
  refine ext_of_map_dual fun L => ?_
  set α := L (1, 0)
  set β := L (0, 1)
  have hL : ⇑L = fun q : ℝ × ℝ => α * q.1 + β * q.2 := by
    ext q
    rw [show q = q.1 • ((1 : ℝ), (0 : ℝ)) + q.2 • ((0 : ℝ), (1 : ℝ)) by ext <;> simp, map_add, map_smul, map_smul]
    simp [α, β, mul_comm]
  have hca : c ⬝ᵥ V *ᵥ a = 0 := hV.1.isSymm.dotProduct_mulVec_comm.trans hac
  have hva := hV.dotProduct_mulVec_nonneg a
  have hvc := hV.dotProduct_mulVec_nonneg c
  simp only [star_trivial] at hva hvc
  rw [hL, Measure.map_map (by fun_prop) hm, map_add_prod _ _ (by fun_prop) (by fun_prop),
    gaussianReal_map_const_mul, gaussianReal_map_const_mul, gaussianReal_conv_gaussianReal]
  rw [show ((fun q : ℝ × ℝ => α * q.1 + β * q.2) ∘ fun g => (a ⬝ᵥ g, c ⬝ᵥ g)) = ((α • a + β • c) ⬝ᵥ ·) by
    ext g; simp [add_dotProduct, smul_dotProduct], gaussCov_map_dot hV]
  have hv : (α • a + β • c) ⬝ᵥ V *ᵥ (α • a + β • c) = α ^ 2 * (a ⬝ᵥ V *ᵥ a) + β ^ 2 * (c ⬝ᵥ V *ᵥ c) := by
    simp only [mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, hac, hca,
      smul_eq_mul]
    ring
  congr 1
  · simp
  · ext
    rw [hv]
    simp only [NNReal.coe_add, NNReal.coe_mul, NNReal.coe_mk, Real.coe_toNNReal _ hva, Real.coe_toNNReal _ hvc,
      Real.coe_toNNReal _ (by positivity : 0 ≤ α ^ 2 * (a ⬝ᵥ V *ᵥ a) + β ^ 2 * (c ⬝ᵥ V *ᵥ c))]

/-- The unit-normalised direction c = V⁻¹u / (uᵀV⁻¹u) (referee fix F1): cᵀu = 1 and V c = u/(uᵀV⁻¹u). -/
def stepDir (V : Matrix (Fin k) (Fin k) ℝ) (u : Fin k → ℝ) : Fin k → ℝ := (u ⬝ᵥ V⁻¹ *ᵥ u)⁻¹ • V⁻¹ *ᵥ u

/-- One swap: the coordinate ζ = cᵀG of G along u (c = `stepDir V u`) is replaced by Q(ζ + w). -/
def swapStep (V : Matrix (Fin k) (Fin k) ℝ) (u : Fin k → ℝ) (Q : ℝ → ℝ) (p : (Fin k → ℝ) × ℝ) : Fin k → ℝ :=
  p.1 + (Q (stepDir V u ⬝ᵥ p.1 + p.2) - stepDir V u ⬝ᵥ p.1) • u

theorem measurable_swapStep (V : Matrix (Fin k) (Fin k) ℝ) (u : Fin k → ℝ) {Q : ℝ → ℝ} (hQ : Measurable Q) :
    Measurable (swapStep V u Q) := by
  unfold swapStep
  have hc := measurable_dot (stepDir V u)
  exact measurable_fst.add (((hQ.comp ((hc.comp measurable_fst).add measurable_snd)).sub
    (hc.comp measurable_fst)).smul_const u)

/-- **One swap step** (plan §2.3 (i)): N(0, V) ⊗ ν ↦ N(0, V + uuᵀ) whenever Q(σZ + w) ~ N(0, σ² + 1) with
    σ² = 1/(uᵀV⁻¹u) (this forces u ≠ 0). -/
theorem swapStep_law {V : Matrix (Fin k) (Fin k) ℝ} (hV : V.PosDef) {u : Fin k → ℝ} {ν : Measure ℝ}
    [IsProbabilityMeasure ν] {Q : ℝ → ℝ} (hQ : Measurable Q) {σ : ℝ} (hσ : σ ^ 2 * (u ⬝ᵥ V⁻¹ *ᵥ u) = 1)
    (hQlaw : ((gaussianReal 0 1).prod ν).map (fun p => Q (σ * p.1 + p.2)) = gaussianReal 0 (σ ^ 2 + 1).toNNReal) :
    ((gaussCov V).prod ν).map (swapStep V u Q) = gaussCov (V + vecMulVec u u) := by
  set x := u ⬝ᵥ V⁻¹ *ᵥ u
  set c := stepDir V u
  have hx : x ≠ 0 := by rintro h; simp [h] at hσ
  have hVV : V *ᵥ (V⁻¹ *ᵥ u) = u := by
    rw [mulVec_mulVec, mul_nonsing_inv _ (isUnit_iff_ne_zero.2 hV.det_pos.ne'), one_mulVec]
  have hsym : ∀ a b : Fin k → ℝ, a ⬝ᵥ V *ᵥ b = b ⬝ᵥ V *ᵥ a := fun _ _ => hV.1.isSymm.dotProduct_mulVec_comm
  have hVc : ∀ b, b ⬝ᵥ V *ᵥ c = x⁻¹ * (b ⬝ᵥ u) := fun b => by
    simp only [c, stepDir, mulVec_smul, hVV, dotProduct_smul, smul_eq_mul]
    rfl
  have hcu : c ⬝ᵥ u = 1 := by
    simp only [c, stepDir]
    rw [dotProduct_comm, dotProduct_smul, smul_eq_mul]
    exact inv_mul_cancel₀ hx
  have hcc : c ⬝ᵥ V *ᵥ c = σ ^ 2 := by
    rw [hVc, hcu, mul_one]
    exact eq_inv_of_mul_eq_one_left hσ |>.symm
  have hPSD := hV.posSemidef.add (posSemidef_vecMulVec_self_star u)
  simp only [star_trivial] at hPSD
  refine eq_gaussCov hPSD fun b => ?_
  set β := b ⬝ᵥ u
  set a := b - β • c
  have hac : a ⬝ᵥ V *ᵥ c = 0 := by
    simp only [a, sub_dotProduct, smul_dotProduct, hVc, hcu, β, smul_eq_mul]
    ring
  have haa : a ⬝ᵥ V *ᵥ a = b ⬝ᵥ V *ᵥ b - β ^ 2 * σ ^ 2 := by
    rw [hsym, show a = b - β • c from rfl, mulVec_sub, mulVec_smul, dotProduct_sub, dotProduct_smul]
    simp only [sub_dotProduct, smul_dotProduct, hVc, hcu, smul_eq_mul, hsym c b]
    rw [show x⁻¹ = σ ^ 2 from (eq_inv_of_mul_eq_one_left hσ).symm]
    ring
  have hstep : (fun p => b ⬝ᵥ swapStep V u Q p) = fun p => a ⬝ᵥ p.1 + β * Q (c ⬝ᵥ p.1 + p.2) := by
    ext p
    simp only [swapStep, dotProduct_add, dotProduct_smul, smul_eq_mul, a, sub_dotProduct, smul_dotProduct, c]
    ring
  have hN2 : gaussianReal 0 (c ⬝ᵥ V *ᵥ c).toNNReal = (gaussianReal 0 1).map (σ * ·) := by
    rw [gaussianReal_map_const_mul, hcc]
    congr 1
    · simp
    · ext; simp [Real.coe_toNNReal _ (sq_nonneg σ)]
  have hpair := gaussCov_map_pair hV.posSemidef hac
  have hm : Measurable fun g : Fin k → ℝ => (a ⬝ᵥ g, c ⬝ᵥ g) := (measurable_dot a).prodMk (measurable_dot c)
  have hβQ : ((gaussianReal 0 (c ⬝ᵥ V *ᵥ c).toNNReal).prod ν).map (fun q => β * Q (q.1 + q.2)) =
      gaussianReal 0 (β ^ 2 * (σ ^ 2 + 1)).toNNReal := by
    rw [hN2, ← Measure.map_id (μ := ν), Measure.map_prod_map _ _ (measurable_const_mul σ) measurable_id,
      Measure.map_map (g := fun q : ℝ × ℝ => β * Q (q.1 + q.2)) (by fun_prop)
        ((measurable_const_mul σ).prodMap measurable_id),
      show (fun q : ℝ × ℝ => β * Q (q.1 + q.2)) ∘ Prod.map (σ * ·) id =
        (β * ·) ∘ fun p : ℝ × ℝ => Q (σ * p.1 + p.2) from rfl,
      ← Measure.map_map (measurable_const_mul β) (by fun_prop),
      hQlaw, gaussianReal_map_const_mul]
    congr 1
    · simp
    · ext
      simp [Real.coe_toNNReal _ (by positivity : (0 : ℝ) ≤ σ ^ 2 + 1),
        Real.coe_toNNReal _ (by positivity : (0 : ℝ) ≤ β ^ 2 * (σ ^ 2 + 1))]
  rw [Measure.map_map (measurable_dot b) (measurable_swapStep V u hQ), Function.comp_def, hstep,
    show (fun p : (Fin k → ℝ) × ℝ => a ⬝ᵥ p.1 + β * Q (c ⬝ᵥ p.1 + p.2)) =
      (fun q : (ℝ × ℝ) × ℝ => q.1.1 + β * Q (q.1.2 + q.2)) ∘ Prod.map (fun g => (a ⬝ᵥ g, c ⬝ᵥ g)) id from rfl,
    ← Measure.map_map (by fun_prop) (hm.prodMap measurable_id), ← Measure.map_prod_map _ _ hm measurable_id,
    Measure.map_id, hpair,
    show (fun q : (ℝ × ℝ) × ℝ => q.1.1 + β * Q (q.1.2 + q.2)) =
      (fun q : ℝ × (ℝ × ℝ) => id q.1 + β * Q (q.2.1 + q.2.2)) ∘ MeasurableEquiv.prodAssoc from rfl,
    ← Measure.map_map (by fun_prop) MeasurableEquiv.prodAssoc.measurable, Measure.prodAssoc_prod,
    map_add_prod _ _ measurable_id (g := fun q : ℝ × ℝ => β * Q (q.1 + q.2)) (by fun_prop), Measure.map_id, hβQ,
    gaussianReal_conv_gaussianReal]
  have hbb := hPSD.dotProduct_mulVec_nonneg b
  simp only [star_trivial] at hbb
  congr 1
  · simp
  · have ha0 : 0 ≤ a ⬝ᵥ V *ᵥ a := by simpa using hV.posSemidef.dotProduct_mulVec_nonneg a
    ext
    rw [NNReal.coe_add, Real.coe_toNNReal _ ha0, Real.coe_toNNReal _ (by positivity), Real.coe_toNNReal _ hbb, haa,
      add_mulVec, dotProduct_add, vecMulVec_mulVec, dotProduct_smul, op_smul_eq_smul, smul_eq_mul,
      dotProduct_comm u b]
    ring

/-- σ = (uᵀV⁻¹u)^{−1/2}, the smoothing scale of the step. -/
def swapScale (V : Matrix (Fin k) (Fin k) ℝ) (u : Fin k → ℝ) : ℝ := (Real.sqrt (u ⬝ᵥ V⁻¹ *ᵥ u))⁻¹

/-- The step with the swap map Q_{ν,σ} of `Swap.Quantile` at σ = `swapScale V u`. -/
theorem swapStep_swapMap_law {V : Matrix (Fin k) (Fin k) ℝ} (hV : V.PosDef) {u : Fin k → ℝ} (hu : u ≠ 0)
    {ν : Measure ℝ} [IsProbabilityMeasure ν] :
    ((gaussCov V).prod ν).map (swapStep V u (swapMap ν (swapScale V u))) = gaussCov (V + vecMulVec u u) := by
  have hx : 0 < u ⬝ᵥ V⁻¹ *ᵥ u := by simpa using hV.inv.dotProduct_mulVec_pos hu
  refine swapStep_law hV ((measurable_swapMap (ν := ν)).comp (measurable_const.prodMk measurable_id)) ?_
    (swapMap_law (inv_pos.2 (Real.sqrt_pos.2 hx)))
  rw [swapScale, inv_pow, Real.sq_sqrt hx.le, inv_mul_cancel₀ hx.ne']
