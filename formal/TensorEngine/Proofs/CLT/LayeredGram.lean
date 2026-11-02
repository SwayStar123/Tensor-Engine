/- Multi-input Gram fluctuations through every fixed depth of a Gaussian MLP, jointly with the next
   layer's statistics. -/
import TensorEngine.Proofs.CLT.GramStep

open MeasureTheory ProbabilityTheory Matrix Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

variable {k : ℕ}

/-- The Gram matrix of the inputs of layer l + 1 over k network inputs, as executed. -/
def gramPost (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x : Fin k → Fin d0 → ℝ) (l : ℕ) (ω : Space d0 n l) :
    Matrix (Fin k) (Fin k) ℝ :=
  gram (fanIn d0 n l) (fun a => post d0 n σ φ (x a) l ω)

/-- The tests φ(u_a) φ(u_b) whose averages over units are the next Gram matrix. -/
def productTests (φ : ℝ → ℝ) : Fin k × Fin k → (Fin k → ℝ) → ℝ :=
  fun ab u => φ (u ab.1) * φ (u ab.2)

/-- The multi-input kernel recursion: K_(l+1) = E φ(U) φ(U)ᵀ, U ~ N(0, σ² K_l). -/
def gramKernel (σ : ℝ) (φ : ℝ → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) : ℕ → Matrix (Fin k) (Fin k) ℝ
  | 0 => K0
  | l + 1 => Matrix.of fun a b => gaussMean (productTests φ (a, b)) (σ ^ 2 • gramKernel σ φ K0 l)

/-- The Gram fluctuation covariance: fresh product-test covariance plus the previous Gram covariance
    propagated through the covariance gradient. -/
def gramVariance (σ : ℝ) (φ : ℝ → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) :
    ℕ → Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ
  | 0 => 0
  | l + 1 => gramTestCov σ (productTests φ) (gramKernel σ φ K0 l) +
      gramSlope σ (productTests φ) (gramKernel σ φ K0 l) * gramVariance σ φ K0 l *
        (gramSlope σ (productTests φ) (gramKernel σ φ K0 l))ᵀ

/-- Polynomially bounded measurable tests are square-integrable under every Gaussian. -/
lemma memLp_gaussian_test {ι : Type*} [Fintype ι] [DecidableEq ι] {ψ : (ι → ℝ) → ℝ}
    (hψm : Measurable ψ) {C : ℝ} {p : ℕ} (hψ : ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p))
    (S : Matrix ι ι ℝ) :
    MemLp (fun y : EuclideanSpace ℝ ι => ψ y.ofLp) 2 (multivariateGaussian 0 S) := by
  set ν := multivariateGaussian 0 S
  have hm : AEStronglyMeasurable (fun y : EuclideanSpace ℝ ι => ψ y.ofLp) ν :=
    (hψm.comp (by fun_prop)).aestronglyMeasurable
  refine (memLp_two_iff_integrable_sq hm).2 ?_
  have hnorm : Integrable (fun y : EuclideanSpace ℝ ι => ‖y‖ ^ (2 * p)) ν :=
    (IsGaussian.memLp_id ν ((2 * p : ℕ) : ENNReal) (ENNReal.natCast_ne_top _)).integrable_norm_pow'
  refine ((integrable_const (1 : ℝ)).add hnorm |>.const_mul (2 * C ^ 2)).mono' (hm.pow 2)
    (Filter.Eventually.of_forall fun y => ?_)
  have hr : ‖y.ofLp‖ ≤ ‖y‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg y)).2 fun i => PiLp.norm_apply_le y i
  have ha : 0 ≤ ‖y.ofLp‖ ^ p := by positivity
  have h1 : |ψ y.ofLp| ^ 2 ≤ (C * (1 + ‖y.ofLp‖ ^ p)) ^ 2 :=
    pow_le_pow_left₀ (abs_nonneg _) (hψ _) 2
  have h2 : (‖y.ofLp‖ ^ p) ^ 2 ≤ ‖y‖ ^ (2 * p) := by
    rw [← pow_mul, mul_comm]
    exact pow_le_pow_left₀ (norm_nonneg _) hr _
  simp only [Real.norm_eq_abs, abs_pow, Pi.add_apply]
  nlinarith [mul_nonneg (sq_nonneg C) (sq_nonneg (1 - ‖y.ofLp‖ ^ p)),
    mul_le_mul_of_nonneg_left h2 (sq_nonneg C)]

lemma productTests_measurable {φ : ℝ → ℝ} (hφm : Measurable φ) (ab : Fin k × Fin k) :
    Measurable (productTests φ ab) := by
  unfold productTests
  fun_prop

lemma productTests_continuous {φ : ℝ → ℝ} (hφc : Continuous φ) (ab : Fin k × Fin k) :
    Continuous (productTests φ ab) := by
  unfold productTests
  fun_prop

/-- Products of polynomially bounded activations are polynomially bounded. -/
lemma productTests_growth {φ : ℝ → ℝ} {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (ab : Fin k × Fin k) (u : Fin k → ℝ) :
    |productTests φ ab u| ≤ 2 * Cφ ^ 2 * (1 + ‖u‖ ^ (2 * pφ)) := by
  have hC : 0 ≤ Cφ := by
    have h := (abs_nonneg (φ 0)).trans (hφ 0)
    have hpos : 0 < 1 + |(0 : ℝ)| ^ pφ := by positivity
    exact nonneg_of_mul_nonneg_left h hpos
  have hb (i : Fin k) : |φ (u i)| ≤ Cφ * (1 + ‖u‖ ^ pφ) :=
    (hφ _).trans (by gcongr; exact norm_le_pi_norm u i)
  have hA : 0 ≤ ‖u‖ ^ pφ := by positivity
  rw [productTests, abs_mul]
  calc |φ (u ab.1)| * |φ (u ab.2)|
      ≤ (Cφ * (1 + ‖u‖ ^ pφ)) * (Cφ * (1 + ‖u‖ ^ pφ)) :=
        mul_le_mul (hb _) (hb _) (abs_nonneg _) (by positivity)
    _ ≤ 2 * Cφ ^ 2 * (1 + ‖u‖ ^ (2 * pφ)) := by
        rw [pow_mul', sq]
        nlinarith [mul_nonneg (sq_nonneg Cφ) (sq_nonneg (1 - ‖u‖ ^ pφ))]

/-- The product tests are square-integrable under every limiting row law. -/
lemma memLp_productTests {σ : ℝ} {φ : ℝ → ℝ} (hφm : Measurable φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (K : Matrix (Fin k) (Fin k) ℝ) (t : Fin k × Fin k) :
    MemLp (fun y : EuclideanSpace ℝ (Fin k) => productTests φ t y.ofLp) 2
      (multivariateGaussian 0 (σ ^ 2 • K)) :=
  memLp_gaussian_test (productTests_measurable hφm t) (productTests_growth hφ t) _

lemma gramTestCov_posSemidef {σ : ℝ} {φ : ℝ → ℝ} (hφm : Measurable φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (K : Matrix (Fin k) (Fin k) ℝ) :
    (gramTestCov σ (productTests φ) K).PosSemidef :=
  testCov_posSemidef _ (memLp_productTests hφm hφ K)

lemma gramVariance_posSemidef (σ : ℝ) (φ : ℝ → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) (l : ℕ)
    (hφm : Measurable φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) :
    (gramVariance σ φ K0 l).PosSemidef := by
  induction l with
  | zero => exact Matrix.PosSemidef.zero
  | succ l ih =>
      refine (gramTestCov_posSemidef hφm hφ _).add ?_
      simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using
        ih.mul_mul_conjTranspose_same (gramSlope σ (productTests φ) (gramKernel σ φ K0 l))

/-- A nonconstant activation keeps the kernel nondegenerate at every depth. -/
theorem gramKernel_posDef {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (hnc : ∃ y z, φ y ≠ φ z)
    {K0 : Matrix (Fin k) (Fin k) ℝ} (hK0 : K0.PosDef) (l : ℕ) : (gramKernel σ φ K0 l).PosDef := by
  induction l with
  | zero => exact hK0
  | succ l ih =>
      have hS : (σ ^ 2 • gramKernel σ φ K0 l).PosDef := ih.smul (by positivity)
      set ν := multivariateGaussian 0 (σ ^ 2 • gramKernel σ φ K0 l)
      have hint (a b : Fin k) :
          Integrable (fun y : EuclideanSpace ℝ (Fin k) => φ (y.ofLp a) * φ (y.ofLp b)) ν :=
        (memLp_productTests hφc.measurable hφ _ (a, b)).integrable one_le_two
      rw [Matrix.posDef_iff_dotProduct_mulVec]
      refine ⟨?_, fun c hc => ?_⟩
      · ext a b
        simp [gramKernel, gaussMean, productTests, mul_comm]
      have hexp (c : Fin k → ℝ) (y : EuclideanSpace ℝ (Fin k)) :
          (∑ a, c a * φ (y.ofLp a)) ^ 2 =
            ∑ a, ∑ b, c a * c b * (φ (y.ofLp a) * φ (y.ofLp b)) := by
        rw [sq, Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
      have hgint : Integrable (fun y : EuclideanSpace ℝ (Fin k) =>
          (∑ a, c a * φ (y.ofLp a)) ^ 2) ν := by
        simp only [hexp]
        exact integrable_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ =>
          (hint a b).const_mul _
      have hq : star c ⬝ᵥ (gramKernel σ φ K0 (l + 1) *ᵥ c) =
          ∫ y, (∑ a, c a * φ (y.ofLp a)) ^ 2 ∂ν := by
        simp only [hexp]
        rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ =>
          (hint a b).const_mul _]
        simp only [dotProduct, mulVec, star_trivial, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [integral_finsetSum _ fun b _ => (hint a b).const_mul _]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [integral_const_mul]
        simp only [gramKernel, gaussMean, productTests, Matrix.of_apply]
        ring
      rw [hq]
      obtain ⟨a, ha⟩ := Function.ne_iff.1 hc
      obtain ⟨y0, z0, hyz⟩ := hnc
      refine integral_multivariateGaussian_pos hS (by fun_prop) (fun y => sq_nonneg _) ?_ hgint
      by_contra hneg
      push Not at hneg
      have hzero (y : EuclideanSpace ℝ (Fin k)) : ∑ b, c b * φ (y.ofLp b) = 0 :=
        pow_eq_zero_iff (two_ne_zero) |>.1 (le_antisymm (hneg y) (sq_nonneg _))
      have hdiff := (hzero (WithLp.toLp 2 (Function.update 0 a y0))).trans
        (hzero (WithLp.toLp 2 (Function.update 0 a z0))).symm
      rw [← sub_eq_zero, ← Finset.sum_sub_distrib, Finset.sum_eq_single a] at hdiff
      · simp only [Function.update_self, ← mul_sub] at hdiff
        exact (mul_ne_zero ha (sub_ne_zero.2 hyz)) hdiff
      · intro b _ hb
        simp [Function.update_of_ne hb]
      · simp

/-- The statistic block of a centred Gaussian vector is Gaussian with the lower-right covariance block. -/
lemma map_inr_multivariateGaussian {I T : Type*} [Fintype I] [Fintype T] [DecidableEq I]
    [DecidableEq T] {S : Matrix (I ⊕ T) (I ⊕ T) ℝ} (hS : S.PosSemidef) :
    (multivariateGaussian 0 S).map
        (fun z : EuclideanSpace ℝ (I ⊕ T) => (WithLp.toLp 2 fun t => z (Sum.inr t) :
          EuclideanSpace ℝ T)) = multivariateGaussian 0 S.toBlocks₂₂ := by
  refine Measure.ext_of_charFun (funext fun t => ?_)
  have h22 : S.toBlocks₂₂.PosSemidef := hS.submatrix Sum.inr
  rw [charFun_multivariateGaussian h22, charFun_apply,
    integral_map (by fun_prop) (by fun_prop)]
  let e : EuclideanSpace ℝ (I ⊕ T) := WithLp.toLp 2 (Sum.elim 0 t.ofLp)
  have hinner (y : EuclideanSpace ℝ (I ⊕ T)) :
      inner ℝ (WithLp.toLp 2 fun t => y (Sum.inr t) : EuclideanSpace ℝ T) t = inner ℝ y e := by
    simp [e, PiLp.inner_apply, Fintype.sum_sum_type]
  simp_rw [hinner]
  rw [← charFun_apply, charFun_multivariateGaussian hS]
  simp [e, dotProduct, Matrix.mulVec, Fintype.sum_sum_type, Matrix.toBlocks₂₂]

/-- The Gram matrix entering layer l + 1 and statistics of its preactivation rows, √n-centred. -/
def layeredGramStatistic {d0 : ℕ} {T : Type*} (σ : ℝ) (φ : ℝ → ℝ) (ψ : T → (Fin k → ℝ) → ℝ)
    (x : Fin k → Fin d0 → ℝ) (l n : ℕ) (ω : Space d0 n (l + 1)) :
    EuclideanSpace ℝ ((Fin k × Fin k) ⊕ T) :=
  gramStepStatistic σ ψ (gramKernel σ φ (gram d0 x) l) (fanIn d0 n l) n
    (fun a => post d0 n σ φ (x a) l ω.1) ω.2

/-- One layer from the Gram CLT of its inputs: the step theorem on the executed network. -/
private lemma layered_gram_step {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ)
    {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ))
    {d0 : ℕ} (x : Fin k → Fin d0 → ℝ) (l : ℕ) (hK : (gramKernel σ φ (gram d0 x) l).PosDef)
    (hprev : TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gramPost d0 n σ φ x l ω ab.1 ab.2 - gramKernel σ φ (gram d0 x) l ab.1 ab.2) :
          EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l) (multivariateGaussian 0 (gramVariance σ φ (gram d0 x) l))) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVariance σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l))
        (gramSlope σ ψ (gramKernel σ φ (gram d0 x) l)))) :=
  gaussian_gram_step_joint_clt (fun n => law d0 n l) (fun n => fanIn d0 n l)
    (fun n ω b => post d0 n σ φ (x b) l ω)
    (fun n => measurable_pi_iff.2 fun b => measurable_post d0 n σ hφc.measurable (x b) l) hK
    (gramVariance_posSemidef σ φ _ l hφc.measurable hφ) hprev hσ hψc hψ

/-- **Gram CLT at every fixed depth.** The √n-centred Gram matrix of the inputs of layer l + 1. -/
theorem layered_gram_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (hK : ∀ m < l, (gramKernel σ φ (gram d0 x) m).PosDef) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gramPost d0 n σ φ x l ω ab.1 ab.2 - gramKernel σ φ (gram d0 x) l ab.1 ab.2) :
          EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l) (multivariateGaussian 0 (gramVariance σ φ (gram d0 x) l)) := by
  induction l with
  | zero =>
      refine ⟨fun n => ?_, aemeasurable_id, ?_⟩
      · simp only [gramPost, gramKernel, fanIn, post, sub_self, mul_zero]
        exact aemeasurable_const
      simp only [gramPost, gramKernel, gramVariance, fanIn, post, sub_self, mul_zero,
        Measure.map_const, measure_univ, one_smul, Measure.map_id]
      have h0 : multivariateGaussian (0 : EuclideanSpace ℝ (Fin k × Fin k)) 0 =
          Measure.dirac 0 := by
        simp [multivariateGaussian, Measure.map_const]
      exact tendsto_const_nhds.congr fun n => Subtype.ext h0
  | succ l ih =>
      have hKl : (gramKernel σ φ (gram d0 x) l).PosDef := hK l (Nat.lt_succ_self l)
      have hstep := layered_gram_step hσ hφc hφ
        (ψ := productTests φ) (productTests_continuous hφc) (productTests_growth hφ) x l hKl
        (ih fun m hm => hK m (Nat.lt_succ_of_lt hm))
      have h := hstep.continuous_comp
        (g := fun z : EuclideanSpace ℝ ((Fin k × Fin k) ⊕ (Fin k × Fin k)) =>
          (WithLp.toLp 2 fun t => z (Sum.inr t) : EuclideanSpace ℝ (Fin k × Fin k))) (by fun_prop)
      have hlimit := map_inr_multivariateGaussian (gramStepCovariance_posSemidef
        (gramVariance_posSemidef σ φ (gram d0 x) l hφc.measurable hφ)
        (gramTestCov_posSemidef (σ := σ) hφc.measurable hφ (gramKernel σ φ (gram d0 x) l))
        (gramSlope σ (productTests φ) (gramKernel σ φ (gram d0 x) l)))
      refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
      have ht := h.tendsto
      simp only [Function.comp_def, id_eq, hlimit] at ht
      simp only [Measure.map_id]
      exact ht

/-- **Joint multi-input CLT at every fixed depth.** The Gram matrix of layer l over k inputs and
    finitely many statistics of the layer-(l+1) preactivation rows converge jointly to a Gaussian whose
    covariance is given by the explicit recursion: Gram block `gramVariance`, cross block V Jᵀ, and
    statistic block C + J V Jᵀ (C the fresh test covariance, J the covariance gradient). -/
theorem layered_gram_statistic_joint_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ)
    {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (hK : ∀ m ≤ l, (gramKernel σ φ (gram d0 x) m).PosDef) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVariance σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l)) (gramSlope σ ψ (gramKernel σ φ (gram d0 x) l)))) :=
  layered_gram_step hσ hφc hφ hψc hψ x l (hK l le_rfl)
    (layered_gram_clt hσ hφc hφ d0 x l fun m hm => hK m hm.le)

/-- The same with the nondegeneracy discharged: linearly independent inputs (nondegenerate input Gram)
    and a nonconstant activation. -/
theorem layered_gram_statistic_joint_clt_of_nonconstant {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hnc : ∃ y z, φ y ≠ φ z)
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (hx : (gram d0 x).PosDef) (l : ℕ) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVariance σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l)) (gramSlope σ ψ (gramKernel σ φ (gram d0 x) l)))) :=
  layered_gram_statistic_joint_clt hσ hφc hφ hψc hψ d0 x l
    fun m _ => gramKernel_posDef hσ hφc hφ hnc hx m

#print axioms gramVariance_posSemidef
#print axioms gramKernel_posDef
#print axioms layered_gram_clt
#print axioms layered_gram_statistic_joint_clt
#print axioms layered_gram_statistic_joint_clt_of_nonconstant

end TensorEngine.CLT
