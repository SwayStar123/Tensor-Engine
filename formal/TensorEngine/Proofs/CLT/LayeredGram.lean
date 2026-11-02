/- Gram fluctuations through every fixed depth of a layered program (k vectors per layer, one fresh
   Gaussian matrix per layer), jointly with the next layer's statistics; the Gaussian MLP is an instance. -/
import TensorEngine.Proofs.CLT.GramStep

open MeasureTheory ProbabilityTheory Matrix Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

variable {k : ℕ}

/-- The k vectors entering layer l + 1 of a layered program: the inputs, then φ l a of each unit's k
    preactivation coordinates. -/
def progPost (d0 n : ℕ) (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ) (x : Fin k → Fin d0 → ℝ) :
    (l : ℕ) → Space d0 n l → Fin k → Fin (fanIn d0 n l) → ℝ
  | 0 => fun _ => x
  | l + 1 => fun ω a i => φ l a (fun b =>
      Ops.linear (σ / Real.sqrt (fanIn d0 n l)) ω.2 (progPost d0 n σ φ x l ω.1 b) i)

/-- The tests φ_a(u) φ_b(u) whose averages over units are the next Gram matrix. -/
def productTests (φ : Fin k → (Fin k → ℝ) → ℝ) : Fin k × Fin k → (Fin k → ℝ) → ℝ :=
  fun ab u => φ ab.1 u * φ ab.2 u

/-- The multi-input kernel recursion: K_(l+1) = E φ_l(U) φ_l(U)ᵀ, U ~ N(0, σ² K_l). -/
def gramKernel (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) :
    ℕ → Matrix (Fin k) (Fin k) ℝ
  | 0 => K0
  | l + 1 => Matrix.of fun a b =>
      gaussMean (productTests (φ l) (a, b)) (σ ^ 2 • gramKernel σ φ K0 l)

/-- The Gram fluctuation covariance for a given covariance slope: fresh product-test covariance plus the
    previous Gram covariance propagated through the slope. -/
def gramVarianceWith (slope : (Fin k × Fin k → (Fin k → ℝ) → ℝ) → Matrix (Fin k) (Fin k) ℝ →
      Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ)
    (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) :
    ℕ → Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ
  | 0 => 0
  | l + 1 => gramTestCov σ (productTests (φ l)) (gramKernel σ φ K0 l) +
      slope (productTests (φ l)) (gramKernel σ φ K0 l) * gramVarianceWith slope σ φ K0 l *
        (slope (productTests (φ l)) (gramKernel σ φ K0 l))ᵀ

/-- The Gram fluctuation covariance with the covariance-gradient slope (nondegenerate kernels). -/
def gramVariance (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) :
    ℕ → Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ :=
  gramVarianceWith (gramSlope σ) σ φ K0

@[simp] lemma gramVariance_zero (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) :
    gramVariance σ φ K0 0 = 0 := rfl

lemma gramVariance_succ (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ) (K0 : Matrix (Fin k) (Fin k) ℝ) (l : ℕ) :
    gramVariance σ φ K0 (l + 1) = gramTestCov σ (productTests (φ l)) (gramKernel σ φ K0 l) +
      gramSlope σ (productTests (φ l)) (gramKernel σ φ K0 l) * gramVariance σ φ K0 l *
        (gramSlope σ (productTests (φ l)) (gramKernel σ φ K0 l))ᵀ := rfl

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
  have ha : 0 ≤ ‖y.ofLp‖ ^ p := by positivity
  have h1 : |ψ y.ofLp| ^ 2 ≤ (C * (1 + ‖y.ofLp‖ ^ p)) ^ 2 :=
    pow_le_pow_left₀ (abs_nonneg _) (hψ _) 2
  have h2 : (‖y.ofLp‖ ^ p) ^ 2 ≤ ‖y‖ ^ (2 * p) := by
    rw [← pow_mul, mul_comm]
    exact pow_le_pow_left₀ (norm_nonneg _) (norm_ofLp_le y) _
  simp only [Real.norm_eq_abs, abs_pow, Pi.add_apply]
  nlinarith [mul_nonneg (sq_nonneg C) (sq_nonneg (1 - ‖y.ofLp‖ ^ p)),
    mul_le_mul_of_nonneg_left h2 (sq_nonneg C)]

lemma measurable_progPost (d0 n : ℕ) (σ : ℝ) {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφm : ∀ l a, Measurable (φ l a)) (x : Fin k → Fin d0 → ℝ) :
    ∀ l, Measurable (progPost d0 n σ φ x l)
  | 0 => measurable_const
  | l + 1 => by
      have ih := measurable_progPost d0 n σ hφm x l
      refine measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun i : Fin n => ?_
      refine (hφm l a).comp (measurable_pi_iff.2 fun b => ?_)
      show Measurable fun p : Space d0 n l × (Fin n → Fin (fanIn d0 n l) → ℝ) =>
        Ops.linear (σ / Real.sqrt (fanIn d0 n l)) p.2 (progPost d0 n σ φ x l p.1 b) i
      simp only [Ops.linear_apply]
      exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
          ((measurable_pi_apply j).comp ((measurable_pi_apply b).comp (ih.comp measurable_fst)))) _

lemma productTests_measurable {φ : Fin k → (Fin k → ℝ) → ℝ} (hφm : ∀ a, Measurable (φ a))
    (ab : Fin k × Fin k) : Measurable (productTests φ ab) :=
  (hφm _).mul (hφm _)

lemma productTests_continuous {φ : Fin k → (Fin k → ℝ) → ℝ} (hφc : ∀ a, Continuous (φ a))
    (ab : Fin k × Fin k) : Continuous (productTests φ ab) :=
  (hφc _).mul (hφc _)

/-- Products of polynomially bounded layer maps are polynomially bounded. -/
lemma productTests_growth {φ : Fin k → (Fin k → ℝ) → ℝ} {C : ℝ} {p : ℕ}
    (hφ : ∀ a u, |φ a u| ≤ C * (1 + ‖u‖ ^ p)) (ab : Fin k × Fin k) (u : Fin k → ℝ) :
    |productTests φ ab u| ≤ 2 * C ^ 2 * (1 + ‖u‖ ^ (2 * p)) := by
  have hC : 0 ≤ C := nonneg_of_growth (by positivity) (hφ ab.1 0)
  have hA : 0 ≤ ‖u‖ ^ p := by positivity
  rw [productTests, abs_mul]
  calc |φ ab.1 u| * |φ ab.2 u|
      ≤ (C * (1 + ‖u‖ ^ p)) * (C * (1 + ‖u‖ ^ p)) :=
        mul_le_mul (hφ _ _) (hφ _ _) (abs_nonneg _) (by positivity)
    _ ≤ 2 * C ^ 2 * (1 + ‖u‖ ^ (2 * p)) := by
        rw [pow_mul', sq]
        nlinarith [mul_nonneg (sq_nonneg C) (sq_nonneg (1 - ‖u‖ ^ p))]

private lemma pow_le_one_add_pow {x : ℝ} (hx : 0 ≤ x) {m n : ℕ} (h : m ≤ n) : x ^ m ≤ 1 + x ^ n := by
  rcases le_total x 1 with h1 | h1
  · have := pow_le_one₀ hx h1 (n := m)
    have : 0 ≤ x ^ n := by positivity
    linarith
  · have := pow_le_pow_right₀ h1 h
    linarith

/-- Finitely many polynomially bounded maps share one polynomial bound. -/
private lemma layer_growth {φ : Fin k → (Fin k → ℝ) → ℝ}
    (h : ∀ a, ∃ C p, ∀ u, |φ a u| ≤ C * (1 + ‖u‖ ^ p)) :
    ∃ C p, ∀ a u, |φ a u| ≤ C * (1 + ‖u‖ ^ p) := by
  choose C p hCp using h
  have hC (a : Fin k) : 0 ≤ C a := nonneg_of_growth (by positivity) (hCp a 0)
  refine ⟨2 * ∑ a, C a, Finset.univ.sup p, fun a u => ?_⟩
  have hle : C a ≤ ∑ a, C a := Finset.single_le_sum (fun b _ => hC b) (Finset.mem_univ a)
  have hpow := pow_le_one_add_pow (norm_nonneg u) (Finset.le_sup (f := p) (Finset.mem_univ a))
  have hn : 0 ≤ ‖u‖ ^ Finset.univ.sup p := by positivity
  calc |φ a u| ≤ C a * (1 + ‖u‖ ^ p a) := hCp a u
    _ ≤ C a * (2 * (1 + ‖u‖ ^ Finset.univ.sup p)) := mul_le_mul_of_nonneg_left (by linarith) (hC a)
    _ ≤ (2 * ∑ a, C a) * (1 + ‖u‖ ^ Finset.univ.sup p) := by nlinarith [hC a]

/-- The product tests are square-integrable under every limiting row law. -/
lemma memLp_productTests {σ : ℝ} {φ : Fin k → (Fin k → ℝ) → ℝ} (hφm : ∀ a, Measurable (φ a))
    {C : ℝ} {p : ℕ} (hφ : ∀ a u, |φ a u| ≤ C * (1 + ‖u‖ ^ p)) (K : Matrix (Fin k) (Fin k) ℝ)
    (t : Fin k × Fin k) :
    MemLp (fun y : EuclideanSpace ℝ (Fin k) => productTests φ t y.ofLp) 2
      (multivariateGaussian 0 (σ ^ 2 • K)) :=
  memLp_gaussian_test (productTests_measurable hφm t) (productTests_growth hφ t) _

lemma gramTestCov_posSemidef {σ : ℝ} {φ : Fin k → (Fin k → ℝ) → ℝ} (hφm : ∀ a, Measurable (φ a))
    {C : ℝ} {p : ℕ} (hφ : ∀ a u, |φ a u| ≤ C * (1 + ‖u‖ ^ p)) (K : Matrix (Fin k) (Fin k) ℝ) :
    (gramTestCov σ (productTests φ) K).PosSemidef :=
  testCov_posSemidef _ (memLp_productTests hφm hφ K)

lemma gramVarianceWith_posSemidef (slope : (Fin k × Fin k → (Fin k → ℝ) → ℝ) → Matrix (Fin k) (Fin k) ℝ →
      Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ) (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ)
    (K0 : Matrix (Fin k) (Fin k) ℝ) (l : ℕ) (hφc : ∀ l a, Continuous (φ l a))
    (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p)) :
    (gramVarianceWith slope σ φ K0 l).PosSemidef := by
  induction l with
  | zero => exact Matrix.PosSemidef.zero
  | succ l ih =>
      obtain ⟨C, p, hCp⟩ := layer_growth (hφ l)
      refine (gramTestCov_posSemidef (fun a => (hφc l a).measurable) hCp _).add ?_
      simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using
        ih.mul_mul_conjTranspose_same (slope (productTests (φ l)) (gramKernel σ φ K0 l))

lemma gramVariance_posSemidef (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ)
    (K0 : Matrix (Fin k) (Fin k) ℝ) (l : ℕ) (hφc : ∀ l a, Continuous (φ l a))
    (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p)) :
    (gramVariance σ φ K0 l).PosSemidef :=
  gramVarianceWith_posSemidef _ σ φ K0 l hφc hφ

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
def layeredGramStatistic {d0 : ℕ} {T : Type*} (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ)
    (ψ : T → (Fin k → ℝ) → ℝ) (x : Fin k → Fin d0 → ℝ) (l n : ℕ) (ω : Space d0 n (l + 1)) :
    EuclideanSpace ℝ ((Fin k × Fin k) ⊕ T) :=
  gramStepStatistic σ ψ (gramKernel σ φ (gram d0 x) l) (fanIn d0 n l) n
    (progPost d0 n σ φ x l ω.1) ω.2

/-- One layer from the Gram CLT of its inputs: the step theorem on the executed program. -/
private lemma layered_gram_step {σ : ℝ} (hσ : σ ≠ 0) {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφc : ∀ l a, Continuous (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ))
    {d0 : ℕ} (x : Fin k → Fin d0 → ℝ) (l : ℕ) (hK : (gramKernel σ φ (gram d0 x) l).PosDef)
    (hprev : TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn d0 n l) (progPost d0 n σ φ x l ω) ab.1 ab.2 -
          gramKernel σ φ (gram d0 x) l ab.1 ab.2) : EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l) (multivariateGaussian 0 (gramVariance σ φ (gram d0 x) l))) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVariance σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l))
        (gramSlope σ ψ (gramKernel σ φ (gram d0 x) l)))) :=
  gaussian_gram_step_joint_clt (fun n => law d0 n l) (fun n => fanIn d0 n l)
    (fun n ω => progPost d0 n σ φ x l ω)
    (fun n => measurable_progPost d0 n σ (fun l a => (hφc l a).measurable) x l) hK
    (gramVariance_posSemidef σ φ _ l hφc hφ) hprev hσ hψc hψ

/-- **Gram CLT at every fixed depth.** The √n-centred Gram matrix of the inputs of layer l + 1. -/
theorem layered_gram_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφc : ∀ l a, Continuous (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (hK : ∀ m < l, (gramKernel σ φ (gram d0 x) m).PosDef) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn d0 n l) (progPost d0 n σ φ x l ω) ab.1 ab.2 -
          gramKernel σ φ (gram d0 x) l ab.1 ab.2) : EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l) (multivariateGaussian 0 (gramVariance σ φ (gram d0 x) l)) := by
  induction l with
  | zero =>
      refine ⟨fun n => ?_, aemeasurable_id, ?_⟩
      · simp only [progPost, gramKernel, fanIn, sub_self, mul_zero]
        exact aemeasurable_const
      simp only [progPost, gramKernel, gramVariance, fanIn, sub_self, mul_zero,
        Measure.map_const, measure_univ, one_smul, Measure.map_id]
      have h0 : multivariateGaussian (0 : EuclideanSpace ℝ (Fin k × Fin k)) 0 =
          Measure.dirac 0 := by
        simp [multivariateGaussian, Measure.map_const]
      exact tendsto_const_nhds.congr fun n => Subtype.ext h0
  | succ l ih =>
      have hKl : (gramKernel σ φ (gram d0 x) l).PosDef := hK l (Nat.lt_succ_self l)
      obtain ⟨C, p, hCp⟩ := layer_growth (hφ l)
      have hstep := layered_gram_step hσ hφc hφ
        (ψ := productTests (φ l)) (productTests_continuous (hφc l)) (productTests_growth hCp) x l hKl
        (ih fun m hm => hK m (Nat.lt_succ_of_lt hm))
      have h := hstep.continuous_comp
        (g := fun z : EuclideanSpace ℝ ((Fin k × Fin k) ⊕ (Fin k × Fin k)) =>
          (WithLp.toLp 2 fun t => z (Sum.inr t) : EuclideanSpace ℝ (Fin k × Fin k))) (by fun_prop)
      have hlimit := map_inr_multivariateGaussian (gramStepCovariance_posSemidef
        (gramVariance_posSemidef σ φ (gram d0 x) l hφc hφ)
        (gramTestCov_posSemidef (σ := σ) (fun a => (hφc l a).measurable) hCp
          (gramKernel σ φ (gram d0 x) l))
        (gramSlope σ (productTests (φ l)) (gramKernel σ φ (gram d0 x) l)))
      refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
      have ht := h.tendsto
      simp only [Function.comp_def, id_eq, hlimit] at ht
      simp only [Measure.map_id]
      exact ht

/-- **Joint multi-input CLT at every fixed depth.** The Gram matrix entering layer l + 1 and statistics of
    its preactivation rows converge jointly to a Gaussian: Gram block `gramVariance`, cross block V Jᵀ,
    statistic block C + J V Jᵀ (C the fresh test covariance, J the covariance gradient). -/
theorem layered_gram_statistic_joint_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφc : ∀ l a, Continuous (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (hK : ∀ m ≤ l, (gramKernel σ φ (gram d0 x) m).PosDef) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVariance σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l))
        (gramSlope σ ψ (gramKernel σ φ (gram d0 x) l)))) :=
  layered_gram_step hσ hφc hφ hψc hψ x l (hK l le_rfl)
    (layered_gram_clt hσ hφc hφ d0 x l fun m hm => hK m hm.le)

/-! ### The Gaussian MLP as a layered program -/

/-- The MLP layer maps: the activation φ applied to each input's own preactivation coordinate. -/
def mlpLayers (φ : ℝ → ℝ) : ℕ → Fin k → (Fin k → ℝ) → ℝ := fun _ a u => φ (u a)

/-- The layered program with MLP layer maps executes the MLP of `Limits/Defs.lean` on each input. -/
lemma progPost_mlpLayers (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x : Fin k → Fin d0 → ℝ) :
    ∀ (l : ℕ) (ω : Space d0 n l) (a : Fin k),
      progPost d0 n σ (mlpLayers φ) x l ω a = post d0 n σ φ (x a) l ω
  | 0, _, _ => rfl
  | l + 1, ω, a => by
      funext i
      simp only [progPost, post, mlpLayers, progPost_mlpLayers d0 n σ φ x l ω.1 a]

private lemma progPost_mlpLayers_eq (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (ω : Space d0 n l) : progPost d0 n σ (mlpLayers φ) x l ω = fun a => post d0 n σ φ (x a) l ω :=
  funext (progPost_mlpLayers d0 n σ φ x l ω)

lemma mlpLayers_growth {φ : ℝ → ℝ} {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (l : ℕ) (a : Fin k) (u : Fin k → ℝ) :
    |mlpLayers φ l a u| ≤ Cφ * (1 + ‖u‖ ^ pφ) := by
  have hC : 0 ≤ Cφ := nonneg_of_growth (by positivity) (hφ 0)
  exact (hφ _).trans (by gcongr; exact norm_le_pi_norm u a)

private lemma mlpLayers_continuous {φ : ℝ → ℝ} (hφc : Continuous φ) (l : ℕ) (a : Fin k) :
    Continuous (mlpLayers φ l a) :=
  hφc.comp (continuous_apply a)

/-- A nonconstant activation keeps the kernel nondegenerate at every depth. -/
theorem gramKernel_mlpLayers_posDef {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ) {Cφ : ℝ}
    {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (hnc : ∃ y z, φ y ≠ φ z)
    {K0 : Matrix (Fin k) (Fin k) ℝ} (hK0 : K0.PosDef) (l : ℕ) :
    (gramKernel σ (mlpLayers φ) K0 l).PosDef := by
  induction l with
  | zero => exact hK0
  | succ l ih =>
      have hS : (σ ^ 2 • gramKernel σ (mlpLayers φ) K0 l).PosDef := ih.smul (by positivity)
      set ν := multivariateGaussian 0 (σ ^ 2 • gramKernel σ (mlpLayers φ) K0 l)
      have hint (a b : Fin k) :
          Integrable (fun y : EuclideanSpace ℝ (Fin k) => φ (y.ofLp a) * φ (y.ofLp b)) ν :=
        (memLp_productTests (φ := mlpLayers φ l) (fun a => (mlpLayers_continuous hφc l a).measurable)
          (mlpLayers_growth hφ 0) _ (a, b)).integrable one_le_two
      rw [Matrix.posDef_iff_dotProduct_mulVec]
      refine ⟨?_, fun c hc => ?_⟩
      · ext a b
        simp [gramKernel, gaussMean, productTests, mlpLayers, mul_comm]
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
      have hq : star c ⬝ᵥ (gramKernel σ (mlpLayers φ) K0 (l + 1) *ᵥ c) =
          ∫ y, (∑ a, c a * φ (y.ofLp a)) ^ 2 ∂ν := by
        simp only [hexp]
        rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ =>
          (hint a b).const_mul _]
        simp only [dotProduct, mulVec, star_trivial, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [integral_finsetSum _ fun b _ => (hint a b).const_mul _]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [integral_const_mul]
        simp only [gramKernel, gaussMean, productTests, mlpLayers, Matrix.of_apply]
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

/-- **Joint multi-input CLT for the Gaussian MLP.** The layered joint CLT with the executed `post`. -/
theorem mlp_gram_statistic_joint_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ)
    {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (hnc : ∃ y z, φ y ≠ φ z)
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (hx : (gram d0 x).PosDef) (l : ℕ) :
    TendstoInDistribution
      (fun n (ω : Space d0 n (l + 1)) => gramStepStatistic σ ψ
        (gramKernel σ (mlpLayers φ) (gram d0 x) l) (fanIn d0 n l) n
        (fun a => post d0 n σ φ (x a) l ω.1) ω.2)
      atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVariance σ (mlpLayers φ) (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ (mlpLayers φ) (gram d0 x) l))
        (gramSlope σ ψ (gramKernel σ (mlpLayers φ) (gram d0 x) l)))) := by
  have h := layered_gram_statistic_joint_clt hσ (mlpLayers_continuous hφc)
    (fun l a => ⟨Cφ, pφ, mlpLayers_growth hφ l a⟩) hψc hψ d0 x l
    fun m _ => gramKernel_mlpLayers_posDef hσ hφc hφ hnc hx m
  have he : (fun n (ω : Space d0 n (l + 1)) => gramStepStatistic σ ψ
      (gramKernel σ (mlpLayers φ) (gram d0 x) l) (fanIn d0 n l) n
      (fun a => post d0 n σ φ (x a) l ω.1) ω.2) = layeredGramStatistic σ (mlpLayers φ) ψ x l := by
    funext n ω
    simp only [layeredGramStatistic, progPost_mlpLayers_eq]
  rw [he]
  exact h

/-- **Gram CLT for the Gaussian MLP.** The √n-centred Gram matrix of the executed inputs of layer l + 1. -/
theorem mlp_gram_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ)
    {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) (hnc : ∃ y z, φ y ≠ φ z)
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (hx : (gram d0 x).PosDef) (l : ℕ) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn d0 n l) (fun a => post d0 n σ φ (x a) l ω) ab.1 ab.2 -
          gramKernel σ (mlpLayers φ) (gram d0 x) l ab.1 ab.2) : EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l)
      (multivariateGaussian 0 (gramVariance σ (mlpLayers φ) (gram d0 x) l)) := by
  have h := layered_gram_clt hσ (mlpLayers_continuous hφc)
    (fun l a => ⟨Cφ, pφ, mlpLayers_growth hφ l a⟩) d0 x l
    fun m _ => gramKernel_mlpLayers_posDef hσ hφc hφ hnc hx m
  simpa only [progPost_mlpLayers_eq] using h

#print axioms gramVariance_posSemidef
#print axioms layered_gram_clt
#print axioms layered_gram_statistic_joint_clt
#print axioms progPost_mlpLayers
#print axioms gramKernel_mlpLayers_posDef
#print axioms mlp_gram_statistic_joint_clt
#print axioms mlp_gram_clt

end TensorEngine.CLT
