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

/-- Products of smooth polynomially bounded functions are smooth and polynomially bounded. -/
private lemma smoothGrowth_mul {f g : (Fin k → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hf : SmoothGrowth f C p)
    (hg : SmoothGrowth g C p) : SmoothGrowth (fun u => f u * g u) (8 * C ^ 2) (2 * p) := by
  have hdf : Differentiable ℝ f := hf.1.differentiable (by norm_num)
  have hdg : Differentiable ℝ g := hg.1.differentiable (by norm_num)
  have hdf' : Differentiable ℝ (fderiv ℝ f) :=
    (hf.1.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
  have hdg' : Differentiable ℝ (fderiv ℝ g) :=
    (hg.1.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
  have hD : fderiv ℝ (fun u => f u * g u) =
      fun u => f u • fderiv ℝ g u + g u • fderiv ℝ f u :=
    funext fun u => fderiv_fun_mul (hdf u) (hdg u)
  refine ⟨hf.1.mul hg.1, fun u => ?_⟩
  obtain ⟨hf0, hf1, hf2⟩ := hf.2 u
  obtain ⟨hg0, hg1, hg2⟩ := hg.2 u
  have hC : 0 ≤ C := nonneg_of_growth (by positivity) hf0
  have hA : 0 ≤ ‖u‖ ^ p := by positivity
  set B := C * (1 + ‖u‖ ^ p) with hBdef
  have hB : B ^ 2 ≤ 2 * C ^ 2 * (1 + ‖u‖ ^ (2 * p)) := by
    rw [hBdef, pow_mul', mul_pow]
    nlinarith [mul_nonneg (sq_nonneg C) (sq_nonneg (1 - ‖u‖ ^ p))]
  have hBn : 0 ≤ B := by positivity
  have h2 : ‖fderiv ℝ (fderiv ℝ fun u => f u * g u) u‖ ≤ 4 * B ^ 2 := by
    have h1 : DifferentiableAt ℝ (fun y => f y • fderiv ℝ g y) u := (hdf u).smul (hdg' u)
    have h2 : DifferentiableAt ℝ (fun y => g y • fderiv ℝ f y) u := (hdg u).smul (hdf' u)
    rw [hD, fderiv_fun_add h1 h2, fderiv_fun_smul (hdf u) (hdg' u), fderiv_fun_smul (hdg u) (hdf' u)]
    have hs (A B : (Fin k → ℝ) →L[ℝ] (Fin k → ℝ) →L[ℝ] ℝ) : ‖A + B‖ ≤ ‖A‖ + ‖B‖ := norm_add_le A B
    refine le_trans (hs _ _) ?_
    refine le_trans (add_le_add (hs _ _) (hs _ _)) ?_
    have hsm (c : ℝ) (A : (Fin k → ℝ) →L[ℝ] (Fin k → ℝ) →L[ℝ] ℝ) : ‖c • A‖ ≤ |c| * ‖A‖ := by
      simpa only [Real.norm_eq_abs] using ContinuousLinearMap.opNorm_smul_le c A
    have hsr (A : (Fin k → ℝ) →L[ℝ] ℝ) (B : (Fin k → ℝ) →L[ℝ] ℝ) : ‖A.smulRight B‖ = ‖A‖ * ‖B‖ :=
      ContinuousLinearMap.norm_smulRight_apply A B
    rw [hsr, hsr]
    have e1 := hsm (f u) (fderiv ℝ (fderiv ℝ g) u)
    have e2 := hsm (g u) (fderiv ℝ (fderiv ℝ f) u)
    nlinarith [mul_le_mul hf0 hg2 (norm_nonneg (fderiv ℝ (fderiv ℝ g) u)) hBn,
      mul_le_mul hf1 hg1 (norm_nonneg (fderiv ℝ g u)) hBn,
      mul_le_mul hg0 hf2 (norm_nonneg (fderiv ℝ (fderiv ℝ f) u)) hBn,
      mul_le_mul hg1 hf1 (norm_nonneg (fderiv ℝ f u)) hBn]
  have h1 : ‖fderiv ℝ (fun u => f u * g u) u‖ ≤ 2 * B ^ 2 := by
    rw [hD]
    have hs (A B : (Fin k → ℝ) →L[ℝ] ℝ) : ‖A + B‖ ≤ ‖A‖ + ‖B‖ := norm_add_le A B
    refine le_trans (hs _ _) ?_
    simp only [norm_smul, Real.norm_eq_abs]
    nlinarith [mul_le_mul hf0 hg1 (norm_nonneg _) hBn, mul_le_mul hg0 hf1 (norm_nonneg _) hBn]
  have h0 : |f u * g u| ≤ B ^ 2 := by
    rw [abs_mul, sq]
    exact mul_le_mul hf0 hg0 (abs_nonneg _) hBn
  have hC2 : 0 ≤ C ^ 2 * (1 + ‖u‖ ^ (2 * p)) := by positivity
  refine ⟨?_, ?_, ?_⟩ <;> nlinarith

/-- Products of smooth polynomially bounded layer maps are smooth and polynomially bounded, with the
    degree doubled. -/
lemma productTests_smoothGrowth {φ : Fin k → (Fin k → ℝ) → ℝ} {C : ℝ} {p : ℕ}
    (hφ : ∀ a, SmoothGrowth (φ a) C p) (ab : Fin k × Fin k) :
    SmoothGrowth (productTests φ ab) (8 * C ^ 2) (2 * p) :=
  smoothGrowth_mul (hφ ab.1) (hφ ab.2)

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

private lemma smoothGrowth_mono {ψ : (Fin k → ℝ) → ℝ} {C C' : ℝ} {p p' : ℕ} (hψ : SmoothGrowth ψ C p)
    (hC : 2 * C ≤ C') (hp : p ≤ p') : SmoothGrowth ψ C' p' := by
  refine ⟨hψ.1, fun u => ?_⟩
  have hC0 : 0 ≤ C := nonneg_of_growth (by positivity) (hψ.2 0).1
  have hpow := pow_le_one_add_pow (norm_nonneg u) hp
  have hn : 0 ≤ ‖u‖ ^ p' := by positivity
  have key : C * (1 + ‖u‖ ^ p) ≤ C' * (1 + ‖u‖ ^ p') := by
    nlinarith [mul_le_mul_of_nonneg_left hpow hC0]
  obtain ⟨h0, h1, h2⟩ := hψ.2 u
  exact ⟨h0.trans key, h1.trans key, h2.trans key⟩

/-- Finitely many smooth polynomially bounded maps share one polynomial bound. -/
private lemma layer_smoothGrowth {φ : Fin k → (Fin k → ℝ) → ℝ}
    (h : ∀ a, ∃ C p, SmoothGrowth (φ a) C p) : ∃ C p, ∀ a, SmoothGrowth (φ a) C p := by
  choose C p hCp using h
  have hC (a : Fin k) : 0 ≤ C a := nonneg_of_growth (by positivity) ((hCp a).2 0).1
  refine ⟨2 * ∑ a, C a, Finset.univ.sup p, fun a => smoothGrowth_mono (hCp a) ?_
    (Finset.le_sup (f := p) (Finset.mem_univ a))⟩
  have hle : C a ≤ ∑ a, C a := Finset.single_le_sum (fun b _ => hC b) (Finset.mem_univ a)
  linarith

/-- The product tests are square-integrable under every limiting row law. -/
lemma memLp_productTests {σ : ℝ} {φ : Fin k → (Fin k → ℝ) → ℝ} (hφm : ∀ a, Measurable (φ a))
    {C : ℝ} {p : ℕ} (hφ : ∀ a u, |φ a u| ≤ C * (1 + ‖u‖ ^ p)) (K : Matrix (Fin k) (Fin k) ℝ)
    (t : Fin k × Fin k) :
    MemLp (fun y : EuclideanSpace ℝ (Fin k) => productTests φ t y.ofLp) 2
      (multivariateGaussian 0 (σ ^ 2 • K)) :=
  memLp_gaussian_test (productTests_measurable hφm t) (productTests_growth hφ t) _

/-- The quadratic form of the next kernel is the second moment of a combination of the layer maps. -/
private lemma gramKernel_succ_quad (σ : ℝ) {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφm : ∀ l a, Measurable (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    (K0 : Matrix (Fin k) (Fin k) ℝ) (l : ℕ) (c : Fin k → ℝ) :
    Integrable (fun y : EuclideanSpace ℝ (Fin k) => (∑ a, c a * φ l a y.ofLp) ^ 2)
        (multivariateGaussian 0 (σ ^ 2 • gramKernel σ φ K0 l)) ∧
      star c ⬝ᵥ (gramKernel σ φ K0 (l + 1) *ᵥ c) =
        ∫ y, (∑ a, c a * φ l a y.ofLp) ^ 2 ∂(multivariateGaussian 0 (σ ^ 2 • gramKernel σ φ K0 l)) := by
  obtain ⟨C, p, hCp⟩ := layer_growth (hφ l)
  set ν := multivariateGaussian 0 (σ ^ 2 • gramKernel σ φ K0 l)
  have hint (a b : Fin k) :
      Integrable (fun y : EuclideanSpace ℝ (Fin k) => φ l a y.ofLp * φ l b y.ofLp) ν :=
    (memLp_productTests (φ := φ l) (fun a => hφm l a) hCp _ (a, b)).integrable one_le_two
  have hexp (y : EuclideanSpace ℝ (Fin k)) :
      (∑ a, c a * φ l a y.ofLp) ^ 2 =
        ∑ a, ∑ b, c a * c b * (φ l a y.ofLp * φ l b y.ofLp) := by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  simp only [hexp]
  refine ⟨integrable_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (hint a b).const_mul _, ?_⟩
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (hint a b).const_mul _]
  simp only [dotProduct, mulVec, star_trivial, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun b _ => (hint a b).const_mul _]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [integral_const_mul]
  simp only [gramKernel, gaussMean, productTests, Matrix.of_apply]
  ring

private lemma gramKernel_succ_posSemidef (σ : ℝ) {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφm : ∀ l a, Measurable (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    (K0 : Matrix (Fin k) (Fin k) ℝ) (l : ℕ) : (gramKernel σ φ K0 (l + 1)).PosSemidef := by
  rw [Matrix.posSemidef_iff_dotProduct_mulVec]
  refine ⟨?_, fun c => ?_⟩
  · ext a b
    simp [gramKernel, gaussMean, productTests, mul_comm]
  · rw [(gramKernel_succ_quad σ hφm hφ K0 l c).2]
    exact integral_nonneg fun y => sq_nonneg _

/-- Every kernel of the recursion is positive semidefinite when the input one is. -/
lemma gramKernel_posSemidef (σ : ℝ) {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφm : ∀ l a, Measurable (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    {K0 : Matrix (Fin k) (Fin k) ℝ} (hK0 : K0.PosSemidef) : ∀ l, (gramKernel σ φ K0 l).PosSemidef
  | 0 => hK0
  | l + 1 => gramKernel_succ_posSemidef σ hφm hφ K0 l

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

/-- Selecting an injective family of coordinates of a centred Gaussian gives the submatrix Gaussian. -/
lemma map_select_multivariateGaussian {I J : Type*} [Fintype I] [Fintype J] [DecidableEq I]
    [DecidableEq J] {S : Matrix I I ℝ} (hS : S.PosSemidef) {f : J → I} (hf : Function.Injective f) :
    (multivariateGaussian 0 S).map
        (fun z : EuclideanSpace ℝ I => (WithLp.toLp 2 fun j => z (f j) : EuclideanSpace ℝ J)) =
      multivariateGaussian 0 (S.submatrix f f) := by
  refine Measure.ext_of_charFun (funext fun t => ?_)
  rw [charFun_multivariateGaussian (hS.submatrix f), charFun_apply,
    integral_map (by fun_prop) (by fun_prop)]
  let e : EuclideanSpace ℝ I := WithLp.toLp 2 (Function.extend f t.ofLp 0)
  have he (i : I) (hi : i ∉ Set.range f) : Function.extend f t.ofLp 0 i = 0 := by
    simp [Function.extend_apply' _ _ _ (by simpa using hi)]
  have hef (j : J) : Function.extend f t.ofLp 0 (f j) = t j := hf.extend_apply _ _ j
  have hinner (z : EuclideanSpace ℝ I) :
      inner ℝ (WithLp.toLp 2 fun j => z (f j) : EuclideanSpace ℝ J) t = inner ℝ z e := by
    simp only [PiLp.inner_apply, e, RCLike.inner_apply, conj_trivial]
    refine (Fintype.sum_of_injective f hf (fun j => t.ofLp j * z.ofLp (f j))
      (fun i => Function.extend f t.ofLp 0 i * z.ofLp i) (fun i hi => ?_) (fun j => ?_))
    · simp [he i hi]
    · simp [hef]
  simp_rw [hinner]
  rw [← charFun_apply, charFun_multivariateGaussian hS]
  have hq : e.ofLp ⬝ᵥ S *ᵥ e.ofLp = t.ofLp ⬝ᵥ (S.submatrix f f *ᵥ t.ofLp) := by
    have hrow (i : I) : (S *ᵥ e.ofLp) i = ∑ j, S i (f j) * t.ofLp j := by
      simp only [mulVec, dotProduct, e]
      refine (Fintype.sum_of_injective f hf (fun j => S i (f j) * t.ofLp j)
        (fun i' => S i i' * Function.extend f t.ofLp 0 i') (fun i' hi' => ?_) (fun j => ?_)).symm
      · simp [he i' hi']
      · simp [hef]
    calc e.ofLp ⬝ᵥ S *ᵥ e.ofLp
        = ∑ i, Function.extend f t.ofLp 0 i * ∑ j, S i (f j) * t.ofLp j := by
          simp only [dotProduct, hrow, e]
      _ = ∑ j, t.ofLp j * ∑ j', S (f j) (f j') * t.ofLp j' :=
          Fintype.sum_of_injective f hf (fun j => t.ofLp j * ∑ j', S (f j) (f j') * t.ofLp j')
            (fun i => Function.extend f t.ofLp 0 i * ∑ j, S i (f j) * t.ofLp j)
            (fun i hi => by simp [he i hi]) (fun j => by simp [hef]) |>.symm
      _ = t.ofLp ⬝ᵥ (S.submatrix f f *ᵥ t.ofLp) := by
          simp [dotProduct, mulVec]
  simp [hq, e]

/-- The statistic block of a centred Gaussian vector is Gaussian with the lower-right covariance block. -/
lemma map_inr_multivariateGaussian {I T : Type*} [Fintype I] [Fintype T] [DecidableEq I]
    [DecidableEq T] {S : Matrix (I ⊕ T) (I ⊕ T) ℝ} (hS : S.PosSemidef) :
    (multivariateGaussian 0 S).map
        (fun z : EuclideanSpace ℝ (I ⊕ T) => (WithLp.toLp 2 fun t => z (Sum.inr t) :
          EuclideanSpace ℝ T)) = multivariateGaussian 0 S.toBlocks₂₂ :=
  map_select_multivariateGaussian hS Sum.inr_injective

/-- The Gram matrix entering layer l + 1 and statistics of its preactivation rows, √n-centred. -/
def layeredGramStatistic {d0 : ℕ} {T : Type*} (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ)
    (ψ : T → (Fin k → ℝ) → ℝ) (x : Fin k → Fin d0 → ℝ) (l n : ℕ) (ω : Space d0 n (l + 1)) :
    EuclideanSpace ℝ ((Fin k × Fin k) ⊕ T) :=
  gramStepStatistic σ ψ (gramKernel σ φ (gram d0 x) l) (fanIn d0 n l) n
    (progPost d0 n σ φ x l ω.1) ω.2

/-- The Gaussian means of the tests have gradient `J` in the covariance cone at `K`. -/
private abbrev CovSlope {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ) (K : Matrix (Fin k) (Fin k) ℝ)
    (J : Matrix T (Fin k × Fin k) ℝ) : Prop :=
  ∀ t, HasGradientWithinAt (fun v => gaussMean (ψ t) (σ ^ 2 • covMat v)) (WithLp.toLp 2 (J t))
    {v | (covMat v).PosSemidef} (covVec K)

/-- One layer from the Gram CLT of its inputs: the step theorem on the executed program, for any slope. -/
private lemma layered_gram_step_of_slope {σ : ℝ}
    (slope : (Fin k × Fin k → (Fin k → ℝ) → ℝ) → Matrix (Fin k) (Fin k) ℝ →
      Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ)
    {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφc : ∀ l a, Continuous (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t))
    {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ)) {J : Matrix T (Fin k × Fin k) ℝ}
    {d0 : ℕ} (x : Fin k → Fin d0 → ℝ) (l : ℕ) (hK : (gramKernel σ φ (gram d0 x) l).PosSemidef)
    (hJ : CovSlope σ ψ (gramKernel σ φ (gram d0 x) l) J)
    (hprev : TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn d0 n l) (progPost d0 n σ φ x l ω) ab.1 ab.2 -
          gramKernel σ φ (gram d0 x) l ab.1 ab.2) : EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l)
      (multivariateGaussian 0 (gramVarianceWith slope σ φ (gram d0 x) l))) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVarianceWith slope σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l)) J)) :=
  gaussian_gram_step_joint_clt_of_slope (fun n => law d0 n l) (fun n => fanIn d0 n l)
    (fun n ω => progPost d0 n σ φ x l ω)
    (fun n => measurable_progPost d0 n σ (fun l a => (hφc l a).measurable) x l) hK
    (gramVarianceWith_posSemidef slope σ φ _ l hφc hφ) hprev hψc hψ hJ

/-- The Gram CLT at every fixed depth for any slope whose covariance-gradient hypothesis holds below `l`. -/
private lemma layered_gram_clt_of_slope {σ : ℝ}
    (slope : (Fin k × Fin k → (Fin k → ℝ) → ℝ) → Matrix (Fin k) (Fin k) ℝ →
      Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ)
    {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφc : ∀ l a, Continuous (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (hK : ∀ m < l, (gramKernel σ φ (gram d0 x) m).PosSemidef)
    (hslope : ∀ m < l, CovSlope σ (productTests (φ m)) (gramKernel σ φ (gram d0 x) m)
      (slope (productTests (φ m)) (gramKernel σ φ (gram d0 x) m))) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn d0 n l) (progPost d0 n σ φ x l ω) ab.1 ab.2 -
          gramKernel σ φ (gram d0 x) l ab.1 ab.2) : EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l) (multivariateGaussian 0 (gramVarianceWith slope σ φ (gram d0 x) l)) := by
  induction l with
  | zero =>
      refine ⟨fun n => ?_, aemeasurable_id, ?_⟩
      · simp only [progPost, gramKernel, fanIn, sub_self, mul_zero]
        exact aemeasurable_const
      simp only [progPost, gramKernel, gramVarianceWith, fanIn, sub_self, mul_zero,
        Measure.map_const, measure_univ, one_smul, Measure.map_id]
      have h0 : multivariateGaussian (0 : EuclideanSpace ℝ (Fin k × Fin k)) 0 =
          Measure.dirac 0 := by
        simp [multivariateGaussian, Measure.map_const]
      exact tendsto_const_nhds.congr fun n => Subtype.ext h0
  | succ l ih =>
      obtain ⟨C, p, hCp⟩ := layer_growth (hφ l)
      have hstep := layered_gram_step_of_slope slope hφc hφ
        (ψ := productTests (φ l)) (productTests_continuous (hφc l)) (productTests_growth hCp) x l
        (hK l (Nat.lt_succ_self l)) (hslope l (Nat.lt_succ_self l))
        (ih (fun m hm => hK m (Nat.lt_succ_of_lt hm)) fun m hm => hslope m (Nat.lt_succ_of_lt hm))
      have h := hstep.continuous_comp
        (g := fun z : EuclideanSpace ℝ ((Fin k × Fin k) ⊕ (Fin k × Fin k)) =>
          (WithLp.toLp 2 fun t => z (Sum.inr t) : EuclideanSpace ℝ (Fin k × Fin k))) (by fun_prop)
      have hlimit := map_inr_multivariateGaussian (gramStepCovariance_posSemidef
        (gramVarianceWith_posSemidef slope σ φ (gram d0 x) l hφc hφ)
        (gramTestCov_posSemidef (σ := σ) (fun a => (hφc l a).measurable) hCp
          (gramKernel σ φ (gram d0 x) l))
        (slope (productTests (φ l)) (gramKernel σ φ (gram d0 x) l)))
      refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
      have ht := h.tendsto
      simp only [Function.comp_def, id_eq, hlimit] at ht
      simp only [Measure.map_id]
      exact ht

/-- **Gram CLT at every fixed depth.** The √n-centred Gram matrix of the inputs of layer l + 1. -/
theorem layered_gram_clt {σ : ℝ} (hσ : σ ≠ 0) {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφc : ∀ l a, Continuous (φ l a)) (hφ : ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p))
    (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ)
    (hK : ∀ m < l, (gramKernel σ φ (gram d0 x) m).PosDef) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn d0 n l) (progPost d0 n σ φ x l ω) ab.1 ab.2 -
          gramKernel σ φ (gram d0 x) l ab.1 ab.2) : EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l) (multivariateGaussian 0 (gramVariance σ φ (gram d0 x) l)) :=
  layered_gram_clt_of_slope (gramSlope σ) hφc hφ d0 x l (fun m hm => (hK m hm).posSemidef)
    fun m hm => by
      obtain ⟨C, p, hCp⟩ := layer_growth (hφ m)
      exact hasGradientWithinAt_gramSlope hσ (productTests_continuous (hφc m)) (productTests_growth hCp)
        (hK m hm)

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
  layered_gram_step_of_slope (gramSlope σ) hφc hφ hψc hψ x l (hK l le_rfl).posSemidef
    (hasGradientWithinAt_gramSlope hσ hψc hψ (hK l le_rfl))
    (layered_gram_clt hσ hφc hφ d0 x l fun m hm => hK m hm.le)

/-! ### Smooth layer maps: singular kernels, any scale and any inputs -/

/-- Smooth layer maps are continuous and polynomially bounded. -/
private lemma layer_smooth_aux {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφ : ∀ l a, ∃ C p, SmoothGrowth (φ l a) C p) :
    (∀ l a, Continuous (φ l a)) ∧ ∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p) := by
  refine ⟨fun l a => ?_, fun l a => ?_⟩
  · obtain ⟨C, p, h⟩ := hφ l a
    exact h.1.continuous
  · obtain ⟨C, p, h⟩ := hφ l a
    exact ⟨C, p, fun u => (h.2 u).1⟩

/-- Smooth layer maps give the Hessian slope along the covariance cone at every kernel of the recursion. -/
private lemma layered_covSlope_smooth {σ : ℝ} {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφ : ∀ l a, ∃ C p, SmoothGrowth (φ l a) C p) {d0 : ℕ} (x : Fin k → Fin d0 → ℝ) (m : ℕ) :
    CovSlope σ (productTests (φ m)) (gramKernel σ φ (gram d0 x) m)
      (gramHessSlope σ (productTests (φ m)) (gramKernel σ φ (gram d0 x) m)) := by
  obtain ⟨C, p, hCp⟩ := layer_smoothGrowth (hφ m)
  obtain ⟨hφc, hφg⟩ := layer_smooth_aux hφ
  exact hasGradientWithinAt_gramHessSlope (productTests_smoothGrowth hCp)
    (gramKernel_posSemidef σ (fun l a => (hφc l a).measurable) hφg (gram_posSemidef d0 x) m)

/-- **Gram CLT at every fixed depth, smooth layer maps.** Singular kernels, any σ and any inputs. -/
theorem layered_gram_clt_smooth {σ : ℝ} {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφ : ∀ l a, ∃ C p, SmoothGrowth (φ l a) C p) (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn d0 n l) (progPost d0 n σ φ x l ω) ab.1 ab.2 -
          gramKernel σ φ (gram d0 x) l ab.1 ab.2) : EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id (fun n => law d0 n l)
      (multivariateGaussian 0 (gramVarianceWith (gramHessSlope σ) σ φ (gram d0 x) l)) := by
  obtain ⟨hφc, hφg⟩ := layer_smooth_aux hφ
  exact layered_gram_clt_of_slope (gramHessSlope σ) hφc hφg d0 x l
    (fun m _ => gramKernel_posSemidef σ (fun l a => (hφc l a).measurable) hφg (gram_posSemidef d0 x) m)
    fun m _ => layered_covSlope_smooth hφ x m

/-- **Joint multi-input CLT at every fixed depth, smooth layer maps and tests.** The Hessian-slope version
    of `layered_gram_statistic_joint_clt`, with no nondegeneracy hypothesis. -/
theorem layered_gram_statistic_joint_clt_smooth {σ : ℝ} {φ : ℕ → Fin k → (Fin k → ℝ) → ℝ}
    (hφ : ∀ l a, ∃ C p, SmoothGrowth (φ l a) C p)
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} {Cψ : ℝ} {pψ : ℕ}
    (hψ : ∀ t, SmoothGrowth (ψ t) Cψ pψ) (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ) :
    TendstoInDistribution (layeredGramStatistic σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance (gramVarianceWith (gramHessSlope σ) σ φ (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ φ (gram d0 x) l))
        (gramHessSlope σ ψ (gramKernel σ φ (gram d0 x) l)))) := by
  obtain ⟨hφc, hφg⟩ := layer_smooth_aux hφ
  have hKpsd := gramKernel_posSemidef σ (fun l a => (hφc l a).measurable) hφg (gram_posSemidef d0 x) l
  exact layered_gram_step_of_slope (gramHessSlope σ) hφc hφg (fun t => (hψ t).1.continuous)
    (fun t u => (hψ t).2 u |>.1) x l hKpsd (hasGradientWithinAt_gramHessSlope hψ hKpsd)
    (layered_gram_clt_smooth hφ d0 x l)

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
      have hφm : ∀ m a, Measurable (mlpLayers (k := k) φ m a) := fun m a =>
        (mlpLayers_continuous hφc m a).measurable
      have hφg : ∀ m a, ∃ C p, ∀ u, |mlpLayers (k := k) φ m a u| ≤ C * (1 + ‖u‖ ^ p) :=
        fun m a => ⟨Cφ, pφ, mlpLayers_growth hφ m a⟩
      rw [Matrix.posDef_iff_dotProduct_mulVec]
      refine ⟨(gramKernel_succ_posSemidef σ hφm hφg K0 l).isHermitian, fun c hc => ?_⟩
      obtain ⟨hgint, hq⟩ := gramKernel_succ_quad σ hφm hφg K0 l c
      simp only [mlpLayers] at hgint hq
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

/-- A C² activation with polynomially bounded derivatives gives smooth, polynomially bounded MLP layer maps. -/
lemma mlpLayers_smoothGrowth {φ : ℝ → ℝ} (hφ2 : ContDiff ℝ 2 φ) {C : ℝ} {p : ℕ}
    (hφ : ∀ z, |φ z| ≤ C * (1 + |z| ^ p) ∧ |deriv φ z| ≤ C * (1 + |z| ^ p) ∧
      |deriv (deriv φ) z| ≤ C * (1 + |z| ^ p)) (l : ℕ) (a : Fin k) :
    SmoothGrowth (mlpLayers φ l a) C p := by
  show SmoothGrowth (fun u : Fin k → ℝ => φ (u a)) C p
  let ev : (Fin k → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj a
  have hev : ‖ev‖ ≤ 1 :=
    ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun u => by
      simpa [ev] using norm_le_pi_norm u a
  have hd1 : Differentiable ℝ φ := hφ2.differentiable (by norm_num)
  have hd2 : Differentiable ℝ (deriv φ) :=
    ((contDiff_succ_iff_deriv (n := 1)).1 hφ2).2.2.differentiable (by norm_num)
  have hD : fderiv ℝ (fun u : Fin k → ℝ => φ (u a)) = fun u => deriv φ (u a) • ev := funext fun u =>
    (((hd1 (u a)).hasDerivAt).comp_hasFDerivAt u ev.hasFDerivAt).fderiv
  refine ⟨hφ2.comp (contDiff_apply ℝ ℝ a), fun u => ?_⟩
  obtain ⟨h0, h1, h2⟩ := hφ (u a)
  have hC : 0 ≤ C := nonneg_of_growth (by positivity) h0
  have hu : |u a| ≤ ‖u‖ := by simpa using norm_le_pi_norm u a
  have hm : C * (1 + |u a| ^ p) ≤ C * (1 + ‖u‖ ^ p) := by gcongr
  refine ⟨h0.trans hm, ?_, ?_⟩
  · rw [hD]
    calc ‖deriv φ (u a) • ev‖ = |deriv φ (u a)| * ‖ev‖ := by rw [norm_smul, Real.norm_eq_abs]
      _ ≤ _ := (mul_le_of_le_one_right (abs_nonneg _) hev).trans (h1.trans hm)
  · rw [hD]
    have hs : HasFDerivAt (fun u : Fin k → ℝ => deriv φ (u a) • ev)
        ((deriv (deriv φ) (u a) • ev).smulRight ev) u :=
      HasFDerivAt.smul_const (c := deriv φ ∘ ev)
        (HasDerivAt.comp_hasFDerivAt u (hd2 (u a)).hasDerivAt ev.hasFDerivAt) ev
    rw [hs.fderiv, ContinuousLinearMap.norm_smulRight_apply, norm_smul, Real.norm_eq_abs]
    calc |deriv (deriv φ) (u a)| * ‖ev‖ * ‖ev‖ ≤ |deriv (deriv φ) (u a)| * 1 * 1 := by gcongr
      _ ≤ _ := by simpa using h2.trans hm

/-- **Joint multi-input CLT for the Gaussian MLP, smooth activation.** Any σ and any inputs (collinear or
    repeated ones included), for a C² activation with polynomially bounded derivatives. -/
theorem mlp_gram_statistic_joint_clt_smooth {σ : ℝ} {φ : ℝ → ℝ} (hφ2 : ContDiff ℝ 2 φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ) ∧ |deriv φ z| ≤ Cφ * (1 + |z| ^ pφ) ∧
      |deriv (deriv φ) z| ≤ Cφ * (1 + |z| ^ pφ))
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ} {Cψ : ℝ} {pψ : ℕ}
    (hψ : ∀ t, SmoothGrowth (ψ t) Cψ pψ) (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ) :
    TendstoInDistribution
      (fun n (ω : Space d0 n (l + 1)) => gramStepStatistic σ ψ
        (gramKernel σ (mlpLayers φ) (gram d0 x) l) (fanIn d0 n l) n
        (fun a => post d0 n σ φ (x a) l ω.1) ω.2)
      atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (gramStepCovariance
        (gramVarianceWith (gramHessSlope σ) σ (mlpLayers φ) (gram d0 x) l)
        (gramTestCov σ ψ (gramKernel σ (mlpLayers φ) (gram d0 x) l))
        (gramHessSlope σ ψ (gramKernel σ (mlpLayers φ) (gram d0 x) l)))) := by
  have h := layered_gram_statistic_joint_clt_smooth (σ := σ)
    (fun l a => ⟨Cφ, pφ, mlpLayers_smoothGrowth hφ2 hφ l a⟩) hψ d0 x l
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
#print axioms productTests_smoothGrowth
#print axioms layered_gram_clt_smooth
#print axioms layered_gram_statistic_joint_clt_smooth
#print axioms progPost_mlpLayers
#print axioms gramKernel_mlpLayers_posDef
#print axioms mlp_gram_statistic_joint_clt
#print axioms mlpLayers_smoothGrowth
#print axioms mlp_gram_statistic_joint_clt_smooth
#print axioms mlp_gram_clt

end TensorEngine.CLT
