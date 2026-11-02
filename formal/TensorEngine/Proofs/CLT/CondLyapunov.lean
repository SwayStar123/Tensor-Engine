/- Conditionally independent, non-identically distributed fresh noise: a row-wise centred sum is
   asymptotically Gaussian with the limiting average conditional variance, independent of the past. -/
import Mathlib.Analysis.InnerProductSpace.EuclideanDist
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import TensorEngine.Proofs.Blocks.RandStream

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

/-- Third-order Taylor bound for the unit-modulus exponential. -/
private lemma norm_exp_taylor_le (x : ℝ) :
    ‖Complex.exp (x * Complex.I) - (1 + x * Complex.I - ((x ^ 2 / 2 : ℝ) : ℂ))‖ ≤ 4 * |x| ^ 3 := by
  have hx0 : 0 ≤ |x| := abs_nonneg x
  by_cases hx : |x| ≤ 1
  · have h := Complex.exp_bound (x := (x : ℂ) * Complex.I) (by simpa using hx) (n := 3) (by norm_num)
    have hs : ∑ m ∈ Finset.range 3, ((x : ℂ) * Complex.I) ^ m / (m.factorial : ℂ) =
        1 + x * Complex.I - ((x ^ 2 / 2 : ℝ) : ℂ) := by
      simp [Finset.sum_range_succ, Nat.factorial, pow_succ]
      ring_nf
      simp [Complex.I_sq]
      ring
    rw [hs] at h
    have hn : ‖(x : ℂ) * Complex.I‖ = |x| := by simp
    rw [hn] at h
    refine h.trans ?_
    norm_num [Nat.factorial]
    nlinarith [pow_nonneg hx0 3]
  · have hx' : 1 < |x| := not_le.1 hx
    have h1 : ‖Complex.exp (x * Complex.I)‖ = 1 := Complex.norm_exp_ofReal_mul_I x
    have h2 : ‖(1 + x * Complex.I - ((x ^ 2 / 2 : ℝ) : ℂ))‖ ≤ 1 + |x| + x ^ 2 / 2 := by
      refine (norm_sub_le _ _).trans (add_le_add ((norm_add_le _ _).trans ?_) ?_)
      · simp
      · simp
    have h3 : 1 ≤ |x| ^ 2 := by nlinarith
    have h4 : |x| ^ 2 ≤ |x| ^ 3 := by nlinarith
    calc _ ≤ ‖Complex.exp (x * Complex.I)‖ + ‖(1 + x * Complex.I - ((x ^ 2 / 2 : ℝ) : ℂ))‖ :=
          norm_sub_le _ _
      _ ≤ 4 * |x| ^ 3 := by nlinarith [sq_abs x]

/-- The one-sided Taylor bound for a decaying exponential. -/
private lemma abs_exp_neg_sub_le {a : ℝ} (ha : 0 ≤ a) : |Real.exp (-a) - (1 - a)| ≤ a ^ 2 := by
  by_cases h : a ≤ 1
  · have := Real.abs_exp_sub_one_sub_id_le (x := -a) (by rwa [abs_neg, abs_of_nonneg ha])
    have e : Real.exp (-a) - (1 - a) = Real.exp (-a) - 1 - -a := by ring
    rw [e]
    exact this.trans_eq (neg_sq a)
  · have h1 : 1 < a := not_le.1 h
    have h2 := Real.exp_pos (-a)
    have h3 : Real.exp (-a) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
    rw [abs_le]
    constructor <;> nlinarith

/-- A product of unit-bounded complex numbers is Lipschitz in each factor. -/
private lemma norm_prod_sub_prod_le {ι : Type*} (s : Finset ι) (a b : ι → ℂ) (ha : ∀ i, ‖a i‖ ≤ 1)
    (hb : ∀ i, ‖b i‖ ≤ 1) : ‖∏ i ∈ s, a i - ∏ i ∈ s, b i‖ ≤ ∑ i ∈ s, ‖a i - b i‖ := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert j s hj ih =>
    rw [Finset.prod_insert hj, Finset.prod_insert hj, Finset.sum_insert hj]
    have hdec : a j * ∏ i ∈ s, a i - b j * ∏ i ∈ s, b i =
        a j * (∏ i ∈ s, a i - ∏ i ∈ s, b i) + (a j - b j) * ∏ i ∈ s, b i := by ring
    have hbp : ‖∏ i ∈ s, b i‖ ≤ 1 :=
      (norm_prod s b).trans_le (Finset.prod_le_one₀ (fun _ _ => norm_nonneg _) fun i _ => hb i)
    rw [hdec]
    calc _ ≤ ‖a j * (∏ i ∈ s, a i - ∏ i ∈ s, b i)‖ + ‖(a j - b j) * ∏ i ∈ s, b i‖ :=
          norm_add_le _ _
      _ ≤ ‖∏ i ∈ s, a i - ∏ i ∈ s, b i‖ + ‖a j - b j‖ := by
        rw [norm_mul, norm_mul]
        gcongr
        · exact (mul_le_of_le_one_left (norm_nonneg _) (ha j))
        · exact (mul_le_of_le_one_right (norm_nonneg _) hbp)
      _ ≤ ‖a j - b j‖ + ∑ i ∈ s, ‖a i - b i‖ := by linarith

/-- Cauchy–Schwarz for integrals. -/
private lemma integral_mul_le_sqrt_mul_sqrt {A : Type*} [MeasurableSpace A] {ν : Measure A}
    {u w : A → ℝ} (hu : Integrable (fun z => u z ^ 2) ν) (hw : Integrable (fun z => w z ^ 2) ν)
    (huw : Integrable (fun z => u z * w z) ν) :
    ∫ z, u z * w z ∂ν ≤ √(∫ z, u z ^ 2 ∂ν) * √(∫ z, w z ^ 2 ∂ν) := by
  have hq (t : ℝ) : 0 ≤ (∫ z, u z ^ 2 ∂ν) * (t * t) + (-2 * ∫ z, u z * w z ∂ν) * t +
      ∫ z, w z ^ 2 ∂ν := by
    have hexp : ∫ z, (t * u z - w z) ^ 2 ∂ν =
        t ^ 2 * ∫ z, u z ^ 2 ∂ν - 2 * t * ∫ z, u z * w z ∂ν + ∫ z, w z ^ 2 ∂ν := by
      have hfun : (fun z => (t * u z - w z) ^ 2) =
          fun z => (t ^ 2 * u z ^ 2 - 2 * t * (u z * w z)) + w z ^ 2 := by
        ext z
        ring
      have hI : Integrable (fun z => t ^ 2 * u z ^ 2 - 2 * t * (u z * w z)) ν :=
        (hu.const_mul _).sub (huw.const_mul _)
      rw [hfun, integral_add hI hw, integral_sub (hu.const_mul _) (huw.const_mul _),
        integral_const_mul, integral_const_mul]
    have hnn : 0 ≤ ∫ z, (t * u z - w z) ^ 2 ∂ν := integral_nonneg fun z => sq_nonneg _
    rw [hexp] at hnn
    linarith
  have hd := discrim_le_zero hq
  rw [discrim] at hd
  have hi : 0 ≤ ∫ z, u z ^ 2 ∂ν := integral_nonneg fun z => sq_nonneg _
  have hj : 0 ≤ ∫ z, w z ^ 2 ∂ν := integral_nonneg fun z => sq_nonneg _
  rw [← Real.sqrt_mul hi]
  exact Real.le_sqrt_of_sq_le (by nlinarith)

/-- The moments of a fourth-power integrable function that the Lyapunov bounds use. -/
private lemma moments_integrable {A : Type*} [MeasurableSpace A] {ν : Measure A}
    [IsProbabilityMeasure ν] {F : A → ℝ} (hF : MemLp F 4 ν) (k : ℕ) (hk : k ≤ 4) :
    Integrable (fun z => |F z| ^ k) ν := by
  have h4 : Integrable (fun z => ‖F z‖ ^ 4) ν := hF.integrable_norm_pow (by norm_num)
  simpa only [Real.norm_eq_abs] using integrable_norm_pow_of_le hF.aestronglyMeasurable hk h4

/-- One summand of the Lyapunov expansion: a centred fourth-moment function against its Gaussian
    characteristic factor. -/
private lemma single_summand_bound {A : Type*} [MeasurableSpace A] (ν : Measure A)
    [IsProbabilityMeasure ν] {F : A → ℝ} (hF : MemLp F 4 ν) (h0 : ∫ z, F z ∂ν = 0) (r : ℝ) :
    ‖∫ z, Complex.exp ((r * F z : ℝ) * Complex.I) ∂ν -
        (Real.exp (-(r ^ 2 / 2 * ∫ z, F z ^ 2 ∂ν)) : ℝ)‖ ≤
      4 * |r| ^ 3 * (√(∫ z, F z ^ 2 ∂ν) * √(∫ z, F z ^ 4 ∂ν)) + r ^ 4 / 4 * ∫ z, F z ^ 4 ∂ν := by
  have hI1 := moments_integrable hF 1 (by norm_num)
  have hI2 := moments_integrable hF 2 (by norm_num)
  have hI3 := moments_integrable hF 3 (by norm_num)
  have hI4 := moments_integrable hF 4 (by norm_num)
  have hF1 : Integrable F ν := hF.integrable (by norm_num)
  have hF2 : Integrable (fun z => F z ^ 2) ν := by simpa only [sq_abs] using hI2
  have hF4 : Integrable (fun z => F z ^ 4) ν := by
    simpa only [Even.pow_abs (by decide : Even 4)] using hI4
  set m2 := ∫ z, F z ^ 2 ∂ν with hm2
  set m4 := ∫ z, F z ^ 4 ∂ν with hm4
  have hm2nn : 0 ≤ m2 := integral_nonneg fun z => sq_nonneg _
  have hm4nn : 0 ≤ m4 := integral_nonneg fun z => by positivity
  have hcs3 : ∫ z, |F z| ^ 3 ∂ν ≤ √m2 * √m4 := by
    have h := integral_mul_le_sqrt_mul_sqrt (ν := ν) (u := fun z => |F z|) (w := fun z => F z ^ 2)
      (by simpa only [sq_abs] using hF2) (by simpa only [← pow_mul] using hF4)
      (by simpa only [pow_succ', ← sq_abs (F _), ← pow_mul] using hI3)
    have e1 : (fun z => |F z| ^ 3) = fun z => |F z| * F z ^ 2 := by
      ext z
      rw [← sq_abs (F z)]
      ring
    have e2 : ∫ z, (F z ^ 2) ^ 2 ∂ν = m4 := by
      rw [hm4]
      congr 1
      ext z
      ring
    simp only [sq_abs] at h
    rw [e1]
    simpa only [e2, ← hm2] using h
  have hcs2 : m2 ≤ √m4 := by
    have h := integral_mul_le_sqrt_mul_sqrt (ν := ν) (u := fun _ => (1 : ℝ)) (w := fun z => F z ^ 2)
      (by simp) (by simpa only [← pow_mul] using hF4)
      (by simpa using hF2)
    have e2 : ∫ z, (F z ^ 2) ^ 2 ∂ν = m4 := by
      rw [hm4]
      congr 1
      ext z
      ring
    simpa only [one_mul, one_pow, integral_const, e2, probReal_univ, smul_eq_mul, mul_one,
      Real.sqrt_one, ← hm2] using h
  have hm22 : m2 ^ 2 ≤ m4 := by
    nlinarith [Real.sq_sqrt hm4nn, Real.sqrt_nonneg m4]
  have hmeas : AEStronglyMeasurable F ν := hF.aestronglyMeasurable
  have hg : Integrable (fun z => Complex.exp ((r * F z : ℝ) * Complex.I)) ν := by
    refine Integrable.of_bound ?_ 1 (Eventually.of_forall fun z => ?_)
    · exact Complex.continuous_exp.comp_aestronglyMeasurable
        ((Complex.continuous_ofReal.comp_aestronglyMeasurable (hmeas.const_mul r)).mul_const _)
    · exact (Complex.norm_exp_ofReal_mul_I _).le
  have hA : Integrable (fun z => ((r * F z : ℝ) : ℂ) * Complex.I) ν :=
    ((hF1.const_mul r).ofReal).mul_const _
  have hB : Integrable (fun z => (((r * F z) ^ 2 / 2 : ℝ) : ℂ)) ν := by
    have e : ∀ z, (r * F z) ^ 2 / 2 = r ^ 2 / 2 * F z ^ 2 := fun z => by ring
    simp only [e]
    exact (hF2.const_mul _).ofReal
  have hI : Integrable (fun z => (1 : ℂ) + ((r * F z : ℝ) : ℂ) * Complex.I) ν :=
    (integrable_const _).add hA
  have hq : Integrable (fun z => (1 : ℂ) + ((r * F z : ℝ) : ℂ) * Complex.I -
      (((r * F z) ^ 2 / 2 : ℝ) : ℂ)) ν := hI.sub hB
  have hqint : ∫ z, ((1 : ℂ) + ((r * F z : ℝ) : ℂ) * Complex.I - (((r * F z) ^ 2 / 2 : ℝ) : ℂ)) ∂ν =
      ((1 - r ^ 2 / 2 * m2 : ℝ) : ℂ) := by
    rw [integral_sub hI hB, integral_add (integrable_const _) hA,
      integral_mul_const, integral_complex_ofReal, integral_complex_ofReal, integral_const_mul, h0]
    have : ∫ z, (r * F z) ^ 2 / 2 ∂ν = r ^ 2 / 2 * m2 := by
      rw [hm2, ← integral_const_mul]
      congr 1
      ext z
      ring
    simp [this]
  have hdiff : ‖∫ z, Complex.exp ((r * F z : ℝ) * Complex.I) ∂ν - ((1 - r ^ 2 / 2 * m2 : ℝ) : ℂ)‖ ≤
      4 * |r| ^ 3 * ∫ z, |F z| ^ 3 ∂ν := by
    rw [← hqint, ← integral_sub hg hq, ← integral_const_mul]
    refine norm_integral_le_of_norm_le (hI3.const_mul _) (Eventually.of_forall fun z => ?_)
    have := norm_exp_taylor_le (r * F z)
    have h3 : |r * F z| ^ 3 = |r| ^ 3 * |F z| ^ 3 := by rw [abs_mul, mul_pow]
    rw [h3] at this
    exact this.trans_eq (by ring)
  have hmain : |Real.exp (-(r ^ 2 / 2 * m2)) - (1 - r ^ 2 / 2 * m2)| ≤ r ^ 4 / 4 * m4 := by
    refine (abs_exp_neg_sub_le (by positivity)).trans ?_
    have : (r ^ 2 / 2 * m2) ^ 2 = r ^ 4 / 4 * m2 ^ 2 := by ring
    rw [this]
    gcongr
  have hcast : ((1 - r ^ 2 / 2 * m2 : ℝ) : ℂ) - ((Real.exp (-(r ^ 2 / 2 * m2)) : ℝ) : ℂ) =
      (((1 - r ^ 2 / 2 * m2) - Real.exp (-(r ^ 2 / 2 * m2)) : ℝ) : ℂ) := by
    push_cast
    ring
  calc _ = ‖(∫ z, Complex.exp ((r * F z : ℝ) * Complex.I) ∂ν - ((1 - r ^ 2 / 2 * m2 : ℝ) : ℂ)) +
        (((1 - r ^ 2 / 2 * m2 : ℝ) : ℂ) - ((Real.exp (-(r ^ 2 / 2 * m2)) : ℝ) : ℂ))‖ := by
          congr 1
          ring
    _ ≤ _ := norm_add_le _ _
    _ ≤ 4 * |r| ^ 3 * (√m2 * √m4) + r ^ 4 / 4 * m4 := by
      refine add_le_add (hdiff.trans ?_) ?_
      · gcongr
      · rw [hcast, Complex.norm_real, Real.norm_eq_abs, abs_sub_comm]
        exact hmain

/-- The characteristic function of a sum of independent centred fourth-moment summands against its
    Gaussian approximation. -/
private lemma pi_sum_bound {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {n : ℕ} {F : Fin n → A → ℝ} (hF : ∀ i, MemLp (F i) 4 ν) (h0 : ∀ i, ∫ z, F i z ∂ν = 0) (r : ℝ) :
    ‖∫ z, Complex.exp ((∑ i, r * F i (z i) : ℝ) * Complex.I) ∂(Measure.pi fun _ : Fin n => ν) -
        (Real.exp (-(r ^ 2 / 2 * ∑ i, ∫ z, F i z ^ 2 ∂ν)) : ℝ)‖ ≤
      ∑ i, (4 * |r| ^ 3 * (√(∫ z, F i z ^ 2 ∂ν) * √(∫ z, F i z ^ 4 ∂ν)) +
        r ^ 4 / 4 * ∫ z, F i z ^ 4 ∂ν) := by
  have hprod : ∀ z : Fin n → A, Complex.exp ((∑ i, r * F i (z i) : ℝ) * Complex.I) =
      ∏ i, Complex.exp ((r * F i (z i) : ℝ) * Complex.I) := fun z => by
    rw [← Complex.exp_sum]
    congr 1
    push_cast
    rw [Finset.sum_mul]
  have hexp : ((Real.exp (-(r ^ 2 / 2 * ∑ i, ∫ z, F i z ^ 2 ∂ν)) : ℝ) : ℂ) =
      ∏ i, ((Real.exp (-(r ^ 2 / 2 * ∫ z, F i z ^ 2 ∂ν)) : ℝ) : ℂ) := by
    rw [← Complex.ofReal_prod, ← Real.exp_sum, Finset.mul_sum, ← Finset.sum_neg_distrib]
  simp only [hprod]
  rw [integral_fintype_prod_eq_prod (fun i a => Complex.exp ((r * F i a : ℝ) * Complex.I)), hexp]
  refine (norm_prod_sub_prod_le _ _ _ (fun i => ?_) (fun i => ?_)).trans ?_
  · refine (norm_integral_le_of_norm_le_const (C := 1)
      (Eventually.of_forall fun z => (Complex.norm_exp_ofReal_mul_I _).le)).trans ?_
    simp
  · rw [Complex.norm_real, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    exact Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg (by positivity)
      (integral_nonneg fun z => sq_nonneg _)))
  · exact Finset.sum_le_sum fun i _ => single_summand_bound ν (hF i) (h0 i) r

/-- The characteristic function at `c` of the normalised sum of independent fresh noise given the past. -/
private def condChar {A P : Type*} [MeasurableSpace A] (ν : Measure A) (f : P → A → ℝ) (c : ℝ) {n : ℕ}
    (g : Fin n → P) : ℂ :=
  ∫ z, Complex.exp ((c * ((√(n : ℝ))⁻¹ * ∑ i, f (g i) (z i)) : ℝ) * Complex.I)
    ∂(Measure.pi fun _ : Fin n => ν)

/-- The normalised sum of fresh noise, jointly measurable in the past and the noise. -/
private lemma measurable_lyapSum {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {A P : Type*}
    [MeasurableSpace A] [MeasurableSpace P] {f : P → A → ℝ} (hf : Measurable (Function.uncurry f))
    {G : ∀ n, Ω n → Fin n → P} (hG : ∀ n, Measurable (G n)) (n : ℕ) :
    Measurable (fun p : Ω n × (Fin n → A) => (√(n : ℝ))⁻¹ * ∑ i, f (G n p.1 i) (p.2 i)) :=
  Measurable.const_mul (Finset.measurable_sum _ fun i _ =>
    hf.comp (((measurable_pi_apply i).comp ((hG n).comp measurable_fst)).prodMk
      ((measurable_pi_apply i).comp measurable_snd))) _

/-- The conditional characteristic function has modulus at most one. -/
private lemma norm_condChar_le_one {A P : Type*} [MeasurableSpace A] (ν : Measure A)
    [IsProbabilityMeasure ν] (f : P → A → ℝ) (c : ℝ) {n : ℕ} (g : Fin n → P) :
    ‖condChar ν f c g‖ ≤ 1 := by
  refine (norm_integral_le_of_norm_le_const (C := 1)
    (Eventually.of_forall fun z => (Complex.norm_exp_ofReal_mul_I _).le)).trans ?_
  simp

/-- The conditional characteristic function is measurable in the past. -/
private lemma measurable_condChar {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {A P : Type*}
    [MeasurableSpace A] [MeasurableSpace P] (ν : Measure A) [IsProbabilityMeasure ν] {f : P → A → ℝ}
    (hf : Measurable (Function.uncurry f)) {G : ∀ n, Ω n → Fin n → P} (hG : ∀ n, Measurable (G n))
    (c : ℝ) (n : ℕ) : Measurable (fun ω => condChar ν f c (G n ω)) := by
  have hH : Measurable (fun p : Ω n × (Fin n → A) => Complex.exp
      ((c * ((√(n : ℝ))⁻¹ * ∑ i, f (G n p.1 i) (p.2 i)) : ℝ) * Complex.I)) :=
    Complex.measurable_exp.comp
      ((Complex.measurable_ofReal.comp ((measurable_lyapSum hf hG n).const_mul c)).mul_const _)
  exact hH.stronglyMeasurable.integral_prod_right'.measurable

/-- The √n-normalised conditional characteristic function against its Gaussian limit, bounded by the
    average variance and the normalised fourth moment. -/
private lemma conditional_charFun_bound {A P : Type*} [MeasurableSpace A] (ν : Measure A)
    [IsProbabilityMeasure ν] (f : P → A → ℝ) (h0 : ∀ x, ∫ z, f x z ∂ν = 0)
    (h4 : ∀ x, MemLp (f x) 4 ν) {n : ℕ} (hn : 0 < n) (g : Fin n → P) (c : ℝ) :
    ‖condChar ν f c g -
        (Real.exp (-(c ^ 2 / 2 * ((∑ i, ∫ z, f (g i) z ^ 2 ∂ν) / n))) : ℝ)‖ ≤
      4 * |c| ^ 3 * (√((∑ i, ∫ z, f (g i) z ^ 2 ∂ν) / n) *
        √((∑ i, ∫ z, f (g i) z ^ 4 ∂ν) / n ^ 2)) +
      c ^ 4 / 4 * ((∑ i, ∫ z, f (g i) z ^ 4 ∂ν) / n ^ 2) := by
  unfold condChar
  set r : ℝ := c * (√n)⁻¹ with hr
  have hN : (0 : ℝ) < n := by exact_mod_cast hn
  have ht : 0 < √(n : ℝ) := Real.sqrt_pos.2 hN
  have ht2 : √(n : ℝ) ^ 2 = n := Real.sq_sqrt hN.le
  have hint : ∀ z : Fin n → A, c * ((√n)⁻¹ * ∑ i, f (g i) (z i)) = ∑ i, r * f (g i) (z i) := fun z => by
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hr]
    ring
  simp only [hint]
  have hr2 : r ^ 2 = c ^ 2 / n := by
    rw [hr, mul_pow, inv_pow, ht2]
    ring
  have h := pi_sum_bound ν (fun i => h4 (g i)) (fun i => h0 (g i)) r
  have hs2 : 0 ≤ ∑ i, ∫ z, f (g i) z ^ 2 ∂ν :=
    Finset.sum_nonneg fun i _ => integral_nonneg fun z => sq_nonneg _
  have hs4 : 0 ≤ ∑ i, ∫ z, f (g i) z ^ 4 ∂ν :=
    Finset.sum_nonneg fun i _ => integral_nonneg fun z => by positivity
  have hCS := Real.sum_sqrt_mul_sqrt_le (Finset.univ : Finset (Fin n))
    (f := fun i => ∫ z, f (g i) z ^ 2 ∂ν) (g := fun i => ∫ z, f (g i) z ^ 4 ∂ν)
    (fun i => integral_nonneg fun z => sq_nonneg _) (fun i => integral_nonneg fun z => by positivity)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at h
  have e1 : r ^ 2 / 2 * ∑ i, ∫ z, f (g i) z ^ 2 ∂ν =
      c ^ 2 / 2 * ((∑ i, ∫ z, f (g i) z ^ 2 ∂ν) / n) := by
    rw [hr2]
    ring
  have e2 : r ^ 4 / 4 * ∑ i, ∫ z, f (g i) z ^ 4 ∂ν =
      c ^ 4 / 4 * ((∑ i, ∫ z, f (g i) z ^ 4 ∂ν) / n ^ 2) := by
    have : r ^ 4 = (r ^ 2) ^ 2 := by ring
    rw [this, hr2]
    ring
  have e3 : |r| ^ 3 * (√(∑ i, ∫ z, f (g i) z ^ 2 ∂ν) * √(∑ i, ∫ z, f (g i) z ^ 4 ∂ν)) =
      |c| ^ 3 * (√((∑ i, ∫ z, f (g i) z ^ 2 ∂ν) / n) * √((∑ i, ∫ z, f (g i) z ^ 4 ∂ν) / n ^ 2)) := by
    rw [Real.sqrt_div hs2, Real.sqrt_div hs4, Real.sqrt_sq hN.le, hr, abs_mul, abs_inv,
      abs_of_pos ht]
    field_simp
    rw [ht2]
    ring
  rw [e1, e2] at h
  refine h.trans ?_
  have hfin : 4 * |r| ^ 3 * ∑ i, √(∫ z, f (g i) z ^ 2 ∂ν) * √(∫ z, f (g i) z ^ 4 ∂ν) ≤
      4 * |c| ^ 3 * (√((∑ i, ∫ z, f (g i) z ^ 2 ∂ν) / n) *
        √((∑ i, ∫ z, f (g i) z ^ 4 ∂ν) / n ^ 2)) := by
    calc _ ≤ 4 * |r| ^ 3 * (√(∑ i, ∫ z, f (g i) z ^ 2 ∂ν) * √(∑ i, ∫ z, f (g i) z ^ 4 ∂ν)) :=
          mul_le_mul_of_nonneg_left hCS (by positivity)
      _ = 4 * (|r| ^ 3 * (√(∑ i, ∫ z, f (g i) z ^ 2 ∂ν) * √(∑ i, ∫ z, f (g i) z ^ 4 ∂ν))) := by ring
      _ = _ := by
        rw [e3]
        ring
  linarith

/-- Conditional characteristic function of the normalised sum converges in probability. -/
private lemma cond_charFun_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))
    {A P : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν] (f : P → A → ℝ)
    (h0 : ∀ x, ∫ z, f x z ∂ν = 0) (h4 : ∀ x, MemLp (f x) 4 ν) (G : ∀ n, Ω n → Fin n → P) (c : ℝ)
    {s : ℝ}
    (hvar : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n) s)
    (hfour : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 4 ∂ν) / n ^ 2) 0) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => μ n {ω | ε ≤ ‖condChar ν f c (G n ω) -
        (Real.exp (-(c ^ 2 / 2 * s)) : ℝ)‖}) atTop (𝓝 0) := by
  let R : ℝ → ℝ → ℝ := fun v q => 4 * |c| ^ 3 * (√v * √q) + c ^ 4 / 4 * q +
    |Real.exp (-(c ^ 2 / 2 * v)) - Real.exp (-(c ^ 2 / 2 * s))|
  have hR : CvP μ (fun n ω => R ((∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n)
      ((∑ i, ∫ z, f (G n ω i) z ^ 4 ∂ν) / n ^ 2)) (R s 0) :=
    CvP.comp₂ hvar hfour R (Continuous.continuousAt (by fun_prop))
  have hR0 : R s 0 = 0 := by simp [R]
  rw [hR0] at hR
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hR ε hε)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  refine measure_mono fun ω hω => ?_
  simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
  have hb := conditional_charFun_bound ν f h0 h4 hn (G n ω) c
  have hbd : ‖((Real.exp (-(c ^ 2 / 2 * ((∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n))) : ℝ) : ℂ) -
      ((Real.exp (-(c ^ 2 / 2 * s)) : ℝ) : ℂ)‖ =
      |Real.exp (-(c ^ 2 / 2 * ((∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n))) - Real.exp (-(c ^ 2 / 2 * s))| := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
  have hRnn : 0 ≤ R ((∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n)
      ((∑ i, ∫ z, f (G n ω i) z ^ 4 ∂ν) / n ^ 2) := by
    positivity
  rw [abs_of_nonneg hRnn]
  refine hω.trans ((norm_sub_le_norm_sub_add_norm_sub _
    ((Real.exp (-(c ^ 2 / 2 * ((∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n))) : ℝ) : ℂ) _).trans ?_)
  simp only [R]
  linarith

/-- Expected distance of the conditional characteristic function from its limit vanishes. -/
private lemma cond_charFun_integral_tendsto {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {A P : Type*} [MeasurableSpace A]
    [MeasurableSpace P] (ν : Measure A) [IsProbabilityMeasure ν] (f : P → A → ℝ)
    (hf : Measurable (Function.uncurry f)) (h0 : ∀ x, ∫ z, f x z ∂ν = 0) (h4 : ∀ x, MemLp (f x) 4 ν)
    (G : ∀ n, Ω n → Fin n → P) (hG : ∀ n, Measurable (G n)) (c : ℝ) {s : ℝ} (hs : 0 ≤ s)
    (hvar : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n) s)
    (hfour : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 4 ∂ν) / n ^ 2) 0) :
    Tendsto (fun n => ∫ ω, ‖condChar ν f c (G n ω) -
        (Real.exp (-(c ^ 2 / 2 * s)) : ℝ)‖ ∂μ n) atTop (𝓝 0) := by
  have hL : ‖((Real.exp (-(c ^ 2 / 2 * s)) : ℝ) : ℂ)‖ ≤ 1 := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    exact Real.exp_le_one_iff.2 (neg_nonpos.2 (by positivity))
  refine Blocks.integral_tendsto_of_cvp μ _ (fun n => ?_) (B := 2) zero_le_two (fun n ω => ?_) ?_
  · exact (((measurable_condChar ν hf hG c n).sub measurable_const).norm)
  · rw [abs_of_nonneg (norm_nonneg _)]
    have := norm_condChar_le_one ν f c (G n ω)
    linarith [norm_sub_le (condChar ν f c (G n ω)) ((Real.exp (-(c ^ 2 / 2 * s)) : ℝ) : ℂ)]
  · intro ε hε
    simpa only [abs_norm, sub_zero] using cond_charFun_cvp μ ν f h0 h4 G c hvar hfour hε

/-- The characteristic function at 1 of the law of a functional of a random vector. -/
private lemma charFun_map_functional {X E : Type*} [MeasurableSpace X] [NormedAddCommGroup E]
    [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E] (ℓ : E →L[ℝ] ℝ) (P : Measure X) {g : X → E}
    (hg : AEMeasurable g P) :
    charFun (P.map (ℓ ∘ g)) 1 = ∫ x, Complex.exp ((ℓ (g x) : ℝ) * Complex.I) ∂P := by
  rw [charFun_apply_real, integral_map (ℓ.continuous.measurable.comp_aemeasurable hg)
    (by fun_prop : Continuous fun x : ℝ =>
      Complex.exp (((1 : ℝ) : ℂ) * (x : ℂ) * Complex.I)).aestronglyMeasurable]
  simp

/-- Convergence in distribution gives convergence of the characteristic function along a functional. -/
private lemma integral_exp_tendsto {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    [MeasurableSpace E] [BorelSpace E] {Ξ : Type*} [MeasurableSpace Ξ] {ρ : Measure Ξ}
    [IsProbabilityMeasure ρ] {Y : ∀ n, Ω n → E} {Z : Ξ → E}
    (hY : TendstoInDistribution Y atTop Z μ ρ) (ℓ : E →L[ℝ] ℝ) :
    Tendsto (fun n => ∫ ω, Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I) ∂μ n) atTop
      (𝓝 (∫ ξ, Complex.exp ((ℓ (Z ξ) : ℝ) * Complex.I) ∂ρ)) := by
  have h := (hY.continuous_comp ℓ.continuous).tendsto_charFun 1
  rw [charFun_map_functional ℓ ρ hY.aemeasurable_limit] at h
  simpa only [charFun_map_functional ℓ _ (hY.forall_aemeasurable _)] using h

/-- The joint characteristic function along `ℓ₁ y + c t` factorises in the limit. -/
private lemma joint_integral_tendsto {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    [MeasurableSpace E] [BorelSpace E] {Ξ : Type*} [MeasurableSpace Ξ] (ρ : Measure Ξ)
    [IsProbabilityMeasure ρ] {Y : ∀ n, Ω n → E} (hYm : ∀ n, Measurable (Y n)) {Z : Ξ → E}
    (hY : TendstoInDistribution Y atTop Z μ ρ) {A P : Type*} [MeasurableSpace A] [MeasurableSpace P]
    (ν : Measure A) [IsProbabilityMeasure ν] (f : P → A → ℝ) (hf : Measurable (Function.uncurry f))
    (G : ∀ n, Ω n → Fin n → P) (hG : ∀ n, Measurable (G n))
    (h0 : ∀ x, ∫ z, f x z ∂ν = 0) (h4 : ∀ x, MemLp (f x) 4 ν) {s : ℝ} (hs : 0 ≤ s)
    (hvar : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n) s)
    (hfour : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 4 ∂ν) / n ^ 2) 0)
    (ℓ : E →L[ℝ] ℝ) (c : ℝ) :
    Tendsto (fun n => ∫ p : Ω n × (Fin n → A), Complex.exp
        ((ℓ (Y n p.1) + c * ((√(n : ℝ))⁻¹ * ∑ i, f (G n p.1 i) (p.2 i)) : ℝ) * Complex.I)
        ∂((μ n).prod (Measure.pi fun _ : Fin n => ν))) atTop
      (𝓝 ((∫ ξ, Complex.exp ((ℓ (Z ξ) : ℝ) * Complex.I) ∂ρ) *
        ((Real.exp (-(c ^ 2 / 2 * s)) : ℝ) : ℂ))) := by
  set L : ℂ := ((Real.exp (-(c ^ 2 / 2 * s)) : ℝ) : ℂ) with hL
  have hem : ∀ n, Measurable (fun ω => Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I)) := fun n =>
    Complex.measurable_exp.comp
      ((Complex.measurable_ofReal.comp (ℓ.continuous.measurable.comp (hYm n))).mul_const _)
  have hen : ∀ n ω, ‖Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I)‖ = 1 := fun n ω =>
    Complex.norm_exp_ofReal_mul_I _
  have hbdd : ∀ n (g : Ω n → ℂ), Measurable g → (∀ ω, ‖g ω‖ ≤ 1) → Integrable g (μ n) :=
    fun n g hg hb => Integrable.of_bound hg.aestronglyMeasurable 1 (Eventually.of_forall hb)
  have hfact : ∀ n, ∫ p : Ω n × (Fin n → A), Complex.exp
      ((ℓ (Y n p.1) + c * ((√(n : ℝ))⁻¹ * ∑ i, f (G n p.1 i) (p.2 i)) : ℝ) * Complex.I)
        ∂((μ n).prod (Measure.pi fun _ : Fin n => ν)) =
      ∫ ω, Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I) * condChar ν f c (G n ω) ∂μ n := by
    intro n
    have hmeas : Measurable (fun p : Ω n × (Fin n → A) => Complex.exp
        ((ℓ (Y n p.1) + c * ((√(n : ℝ))⁻¹ * ∑ i, f (G n p.1 i) (p.2 i)) : ℝ) * Complex.I)) :=
      Complex.measurable_exp.comp ((Complex.measurable_ofReal.comp
        ((ℓ.continuous.measurable.comp ((hYm n).comp measurable_fst)).add
          ((measurable_lyapSum hf hG n).const_mul c))).mul_const _)
    have hint : Integrable (fun p : Ω n × (Fin n → A) => Complex.exp
        ((ℓ (Y n p.1) + c * ((√(n : ℝ))⁻¹ * ∑ i, f (G n p.1 i) (p.2 i)) : ℝ) * Complex.I))
        ((μ n).prod (Measure.pi fun _ : Fin n => ν)) :=
      Integrable.of_bound hmeas.aestronglyMeasurable 1
        (Eventually.of_forall fun p => (Complex.norm_exp_ofReal_mul_I _).le)
    rw [integral_prod _ hint]
    refine integral_congr_ae (Eventually.of_forall fun ω => ?_)
    simp only
    rw [condChar, ← integral_const_mul]
    congr 1
    ext z
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  have hdiff : ∀ n, ‖∫ ω, Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I) * condChar ν f c (G n ω) ∂μ n -
      (∫ ω, Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I) ∂μ n) * L‖ ≤
      ∫ ω, ‖condChar ν f c (G n ω) - L‖ ∂μ n := by
    intro n
    have hφm := measurable_condChar ν hf hG c n
    have h1 := hbdd n (fun ω => Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I) * condChar ν f c (G n ω))
      ((hem n).mul hφm) fun ω => by
        rw [norm_mul, hen, one_mul]
        exact norm_condChar_le_one ν f c _
    have h2 := hbdd n _ (hem n) fun ω => (hen n ω).le
    rw [← integral_mul_const, ← integral_sub h1 (h2.mul_const L)]
    have h3 : Integrable (fun ω => ‖condChar ν f c (G n ω) - L‖) (μ n) :=
      ((hbdd n _ hφm fun ω => norm_condChar_le_one ν f c _).sub (integrable_const L)).norm
    refine norm_integral_le_of_norm_le h3 (Eventually.of_forall fun ω => ?_)
    rw [← mul_sub, norm_mul, hen, one_mul]
  have h1 : Tendsto (fun n => ∫ ω, Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I) * condChar ν f c (G n ω)
      ∂μ n - (∫ ω, Complex.exp ((ℓ (Y n ω) : ℝ) * Complex.I) ∂μ n) * L) atTop (𝓝 0) :=
    squeeze_zero_norm hdiff (cond_charFun_integral_tendsto μ ν f hf h0 h4 G hG c hs hvar hfour)
  have h2 := (integral_exp_tendsto hY ℓ).mul_const L
  have h3 := h1.add h2
  simp only [sub_add_cancel, zero_add] at h3
  exact h3.congr fun n => (hfact n).symm

/-- The characteristic function of a vector in Euclidean coordinates is that of a linear functional. -/
private lemma charFun_map_toEuclidean {V W : Type*} [MeasurableSpace V] [NormedAddCommGroup W]
    [NormedSpace ℝ W] [FiniteDimensional ℝ W] [MeasurableSpace W] [BorelSpace W] (P : Measure V)
    {g : V → W} (hg : AEMeasurable g P) (t : EuclideanSpace ℝ (Fin (Module.finrank ℝ W))) :
    charFun (P.map (toEuclidean ∘ g)) t = ∫ v, Complex.exp
      ((((innerSL ℝ t).comp (toEuclidean (E := W) : W →L[ℝ] _)) (g v) : ℝ) * Complex.I) ∂P := by
  rw [charFun_apply, integral_map (toEuclidean.continuous.measurable.comp_aemeasurable hg)
    (by fun_prop : Continuous fun x : EuclideanSpace ℝ (Fin (Module.finrank ℝ W)) =>
      Complex.exp (((inner ℝ x t : ℝ) : ℂ) * Complex.I)).aestronglyMeasurable]
  simp [real_inner_comm]

/-- Lévy's criterion on a finite-dimensional normed space: every continuous linear functional's
    characteristic function converges. -/
private lemma tendstoInDistribution_of_integral_exp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {W : Type*} [NormedAddCommGroup W] [NormedSpace ℝ W] [FiniteDimensional ℝ W]
    [MeasurableSpace W] [BorelSpace W] {Ξ : Type*} [MeasurableSpace Ξ] {ρ : Measure Ξ}
    [IsProbabilityMeasure ρ] {X : ∀ n, Ω n → W} {X' : Ξ → W} (hX : ∀ n, AEMeasurable (X n) (μ n))
    (hX' : AEMeasurable X' ρ)
    (h : ∀ ℓ : W →L[ℝ] ℝ, Tendsto (fun n => ∫ ω, Complex.exp ((ℓ (X n ω) : ℝ) * Complex.I) ∂μ n)
      atTop (𝓝 (∫ ξ, Complex.exp ((ℓ (X' ξ) : ℝ) * Complex.I) ∂ρ))) :
    TendstoInDistribution X atTop X' μ ρ := by
  have hT : TendstoInDistribution (fun n => toEuclidean ∘ X n) atTop (toEuclidean ∘ X') μ ρ := by
    refine TendstoInDistribution.of_tendsto_charFun
      (fun n => toEuclidean.continuous.measurable.comp_aemeasurable (hX n))
      (toEuclidean.continuous.measurable.comp_aemeasurable hX') fun t => ?_
    simp only [charFun_map_toEuclidean _ hX', charFun_map_toEuclidean _ (hX _)]
    exact h _
  have h' := hT.continuous_comp (toEuclidean (E := W)).symm.continuous
  convert h' using 2 <;> funext <;> simp

/-- The characteristic function of N(0, s) at `c`. -/
private lemma integral_exp_gaussian {s : ℝ} (hs : 0 ≤ s) (c : ℝ) :
    ∫ y, Complex.exp ((c * y : ℝ) * Complex.I) ∂(gaussianReal 0 s.toNNReal) =
      ((Real.exp (-(c ^ 2 / 2 * s)) : ℝ) : ℂ) := by
  have h := charFun_gaussianReal (μ := 0) (v := s.toNNReal) c
  rw [charFun_apply_real] at h
  simp only [Complex.ofReal_mul] at *
  rw [h]
  rw [Complex.ofReal_exp]
  congr 1
  simp [Real.coe_toNNReal s hs]
  ring

/-- The Gaussian side of the joint characteristic function. -/
private lemma integral_exp_prod_gaussian {Ξ E : Type*} [MeasurableSpace Ξ] [NormedAddCommGroup E]
    [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E] (ρ : Measure Ξ) [IsProbabilityMeasure ρ]
    {Z : Ξ → E} (hZ : AEMeasurable Z ρ) {s : ℝ} (hs : 0 ≤ s) (ℓ : E →L[ℝ] ℝ) (c : ℝ) :
    ∫ q : Ξ × ℝ, Complex.exp ((ℓ (Z q.1) + c * q.2 : ℝ) * Complex.I)
        ∂(ρ.prod (gaussianReal 0 s.toNNReal)) =
      (∫ ξ, Complex.exp ((ℓ (Z ξ) : ℝ) * Complex.I) ∂ρ) * ((Real.exp (-(c ^ 2 / 2 * s)) : ℝ) : ℂ) := by
  have hm : AEMeasurable (fun q : Ξ × ℝ => ℓ (Z q.1) + c * q.2) (ρ.prod (gaussianReal 0 s.toNNReal)) :=
    (ℓ.continuous.measurable.comp_aemeasurable
      (hZ.comp_quasiMeasurePreserving Measure.quasiMeasurePreserving_fst)).add
      (measurable_snd.const_mul c).aemeasurable
  have hint : Integrable (fun q : Ξ × ℝ => Complex.exp ((ℓ (Z q.1) + c * q.2 : ℝ) * Complex.I))
      (ρ.prod (gaussianReal 0 s.toNNReal)) :=
    Integrable.of_bound ((by fun_prop : Continuous fun x : ℝ =>
      Complex.exp ((x : ℂ) * Complex.I)).comp_aestronglyMeasurable hm.aestronglyMeasurable) 1
      (Eventually.of_forall fun q => (Complex.norm_exp_ofReal_mul_I _).le)
  rw [integral_prod _ hint, ← integral_mul_const]
  refine integral_congr_ae (Eventually.of_forall fun ξ => ?_)
  simp only
  rw [← integral_exp_gaussian hs c, ← integral_const_mul]
  congr 1
  ext y
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- **Conditional Lyapunov CLT.** Given the past ω, the summands f(G_i(ω), z_i) with iid z_i ~ ν are
    independent, centred and non-identically distributed. If their average conditional variance tends
    to s and Σ_i E f⁴ = o(n²) in probability, the normalised sum converges jointly with any
    convergent statistic of the past, to an independent N(0, s). -/
theorem conditional_lyapunov_clt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    [MeasurableSpace E] [BorelSpace E]
    {Ξ : Type*} [MeasurableSpace Ξ] (ρ : Measure Ξ) [IsProbabilityMeasure ρ]
    {Y : ∀ n, Ω n → E} (hYm : ∀ n, Measurable (Y n)) {Z : Ξ → E}
    (hY : TendstoInDistribution Y atTop Z μ ρ)
    {A P : Type*} [MeasurableSpace A] [MeasurableSpace P] (ν : Measure A) [IsProbabilityMeasure ν]
    (f : P → A → ℝ) (hf : Measurable (Function.uncurry f))
    (G : ∀ n, Ω n → Fin n → P) (hG : ∀ n, Measurable (G n))
    (h0 : ∀ x, ∫ z, f x z ∂ν = 0) (h4 : ∀ x, MemLp (f x) 4 ν)
    {s : ℝ} (hs : 0 ≤ s)
    (hvar : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n) s)
    (hfour : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 4 ∂ν) / n ^ 2) 0) :
    TendstoInDistribution
      (fun n (p : Ω n × (Fin n → A)) => (Y n p.1, (Real.sqrt n)⁻¹ * ∑ i, f (G n p.1 i) (p.2 i)))
      atTop (fun q : Ξ × ℝ => (Z q.1, q.2)) (fun n => (μ n).prod (Measure.pi fun _ => ν))
      (ρ.prod (gaussianReal 0 s.toNNReal)) := by
  have hZ : AEMeasurable (fun q : Ξ × ℝ => (Z q.1, q.2)) (ρ.prod (gaussianReal 0 s.toNNReal)) :=
    (hY.aemeasurable_limit.comp_quasiMeasurePreserving Measure.quasiMeasurePreserving_fst).prodMk
      measurable_snd.aemeasurable
  refine tendstoInDistribution_of_integral_exp
    (fun n => (((hYm n).comp measurable_fst).prodMk (measurable_lyapSum hf hG n)).aemeasurable) hZ
    fun ℓ => ?_
  let ℓ₁ : E →L[ℝ] ℝ := ℓ.comp (ContinuousLinearMap.inl ℝ E ℝ)
  let c : ℝ := ℓ (0, 1)
  have hℓ : ∀ (y : E) (t : ℝ), ℓ (y, t) = ℓ₁ y + c * t := fun y t => by
    have : (y, t) = (y, 0) + t • ((0 : E), (1 : ℝ)) := by simp
    rw [this, map_add, map_smul, smul_eq_mul]
    simp [ℓ₁, c, mul_comm]
  simp only [hℓ]
  have hlim := joint_integral_tendsto μ ρ hYm hY ν f hf G hG h0 h4 hs hvar hfour ℓ₁ c
  convert hlim using 2
  exact integral_exp_prod_gaussian ρ hY.aemeasurable_limit hs ℓ₁ c

#print axioms conditional_lyapunov_clt

end TensorEngine.CLT
