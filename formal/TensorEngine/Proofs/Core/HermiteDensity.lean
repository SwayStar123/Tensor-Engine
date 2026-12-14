import TensorEngine.Proofs.Core.HermiteGauss
import Mathlib.Probability.Moments.MGFAnalytic
import Mathlib.Probability.Moments.ComplexMGF
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.InnerProductSpace.l2Space

/-! Completeness of the Hermite polynomials in L²(γ) and Parseval's identity: `f ∈ L²(γ)` orthogonal to every
monomial vanishes a.e. (the finite measures `f⁺γ`, `f⁻γ` have equal moments and entire moment generating
functions, hence equal complex ones, hence are equal), so the `He_k/√k!` form a Hilbert basis and
`Σ_k c_k²/k! = ∫ g² dγ`. -/

open MeasureTheory ProbabilityTheory Finset Polynomial

noncomputable section

namespace TensorEngine.Core.HermiteGauss

lemma memLp_poly (p : ℝ[X]) : MemLp (fun x => p.eval x) 2 γ :=
  (memLp_two_iff_integrable_sq (by fun_prop)).2 ((polyInt (p ^ 2)).congr (Filter.Eventually.of_forall fun x => by simp))

lemma memLp_pow (n : ℕ) : MemLp (fun x : ℝ => x ^ n) 2 γ := by
  simpa using memLp_poly ((X : ℝ[X]) ^ n)

lemma memLp_exp (t : ℝ) : MemLp (fun x : ℝ => Real.exp (t * x)) 2 γ := by
  refine (memLp_two_iff_integrable_sq (by fun_prop)).2 ?_
  refine (integrable_exp_mul_gaussianReal (μ := 0) (v := 1) (2 * t)).congr (Filter.Eventually.of_forall fun x => ?_)
  simp only
  rw [← Real.exp_nat_mul]
  push_cast
  ring_nf

/-- The measure with density `u` against γ. -/
def dens (u : ℝ → ℝ) : Measure ℝ := γ.withDensity fun x => ENNReal.ofReal (u x)

section Dens

variable {u : ℝ → ℝ} (hu : Measurable u) (hu0 : ∀ x, 0 ≤ u x)
include hu hu0

lemma integral_dens (g : ℝ → ℝ) : ∫ x, g x ∂dens u = ∫ x, u x * g x ∂γ := by
  rw [dens, integral_withDensity_eq_integral_toReal_smul (by fun_prop) (Filter.Eventually.of_forall fun _ => by simp)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  simp [ENNReal.toReal_ofReal (hu0 x)]

lemma integrable_dens {g : ℝ → ℝ} : Integrable g (dens u) ↔ Integrable (fun x => u x * g x) γ := by
  rw [dens, integrable_withDensity_iff_integrable_smul' (by fun_prop) (Filter.Eventually.of_forall fun _ => by simp)]
  refine integrable_congr (Filter.Eventually.of_forall fun x => ?_)
  simp [ENNReal.toReal_ofReal (hu0 x)]

lemma integrableExpSet_dens (hu2 : MemLp u 2 γ) : integrableExpSet id (dens u) = Set.univ := by
  ext t
  simp only [integrableExpSet, Set.mem_ofPred_eq, Set.mem_univ, iff_true, id]
  rw [integrable_dens hu hu0]
  exact (hu2.integrable_mul (memLp_exp t))

end Dens

lemma isFiniteMeasure_dens {u : ℝ → ℝ} (hi : Integrable u γ) : IsFiniteMeasure (dens u) :=
  isFiniteMeasure_withDensity_ofReal hi.hasFiniteIntegral

/-- Two nonnegative L²(γ) densities with the same moments define the same measure: the moment generating functions
are entire with equal Taylor series at 0, hence equal, hence so are the complex ones. -/
theorem dens_eq_of_moments {u v : ℝ → ℝ} (hu : Measurable u) (hv : Measurable v) (hu0 : ∀ x, 0 ≤ u x)
    (hv0 : ∀ x, 0 ≤ v x) (hu2 : MemLp u 2 γ) (hv2 : MemLp v 2 γ)
    (hm : ∀ n : ℕ, ∫ x, x ^ n * u x ∂γ = ∫ x, x ^ n * v x ∂γ) : dens u = dens v := by
  have := isFiniteMeasure_dens (hu2.integrable one_le_two)
  have := isFiniteMeasure_dens (hv2.integrable one_le_two)
  have iu := integrableExpSet_dens hu hu0 hu2
  have iv := integrableExpSet_dens hv hv0 hv2
  have mu : (0 : ℝ) ∈ interior (integrableExpSet id (dens u)) := by
    rw [iu, interior_univ]
    trivial
  have mv : (0 : ℝ) ∈ interior (integrableExpSet id (dens v)) := by
    rw [iv, interior_univ]
    trivial
  have pu := hasFPowerSeriesAt_mgf (X := id) (μ := dens u) (v := 0) mu
  have pv := hasFPowerSeriesAt_mgf (X := id) (μ := dens v) (v := 0) mv
  have hc : (fun n : ℕ => (∫ ω, id ω ^ n * Real.exp (0 * id ω) ∂dens u) / n.factorial) =
      fun n : ℕ => (∫ ω, id ω ^ n * Real.exp (0 * id ω) ∂dens v) / n.factorial := by
    funext n
    simp only [id, zero_mul, Real.exp_zero, mul_one]
    rw [integral_dens hu hu0, integral_dens hv hv0]
    simp_rw [mul_comm (u _), mul_comm (v _)]
    rw [hm n]
  rw [hc] at pu
  have hd := pu.sub pv
  rw [sub_self] at hd
  have hev := hd.eventually_eq_zero
  have ha : AnalyticOnNhd ℝ (mgf id (dens u) - mgf id (dens v)) Set.univ := by
    refine AnalyticOnNhd.sub ?_ ?_
    · simpa [iu] using analyticOnNhd_mgf (X := id) (μ := dens u)
    · simpa [iv] using analyticOnNhd_mgf (X := id) (μ := dens v)
  have hz := ha.eqOn_zero_of_preconnected_of_eventuallyEq_zero isPreconnected_univ (Set.mem_univ 0) hev
  have hmgf : mgf id (dens u) = mgf id (dens v) := by
    funext t
    exact sub_eq_zero.1 (hz (Set.mem_univ t))
  have h0 := congrFun hmgf 0
  rw [mgf_zero', mgf_zero'] at h0
  have hzero : dens u = 0 ↔ dens v = 0 := by
    rw [← Measure.measure_univ_eq_zero, ← Measure.measure_univ_eq_zero, ← measureReal_eq_zero_iff,
      ← measureReal_eq_zero_iff, h0]
  have hc := eqOn_complexMGF_of_mgf' hmgf hzero
  refine Measure.ext_of_complexMGF_id_eq (funext fun z => hc ?_)
  simp [iu]

/-- Polynomials are dense in L²(γ): a measurable `f ∈ L²(γ)` orthogonal to every monomial vanishes a.e. -/
theorem ae_zero_of_orthogonal_monomials {f : ℝ → ℝ} (hf : Measurable f) (hf2 : MemLp f 2 γ)
    (h : ∀ n : ℕ, ∫ x, x ^ n * f x ∂γ = 0) : f =ᵐ[γ] 0 := by
  have hu2 : MemLp (fun x => max (f x) 0) 2 γ := hf2.pos_part
  have hv2 : MemLp (fun x => max (-f x) 0) 2 γ := hf2.neg_part
  have key := dens_eq_of_moments (u := fun x => max (f x) 0) (v := fun x => max (-f x) 0) (by fun_prop)
    (by fun_prop) (fun x => le_max_right _ _) (fun x => le_max_right _ _) hu2 hv2 fun n => by
      have i1 : Integrable (fun x => x ^ n * max (f x) 0) γ := (memLp_pow n).integrable_mul hu2
      have i2 : Integrable (fun x => x ^ n * max (-f x) 0) γ := (memLp_pow n).integrable_mul hv2
      have e : ∀ x, x ^ n * f x = x ^ n * max (f x) 0 - x ^ n * max (-f x) 0 := fun x => by
        rw [← mul_sub, max_zero_sub_max_neg_zero_eq_self]
      have := h n
      simp_rw [e] at this
      rw [integral_sub i1 i2] at this
      linarith
  have hae := (withDensity_eq_iff (by fun_prop) (by fun_prop)
    ((lintegral_ofReal_ne_top_iff_integrable (by fun_prop) (Filter.Eventually.of_forall fun x => le_max_right _ _)).2
      (hu2.integrable one_le_two))).1 key
  filter_upwards [hae] with x hx
  simp only [Pi.zero_apply] at hx ⊢
  rw [ENNReal.ofReal_eq_ofReal_iff (le_max_right _ _) (le_max_right _ _)] at hx
  have := max_zero_sub_max_neg_zero_eq_self (f x)
  simp only [hx, sub_self] at this
  exact this.symm

/-- A function orthogonal to every Hermite polynomial is orthogonal to every polynomial. -/
lemma orthogonal_polys {x : ℝ → ℝ} (hx : MemLp x 2 γ) (h : ∀ k : ℕ, ∫ t, (hermiteR k).eval t * x t ∂γ = 0) :
    ∀ (n : ℕ) (p : ℝ[X]), p.natDegree ≤ n → ∫ t, p.eval t * x t ∂γ = 0 := by
  have hi (p : ℝ[X]) : Integrable (fun t => p.eval t * x t) γ := (memLp_poly p).integrable_mul hx
  intro n
  induction n with
  | zero =>
    intro p hp
    have he := eq_C_of_natDegree_eq_zero (Nat.eq_zero_of_le_zero hp)
    have h0 := h 0
    have e : hermiteR 0 = 1 := by simp [hermiteR, hermite_zero]
    simp only [e, eval_one, one_mul] at h0
    rw [he]
    simp only [eval_C]
    rw [integral_const_mul, h0, mul_zero]
  | succ n ih =>
    intro p hp
    set a := p.coeff (n + 1)
    have hq : (p - C a * hermiteR (n + 1)).natDegree ≤ n := by
      rw [natDegree_le_iff_coeff_eq_zero]
      intro N hN
      rw [coeff_sub, coeff_C_mul]
      rcases (Nat.succ_le_of_lt hN).eq_or_lt with rfl | hl
      · rw [(hermiteR_top (n + 1)).2, mul_one, sub_self]
      · rw [coeff_eq_zero_of_natDegree_lt (hp.trans_lt hl),
          coeff_eq_zero_of_natDegree_lt ((hermiteR_top (n + 1)).1.trans_lt hl), mul_zero, sub_zero]
    have := ih _ hq
    have e : ∀ t, p.eval t * x t = (p - C a * hermiteR (n + 1)).eval t * x t +
        a * ((hermiteR (n + 1)).eval t * x t) := fun t => by
      simp only [eval_sub, eval_mul, eval_C]
      ring
    simp_rw [e]
    rw [integral_add (hi _) ((hi _).const_mul a), integral_const_mul, this, h, mul_zero, add_zero]

/-- The `k`-th Hermite coefficient `c_k = E[g(Z) He_k(Z)]`. -/
def coef (g : ℝ → ℝ) (k : ℕ) : ℝ := ∫ x, g x * (hermiteR k).eval x ∂γ

/-- The normalised Hermite polynomial `He_k/√k!` as an element of L²(γ). -/
def basisVec (k : ℕ) : Lp ℝ 2 γ :=
  ((memLp_poly (C (1 / √(k.factorial : ℝ)) * hermiteR k))).toLp _

lemma inner_toLp {α : Type*} [MeasurableSpace α] {μ : Measure α} {f g : α → ℝ} (hf : MemLp f 2 μ)
    (hg : MemLp g 2 μ) : inner ℝ (hf.toLp f) (hg.toLp g) = ∫ x, f x * g x ∂μ := by
  rw [L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [hf.coeFn_toLp, hg.coeFn_toLp] with x h1 h2
  simp [h1, h2, mul_comm]

lemma basisVec_inner (k l : ℕ) : inner ℝ (basisVec k) (basisVec l) = if k = l then 1 else 0 := by
  rw [basisVec, basisVec, inner_toLp]
  have e : ∀ x, (C (1 / √(k.factorial : ℝ)) * hermiteR k).eval x * (C (1 / √(l.factorial : ℝ)) * hermiteR l).eval x =
      1 / (√(k.factorial : ℝ) * √(l.factorial : ℝ)) * ((hermiteR k).eval x * (hermiteR l).eval x) := fun x => by
    simp only [eval_mul, eval_C]
    field_simp
  simp_rw [e]
  rw [integral_const_mul, hermite_orthogonal]
  split_ifs with h
  · subst h
    have : (0 : ℝ) < √(k.factorial : ℝ) := Real.sqrt_pos.2 (by positivity)
    field_simp
    rw [Real.sq_sqrt (by positivity)]
  · simp

lemma basisVec_orthonormal : Orthonormal ℝ basisVec := by
  rw [orthonormal_iff_ite]
  exact basisVec_inner

lemma inner_basisVec {g : ℝ → ℝ} (hg : MemLp g 2 γ) (k : ℕ) :
    inner ℝ (basisVec k) (hg.toLp g) = coef g k / √(k.factorial : ℝ) := by
  rw [basisVec, inner_toLp, coef, ← integral_div]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  simp only [eval_mul, eval_C]
  ring

lemma inner_basisVec_sq {g : ℝ → ℝ} (hg : MemLp g 2 γ) (k : ℕ) :
    inner ℝ (basisVec k) (hg.toLp g) ^ 2 = coef g k ^ 2 / k.factorial := by
  rw [inner_basisVec hg, div_pow, Real.sq_sqrt (by positivity)]

lemma basisVec_complete : (Submodule.span ℝ (Set.range basisVec))ᗮ = ⊥ := by
  rw [Submodule.eq_bot_iff]
  intro x hx
  have hx2 : MemLp x 2 γ := Lp.memLp x
  have hk : ∀ k : ℕ, ∫ t, (hermiteR k).eval t * x t ∂γ = 0 := by
    intro k
    have h := (Submodule.mem_orthogonal _ _).1 hx (basisVec k) (Submodule.subset_span ⟨k, rfl⟩)
    rw [← Lp.toLp_coeFn x hx2, inner_basisVec, div_eq_zero_iff] at h
    rcases h with h | h
    · simpa only [coef, mul_comm] using h
    · exact absurd h (Real.sqrt_pos.2 (by positivity)).ne'

  have hn : ∀ n : ℕ, ∫ t, t ^ n * x t ∂γ = 0 := fun n => by
    simpa using orthogonal_polys hx2 hk n (X ^ n) (by simp)
  exact (Lp.eq_zero_iff_ae_eq_zero).2 (ae_zero_of_orthogonal_monomials (Lp.stronglyMeasurable x).measurable hx2 hn)

/-- The normalised Hermite polynomials form a Hilbert basis of L²(γ). -/
def hermiteBasis : HilbertBasis ℕ ℝ (Lp ℝ 2 γ) :=
  HilbertBasis.mkOfOrthogonalEqBot basisVec_orthonormal basisVec_complete

@[simp]
lemma coe_hermiteBasis (k : ℕ) : hermiteBasis k = basisVec k := by
  rw [hermiteBasis, HilbertBasis.coe_mkOfOrthogonalEqBot]

/-- **Parseval for the Hermite expansion.** For `g ∈ L²(γ)`: `Σ_k c_k² / k! = ∫ g² dγ`, `c_k = E[g(Z) He_k(Z)]`. -/
theorem hasSum_coef_sq {g : ℝ → ℝ} (hg : MemLp g 2 γ) :
    HasSum (fun k => coef g k ^ 2 / k.factorial) (∫ x, g x ^ 2 ∂γ) := by
  have h := hermiteBasis.hasSum_inner_mul_inner (hg.toLp g) (hg.toLp g)
  rw [inner_toLp hg hg] at h
  have key (k : ℕ) : inner ℝ (hg.toLp g) (hermiteBasis k) * inner ℝ (hermiteBasis k) (hg.toLp g) =
      coef g k ^ 2 / k.factorial := by
    rw [coe_hermiteBasis, real_inner_comm (basisVec k), ← sq, inner_basisVec_sq hg]
  simp only [key] at h
  simpa only [← sq] using h

end TensorEngine.Core.HermiteGauss
