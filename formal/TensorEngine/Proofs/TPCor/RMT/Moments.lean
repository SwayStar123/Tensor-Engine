-- owner: S-G5b
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.MeasureTheory.Function.LocallyIntegrable
import Mathlib.MeasureTheory.Measure.WithDensity
import Mathlib.Probability.Moments.Basic
import Mathlib.Topology.ContinuousMap.Weierstrass
import TensorEngine.Proofs.StepConstants.Wishart

open Filter MeasureTheory ProbabilityTheory
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

abbrev Square (n : ℕ) := Matrix (Fin n) (Fin n) ℝ

def normalizedTrace {n : ℕ} (A : Square n) : ℝ := A.trace / n

def esd {n : ℕ} {A : Square n} (hA : A.IsHermitian) : Measure ℝ :=
  (n : ENNReal)⁻¹ • ∑ i : Fin n, Measure.dirac (hA.eigenvalues i)

abbrev moment (ν : Measure ℝ) (k : ℕ) : ℝ := ProbabilityTheory.moment id k ν

def CompactLaw (ν : Measure ℝ) : Prop :=
  IsProbabilityMeasure ν ∧ ∃ R : ℝ, ∀ᵐ x ∂ν, |x| ≤ R

variable {Ω : Type*} [MeasurableSpace Ω]

def ASLimit {A : Type*} [TopologicalSpace A] (P : Measure Ω) (X : ℕ → Ω → A) (c : A) : Prop :=
  ∀ᵐ ω ∂P, Tendsto (fun n => X n ω) atTop (𝓝 c)

/-- Almost surely all compactly supported continuous tests converge simultaneously, strengthening TP3 [R:11–15]. -/
def WeakAS (P : Measure Ω) (μ : ℕ → Ω → Measure ℝ) (ν : Measure ℝ) : Prop :=
  ∀ᵐ ω ∂P, ∀ f : ℝ → ℝ, Continuous f → HasCompactSupport f →
    Tendsto (fun n => ∫ x, f x ∂(μ n ω)) atTop (𝓝 (∫ x, f x ∂ν))

theorem WeakAS.congr {P : Measure Ω} {μ μ' : ℕ → Ω → Measure ℝ} {ν : Measure ℝ}
    (h : WeakAS P μ ν) (he : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, μ n ω = μ' n ω) : WeakAS P μ' ν := by
  filter_upwards [h, he] with ω hω heω
  intro f hf hc
  exact (hω f hf hc).congr' (heω.mono fun n hn => congrArg (fun ξ : Measure ℝ => ∫ x, f x ∂ξ) hn)

/-- Each marginal is the repo's joint standard Gaussian matrix law, at positive width n + 1. -/
structure SquareDraw (P : Measure Ω) (M : ℕ) where
  raw : (n : ℕ) → Ω → Programs.Idx M (n + 1) → ℝ
  law : ∀ n, MeasurePreserving (raw n) P (Programs.matsLaw M (n + 1))

def gaussianFamily {M n : ℕ} (G : Programs.Idx M n → ℝ) (w : Fin M) : Square n :=
  (Real.sqrt n)⁻¹ • Matrix.of (Programs.blk G w)

def SquareDraw.weight {P : Measure Ω} {M : ℕ} (X : SquareDraw P M)
    (n : ℕ) (ω : Ω) : Fin M → Square (n + 1) := gaussianFamily (X.raw n ω)

/-- The finite spectral theorem converts a power trace into an ESD moment [R:21]. -/
theorem moment_esd {n : ℕ} {A : Square n} (hA : A.IsHermitian) (k : ℕ) :
    moment (esd hA) k = normalizedTrace (A ^ k) := by
  have htrace : (A ^ k).trace = ∑ i : Fin n, hA.eigenvalues i ^ k := by
    calc
      (A ^ k).trace = (Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) ^ k).trace := by
        conv_lhs => rw [hA.spectral_theorem]
        rw [← map_pow, Unitary.conjStarAlgAut_apply, Matrix.trace_mul_cycle,
          Unitary.coe_star_mul_self, one_mul]
      _ = _ := by
        simp only [Matrix.diagonal_pow, Matrix.trace_diagonal, Pi.pow_apply,
          RCLike.ofReal_real_eq_id, Function.id_comp]
  have hdirac (i : Fin n) (_ : i ∈ Finset.univ) :
      Integrable (fun x : ℝ => x ^ k) (Measure.dirac (hA.eigenvalues i)) :=
    integrable_dirac (by simp)
  change (∫ x : ℝ, x ^ k ∂(esd hA)) = normalizedTrace (A ^ k)
  unfold esd normalizedTrace
  rw [integral_smul_measure, integral_finsetSum_measure hdirac]
  simp only [integral_dirac, ENNReal.toReal_inv, ENNReal.toReal_natCast, smul_eq_mul, htrace,
    div_eq_inv_mul]

/-- A finite spectral law assigns full mass to every set containing its listed eigenvalues [J:14–15]. -/
theorem ae_esd_of_eigenvalues {n : ℕ} {A : Square n} (hA : A.IsHermitian)
    {p : ℝ → Prop} (h : ∀ i, p (hA.eigenvalues i)) : ∀ᵐ x ∂(esd hA), p x := by
  unfold esd
  refine Measure.ae_smul_measure (ae_finsetSum_measure_iff.2 ?_) ((n : ENNReal)⁻¹)
  intro i _
  rw [ae_dirac_eq]
  exact eventually_pure.2 (h i)

/-- Integrating over a fresh standard Gaussian probe computes a trace [S:51–54]. -/
theorem gaussian_probe_trace {n : ℕ} (A : Square n) :
    (∫ z : Fin n → ℝ, (∑ i, z i * (A.mulVec z i)) / n ∂(Programs.stdPi n)) =
      normalizedTrace A := by
  letI : MeasureSpace (Fin n → ℝ) := ⟨Programs.stdPi n⟩
  letI : IsProbabilityMeasure (volume : Measure (Fin n → ℝ)) :=
    inferInstanceAs (IsProbabilityMeasure (Programs.stdPi n))
  have hZ : AdamPositions.StdNoise (fun (i : Fin n) (z : Fin n → ℝ) => z i) := by
    refine ⟨?_, ?_⟩
    · exact iIndepFun_pi (μ := fun _ : Fin n => gaussianReal 0 1) (X := fun _ => id)
        (fun _ => aemeasurable_id)
    · exact fun i => (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i).hasLaw
  have hquad : (∫ z : Fin n → ℝ, ∑ i : Fin n, ∑ j : Fin n, z i * A i j * z j
      ∂(Programs.stdPi n)) = A.trace :=
    StepConstants.quad_mean hZ (fun i j => A i j)
  have hexpand (z : Fin n → ℝ) :
      (∑ i, z i * (A.mulVec z i)) = ∑ i, ∑ j, z i * A i j * z j := by
    simp only [Matrix.mulVec, dotProduct, Finset.mul_sum, mul_assoc]
  simp_rw [hexpand]
  rw [integral_div, hquad, normalizedTrace]

/-- Outside the unit interval, one power dominates all the monomials of a polynomial. -/
private theorem abs_eval_le_power (p : Polynomial ℝ) {y : ℝ} (hy : 1 ≤ |y|)
    {k : ℕ} (hk : p.natDegree ≤ k) :
    |p.eval y| ≤ (∑ j ∈ Finset.range (p.natDegree + 1), |p.coeff j|) * |y| ^ k := by
  rw [Polynomial.eval_eq_sum_range, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
  intro j hj
  rw [abs_mul, abs_pow]
  exact mul_le_mul_of_nonneg_left
    (pow_le_pow_right₀ hy ((Nat.le_of_lt_succ (Finset.mem_range.mp hj)).trans hk))
    (abs_nonneg _)

/-- An even-power correction gives a global majorant with arbitrarily small excess on the target. -/
private theorem exists_polynomial_majorant {f : ℝ → ℝ} (hf : Continuous f)
    (hc : HasCompactSupport f) {R ε : ℝ} (hR : 0 ≤ R) (hε : 0 < ε) :
    ∃ q : Polynomial ℝ, (∀ x, f x ≤ q.eval x) ∧ ∀ x, |x| ≤ R → q.eval x ≤ f x + ε := by
  have hcompact : IsCompact (tsupport f) := hc
  obtain ⟨T, hRT, hsupp⟩ := hcompact.isBounded.subset_closedBall_lt R (0 : ℝ)
  have hT := hR.trans_lt hRT
  have hδ : 0 < ε / 3 := by linarith
  obtain ⟨p, hp⟩ := exists_polynomial_near_of_continuousOn (-1) 1 (fun y => f (y * T))
    (hf.comp (continuous_id.mul continuous_const)).continuousOn (ε / 3) hδ
  have hratio (x : ℝ) : |x / T| = |x| / T := by rw [abs_div, abs_of_pos hT]
  have hnear (x : ℝ) (hx : |x| ≤ T) : |p.eval (x / T) - f x| < ε / 3 := by
    have hy : |x / T| ≤ 1 := by simpa only [hratio, div_le_one hT] using hx
    simpa only [div_mul_cancel₀ _ hT.ne'] using hp (x / T) (abs_le.mp hy)
  let B := ∑ j ∈ Finset.range (p.natDegree + 1), |p.coeff j|
  have hB : 0 ≤ B := Finset.sum_nonneg fun j _ => abs_nonneg (p.coeff j)
  have hlim : Tendsto (fun k : ℕ => B * (R / T) ^ k) atTop (𝓝 0) := by
    simpa only [mul_zero] using
      (tendsto_pow_atTop_nhds_zero_of_lt_one (div_nonneg hR hT.le)
        ((div_lt_one hT).2 hRT)).const_mul B
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hlim.eventually_lt_const hδ)
  let k := max N p.natDegree
  have hk : k ≤ 2 * k := by omega
  have hdegree : p.natDegree ≤ 2 * k := (le_max_right N p.natDegree).trans hk
  have hsmall := hN (2 * k) ((le_max_left N p.natDegree).trans hk)
  let u : Polynomial ℝ := Polynomial.X * Polynomial.C T⁻¹
  let q := p.comp u + Polynomial.C (ε / 3) + Polynomial.C B * u ^ (2 * k)
  have hq (x : ℝ) : q.eval x = p.eval (x / T) + ε / 3 + B * |x / T| ^ (2 * k) := by
    simp only [q, u, Polynomial.eval_add, Polynomial.eval_comp, Polynomial.eval_mul,
      Polynomial.eval_C, Polynomial.eval_X, Polynomial.eval_pow, div_eq_mul_inv, pow_mul, sq_abs]
  refine ⟨q, ?_, ?_⟩
  · intro x
    rw [hq]
    by_cases hx : |x| ≤ T
    · have htail := mul_nonneg hB (pow_nonneg (abs_nonneg (x / T)) (2 * k))
      linarith only [(abs_lt.mp (hnear x hx)).1, htail]
    · have hz : f x = 0 := by
        by_contra hfx
        apply hx
        simpa [Metric.mem_closedBall, Real.dist_eq] using hsupp (subset_tsupport f hfx)
      have hy : 1 ≤ |x / T| := by
        rw [hratio, one_le_div hT]
        exact le_of_not_ge hx
      have htail : |p.eval (x / T)| ≤ B * |x / T| ^ (2 * k) := abs_eval_le_power p hy hdegree
      rw [hz]
      linarith only [(abs_le.mp htail).1, hδ]
  · intro x hx
    have hy : |x / T| ≤ R / T := by
      rw [hratio]
      exact div_le_div_of_nonneg_right hx hT.le
    have htail := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) hy (2 * k)) hB
    rw [hq]
    linarith only [(abs_lt.mp (hnear x (hx.trans hRT.le))).2, htail, hsmall]

/-- Integrating a polynomial reads only finitely many moments. -/
private theorem polynomial_integral {ξ : Measure ℝ}
    (hi : ∀ k : ℕ, Integrable (fun x : ℝ => x ^ k) ξ) (p : Polynomial ℝ) :
    Integrable (fun x => p.eval x) ξ ∧
    (∫ x, p.eval x ∂ξ) = ∑ j ∈ Finset.range (p.natDegree + 1), p.coeff j * moment ξ j := by
  have hterm (j : ℕ) : Integrable (fun x : ℝ => p.coeff j * x ^ j) ξ :=
    (hi j).const_mul _
  simp_rw [Polynomial.eval_eq_sum_range]
  refine ⟨integrable_finsetSum _ (fun j _ => hterm j), ?_⟩
  rw [integral_finsetSum _ (fun j _ => hterm j)]
  exact Finset.sum_congr rfl fun j _ => integral_const_mul _ _

/-- Compact target support suffices for TP3's moment method [R:25–37]. -/
theorem compact_moment_method {ν : Measure ℝ} (hν : CompactLaw ν)
    (μ : ℕ → Measure ℝ) (hp : ∀ n, IsProbabilityMeasure (μ n))
    (hi : ∀ n k : ℕ, Integrable (fun x : ℝ => x ^ k) (μ n))
    (hm : ∀ k, Tendsto (fun n => moment (μ n) k) atTop (𝓝 (moment ν k)))
    (f : ℝ → ℝ) (hf : Continuous f) (hc : HasCompactSupport f) :
    Tendsto (fun n => ∫ x, f x ∂(μ n)) atTop (𝓝 (∫ x, f x ∂ν)) := by
  obtain ⟨hprob, R, hR⟩ := hν
  letI : IsProbabilityMeasure ν := hprob
  let S := max 0 R
  have hS : ∀ᵐ x ∂ν, |x| ≤ S := hR.mono fun _ hx => hx.trans (le_max_right 0 R)
  have hiν (k : ℕ) : Integrable (fun x : ℝ => x ^ k) ν := by
    apply (integrable_const (S ^ k)).mono' (continuous_id.pow k).aestronglyMeasurable
    filter_upwards [hS] with x hx
    simpa only [Real.norm_eq_abs, abs_pow, Pi.pow_apply, id] using pow_le_pow_left₀ (abs_nonneg x) hx k
  have hpoly (p : Polynomial ℝ) :
      Tendsto (fun n => ∫ x, p.eval x ∂(μ n)) atTop (𝓝 (∫ x, p.eval x ∂ν)) := by
    have he (n : ℕ) := (polynomial_integral (hi n) p).2
    simp only [he, (polynomial_integral hiν p).2]
    exact tendsto_finsetSum _ fun j _ => (hm j).const_mul (p.coeff j)
  have upper (g : ℝ → ℝ) (hg : Continuous g) (hs : HasCompactSupport g)
      (b : ℝ) (hb : (∫ x, g x ∂ν) < b) : ∀ᶠ n in atTop, (∫ x, g x ∂(μ n)) < b := by
    let δ := (b - ∫ x, g x ∂ν) / 2
    have hδ : 0 < δ := half_pos (sub_pos.mpr hb)
    obtain ⟨p, hglobal, hclose⟩ := exists_polynomial_majorant hg hs (le_max_left 0 R) hδ
    have hgi : Integrable g ν := hg.integrable_of_hasCompactSupport hs
    have hb' : (∫ x, p.eval x ∂ν) < b := calc
      _ ≤ ∫ x, g x + δ ∂ν := integral_mono_ae (polynomial_integral hiν p).1
        (hgi.add (integrable_const δ)) (hS.mono fun x hx => hclose x hx)
      _ = (∫ x, g x ∂ν) + δ := by simp [integral_add hgi (integrable_const δ)]
      _ < b := by
        dsimp only [δ]
        linarith only [hb]
    filter_upwards [(hpoly p).eventually_lt_const hb'] with n hn
    letI : IsProbabilityMeasure (μ n) := hp n
    exact (integral_mono (hg.integrable_of_hasCompactSupport hs)
      (polynomial_integral (hi n) p).1 hglobal).trans_lt hn
  apply tendsto_order.2
  refine ⟨?_, upper f hf hc⟩
  intro a ha
  have hneg : (∫ x, -f x ∂ν) < -a := by simpa only [integral_neg] using neg_lt_neg ha
  filter_upwards [upper (fun x => -f x) hf.neg hc.neg (-a) hneg] with n hn
  simpa only [integral_neg, neg_lt_neg_iff] using hn

/-- A countable intersection of power-trace events gives the weak ESD limit [R:25–32]. -/
theorem weakAS_of_trace_moments {P : Measure Ω} {ν : Measure ℝ} {d : ℕ → ℕ}
    (hd : ∀ n, 0 < d n) (A : (n : ℕ) → Ω → Square (d n))
    (hA : ∀ n ω, (A n ω).IsHermitian) (hν : CompactLaw ν)
    (hm : ∀ k, ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) (moment ν k)) :
    WeakAS P (fun n ω => esd (hA n ω)) ν := by
  have hall : ∀ᵐ ω ∂P, ∀ k, Tendsto (fun n => normalizedTrace (A n ω ^ k)) atTop
      (𝓝 (moment ν k)) := ae_all_iff.2 hm
  have hd₀ (n : ℕ) : (d n : ENNReal) ≠ 0 := by exact_mod_cast (hd n).ne'
  filter_upwards [hall] with ω hω
  intro f hf hc
  refine compact_moment_method hν (fun n => esd (hA n ω)) ?_ ?_ ?_ f hf hc
  · intro n
    refine ⟨?_⟩
    simpa [esd, Measure.smul_apply, Measure.finsetSum_apply, smul_eq_mul] using
      ENNReal.inv_mul_cancel (hd₀ n) (ENNReal.natCast_ne_top (d n))
  · intro n k
    unfold esd
    refine Integrable.smul_measure ?_ (ENNReal.inv_ne_top.mpr (hd₀ n))
    exact integrable_finsetSum_measure.2 fun i _ => integrable_dirac enorm_lt_top
  · intro k
    simpa only [moment_esd] using hω k

end TensorEngine.TPCor.RMT
