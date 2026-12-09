/- Gaussian lemmas for the Limits area: polynomially bounded functions are integrable (and square
   integrable) under every centred Gaussian, their Gaussian average is continuous in the variance, and a
   matrix with iid standard Gaussian entries maps a fixed vector to iid Gaussians (the executed
   `Ops.linear`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Proofs.Limits.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Limits

instance (m d : ℕ) : IsProbabilityMeasure (weightLaw m d) := by
  unfold weightLaw
  infer_instance

/-- A growth bound |f x| ≤ C (1 + |x|^p) forces C ≥ 0. -/
lemma growth_const_nonneg {f : ℝ → ℝ} {C : ℝ} {p : ℕ} (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) :
    0 ≤ C := by
  have h := (abs_nonneg _).trans (hf 0)
  have hpos : 0 < 1 + |(0 : ℝ)| ^ p := by positivity
  exact nonneg_of_mul_nonneg_left h hpos

/-- The square of a polynomially bounded function is polynomially bounded. -/
lemma growth_sq {f : ℝ → ℝ} {C : ℝ} {p : ℕ} (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) :
    ∀ x, |f x ^ 2| ≤ (2 * C ^ 2) * (1 + |x| ^ (2 * p)) := by
  intro x
  have hC := growth_const_nonneg hf
  have h1 : |f x ^ 2| = |f x| ^ 2 := by rw [abs_pow]
  have h2 : |f x| ^ 2 ≤ (C * (1 + |x| ^ p)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hf x) 2
  have h3 : (1 + |x| ^ p) ^ 2 ≤ 2 * (1 + |x| ^ (2 * p)) := by
    have : |x| ^ (2 * p) = (|x| ^ p) ^ 2 := by rw [pow_mul, ← pow_mul, mul_comm, pow_mul]
    rw [this]
    nlinarith [sq_nonneg (|x| ^ p - 1)]
  rw [h1]
  calc |f x| ^ 2 ≤ (C * (1 + |x| ^ p)) ^ 2 := h2
    _ = C ^ 2 * (1 + |x| ^ p) ^ 2 := by ring
    _ ≤ C ^ 2 * (2 * (1 + |x| ^ (2 * p))) := mul_le_mul_of_nonneg_left h3 (sq_nonneg _)
    _ = (2 * C ^ 2) * (1 + |x| ^ (2 * p)) := by ring

/-- |x|^p is integrable under a centred Gaussian (all moments are finite). -/
lemma integrable_abs_pow_gaussian (p : ℕ) (v : NNReal) :
    Integrable (fun x : ℝ => |x| ^ p) (gaussianReal 0 v) := by
  have h := (memLp_id_gaussianReal' (μ := 0) (v := v) (p : ENNReal) (ENNReal.natCast_ne_top p)).integrable_norm_pow'
  simpa [Real.norm_eq_abs] using h

/-- A polynomially bounded measurable function is integrable under a centred Gaussian. -/
lemma integrable_of_growth {f : ℝ → ℝ} (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) (v : NNReal) : Integrable f (gaussianReal 0 v) := by
  refine Integrable.mono' (g := fun x => C * (1 + |x| ^ p)) ?_ hm.aestronglyMeasurable ?_
  · exact ((integrable_const 1).add (integrable_abs_pow_gaussian p v)).const_mul C
  · exact Eventually.of_forall fun x => by simpa [Real.norm_eq_abs] using hf x

/-- A polynomially bounded measurable function is square integrable under a centred Gaussian. -/
lemma memLp_two_of_growth {f : ℝ → ℝ} (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) (v : NNReal) : MemLp f 2 (gaussianReal 0 v) := by
  rw [memLp_two_iff_integrable_sq hm.aestronglyMeasurable]
  exact integrable_of_growth (hm.pow_const 2) (growth_sq hf) v

/-- N(0, v) is the image of N(0, 1) under z ↦ √v z. -/
lemma gaussianReal_eq_map_sqrt (v : NNReal) :
    gaussianReal 0 v = (gaussianReal 0 1).map (fun z => (NNReal.sqrt v : ℝ) * z) := by
  rw [gaussianReal_map_const_mul]
  congr 1
  · simp
  · ext
    simp

/-- E f(Z), Z ~ N(0, v), as an integral against N(0, 1). -/
lemma gaussAvg_eq_std (f : ℝ → ℝ) (hm : Measurable f) (v : NNReal) :
    gaussAvg f v = ∫ z, f ((NNReal.sqrt v : ℝ) * z) ∂(gaussianReal 0 1) := by
  rw [gaussAvg, gaussianReal_eq_map_sqrt v, integral_map (by fun_prop) hm.aestronglyMeasurable]

/-- The Gaussian average of a continuous, polynomially bounded function is continuous in the variance
    (dominated convergence). -/
lemma continuous_gaussAvg {f : ℝ → ℝ} (hc : Continuous f) {C : ℝ} {p : ℕ}
    (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) : Continuous (gaussAvg f) := by
  have hC := growth_const_nonneg hf
  have heq : gaussAvg f = fun v => ∫ z, f ((NNReal.sqrt v : ℝ) * z) ∂(gaussianReal 0 1) :=
    funext (gaussAvg_eq_std f hc.measurable)
  rw [heq, continuous_iff_continuousAt]
  intro v0
  set R : ℝ := Real.sqrt ((v0 : ℝ) + 1)
  refine continuousAt_of_dominated (bound := fun z => C * (1 + R ^ p * |z| ^ p)) ?_ ?_ ?_ ?_
  · exact Eventually.of_forall fun v => (hc.measurable.comp (measurable_const_mul _)).aestronglyMeasurable
  · have hnhds : {v : NNReal | (v : ℝ) < v0 + 1} ∈ 𝓝 v0 := by
      have : Continuous fun v : NNReal => (v : ℝ) := NNReal.continuous_coe
      exact this.isOpen_preimage _ isOpen_Iio |>.mem_nhds (by simp)
    filter_upwards [hnhds] with v hv
    refine Eventually.of_forall fun z => ?_
    rw [Real.norm_eq_abs]
    refine (hf _).trans (mul_le_mul_of_nonneg_left ?_ hC)
    have hs : (NNReal.sqrt v : ℝ) ≤ R := by
      rw [Real.coe_sqrt]
      exact Real.sqrt_le_sqrt hv.le
    have : |(NNReal.sqrt v : ℝ) * z| ^ p ≤ R ^ p * |z| ^ p := by
      rw [abs_mul, mul_pow]
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      exact pow_le_pow_left₀ (abs_nonneg _) (by rwa [abs_of_nonneg (NNReal.coe_nonneg _)]) p
    linarith
  · exact ((integrable_const 1).add ((integrable_abs_pow_gaussian p 1).const_mul (R ^ p))).const_mul C
  · refine Eventually.of_forall fun z => ?_
    have : Continuous fun v : NNReal => f ((NNReal.sqrt v : ℝ) * z) := by fun_prop
    exact this.continuousAt

/-- For a fixed vector a, the functional w ↦ (Σ_j w_j a_j) k of iid N(0, 1) entries has law
    N(0, k² Σ_j a_j²) (characteristic functions). -/
lemma map_row_gaussian {d : ℕ} (k : ℝ) (a : Fin d → ℝ) :
    (Measure.pi fun _ : Fin d => gaussianReal 0 1).map (fun w => (∑ j, w j * a j) * k)
      = gaussianReal 0 (k ^ 2 * ∑ j, a j ^ 2).toNNReal := by
  have hmeas : Measurable (fun w : Fin d → ℝ => (∑ j, w j * a j) * k) := by fun_prop
  apply Measure.ext_of_charFun
  funext t
  rw [charFun_apply_real, integral_map hmeas.aemeasurable (by fun_prop), charFun_gaussianReal]
  have hprod : ∀ w : Fin d → ℝ, Complex.exp (↑t * ↑((∑ j, w j * a j) * k) * Complex.I)
      = ∏ j, Complex.exp (↑(t * k * a j) * ↑(w j) * Complex.I) := by
    intro w
    rw [← Complex.exp_sum]
    congr 1
    push_cast
    rw [Finset.sum_mul, Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  simp_rw [hprod]
  rw [integral_fintype_prod_eq_prod (𝕜 := ℂ) (fun j (x : ℝ) => Complex.exp (↑(t * k * a j) * ↑x * Complex.I))]
  simp_rw [← charFun_apply_real, charFun_gaussianReal, ← Complex.exp_sum]
  congr 1
  have hV : (((k ^ 2 * ∑ j, a j ^ 2).toNNReal : ℝ) : ℂ) = ((k ^ 2 * ∑ j, a j ^ 2 : ℝ) : ℂ) := by
    rw [Real.coe_toNNReal _ (by positivity)]
  rw [hV]
  push_cast
  rw [Finset.mul_sum, Finset.sum_mul, Finset.sum_div, mul_zero, zero_mul, zero_sub, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The executed linear op on a fixed vector a, with iid N(0, 1) weights: the outputs are iid
    N(0, k² Σ_j a_j²). -/
lemma map_linear_gaussian {m d : ℕ} (k : ℝ) (a : Fin d → ℝ) :
    (weightLaw m d).map (fun W => Ops.linear k W a)
      = Measure.pi fun _ : Fin m => gaussianReal 0 (k ^ 2 * ∑ j, a j ^ 2).toNNReal := by
  have hfun : (fun W : Fin m → Fin d → ℝ => Ops.linear k W a)
      = fun W i => (fun w : Fin d → ℝ => (∑ j, w j * a j) * k) (W i) := by
    funext W i
    simp [Ops.linear_apply]
  have hmeas : Measurable (fun w : Fin d → ℝ => (∑ j, w j * a j) * k) := by fun_prop
  have h := Measure.pi_map_pi (μ := fun _ : Fin m => Measure.pi fun _ : Fin d => gaussianReal 0 1)
    (f := fun _ w => (∑ j, w j * a j) * k) (fun _ => hmeas.aemeasurable)
  rw [hfun, weightLaw]
  refine h.trans ?_
  simp_rw [map_row_gaussian]

/-- The average of m iid samples (product measure): (1/m) Σ_i ψ(y_i) is square integrable, has mean
    E_ν ψ and variance Var_ν(ψ)/m. -/
lemma pi_avg (ν : Measure ℝ) [IsProbabilityMeasure ν] {ψ : ℝ → ℝ} (hψ : MemLp ψ 2 ν) {m : ℕ}
    (hm : 0 < m) :
    MemLp (fun y : Fin m → ℝ => (∑ i, ψ (y i)) / m) 2 (Measure.pi fun _ : Fin m => ν) ∧
    (Measure.pi fun _ : Fin m => ν)[fun y : Fin m → ℝ => (∑ i, ψ (y i)) / m] = ∫ x, ψ x ∂ν ∧
    Var[fun y : Fin m → ℝ => (∑ i, ψ (y i)) / m; Measure.pi fun _ : Fin m => ν] = Var[ψ; ν] / m := by
  set P := Measure.pi fun _ : Fin m => ν
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  set g : Fin m → ℝ → ℝ := fun _ x => (m : ℝ)⁻¹ * ψ x with hg
  set X : (Fin m → ℝ) → ℝ := ∑ i, fun y => g i (y i) with hXdef
  have hX : (fun y : Fin m → ℝ => (∑ i, ψ (y i)) / m) = X := by
    funext y
    simp [X, g, Finset.sum_apply, Finset.mul_sum, div_eq_inv_mul]
  rw [hX]
  have hmem : ∀ i, MemLp (g i) 2 ν := fun i => hψ.const_mul _
  have hcomp : ∀ i, MemLp (fun y : Fin m → ℝ => g i (y i)) 2 P :=
    fun i => (hmem i).comp_measurePreserving (measurePreserving_eval _ i)
  refine ⟨?_, ?_, ?_⟩
  · rw [hXdef]
    exact memLp_finsetSum' _ fun i _ => hcomp i
  · have hint : ∀ i, ∫ y, g i (y i) ∂P = (m : ℝ)⁻¹ * ∫ x, ψ x ∂ν := by
      intro i
      have h := integral_map (μ := P) (φ := fun y : Fin m → ℝ => y i) (f := g i)
        (measurable_pi_apply i).aemeasurable
        (by rw [(measurePreserving_eval _ i).map_eq]; exact (hmem i).aestronglyMeasurable)
      rw [(measurePreserving_eval _ i).map_eq] at h
      rw [← h, integral_const_mul]
    have hXa : ∀ y, X y = ∑ i, g i (y i) := fun y => by simp [X]
    show ∫ y, X y ∂P = _
    simp_rw [hXa]
    rw [integral_finsetSum _ fun i _ => (hcomp i).integrable one_le_two]
    simp only [hint, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  · rw [hXdef, variance_sum_pi hmem]
    simp only [g, variance_const_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp

/-- Weak law of large numbers for iid samples, with Chebyshev's rate: under the product of m copies of
    a probability measure ν, P(|(1/m) Σ_i ψ(y_i) − E_ν ψ| ≥ ε) ≤ Var_ν(ψ) / (m ε²). -/
lemma lln_pi (ν : Measure ℝ) [IsProbabilityMeasure ν] {ψ : ℝ → ℝ} (hψ : MemLp ψ 2 ν) {m : ℕ}
    (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|}
      ≤ ENNReal.ofReal (Var[ψ; ν] / (m * ε ^ 2)) := by
  obtain ⟨hL2, hmean, hvar⟩ := pi_avg ν hψ hm
  have hcheb := meas_ge_le_variance_div_sq hL2 hε
  rw [hmean, hvar] at hcheb
  refine hcheb.trans_eq ?_
  congr 1
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  field_simp

/-- E Z⁴ = 3 v² for Z ~ N(0, v): the fourth derivative of the mgf exp(v t²/2) at 0. -/
lemma integral_pow_four_gaussianReal (v : NNReal) :
    ∫ x, x ^ 4 ∂(gaussianReal 0 v) = 3 * (v : ℝ) ^ 2 := by
  have hm : ∫ x, x ^ 4 ∂(gaussianReal 0 v) = iteratedDeriv 4 (mgf (fun x => x) (gaussianReal 0 v)) 0 := by
    rw [iteratedDeriv_mgf_zero] <;> simp
  rw [hm, mgf_fun_id_gaussianReal]
  simp only [zero_mul, zero_add]
  set w : ℝ := (v : ℝ)
  set E : ℝ → ℝ := fun t => Real.exp (w * t ^ 2 / 2) with hEdef
  have hE : ∀ t, HasDerivAt E (w * t * E t) t := by
    intro t
    have h : HasDerivAt (fun t => w * t ^ 2 / 2) (w * t) t := by
      have := ((hasDerivAt_pow 2 t).const_mul w).div_const 2
      convert this using 1
      ring
    convert h.exp using 1
    ring
  have d1 : deriv E = fun t => w * t * E t := funext fun t => (hE t).deriv
  have h2 : ∀ t, HasDerivAt (fun t => w * t * E t) ((w + w ^ 2 * t ^ 2) * E t) t := by
    intro t
    have := ((hasDerivAt_id' t).const_mul w).fun_mul (hE t)
    convert this using 1
    ring
  have d2 : deriv (fun t => w * t * E t) = fun t => (w + w ^ 2 * t ^ 2) * E t :=
    funext fun t => (h2 t).deriv
  have h3 : ∀ t, HasDerivAt (fun t => (w + w ^ 2 * t ^ 2) * E t)
      ((3 * w ^ 2 * t + w ^ 3 * t ^ 3) * E t) t := by
    intro t
    have hp : HasDerivAt (fun t => w + w ^ 2 * t ^ 2) (w ^ 2 * (2 * t)) t := by
      have := ((hasDerivAt_pow 2 t).const_mul (w ^ 2)).const_add w
      convert this using 1
      ring
    convert hp.fun_mul (hE t) using 1
    ring
  have d3 : deriv (fun t => (w + w ^ 2 * t ^ 2) * E t)
      = fun t => (3 * w ^ 2 * t + w ^ 3 * t ^ 3) * E t := funext fun t => (h3 t).deriv
  have h4 : HasDerivAt (fun t => (3 * w ^ 2 * t + w ^ 3 * t ^ 3) * E t) (3 * w ^ 2) 0 := by
    have hp : HasDerivAt (fun t => 3 * w ^ 2 * t + w ^ 3 * t ^ 3) (3 * w ^ 2 * 1 + w ^ 3 * (3 * 0 ^ 2)) 0 :=
      ((hasDerivAt_id' 0).const_mul (3 * w ^ 2)).add ((hasDerivAt_pow 3 0).const_mul (w ^ 3))
    convert hp.fun_mul (hE 0) using 1
    simp [E]
  rw [iteratedDeriv_succ', iteratedDeriv_succ', iteratedDeriv_succ', iteratedDeriv_one, d1, d2, d3]
  exact h4.deriv

/-- Z² is square integrable for Z ~ N(0, v). -/
lemma memLp_sq_gaussianReal (v : NNReal) : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 v) :=
  memLp_two_of_growth (f := fun x : ℝ => x ^ 2) (by fun_prop) (C := 1) (p := 2)
    (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) v

/-- Var(Z²) = 2 v² for Z ~ N(0, v). -/
lemma variance_sq_gaussianReal (v : NNReal) :
    Var[fun x => x ^ 2; gaussianReal 0 v] = 2 * (v : ℝ) ^ 2 := by
  rw [variance_eq_sub (memLp_sq_gaussianReal v)]
  have h4 : ∫ x, ((fun x : ℝ => x ^ 2) ^ 2) x ∂(gaussianReal 0 v) = 3 * (v : ℝ) ^ 2 := by
    rw [← integral_pow_four_gaussianReal]
    congr 1
    funext x
    simp only [Pi.pow_apply]
    ring
  have h2 : ∫ x, x ^ 2 ∂(gaussianReal 0 v) = v := by
    have h := variance_eq_sub (memLp_id_gaussianReal' (μ := 0) (v := v) 2 (by simp))
    simp only [variance_id_gaussianReal, id, integral_id_gaussianReal] at h
    have : (∫ z, (id ^ 2 : ℝ → ℝ) z ∂gaussianReal 0 v) = ∫ z, z ^ 2 ∂gaussianReal 0 v := rfl
    linarith [this]
  rw [h4, h2]
  ring

end TensorEngine.Limits
