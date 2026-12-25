import TensorEngine.Proofs.Core.HermiteDensity
import TensorEngine.Proofs.Programs.Measurable.Moments

/-! Hermite coefficients of derivatives: for `f` with polynomially bounded `f, f'`, `c_k(f') = c_{k+1}(f)` (Gaussian
integration by parts), so `c_k(g^(j)) = c_{k+j}(g)` and Parseval for `g^(j)` gives
`Σ_k c_k² k.descFactorial j / k! = ∫ (g^(j))² dγ` (`hasSum_descFactorial`). -/

open MeasureTheory ProbabilityTheory Finset Polynomial
open scoped ContDiff

noncomputable section

namespace TensorEngine.Core.HermiteGauss

/-- A function of one variable, polynomially bounded as `Programs.Measurable.PolyBounded` on `Fin 1 → ℝ`. -/
scoped[TensorEngine.Core.HermiteGauss] notation "PB[" f "]" =>
  TensorEngine.Programs.Measurable.PolyBounded fun u : Fin 1 → ℝ => f (u 0)

lemma polyBounded_iff {f : ℝ → ℝ} :
    PB[f] ↔ ∃ C : ℝ, 0 ≤ C ∧ ∃ q : ℕ, ∀ x, |f x| ≤ C * (1 + |x|) ^ q := by
  constructor
  · intro h
    obtain ⟨C, hC, q, hb⟩ := h.exists_nonneg
    refine ⟨C, hC, q, fun x => ?_⟩
    simpa [Pi.norm_def] using hb fun _ => x
  · rintro ⟨C, hC, q, hb⟩
    exact ⟨C, q, fun u => by simpa [Pi.norm_def] using hb (u 0)⟩

lemma polyBounded_poly (p : ℝ[X]) : PB[fun x => p.eval x] :=
  polyBounded_iff.2 ⟨size p, Finset.sum_nonneg fun _ _ => abs_nonneg _, p.natDegree, growth le_rfl le_rfl⟩

/-- Two polynomially bounded functions share one bound. -/
lemma polyBounded_common {f h : ℝ → ℝ} (hf : PB[f]) (hh : PB[h]) :
    ∃ (C : ℝ) (q : ℕ), (∀ x, |f x| ≤ C * (1 + |x|) ^ q) ∧ ∀ x, |h x| ≤ C * (1 + |x|) ^ q := by
  obtain ⟨C, hC, q, hb⟩ := polyBounded_iff.1 hf
  obtain ⟨D, hD, r, hd⟩ := polyBounded_iff.1 hh
  have lift {A : ℝ} (hA : 0 ≤ A) (hAC : A ≤ C + D) {p : ℕ} (hp : p ≤ max q r) (x : ℝ) :
      A * (1 + |x|) ^ p ≤ (C + D) * (1 + |x|) ^ max q r :=
    mul_le_mul hAC (pow_le_pow_right₀ (by linarith [abs_nonneg x]) hp) (by positivity) (by linarith)
  exact ⟨C + D, max q r, fun x => (hb x).trans (lift hC (by linarith) (le_max_left q r) x),
    fun x => (hd x).trans (lift hD (by linarith) (le_max_right q r) x)⟩

lemma polyBounded_memLp {h : ℝ → ℝ} (hc : Continuous h) (hb : PB[h]) : MemLp h 2 γ := by
  obtain ⟨C, hC, q, hb⟩ := polyBounded_iff.1 hb
  refine (memLp_two_iff_integrable_sq hc.aestronglyMeasurable).2 ?_
  refine ((Limits.integrable_one_add_abs_pow (2 * q) 1).const_mul (C ^ 2)).mono' (hc.pow 2).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_pow]
  calc |h x| ^ 2 ≤ (C * (1 + |x|) ^ q) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hb x) 2
    _ = _ := by ring

/-- Stein's identity against a polynomial: `E[Z f(Z) p(Z)] = E[f'(Z) p(Z) + f(Z) p'(Z)]`. -/
lemma stein_mul_poly {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (hb : PB[f]) (hb' : PB[f'])
    (p : ℝ[X]) : ∫ x, x * (f x * p.eval x) ∂γ = ∫ x, (f' x * p.eval x + f x * (derivative p).eval x) ∂γ := by
  have hF : ∀ x, HasDerivAt (fun x => f x * p.eval x) (f' x * p.eval x + f x * (derivative p).eval x) x :=
    fun x => (hf x).mul (p.hasDerivAt x)
  have hs := polyBounded_common (f := fun x => f x * p.eval x)
    (h := fun x => f' x * p.eval x + f x * (derivative p).eval x) (hb.mul (polyBounded_poly p))
    ((hb'.mul (polyBounded_poly p)).add (hb.mul (polyBounded_poly (derivative p))))
  obtain ⟨C, q, h1, h2⟩ := hs
  simpa using Programs.stein_gaussianReal 1 hF h1 h2

lemma hasDerivAt_continuous {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) : Continuous f :=
  continuous_iff_continuousAt.2 fun x => (hf x).continuousAt

lemma integrable_mul_poly {f : ℝ → ℝ} (hc : Continuous f) (hb : PB[f]) (p : ℝ[X]) :
    Integrable (fun x => f x * p.eval x) γ :=
  (polyBounded_memLp hc hb).integrable_mul (memLp_poly p)

/-- Hermite coefficients of a derivative shift the index: `c_k(f') = c_{k+1}(f)`. -/
theorem coef_deriv {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (hc' : Continuous f') (hb : PB[f])
    (hb' : PB[f']) (k : ℕ) : coef f' k = coef f (k + 1) := by
  have hc := hasDerivAt_continuous hf
  have h := stein_mul_poly hf hb hb' (hermiteR k)
  have i1 := integrable_mul_poly hc' hb' (hermiteR k)
  have i2 := integrable_mul_poly hc hb (derivative (hermiteR k))
  have i3 := integrable_mul_poly hc hb (X * hermiteR k)
  rw [integral_add i1 i2] at h
  unfold coef
  simp_rw [hermiteR_succ k, eval_sub, mul_sub]
  rw [integral_sub (by simpa using i3) i2]
  simp only [eval_mul, eval_X] at i3 ⊢
  have e : ∀ x, f x * (x * (hermiteR k).eval x) = x * (f x * (hermiteR k).eval x) := fun x => by ring
  simp_rw [e, h]
  ring

/-- The hypotheses on an activation `g`: `n` times continuously differentiable, derivatives up to order `n`
polynomially bounded. -/
structure SmoothPoly (n : ℕ) (g : ℝ → ℝ) : Prop where
  smooth : ContDiff ℝ n g
  growth : ∀ j ≤ n, PB[iteratedDeriv j g]

namespace SmoothPoly

variable {n : ℕ} {g : ℝ → ℝ} (hg : SmoothPoly n g)
include hg

lemma continuous {j : ℕ} (hj : j ≤ n) : Continuous (iteratedDeriv j g) :=
  hg.smooth.continuous_iteratedDeriv j (by exact_mod_cast hj)

lemma hasDerivAt {j : ℕ} (hj : j < n) (x : ℝ) :
    HasDerivAt (iteratedDeriv j g) (iteratedDeriv (j + 1) g x) x := by
  have := (hg.smooth.differentiable_iteratedDeriv j (by exact_mod_cast hj)) x
  rw [iteratedDeriv_succ]
  exact this.hasDerivAt

lemma memLp {j : ℕ} (hj : j ≤ n) : MemLp (iteratedDeriv j g) 2 γ :=
  polyBounded_memLp (hg.continuous hj) (hg.growth j hj)

/-- `c_k(g^(j)) = c_{k+j}(g)`. -/
theorem coef_iteratedDeriv {j : ℕ} (hj : j ≤ n) (k : ℕ) : coef (iteratedDeriv j g) k = coef g (k + j) := by
  induction j generalizing k with
  | zero => simp
  | succ j ih =>
    rw [coef_deriv (hg.hasDerivAt hj) (hg.continuous hj) (hg.growth j (by omega)) (hg.growth _ hj) k,
      ih (by omega), show k + 1 + j = k + (j + 1) by omega]

/-- Parseval for the `j`-th derivative, in the falling-factorial form `Fits` asks for:
`Σ_k (c_k² / k!) k.descFactorial j = ∫ (g^(j))² dγ`. -/
theorem hasSum_descFactorial {j : ℕ} (hj : j ≤ n) :
    HasSum (fun m => coef g m ^ 2 / m.factorial * (m.descFactorial j : ℝ)) (∫ x, iteratedDeriv j g x ^ 2 ∂γ) := by
  have P := hasSum_coef_sq (hg.memLp hj)
  simp_rw [coef_iteratedDeriv hg hj] at P
  refine (hasSum_nat_add_iff' j).1 ?_
  rw [sum_eq_zero (fun i hi => by simp [Nat.descFactorial_eq_zero_iff_lt.2 (mem_range.1 hi)]), sub_zero]
  convert P using 2 with k
  have h := Nat.factorial_mul_descFactorial (n := k + j) (k := j) (by omega)
  rw [Nat.add_sub_cancel] at h
  have h' : (k.factorial : ℝ) * ((k + j).descFactorial j : ℝ) = (k + j).factorial := by exact_mod_cast h
  have hk : (0 : ℝ) < k.factorial := by positivity
  have hkj : (0 : ℝ) < (k + j).factorial := by positivity
  rw [← h']
  field_simp

end SmoothPoly

end TensorEngine.Core.HermiteGauss
