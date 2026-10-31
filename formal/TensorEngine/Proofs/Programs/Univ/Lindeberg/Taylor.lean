/- Lindeberg replacement (task 41), step 1: second-order Taylor bound on ℝ with a polynomially growing third
   derivative, and the resulting growth bound |ψ u| ≤ A (1 + ‖u‖)^(p+3) of a C³ function on ℝ^B with
   ‖D³ψ‖ ≤ C (1 + ‖u‖)^p (the Taylor polynomial of degree 2 at 0 is an unconstrained constant). -/
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

open Set

noncomputable section

namespace TensorEngine.Programs.Univ

/-- Taylor of degree 2 at 0 of a C³ function whose third derivative grows like M (1 + |t|)^p. -/
theorem taylor_two_bound {f : ℝ → ℝ} (hf : ContDiff ℝ 3 f) {M : ℝ} {p : ℕ}
    (hM : ∀ t, |iteratedDeriv 3 f t| ≤ M * (1 + |t|) ^ p) (x : ℝ) :
    |f x - (f 0 + iteratedDeriv 1 f 0 * x + iteratedDeriv 2 f 0 / 2 * x ^ 2)|
      ≤ M * (1 + |x|) ^ p * |x| ^ 3 / 6 := by
  have hM0 : 0 ≤ M := by simpa using (abs_nonneg _).trans (hM 0)
  rcases eq_or_ne x 0 with rfl | hx
  · simp
  have hx' : (0 : ℝ) ≠ x := hx.symm
  obtain ⟨x', hx'mem, hrem⟩ := taylor_mean_remainder_lagrange_iteratedDeriv (n := 2) hx'
    (hf.contDiffOn.of_le (by norm_num))
  have hu : UniqueDiffOn ℝ (uIcc 0 x) := uniqueDiffOn_uIcc hx'
  have h0 : (0 : ℝ) ∈ uIcc 0 x := left_mem_uIcc
  have hk : ∀ k : ℕ, (k : WithTop ℕ∞) ≤ 3 → iteratedDerivWithin k f (uIcc 0 x) 0 = iteratedDeriv k f 0 :=
    fun k hk => iteratedDerivWithin_eq_iteratedDeriv hu (hf.contDiffAt.of_le (by exact_mod_cast hk)) h0
  rw [taylor_within_apply] at hrem
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add] at hrem
  rw [hk 0 (by norm_num), hk 1 (by norm_num), hk 2 (by norm_num)] at hrem
  have hrem' : f x - (f 0 + iteratedDeriv 1 f 0 * x + iteratedDeriv 2 f 0 / 2 * x ^ 2)
      = iteratedDeriv 3 f x' * x ^ 3 / 6 := by
    simp only [iteratedDeriv_zero, iteratedDeriv_one, Nat.factorial, smul_eq_mul] at hrem ⊢
    norm_num at hrem
    linarith
  have hx'abs : |x'| ≤ |x| := by
    obtain ⟨h1, h2⟩ := hx'mem
    rw [abs_le]
    constructor
    · exact (le_min (neg_nonpos.2 (abs_nonneg x)) (neg_abs_le x)).trans h1.le
    · exact h2.le.trans (max_le (abs_nonneg x) (le_abs_self x))
  rw [hrem', abs_div, abs_mul, abs_pow]
  have h3 : |iteratedDeriv 3 f x'| ≤ M * (1 + |x|) ^ p :=
    (hM x').trans (by gcongr)
  norm_num
  calc |iteratedDeriv 3 f x'| * |x| ^ 3 / 6 ≤ M * (1 + |x|) ^ p * |x| ^ 3 / 6 := by gcongr

section Ray

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {ψ : E → ℝ}

/-- The k-th derivative of ψ along the line t ↦ y + t a is the k-th Fréchet derivative applied to (a, …, a). -/
lemma iteratedDeriv_ray (hψ : ContDiff ℝ 3 ψ) {k : ℕ} (hk : k ≤ 3) (y a : E) (t : ℝ) :
    iteratedDeriv k (fun s : ℝ => ψ (y + s • a)) t = iteratedFDeriv ℝ k ψ (y + t • a) (fun _ => a) := by
  have hshift : ContDiff ℝ 3 (fun u => ψ (y + u)) := hψ.comp (contDiff_const.add contDiff_id)
  have hcomp : (fun s : ℝ => ψ (y + s • a)) = (fun u => ψ (y + u)) ∘ ContinuousLinearMap.toSpanSingleton ℝ a := by
    ext s
    simp
  rw [iteratedDeriv_eq_iteratedFDeriv, hcomp,
    (ContinuousLinearMap.toSpanSingleton ℝ a).iteratedFDeriv_comp_right hshift t (by exact_mod_cast hk),
    iteratedFDeriv_comp_add_left]
  simp

lemma abs_iteratedDeriv_ray_le (hψ : ContDiff ℝ 3 ψ) {k : ℕ} (hk : k ≤ 3) (y a : E) (t : ℝ) :
    |iteratedDeriv k (fun s : ℝ => ψ (y + s • a)) t| ≤ ‖iteratedFDeriv ℝ k ψ (y + t • a)‖ * ‖a‖ ^ k := by
  rw [iteratedDeriv_ray hψ hk, ← Real.norm_eq_abs]
  refine (ContinuousMultilinearMap.le_opNorm _ _).trans ?_
  simp

variable {C : ℝ} {p : ℕ}

lemma nonneg_of_deriv_bound (hC : ∀ u : E, ‖iteratedFDeriv ℝ 3 ψ u‖ ≤ C * (1 + ‖u‖) ^ p) : 0 ≤ C := by
  simpa using (norm_nonneg _).trans (hC 0)

/-- Along a line the third derivative of ψ grows like M (1 + |t|)^p with M = C ‖a‖³ (1 + ‖y‖ + ‖a‖)^p. -/
lemma ray_third_bound (hψ : ContDiff ℝ 3 ψ) (hC : ∀ u : E, ‖iteratedFDeriv ℝ 3 ψ u‖ ≤ C * (1 + ‖u‖) ^ p)
    (y a : E) (t : ℝ) :
    |iteratedDeriv 3 (fun s : ℝ => ψ (y + s • a)) t|
      ≤ C * ‖a‖ ^ 3 * (1 + ‖y‖ + ‖a‖) ^ p * (1 + |t|) ^ p := by
  have hC0 := nonneg_of_deriv_bound hC
  refine (abs_iteratedDeriv_ray_le hψ le_rfl y a t).trans ?_
  have hnorm : 1 + ‖y + t • a‖ ≤ (1 + ‖y‖ + ‖a‖) * (1 + |t|) := by
    have := norm_add_le y (t • a)
    rw [norm_smul, Real.norm_eq_abs] at this
    nlinarith [norm_nonneg y, norm_nonneg a, abs_nonneg t, mul_nonneg (norm_nonneg y) (abs_nonneg t),
      mul_nonneg (norm_nonneg a) (abs_nonneg t)]
  calc ‖iteratedFDeriv ℝ 3 ψ (y + t • a)‖ * ‖a‖ ^ 3
      ≤ C * (1 + ‖y + t • a‖) ^ p * ‖a‖ ^ 3 := by
        gcongr
        exact hC _
    _ ≤ C * ((1 + ‖y‖ + ‖a‖) * (1 + |t|)) ^ p * ‖a‖ ^ 3 := by gcongr
    _ = C * ‖a‖ ^ 3 * (1 + ‖y‖ + ‖a‖) ^ p * (1 + |t|) ^ p := by
      rw [mul_pow]
      ring

/-- A C³ function whose third derivative grows like (1 + ‖u‖)^p grows at most like (1 + ‖u‖)^(p+3). -/
lemma poly_growth (hψ : ContDiff ℝ 3 ψ) (hC : ∀ u : E, ‖iteratedFDeriv ℝ 3 ψ u‖ ≤ C * (1 + ‖u‖) ^ p) :
    ∃ A : ℝ, ∀ u, |ψ u| ≤ A * (1 + ‖u‖) ^ (p + 3) := by
  have hC0 := nonneg_of_deriv_bound hC
  refine ⟨|ψ 0| + ‖iteratedFDeriv ℝ 1 ψ 0‖ + ‖iteratedFDeriv ℝ 2 ψ 0‖ + C * 2 ^ p, fun u => ?_⟩
  set f : ℝ → ℝ := fun s => ψ ((0 : E) + s • u) with hf
  have hfC : ContDiff ℝ 3 f := hψ.comp (contDiff_const.add (contDiff_id.smul contDiff_const))
  have hT := taylor_two_bound hfC (ray_third_bound hψ hC 0 u) 1
  have hf0 : f 0 = ψ 0 := by simp [hf]
  have hf1 : f 1 = ψ u := by simp [hf]
  have h1 : |iteratedDeriv 1 f 0| ≤ ‖iteratedFDeriv ℝ 1 ψ 0‖ * ‖u‖ ^ 1 := by
    simpa [hf] using abs_iteratedDeriv_ray_le hψ (k := 1) (by norm_num) 0 u 0
  have h2 : |iteratedDeriv 2 f 0| ≤ ‖iteratedFDeriv ℝ 2 ψ 0‖ * ‖u‖ ^ 2 := by
    simpa [hf] using abs_iteratedDeriv_ray_le hψ (k := 2) (by norm_num) 0 u 0
  rw [hf0, hf1] at hT
  have hu : 0 ≤ ‖u‖ := norm_nonneg u
  have hb : 1 ≤ 1 + ‖u‖ := by linarith
  have hW : 1 ≤ (1 + ‖u‖) ^ (p + 3) := one_le_pow₀ hb
  have e1 : ‖u‖ ≤ (1 + ‖u‖) ^ (p + 3) := by
    calc ‖u‖ ≤ 1 + ‖u‖ := by linarith
      _ = (1 + ‖u‖) ^ 1 := (pow_one _).symm
      _ ≤ (1 + ‖u‖) ^ (p + 3) := pow_le_pow_right₀ hb (by omega)
  have e2 : ‖u‖ ^ 2 ≤ (1 + ‖u‖) ^ (p + 3) :=
    (pow_le_pow_left₀ hu (by linarith) 2).trans (pow_le_pow_right₀ hb (by omega))
  have e3 : ‖u‖ ^ 3 * (1 + ‖u‖) ^ p ≤ (1 + ‖u‖) ^ (p + 3) := by
    rw [pow_add (1 + ‖u‖) p 3, mul_comm]
    gcongr
    linarith
  have hT' : |ψ u - (ψ 0 + iteratedDeriv 1 f 0 + iteratedDeriv 2 f 0 / 2)|
      ≤ C * ‖u‖ ^ 3 * (1 + ‖u‖) ^ p * 2 ^ p / 6 := by
    simpa [one_add_one_eq_two] using hT
  have hR : C * ‖u‖ ^ 3 * (1 + ‖u‖) ^ p * 2 ^ p / 6 ≤ C * 2 ^ p * (1 + ‖u‖) ^ (p + 3) := by
    have hC2 : 0 ≤ C * 2 ^ p := by positivity
    have := mul_le_mul_of_nonneg_left e3 hC2
    nlinarith [this, hC2]
  have h1' := mul_le_mul_of_nonneg_left e1 (norm_nonneg (iteratedFDeriv ℝ 1 ψ 0))
  have h2' := mul_le_mul_of_nonneg_left e2 (norm_nonneg (iteratedFDeriv ℝ 2 ψ 0))
  have h0' := mul_le_mul_of_nonneg_left hW (abs_nonneg (ψ 0))
  have hP := (abs_sub_abs_le_abs_sub (ψ u) (ψ 0 + iteratedDeriv 1 f 0 + iteratedDeriv 2 f 0 / 2)).trans hT'
  have h3 := abs_add_three (ψ 0) (iteratedDeriv 1 f 0) (iteratedDeriv 2 f 0 / 2)
  rw [abs_div, abs_two] at h3
  simp only [pow_one] at h1
  have h2'' : 0 ≤ ‖iteratedFDeriv ℝ 2 ψ 0‖ * (1 + ‖u‖) ^ (p + 3) := by positivity
  nlinarith [hP, hR, h1, h2, h1', h2', h0', h3, h2'']

end Ray

end TensorEngine.Programs.Univ
