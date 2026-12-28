/- The smoothed prefix test F_* and the identity μ_k F_* = μ_(k+1) f (the limit-law recursion of `Limit.lean`).
   

   The regressors v(u) = (Y(u), U(u)) on the retained bases and the coefficients a = (c, d) live in Euclidean space
   over S_X ⊕ S_U, so m_*(u) = ⟪a_*, v(u)⟫ (`meanStar_eq_inner`) and F_*(u) = E f(u, m_*(u) + √q_* N) is the
   smoothing K_f(a_*, √q_*; u) of `Smoothing.lean` (`smoothStar`). For a Borel μ_(k+1)-integrable f,
   ∫ f dμ_(k+1) = ∫ F_* dμ_k (`integral_limLaw_succ`); for polynomially bounded φ and f, F_* is Borel and
   polynomially bounded (`measurable_smoothStar`, `polyBounded_smoothStar`). -/
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Measurable.Smoothing

open Finset MeasureTheory ProbabilityTheory
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (θ : ℕ → ℝ) {k : ℕ}
  (ν : Measure (Fin k → ℝ))

/-- The index type S_X ⊕ S_U of the retained bases. -/
abbrev RegIdx : Type := retained mat tr σ φ ν (cls mat tr k) ⊕ retained mat tr σ φ ν (oppClass mat tr k)

/-- The regressors v(u) = (Y(u), U(u)) on the retained bases. -/
def regVec (u : Fin k → ℝ) : EuclideanSpace ℝ (RegIdx mat tr σ φ ν) :=
  WithLp.toLp 2 (Sum.elim (fun j => eg u j) fun t => inp σ φ k t u)

/-- The coefficients (c, d) on the retained bases. -/
def regCoef (c d : ℕ → ℝ) : EuclideanSpace ℝ (RegIdx mat tr σ φ ν) :=
  WithLp.toLp 2 (Sum.elim (fun j => c j) fun t => d t)

/-- The smoothed test F_*(u) = E f(u, m_*(u) + √q_* N). -/
def smoothStar (f : (Fin (k + 1) → ℝ) → ℝ) : (Fin k → ℝ) → ℝ :=
  smoothK (fun u y => f (Fin.snoc (α := fun _ => ℝ) u y)) (regVec mat tr σ φ ν)
    (regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν)) √(qStar mat tr σ φ ν)

variable {mat tr σ φ θ ν}

lemma inner_regCoef_regVec (c d : ℕ → ℝ) (u : Fin k → ℝ) :
    ⟪regCoef mat tr σ φ ν c d, regVec mat tr σ φ ν u⟫ =
      ∑ j ∈ retained mat tr σ φ ν (cls mat tr k), c j * eg u j
        + ∑ t ∈ retained mat tr σ φ ν (oppClass mat tr k), d t * inp σ φ k t u := by
  simp only [regCoef, regVec, PiLp.inner_apply, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr,
    RCLike.inner_apply, conj_trivial]
  rw [← Finset.sum_coe_sort (retained mat tr σ φ ν (cls mat tr k)),
    ← Finset.sum_coe_sort (retained mat tr σ φ ν (oppClass mat tr k))]
  congr 1 <;> exact Finset.sum_congr rfl fun i _ => mul_comm _ _

lemma meanStar_eq_inner (u : Fin k → ℝ) :
    meanStar mat tr σ φ θ ν u =
      ⟪regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν), regVec mat tr σ φ ν u⟫ :=
  (inner_regCoef_regVec _ _ u).symm

lemma smoothStar_apply (f : (Fin (k + 1) → ℝ) → ℝ) (u : Fin k → ℝ) :
    smoothStar mat tr σ φ θ ν f u = ∫ z, f (stepRow mat tr σ φ θ ν (u, z)) ∂gaussianReal 0 1 := by
  simp only [smoothStar, smoothK, stepRow, meanStar_eq_inner]

variable (hφm : ∀ a, Measurable (φ a))
include hφm

lemma measurable_regVec : Measurable (regVec mat tr σ φ ν) :=
  (WithLp.measurable_toLp 2 _).comp (measurable_pi_iff.2 fun i => by
    cases i with
    | inl j => exact measurable_eg k j
    | inr t => exact measurable_inp hφm k t)

/-- **The limit-law recursion**: μ_(k+1) f = μ_k F_*. -/
theorem integral_limLaw_succ {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f)
    (hint : Integrable f (limLaw mat tr σ φ θ (k + 1))) :
    ∫ y, f y ∂(limLaw mat tr σ φ θ (k + 1)) =
      ∫ u, smoothStar mat tr σ φ θ (limLaw mat tr σ φ θ k) f u ∂(limLaw mat tr σ φ θ k) := by
  have := isProbabilityMeasure_limLaw (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφm k
  have hst := measurable_stepRow (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφm (limLaw mat tr σ φ θ k)
  rw [limLaw] at hint ⊢
  rw [integral_map hst.aemeasurable hf.aestronglyMeasurable,
    integral_prod (f := fun x => f (stepRow mat tr σ φ θ (limLaw mat tr σ φ θ k) x))
      ((integrable_map_measure hf.aestronglyMeasurable hst.aemeasurable).1 hint)]
  simp only [smoothStar_apply]

lemma measurable_smoothStar {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f) :
    Measurable (smoothStar mat tr σ φ θ ν f) :=
  measurable_smoothK (f := fun u y => f (Fin.snoc (α := fun _ => ℝ) u y)) (hf.comp (measurable_snoc k))
    (measurable_regVec hφm) _ _

omit hφm in
lemma abs_comp_snoc_le {f : (Fin (k + 1) → ℝ) → ℝ} {A : ℝ} {p : ℕ} (hA : 0 ≤ A)
    (hp : ∀ w, |f w| ≤ A * (1 + ‖w‖) ^ p) (u : Fin k → ℝ) (y : ℝ) :
    |f (Fin.snoc (α := fun _ => ℝ) u y)| ≤ A * (1 + ‖u‖ + |y|) ^ p :=
  (hp _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [Limits.norm_snoc_le u y]) p) hA)

omit hφm in
/-- ‖x‖ ≤ Σ_i |x_i| on Euclidean space. -/
lemma norm_le_sum_abs {ι : Type*} [Fintype ι] (x : EuclideanSpace ℝ ι) : ‖x‖ ≤ ∑ i, |x i| := by
  rw [EuclideanSpace.norm_eq]
  refine Real.sqrt_le_iff.2 ⟨Finset.sum_nonneg fun i _ => abs_nonneg _, ?_⟩
  simpa [Real.norm_eq_abs, sq_abs] using Finset.sum_sq_le_sq_sum_of_nonneg (s := univ) fun i _ => abs_nonneg (x i)

omit hφm in
/-- ‖v(u)‖ ≤ V(1 + ‖u‖)^d with d ≥ 1. -/
lemma exists_regVec_bound (hφ : ∀ a, PolyBounded (φ a)) :
    ∃ V, 0 ≤ V ∧ ∃ d, 1 ≤ d ∧ ∀ u, ‖regVec mat tr σ φ ν u‖ ≤ V * (1 + ‖u‖) ^ d := by
  have hv : PolyBounded fun u => ∑ i, |(regVec mat tr σ φ ν u) i| := by
    refine PolyBounded.sum _ fun i _ => ?_
    have h : PolyBounded fun u => (regVec mat tr σ φ ν u) i := by
      cases i with
      | inl j => exact polyBounded_eg j
      | inr t => exact polyBounded_inp hφ t
    obtain ⟨B, q, hq⟩ := h
    exact ⟨B, q, fun u => by simpa using hq u⟩
  obtain ⟨V, hV, d, hd⟩ := hv.exists_nonneg
  refine ⟨V, hV, d + 1, Nat.le_add_left 1 d, fun u => le_trans ?_ (bound_mono_pow hV hd (Nat.le_succ d) u)⟩
  rw [abs_of_nonneg (Finset.sum_nonneg fun i _ => abs_nonneg _)]
  exact norm_le_sum_abs _

omit hφm in
lemma polyBounded_smoothStar (hφ : ∀ a, PolyBounded (φ a)) {f : (Fin (k + 1) → ℝ) → ℝ} (hf : PolyBounded f) :
    PolyBounded (smoothStar mat tr σ φ θ ν f) := by
  obtain ⟨A, hA, p, hp⟩ := hf.exists_nonneg
  obtain ⟨V, hV, d, hd, hvn⟩ := exists_regVec_bound (mat := mat) (tr := tr) (ν := ν) hφ
  exact ⟨_, _, fun u => abs_smoothK_le (abs_comp_snoc_le hA hp) hd hV hvn le_rfl (Real.sqrt_nonneg _) le_rfl u⟩

end TensorEngine.Programs.Measurable
