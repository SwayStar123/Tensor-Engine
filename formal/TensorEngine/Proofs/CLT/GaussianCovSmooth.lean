/- For a test with two polynomially bounded derivatives, E ψ(N(0, S)) is differentiable along positive
   semidefinite covariances, singular ones included, with gradient ½ E ∂_a∂_b ψ (heat equation). -/
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.GaussianCovDerivative
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Matrix Filter Topology
open scoped InnerProductSpace MatrixOrder

noncomputable section

namespace TensorEngine.CLT

open Programs

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Twice continuously differentiable with the function and its first two derivatives polynomially bounded. -/
def SmoothGrowth (ψ : (ι → ℝ) → ℝ) (C : ℝ) (p : ℕ) : Prop :=
  ContDiff ℝ 2 ψ ∧ ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p) ∧ ‖fderiv ℝ ψ u‖ ≤ C * (1 + ‖u‖ ^ p) ∧
    ‖fderiv ℝ (fderiv ℝ ψ) u‖ ≤ C * (1 + ‖u‖ ^ p)

/-- ½ E ∂_a ∂_b ψ(X), X ~ N(0, S), over index pairs. -/
def gaussHessGrad (ψ : (ι → ℝ) → ℝ) (S : Matrix ι ι ℝ) : EuclideanSpace ℝ (ι × ι) :=
  WithLp.toLp 2 fun ab =>
    gaussMean (fun u => fderiv ℝ (fderiv ℝ ψ) u (Pi.single ab.1 1) (Pi.single ab.2 1)) S / 2

/-- The second derivative of `ψ` along two coordinate directions. -/
private def hessEntry (ψ : (ι → ℝ) → ℝ) (a b : ι) (u : ι → ℝ) : ℝ :=
  fderiv ℝ (fderiv ℝ ψ) u (Pi.single a 1) (Pi.single b 1)

/-- The entrywise ℓ¹ size of a matrix. -/
private def absSum {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) : ℝ := ∑ i, ∑ j, |B i j|

omit [DecidableEq ι] in
private lemma absSum_nonneg {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) : 0 ≤ absSum B := by
  unfold absSum
  positivity

omit [DecidableEq ι] in
private lemma norm_mulVec_le {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) (z : κ → ℝ) :
    ‖B *ᵥ z‖ ≤ absSum B * ‖z‖ := by
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (absSum_nonneg B) (norm_nonneg z))).2 fun i => ?_
  rw [Real.norm_eq_abs]
  calc |(B *ᵥ z) i| ≤ ∑ j, |B i j| * ‖z‖ := by
        refine (Finset.abs_sum_le_sum_abs (fun j => B i j * z j) Finset.univ).trans
          (Finset.sum_le_sum fun j _ => ?_)
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm z j) (abs_nonneg _)
    _ = (∑ j, |B i j|) * ‖z‖ := (Finset.sum_mul _ _ _).symm
    _ ≤ absSum B * ‖z‖ :=
        mul_le_mul_of_nonneg_right
          (Finset.single_le_sum (f := fun i => ∑ j, |B i j|) (fun i _ => by positivity)
            (Finset.mem_univ i)) (norm_nonneg z)

omit [DecidableEq ι] in
/-- A polynomially bounded function of `B z` is polynomially bounded in `z`. -/
private lemma growth_mulVec {k : ℕ} {G : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ}
    (hG : ∀ u, G u ≤ C * (1 + ‖u‖ ^ p)) {B : Matrix ι (Fin k) ℝ} {M : ℝ} (hM : absSum B ≤ M)
    (z : Fin k → ℝ) : G (B *ᵥ z) ≤ |C| * (1 + M ^ p) * (1 + ‖z‖) ^ (p + 1) := by
  have hM0 : 0 ≤ M := (absSum_nonneg B).trans hM
  have hn : ‖B *ᵥ z‖ ≤ M * ‖z‖ := (norm_mulVec_le B z).trans (by gcongr)
  have h1 : ‖B *ᵥ z‖ ^ p ≤ M ^ p * (1 + ‖z‖) ^ p :=
    calc ‖B *ᵥ z‖ ^ p ≤ (M * ‖z‖) ^ p := by gcongr
      _ = M ^ p * ‖z‖ ^ p := mul_pow _ _ _
      _ ≤ M ^ p * (1 + ‖z‖) ^ p := by
          gcongr
          linarith
  have h2 : (1 : ℝ) ≤ (1 + ‖z‖) ^ p := one_le_pow₀ (by linarith [norm_nonneg z])
  have h3 : (1 + ‖z‖) ^ p ≤ (1 + ‖z‖) ^ (p + 1) :=
    pow_le_pow_right₀ (by linarith [norm_nonneg z]) (Nat.le_succ p)
  calc G (B *ᵥ z) ≤ |C| * (1 + ‖B *ᵥ z‖ ^ p) :=
        (hG _).trans (mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity))
    _ ≤ |C| * ((1 + M ^ p) * (1 + ‖z‖) ^ (p + 1)) := by
        gcongr
        nlinarith [pow_nonneg hM0 p]
    _ = |C| * (1 + M ^ p) * (1 + ‖z‖) ^ (p + 1) := by ring

/-- A vector is the combination of its coordinates. -/
private lemma eq_sum_single (v : ι → ℝ) : v = ∑ c, v c • (Pi.single c 1 : ι → ℝ) := by
  ext a
  simp [Finset.sum_apply, Pi.single_apply]

/-- A linear functional is read off the coordinate directions. -/
private lemma clm_eq_sum (L : (ι → ℝ) →L[ℝ] ℝ) (v : ι → ℝ) :
    L v = ∑ c, v c * L (Pi.single c 1) := by
  conv_lhs => rw [eq_sum_single v]
  simp [map_sum]

/-- The matrix as a continuous linear map. -/
private def mulVecCLM {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) : (κ → ℝ) →L[ℝ] (ι → ℝ) :=
  LinearMap.toContinuousLinearMap (Matrix.mulVecLin B)

omit [Fintype ι] [DecidableEq ι] in
private lemma mulVecCLM_apply {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) (z : κ → ℝ) :
    mulVecCLM B z = B *ᵥ z := rfl

private lemma hasFDerivAt_fderiv_comp {ψ : (ι → ℝ) → ℝ} (hψ : ContDiff ℝ 2 ψ) {k : ℕ}
    (B : Matrix ι (Fin k) ℝ) (a : ι) (z : Fin k → ℝ) :
    HasFDerivAt (fun z => fderiv ℝ ψ (B *ᵥ z) (Pi.single a 1))
      (((fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z)).flip (Pi.single a 1)).comp (mulVecCLM B)) z := by
  have h1 : HasFDerivAt (fderiv ℝ ψ) (fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z)) (B *ᵥ z) :=
    ((hψ.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num) _).hasFDerivAt
  have h2 := (h1.clm_apply (hasFDerivAt_const (Pi.single a (1 : ℝ) : ι → ℝ) (B *ᵥ z)))
  refine (h2.comp z (mulVecCLM B).hasFDerivAt).congr_fderiv ?_
  ext v
  simp


private lemma norm_single_le (a : ι) : ‖(Pi.single a 1 : ι → ℝ)‖ ≤ 1 := by
  rw [Pi.norm_single]
  simp

private lemma stein_comp {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p) {k : ℕ}
    (B : Matrix ι (Fin k) ℝ) (a : ι) (j : Fin k) :
    ∫ z, z j * fderiv ℝ ψ (B *ᵥ z) (Pi.single a 1) ∂stdPi k =
      ∫ z, ∑ c, B c j * hessEntry ψ c a (B *ᵥ z) ∂stdPi k := by
  obtain ⟨hd, hb⟩ := hψ
  have hM := absSum_nonneg B
  have hK : 0 ≤ |C| * (1 + absSum B ^ p) := by positivity
  have hg1 := growth_mulVec (fun u => (hb u).2.1) (le_refl (absSum B))
  have hg2 := growth_mulVec (fun u => (hb u).2.2) (le_refl (absSum B))
  have hz : ∀ z : Fin k → ℝ, 0 ≤ (1 + ‖z‖) ^ (p + 1) := fun z => by positivity
  have hej : ‖(Pi.single j 1 : Fin k → ℝ)‖ ≤ 1 := by
    rw [Pi.norm_single]
    simp
  have h := stein_stdPi j (f := fun z => fderiv ℝ ψ (B *ᵥ z) (Pi.single a 1))
    (f' := fun z => ((fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z)).flip (Pi.single a 1)).comp (mulVecCLM B))
    (fun z => hasFDerivAt_fderiv_comp hd B a z)
    (C := |C| * (1 + absSum B ^ p) * (1 + absSum B)) (q := p + 1)
    (fun z => ?_) (fun z => ?_)
  · rw [h]
    refine integral_congr_ae (Eventually.of_forall fun z => ?_)
    have hv : mulVecCLM B (Pi.single j 1) = fun c => B c j := by
      rw [mulVecCLM_apply, Matrix.mulVec_single_one]
      rfl
    simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.flip_apply, hv]
    simpa [hessEntry] using clm_eq_sum ((fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z)).flip (Pi.single a 1))
      (fun c => B c j)
  · calc |fderiv ℝ ψ (B *ᵥ z) (Pi.single a 1)|
        ≤ ‖fderiv ℝ ψ (B *ᵥ z)‖ * ‖(Pi.single a 1 : ι → ℝ)‖ :=
          (Real.norm_eq_abs _ ▸ (fderiv ℝ ψ (B *ᵥ z)).le_opNorm _)
      _ ≤ ‖fderiv ℝ ψ (B *ᵥ z)‖ * 1 := by
          gcongr
          exact norm_single_le a
      _ ≤ |C| * (1 + absSum B ^ p) * (1 + ‖z‖) ^ (p + 1) := by simpa using hg1 z
      _ ≤ |C| * (1 + absSum B ^ p) * (1 + absSum B) * (1 + ‖z‖) ^ (p + 1) := by
          rw [mul_assoc _ (1 + absSum B)]
          nlinarith [mul_nonneg hK (hz z), mul_nonneg (mul_nonneg hK (hz z)) hM]
  · simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.flip_apply, mulVecCLM_apply]
    calc |fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z) (B *ᵥ Pi.single j 1) (Pi.single a 1)|
        ≤ ‖fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z) (B *ᵥ Pi.single j 1)‖ * ‖(Pi.single a 1 : ι → ℝ)‖ :=
          (Real.norm_eq_abs _ ▸ (fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z) (B *ᵥ Pi.single j 1)).le_opNorm _)
      _ ≤ (‖fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z)‖ * ‖B *ᵥ (Pi.single j 1 : Fin k → ℝ)‖) * 1 := by
          gcongr
          · exact (fderiv ℝ (fderiv ℝ ψ) (B *ᵥ z)).le_opNorm _
          · exact norm_single_le a
      _ ≤ (|C| * (1 + absSum B ^ p) * (1 + ‖z‖) ^ (p + 1)) * absSum B := by
          rw [mul_one]
          gcongr
          · exact hg2 z
          · exact (norm_mulVec_le B _).trans (by simpa using mul_le_mul_of_nonneg_left hej hM)
      _ ≤ |C| * (1 + absSum B ^ p) * (1 + absSum B) * (1 + ‖z‖) ^ (p + 1) := by
          nlinarith [mul_nonneg hK (hz z), mul_nonneg (mul_nonneg hK (hz z)) hM]


omit [Fintype ι] [DecidableEq ι] in
private lemma continuous_mulVec {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) :
    Continuous fun z : κ → ℝ => B *ᵥ z :=
  (mulVecCLM B).continuous

private lemma abs_hessEntry_le {ψ : (ι → ℝ) → ℝ} (c a : ι) (u : ι → ℝ) :
    |hessEntry ψ c a u| ≤ ‖fderiv ℝ (fderiv ℝ ψ) u‖ :=
  calc |hessEntry ψ c a u|
      ≤ ‖fderiv ℝ (fderiv ℝ ψ) u (Pi.single c 1)‖ * ‖(Pi.single a 1 : ι → ℝ)‖ :=
        Real.norm_eq_abs _ ▸ (fderiv ℝ (fderiv ℝ ψ) u (Pi.single c 1)).le_opNorm _
    _ ≤ (‖fderiv ℝ (fderiv ℝ ψ) u‖ * ‖(Pi.single c 1 : ι → ℝ)‖) * 1 := by
        gcongr
        · exact (fderiv ℝ (fderiv ℝ ψ) u).le_opNorm _
        · exact norm_single_le a
    _ ≤ ‖fderiv ℝ (fderiv ℝ ψ) u‖ := by
        have := norm_single_le (ι := ι) c
        nlinarith [norm_nonneg (fderiv ℝ (fderiv ℝ ψ) u)]

private lemma abs_fderiv_apply_le {ψ : (ι → ℝ) → ℝ} (a : ι) (u : ι → ℝ) :
    |fderiv ℝ ψ u (Pi.single a 1)| ≤ ‖fderiv ℝ ψ u‖ :=
  calc |fderiv ℝ ψ u (Pi.single a 1)| ≤ ‖fderiv ℝ ψ u‖ * ‖(Pi.single a 1 : ι → ℝ)‖ :=
        Real.norm_eq_abs _ ▸ (fderiv ℝ ψ u).le_opNorm _
    _ ≤ ‖fderiv ℝ ψ u‖ := by
        have := norm_single_le (ι := ι) a
        nlinarith [norm_nonneg (fderiv ℝ ψ u)]

private lemma continuous_hessEntry {ψ : (ι → ℝ) → ℝ} (hψ : ContDiff ℝ 2 ψ) (c a : ι) :
    Continuous (hessEntry ψ c a) := by
  have h : Continuous (fderiv ℝ (fderiv ℝ ψ)) :=
    (hψ.fderiv_right (m := 1) (by norm_num)).continuous_fderiv (by norm_num)
  unfold hessEntry
  fun_prop

omit [DecidableEq ι] in
/-- A continuous polynomially bounded test of `B z` is integrable under the standard Gaussian. -/
private lemma integrable_comp_mulVec {g : (ι → ℝ) → ℝ} (hg : Continuous g) {C : ℝ} {p : ℕ}
    (hb : ∀ u, |g u| ≤ C * (1 + ‖u‖ ^ p)) {k : ℕ} (B : Matrix ι (Fin k) ℝ) :
    Integrable (fun z => g (B *ᵥ z)) (stdPi k) :=
  integrable_stdPi_of_growth (hg.comp (continuous_mulVec B)).aestronglyMeasurable
    (fun z => by
      have := growth_mulVec hb (le_refl (absSum B)) z
      rwa [← Real.norm_eq_abs] at this ⊢)

omit [DecidableEq ι] in
/-- The same with a coordinate of `z` as extra factor. -/
private lemma integrable_coord_mul {g : (ι → ℝ) → ℝ} (hg : Continuous g) {C : ℝ} {p : ℕ}
    (hb : ∀ u, |g u| ≤ C * (1 + ‖u‖ ^ p)) {k : ℕ} (B : Matrix ι (Fin k) ℝ) (j : Fin k) :
    Integrable (fun z => z j * g (B *ᵥ z)) (stdPi k) := by
  refine integrable_stdPi_of_growth (C := |C| * (1 + absSum B ^ p)) (r := p + 2)
    (((measurable_pi_apply j).aestronglyMeasurable).mul
      (hg.comp (continuous_mulVec B)).aestronglyMeasurable) fun z => ?_
  have h1 := growth_mulVec hb (le_refl (absSum B)) z
  have h2 : |z j| ≤ 1 + ‖z‖ := by
    have := norm_le_pi_norm z j
    rw [Real.norm_eq_abs] at this
    linarith
  rw [abs_mul]
  calc |z j| * |g (B *ᵥ z)| ≤ (1 + ‖z‖) * (|C| * (1 + absSum B ^ p) * (1 + ‖z‖) ^ (p + 1)) :=
        mul_le_mul h2 h1 (abs_nonneg _) (by positivity)
    _ = _ := by ring


omit [Fintype ι] [DecidableEq ι] in
private lemma hasDerivAt_mulVec {κ : Type*} [Fintype κ] {B B' : ℝ → Matrix ι κ ℝ} {r : ℝ}
    (h : ∀ a j, HasDerivAt (fun r => B r a j) (B' r a j) r) (z : κ → ℝ) :
    HasDerivAt (fun r => B r *ᵥ z) (B' r *ᵥ z) r := by
  rw [hasDerivAt_pi]
  intro a
  simp only [Matrix.mulVec, dotProduct]
  exact HasDerivAt.fun_sum fun j _ => (h a j).mul_const (z j)

/-- Derivative of a Gaussian mean along a matrix path: `d/dt E ψ(B_t z) = Σ (B'_t B_tᵀ)_{ac} E ∂_c ∂_a ψ`. -/
private lemma hasDerivAt_heat {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p) {k : ℕ}
    {B B' : ℝ → Matrix ι (Fin k) ℝ} {t M : ℝ} {s : Set ℝ} (hs : s ∈ 𝓝 t)
    (hB : ∀ r ∈ s, ∀ a j, HasDerivAt (fun r => B r a j) (B' r a j) r)
    (hM : ∀ r ∈ s, absSum (B r) ≤ M ∧ absSum (B' r) ≤ M) :
    HasDerivAt (fun r => ∫ z, ψ (B r *ᵥ z) ∂stdPi k)
      (∑ a, ∑ c, (B' t * (B t)ᵀ) a c * ∫ z, hessEntry ψ c a (B t *ᵥ z) ∂stdPi k) t := by
  obtain ⟨hd, hb⟩ := hψ
  have ht : t ∈ s := mem_of_mem_nhds hs
  have hcψ : Continuous ψ := hd.continuous
  have hcf : Continuous (fderiv ℝ ψ) := hd.continuous_fderiv (by norm_num)
  have hM0 : 0 ≤ M := (absSum_nonneg (B' t)).trans (hM t ht).2
  have hD := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := stdPi k) (s := s) (x₀ := t)
    (F := fun r z => ψ (B r *ᵥ z)) (F' := fun r z => fderiv ℝ ψ (B r *ᵥ z) (B' r *ᵥ z)) hs
    (Eventually.of_forall fun r => (hcψ.comp (continuous_mulVec (B r))).aestronglyMeasurable)
    (integrable_comp_mulVec hcψ (fun u => (hb u).1) (B t))
    ((hcf.comp (continuous_mulVec (B t))).clm_apply (continuous_mulVec (B' t))).aestronglyMeasurable
    (bound := fun z => |C| * (1 + M ^ p) * M * (1 + ‖z‖) ^ (p + 2))
    (Eventually.of_forall fun z r hr => ?_)
    ((integrable_one_add_norm_pow_stdPi k (p + 2)).const_mul _)
    (Eventually.of_forall fun z r hr => ?_)
  rotate_left
  · have h1 := growth_mulVec (fun u => (hb u).2.1) (hM r hr).1 z
    have h2 := norm_mulVec_le (B' r) z
    have h3 : ‖B' r *ᵥ z‖ ≤ M * (1 + ‖z‖) :=
      h2.trans (mul_le_mul ((hM r hr).2) (by linarith [norm_nonneg z]) (norm_nonneg _)
        ((absSum_nonneg _).trans (hM r hr).2))
    calc ‖fderiv ℝ ψ (B r *ᵥ z) (B' r *ᵥ z)‖ ≤ ‖fderiv ℝ ψ (B r *ᵥ z)‖ * ‖B' r *ᵥ z‖ :=
          (fderiv ℝ ψ (B r *ᵥ z)).le_opNorm _
      _ ≤ (|C| * (1 + M ^ p) * (1 + ‖z‖) ^ (p + 1)) * (M * (1 + ‖z‖)) := by gcongr
      _ = _ := by ring
  · exact (((hd.differentiable (by norm_num) _).hasFDerivAt) |>.comp_hasDerivAt r (hasDerivAt_mulVec (hB r hr) z))
  refine hD.2.congr_deriv ?_
  have hI : ∀ c a, Integrable (fun z => hessEntry ψ c a (B t *ᵥ z)) (stdPi k) := fun c a =>
    integrable_comp_mulVec (continuous_hessEntry hd c a)
      (fun u => (abs_hessEntry_le c a u).trans (hb u).2.2) (B t)
  have hJ : ∀ a j, Integrable (fun z : Fin k → ℝ => z j * fderiv ℝ ψ (B t *ᵥ z) (Pi.single a 1))
      (stdPi k) := fun a j =>
    integrable_coord_mul (g := fun u => fderiv ℝ ψ u (Pi.single a 1))
      (hcf.clm_apply continuous_const) (fun u => (abs_fderiv_apply_le a u).trans (hb u).2.1) (B t) j
  calc ∫ z, fderiv ℝ ψ (B t *ᵥ z) (B' t *ᵥ z) ∂stdPi k
      = ∫ z, ∑ a, ∑ j, B' t a j * (z j * fderiv ℝ ψ (B t *ᵥ z) (Pi.single a 1)) ∂stdPi k := by
        refine integral_congr_ae (Eventually.of_forall fun z => ?_)
        beta_reduce
        rw [clm_eq_sum (fderiv ℝ ψ (B t *ᵥ z)) (B' t *ᵥ z)]
        refine Finset.sum_congr rfl fun a _ => ?_
        simp only [Matrix.mulVec, dotProduct, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
    _ = ∑ a, ∑ j, B' t a j * ∫ z, z j * fderiv ℝ ψ (B t *ᵥ z) (Pi.single a 1) ∂stdPi k := by
        rw [integral_finsetSum Finset.univ
          (f := fun a z => ∑ j, B' t a j * (z j * fderiv ℝ ψ (B t *ᵥ z) (Pi.single a 1)))
          fun a _ => integrable_finsetSum _ fun j _ => (hJ a j).const_mul _]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [integral_finsetSum Finset.univ
          (f := fun j z => B' t a j * (z j * fderiv ℝ ψ (B t *ᵥ z) (Pi.single a 1)))
          fun j _ => (hJ a j).const_mul _]
        simp only [integral_const_mul]
    _ = ∑ a, ∑ j, B' t a j * ∑ c, B t c j * ∫ z, hessEntry ψ c a (B t *ᵥ z) ∂stdPi k := by
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun j _ => ?_
        rw [stein_comp ⟨hd, hb⟩, integral_finsetSum Finset.univ
          (f := fun c z => B t c j * hessEntry ψ c a (B t *ᵥ z)) fun c _ => (hI c a).const_mul _]
        simp only [integral_const_mul]
    _ = _ := by
        refine Finset.sum_congr rfl fun a _ => ?_
        simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => ?_
        ring


/-- Two `ι × ι` blocks side by side, indexed through `Fin n`. -/
private def stack {n : ℕ} (e : ι ⊕ ι ≃ Fin n) (P Q : Matrix ι ι ℝ) : Matrix ι (Fin n) ℝ :=
  Matrix.of fun i j => Sum.elim (P i) (Q i) (e.symm j)

omit [DecidableEq ι] in
private lemma stack_mul_transpose {n : ℕ} (e : ι ⊕ ι ≃ Fin n) (P Q P' Q' : Matrix ι ι ℝ) :
    stack e P Q * (stack e P' Q')ᵀ = P * P'ᵀ + Q * Q'ᵀ := by
  ext i i'
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.add_apply, stack, Matrix.of_apply]
  rw [← Equiv.sum_comp e (fun j => Sum.elim (P i) (Q i) (e.symm j) * Sum.elim (P' i') (Q' i') (e.symm j))]
  simp [Fintype.sum_sum_type]

omit [DecidableEq ι] in
private lemma absSum_stack {n : ℕ} (e : ι ⊕ ι ≃ Fin n) (P Q : Matrix ι ι ℝ) :
    absSum (stack e P Q) = absSum P + absSum Q := by
  unfold absSum stack
  simp only [Matrix.of_apply]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Equiv.sum_comp e (fun j => |Sum.elim (P i) (Q i) (e.symm j)|)]
  simp [Fintype.sum_sum_type]

omit [DecidableEq ι] in
private lemma absSum_smul (c : ℝ) (P : Matrix ι ι ℝ) : absSum (c • P) = |c| * absSum P := by
  unfold absSum
  simp [abs_mul, Finset.mul_sum]


private lemma sqrt_mul_transpose {S : Matrix ι ι ℝ} (hS : S.PosSemidef) :
    CFC.sqrt S * (CFC.sqrt S)ᵀ = S := by
  have hsa : IsSelfAdjoint (CFC.sqrt S) := (CFC.sqrt_nonneg S).isSelfAdjoint
  rw [← Matrix.conjTranspose_eq_transpose_of_trivial]
  change CFC.sqrt S * star (CFC.sqrt S) = S
  rw [hsa.star_eq]
  exact CFC.sqrt_mul_sqrt_self S (Matrix.nonneg_iff_posSemidef.2 hS)

omit [DecidableEq ι] in
private lemma smul_mul_smul_transpose (c d : ℝ) (P : Matrix ι ι ℝ) :
    (c • P) * (d • P)ᵀ = (c * d) • (P * Pᵀ) := by
  simp [smul_mul_assoc, mul_smul_comm, smul_smul, mul_comm]

/-- The Gaussian mean of a measurable test through any square-root factor of the covariance. -/
private lemma gaussMean_eq_stdPi {φ : (ι → ℝ) → ℝ} (hφ : Measurable φ) {n : ℕ}
    {A : Matrix ι (Fin n) ℝ} {S : Matrix ι ι ℝ} (hA : A * Aᵀ = S) :
    gaussMean φ S = ∫ z, φ (A *ᵥ z) ∂stdPi n := by
  subst hA
  exact (Blocks.integral_mulVec_stdG A φ hφ).symm

private lemma hasDerivAt_path {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p)
    {S S' : Matrix ι ι ℝ} (hS : S.PosSemidef) (hS' : S'.PosSemidef) {t : ℝ} (ht : t ∈ Set.Ioo (0 : ℝ) 1) :
    HasDerivAt (fun r => gaussMean ψ (S + r • (S' - S)))
      (∑ a, ∑ c, (S' - S) a c / 2 * gaussMean (hessEntry ψ c a) (S + t • (S' - S))) t := by
  set n := Fintype.card (ι ⊕ ι)
  let e : ι ⊕ ι ≃ Fin n := Fintype.equivFin _
  set A := CFC.sqrt S
  set A' := CFC.sqrt S'
  have hAA : A * Aᵀ = S := sqrt_mul_transpose hS
  have hAA' : A' * A'ᵀ = S' := sqrt_mul_transpose hS'
  let B : ℝ → Matrix ι (Fin n) ℝ := fun r => stack e (Real.sqrt (1 - r) • A) (Real.sqrt r • A')
  let B' : ℝ → Matrix ι (Fin n) ℝ := fun r =>
    stack e ((-1 / (2 * Real.sqrt (1 - r))) • A) ((1 / (2 * Real.sqrt r)) • A')
  have hBB : ∀ r ∈ Set.Ioo (0 : ℝ) 1, B r * (B r)ᵀ = S + r • (S' - S) := fun r hr => by
    simp only [B, stack_mul_transpose, smul_mul_smul_transpose, hAA, hAA',
      Real.mul_self_sqrt (sub_nonneg.2 hr.2.le), Real.mul_self_sqrt hr.1.le]
    ext i j
    simp
    ring
  have hBB' : ∀ r ∈ Set.Ioo (0 : ℝ) 1, B' r * (B r)ᵀ = (1 / 2 : ℝ) • (S' - S) := fun r hr => by
    have h1 : Real.sqrt (1 - r) ≠ 0 := (Real.sqrt_pos.2 (sub_pos.2 hr.2)).ne'
    have h2 : Real.sqrt r ≠ 0 := (Real.sqrt_pos.2 hr.1).ne'
    simp only [B, B', stack_mul_transpose, smul_mul_smul_transpose, hAA, hAA']
    ext i j
    simp
    field_simp
    ring
  set δ := min t (1 - t) / 2 with hδ
  have hδ0 : 0 < δ := half_pos (lt_min ht.1 (sub_pos.2 ht.2))
  have hδt : δ < t := by linarith [min_le_left t (1 - t)]
  have hδt' : δ < 1 - t := by linarith [min_le_right t (1 - t)]
  have hs : Set.Ioo δ (1 - δ) ∈ 𝓝 t := Ioo_mem_nhds hδt (by linarith)
  have hsIoo : ∀ r ∈ Set.Ioo δ (1 - δ), r ∈ Set.Ioo (0 : ℝ) 1 := fun r hr =>
    ⟨hδ0.trans hr.1, by linarith [hr.2]⟩
  have hB : ∀ r ∈ Set.Ioo δ (1 - δ), ∀ (i : ι) (j : Fin n),
      HasDerivAt (fun r => B r i j) (B' r i j) r := fun r hr i j => by
    have hr' := hsIoo r hr
    have h1 : HasDerivAt (fun r => Real.sqrt (1 - r)) (-1 / (2 * Real.sqrt (1 - r))) r := by
      have := ((hasDerivAt_id r).const_sub 1).sqrt (sub_pos.2 hr'.2).ne'
      simpa using this
    have h2 : HasDerivAt (fun r => Real.sqrt r) (1 / (2 * Real.sqrt r)) r :=
      (hasDerivAt_id r).sqrt hr'.1.ne'
    simp only [B, B', stack, Matrix.of_apply]
    rcases e.symm j with b | b
    · simpa using h1.mul_const (A i b)
    · simpa using h2.mul_const (A' i b)
  set κ := 1 / (2 * Real.sqrt δ)
  have hκ : 0 ≤ κ := by positivity
  have hM : ∀ r ∈ Set.Ioo δ (1 - δ), absSum (B r) ≤ (absSum A + absSum A') * (1 + κ) ∧
      absSum (B' r) ≤ (absSum A + absSum A') * (1 + κ) := fun r hr => by
    have hr' := hsIoo r hr
    have hA0 := absSum_nonneg A
    have hA0' := absSum_nonneg A'
    have hs1 : Real.sqrt δ ≤ Real.sqrt (1 - r) := Real.sqrt_le_sqrt (by linarith [hr.2])
    have hs2 : Real.sqrt δ ≤ Real.sqrt r := Real.sqrt_le_sqrt hr.1.le
    have hsδ : 0 < Real.sqrt δ := Real.sqrt_pos.2 hδ0
    have h1 : |(-1 / (2 * Real.sqrt (1 - r)))| ≤ κ := by
      rw [abs_div, abs_neg, abs_one, abs_of_pos (by linarith : 0 < 2 * Real.sqrt (1 - r))]
      exact one_div_le_one_div_of_le (by positivity) (by linarith)
    have h2 : |(1 / (2 * Real.sqrt r))| ≤ κ := by
      have h2pos : 0 < Real.sqrt r := hsδ.trans_le hs2
      rw [abs_of_pos (by positivity)]
      exact one_div_le_one_div_of_le (by positivity) (by linarith)
    have h3 : |Real.sqrt (1 - r)| ≤ 1 := by
      rw [abs_of_nonneg (Real.sqrt_nonneg _)]
      exact Real.sqrt_le_one.2 (by linarith [hr'.1])
    have h4 : |Real.sqrt r| ≤ 1 := by
      rw [abs_of_nonneg (Real.sqrt_nonneg _)]
      exact Real.sqrt_le_one.2 hr'.2.le
    constructor
    · simp only [B, absSum_stack, absSum_smul]
      nlinarith [mul_le_mul_of_nonneg_right h3 hA0, mul_le_mul_of_nonneg_right h4 hA0']
    · simp only [B', absSum_stack, absSum_smul]
      nlinarith [mul_le_mul_of_nonneg_right h1 hA0, mul_le_mul_of_nonneg_right h2 hA0']
  have hH := hasDerivAt_heat hψ hs hB hM
  refine (hH.congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [Ioo_mem_nhds ht.1 ht.2] with r hr
    exact gaussMean_eq_stdPi hψ.1.continuous.measurable (hBB r hr)
  · refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun c _ => ?_
    rw [hBB' t ht, gaussMean_eq_stdPi (continuous_hessEntry hψ.1 c a).measurable (hBB t ht)]
    simp only [Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul]
    ring


private lemma continuousOn_sqrt_matrix :
    ContinuousOn (CFC.sqrt : Matrix ι ι ℝ → Matrix ι ι ℝ) {S | S.PosSemidef} := by
  have h : {S : Matrix ι ι ℝ | S.PosSemidef} = {S | 0 ≤ S} := by
    ext S
    exact Matrix.nonneg_iff_posSemidef.symm
  rw [h]
  open scoped Matrix.Norms.L2Operator in exact CFC.continuousOn_sqrt

omit [Fintype ι] [DecidableEq ι] in
private lemma isClosed_posSemidef : IsClosed {S : Matrix ι ι ℝ | S.PosSemidef} := by
  have h : {S : Matrix ι ι ℝ | S.PosSemidef} = {S | 0 ≤ S} := by
    ext S
    exact Matrix.nonneg_iff_posSemidef.symm
  rw [h]
  open scoped Matrix.Norms.L2Operator in exact isClosed_le continuous_const continuous_id

/-- A Gaussian mean of a continuous polynomially bounded test is continuous in the covariance over
    positive semidefinite matrices, singular ones included. -/
private lemma continuousWithinAt_gaussMean {φ : (ι → ℝ) → ℝ} (hφ : Continuous φ) {C : ℝ} {p : ℕ}
    (hb : ∀ u, |φ u| ≤ C * (1 + ‖u‖ ^ p)) (S₀ : Matrix ι ι ℝ) :
    ContinuousWithinAt (gaussMean φ) {S | S.PosSemidef} S₀ := by
  by_cases hS₀ : S₀.PosSemidef
  swap
  · exact continuousWithinAt_of_notMem_closure (by rwa [isClosed_posSemidef.closure_eq])
  set n := Fintype.card ι
  let e : ι ≃ Fin n := Fintype.equivFin ι
  let Asq : Matrix ι ι ℝ → Matrix ι (Fin n) ℝ := fun R => (CFC.sqrt R).submatrix id e.symm
  have hAsq : ∀ R : Matrix ι ι ℝ, R.PosSemidef → Asq R * (Asq R)ᵀ = R := fun R hR => by
    simp only [Asq, Matrix.transpose_submatrix]
    rw [Matrix.submatrix_mul_equiv, sqrt_mul_transpose hR]
    rfl
  have hcont : ContinuousOn Asq {S | S.PosSemidef} :=
    (by fun_prop : Continuous fun B : Matrix ι ι ℝ => B.submatrix id e.symm).comp_continuousOn
      continuousOn_sqrt_matrix
  have hsq := hcont S₀ hS₀
  set M₀ : ℝ := absSum (Asq S₀) + 1
  have habs : Continuous fun B : Matrix ι (Fin n) ℝ => absSum B := by
    unfold absSum
    fun_prop
  have hM : ∀ᶠ R : Matrix ι ι ℝ in 𝓝[{S | S.PosSemidef}] S₀, absSum (Asq R) ≤ M₀ :=
    ((habs.continuousAt.tendsto.comp hsq.tendsto).eventually
      (Iio_mem_nhds (lt_add_one (absSum (Asq S₀))))).mono fun R hR => hR.le
  have : (𝓝[{S : Matrix ι ι ℝ | S.PosSemidef}] S₀).IsCountablyGenerated :=
    haveI : FirstCountableTopology (Matrix ι ι ℝ) := inferInstanceAs (FirstCountableTopology (ι → ι → ℝ))
    inferInstance
  have h := tendsto_integral_filter_of_dominated_convergence
    (l := 𝓝[{S | S.PosSemidef}] S₀) (μ := stdPi n)
    (F := fun R z => φ (Asq R *ᵥ z)) (f := fun z => φ (Asq S₀ *ᵥ z))
    (fun z => |C| * (1 + M₀ ^ p) * (1 + ‖z‖) ^ (p + 1))
    (Eventually.of_forall fun R => (hφ.comp (continuous_mulVec _)).aestronglyMeasurable)
    (hM.mono fun R hR => Eventually.of_forall fun z => by
      have := growth_mulVec (G := fun u => |φ u|) hb hR z
      simpa [Real.norm_eq_abs] using this)
    ((integrable_one_add_norm_pow_stdPi n (p + 1)).const_mul _)
    (Eventually.of_forall fun z =>
      (hφ.tendsto _).comp
        ((by fun_prop : Continuous fun B : Matrix ι (Fin n) ℝ => B *ᵥ z).continuousAt.tendsto.comp
          hsq.tendsto))
  have hmeas : Measurable φ := hφ.measurable
  rw [ContinuousWithinAt, gaussMean_eq_stdPi hmeas (hAsq S₀ hS₀)]
  exact h.congr' (eventually_nhdsWithin_of_forall fun R hR => (gaussMean_eq_stdPi hmeas (hAsq R hR)).symm)


private lemma hessEntry_symm {ψ : (ι → ℝ) → ℝ} (hψ : ContDiff ℝ 2 ψ) (c a : ι) (u : ι → ℝ) :
    hessEntry ψ c a u = hessEntry ψ a c u :=
  ContDiffAt.isSymmSndFDerivAt (n := 2) (hψ.contDiffAt (x := u)) (by simp)
    (Pi.single c 1) (Pi.single a 1)

private lemma gaussHessGrad_symm {ψ : (ι → ℝ) → ℝ} (hψ : ContDiff ℝ 2 ψ) (R : Matrix ι ι ℝ)
    (c a : ι) :
    gaussHessGrad ψ R (c, a) = gaussHessGrad ψ R (a, c) := by
  have h : hessEntry ψ c a = hessEntry ψ a c := funext (hessEntry_symm hψ c a)
  change gaussMean (hessEntry ψ c a) R / 2 = gaussMean (hessEntry ψ a c) R / 2
  rw [h]

omit [Fintype ι] [DecidableEq ι] in
private lemma covMat_path (x y : EuclideanSpace ℝ (ι × ι)) (r : ℝ) :
    covMat (x + r • (y - x)) = covMat x + r • (covMat y - covMat x) := by
  ext a b
  simp only [covMat, Matrix.of_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul,
    PiLp.add_apply, PiLp.smul_apply, PiLp.sub_apply]
  ring

omit [Fintype ι] [DecidableEq ι] in
private lemma covMat_sub (x y : EuclideanSpace ℝ (ι × ι)) : covMat (x - y) = covMat x - covMat y := by
  ext a b
  simp only [covMat, Matrix.of_apply, Matrix.sub_apply, PiLp.sub_apply]
  ring

omit [Fintype ι] [DecidableEq ι] in
private lemma posSemidef_path {S S' : Matrix ι ι ℝ} (hS : S.PosSemidef) (hS' : S'.PosSemidef) {r : ℝ}
    (hr : r ∈ Set.Icc (0 : ℝ) 1) : (S + r • (S' - S)).PosSemidef := by
  have h : S + r • (S' - S) = (1 - r) • S + r • S' := by
    ext a b
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul]
    ring
  rw [h]
  exact (hS.smul (sub_nonneg.2 hr.2)).add (hS'.smul hr.1)

omit [DecidableEq ι] in
/-- Pairing a symmetric vector with `h` is the double sum against the symmetrisation `covMat h`. -/
private lemma sum_covMat_mul {W : EuclideanSpace ℝ (ι × ι)} (hW : ∀ c a, W (c, a) = W (a, c))
    (h : EuclideanSpace ℝ (ι × ι)) :
    ∑ a, ∑ c, covMat h a c * W (c, a) = ⟪W, h⟫_ℝ := by
  have h1 : ∑ a, ∑ c, h (a, c) * W (c, a) = ∑ a, ∑ c, h (a, c) * W (a, c) :=
    Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun c _ => by rw [hW c a]
  have h2 : ∑ a, ∑ c, h (c, a) * W (c, a) = ∑ a, ∑ c, h (a, c) * W (a, c) := Finset.sum_comm
  simp only [covMat, Matrix.of_apply, add_mul, div_mul_eq_mul_div, ← Finset.sum_div,
    Finset.sum_add_distrib, h1, h2]
  simp only [PiLp.inner_apply, Fintype.sum_prod_type, RCLike.inner_apply, conj_trivial]
  ring


/-- Mean value form of the heat equation along the segment between two positive semidefinite covariances. -/
private lemma exists_mean_value {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p)
    {S : Matrix ι ι ℝ} (hS : S.PosSemidef) {v : EuclideanSpace ℝ (ι × ι)} (hv : (covMat v).PosSemidef) :
    ∃ τ ∈ Set.Ioo (0 : ℝ) 1, gaussMean ψ (covMat v) - gaussMean ψ S =
      ⟪gaussHessGrad ψ (covMat (covVec S + τ • (v - covVec S))), v - covVec S⟫_ℝ := by
  have h0 : covMat (covVec S) = S := covMat_covVec hS.isHermitian.isSymm
  have hg : ContinuousOn (gaussMean ψ) {S | S.PosSemidef} := fun R _ =>
    continuousWithinAt_gaussMean hψ.1.continuous (fun u => (hψ.2 u).1) R
  have hcont : ContinuousOn (fun r : ℝ => gaussMean ψ (S + r • (covMat v - S))) (Set.Icc 0 1) :=
    hg.comp (continuous_const.add (continuous_id.smul continuous_const)).continuousOn
      fun r hr => posSemidef_path hS hv hr
  obtain ⟨τ, hτ, hd⟩ := exists_hasDerivAt_eq_slope _ _ zero_lt_one hcont
    fun r hr => hasDerivAt_path hψ hS hv hr
  refine ⟨τ, hτ, ?_⟩
  simp only [sub_zero, div_one, zero_smul, add_zero, one_smul, add_sub_cancel] at hd
  rw [← hd, covMat_path, h0, ← sum_covMat_mul (gaussHessGrad_symm hψ.1 _), covMat_sub, h0]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun c _ => ?_
  change _ = _ * (gaussMean (hessEntry ψ c a) _ / 2)
  ring

private lemma continuousWithinAt_hessGrad {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p)
    (x : EuclideanSpace ℝ (ι × ι)) :
    ContinuousWithinAt (fun v => gaussHessGrad ψ (covMat v)) {v | (covMat v).PosSemidef} x := by
  have h : ∀ c a, ContinuousWithinAt (fun v => gaussMean (hessEntry ψ c a) (covMat v) / 2)
      {v | (covMat v).PosSemidef} x := fun c a =>
    ((continuousWithinAt_gaussMean (continuous_hessEntry hψ.1 c a)
      (fun u => (abs_hessEntry_le c a u).trans (hψ.2 u).2.2) (covMat x)).comp
      continuous_covMat.continuousWithinAt fun v hv => hv).div_const 2
  exact (PiLp.continuous_toLp 2 (fun _ : ι × ι => ℝ)).continuousAt.comp_continuousWithinAt
    (continuousWithinAt_pi.2 fun ab => h ab.1 ab.2)

/-- **Heat equation along the PSD cone.** Differentiability of a Gaussian mean in its covariance within
    positive semidefinite matrices, at every positive semidefinite one (singular included). -/
theorem gaussMean_hasGradientWithinAt_smooth {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p)
    {S : Matrix ι ι ℝ} (hS : S.PosSemidef) :
    HasGradientWithinAt (fun v => gaussMean ψ (covMat v)) (gaussHessGrad ψ S)
      {v | (covMat v).PosSemidef} (covVec S) := by
  have h0 : covMat (covVec S) = S := covMat_covVec hS.isHermitian.isSymm
  rw [hasGradientWithinAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro ε hε
  obtain ⟨δ, hδ, hδH⟩ :=
    Metric.continuousWithinAt_iff.1 (continuousWithinAt_hessGrad hψ (covVec S)) ε hε
  filter_upwards [self_mem_nhdsWithin,
    mem_nhdsWithin_of_mem_nhds (Metric.ball_mem_nhds (covVec S) hδ)] with v hv hvδ
  obtain ⟨τ, hτ, hmv⟩ := exists_mean_value hψ hS hv
  have hpsd : (covMat (covVec S + τ • (v - covVec S))).PosSemidef := by
    rw [covMat_path, h0]
    exact posSemidef_path hS hv (Set.Ioo_subset_Icc_self hτ)
  have hnear : ‖v - covVec S‖ < δ := by simpa [dist_eq_norm] using hvδ
  have hd : dist (covVec S + τ • (v - covVec S)) (covVec S) < δ := by
    rw [dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hτ.1]
    nlinarith [norm_nonneg (v - covVec S), hτ.2]
  have hclose := hδH hpsd hd
  rw [h0, dist_eq_norm] at hclose
  change ‖gaussMean ψ (covMat v) - gaussMean ψ (covMat (covVec S)) -
    ⟪gaussHessGrad ψ S, v - covVec S⟫_ℝ‖ ≤ ε * ‖v - covVec S‖
  rw [h0, hmv, ← inner_sub_left]
  exact (norm_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right hclose.le (norm_nonneg _))

/-- At a nondegenerate covariance the two gradient formulas agree (Stein's identity). -/
theorem gaussHessGrad_eq_gaussCovGrad {ψ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : SmoothGrowth ψ C p)
    {S : Matrix ι ι ℝ} (hS : S.PosDef) : gaussHessGrad ψ S = gaussCovGrad ψ S := by
  obtain ⟨c, K, hc, hgood⟩ := eventually_good hS
  have hT : {v | (covMat v).PosSemidef} ∈ 𝓝 (covVec S) := by
    filter_upwards [hgood] with v hv using hv.1.posSemidef
  have h := (hasGradientWithinAt_iff_hasFDerivWithinAt.1
    (gaussMean_hasGradientWithinAt_smooth hψ hS.posSemidef)).hasFDerivAt hT
  exact (hasGradientAt_iff_hasFDerivAt.2 h).unique
    (gaussMean_hasGradientAt hψ.1.continuous.measurable (fun u => (hψ.2 u).1) hS)

#print axioms gaussMean_hasGradientWithinAt_smooth
#print axioms gaussHessGrad_eq_gaussCovGrad

end TensorEngine.CLT
