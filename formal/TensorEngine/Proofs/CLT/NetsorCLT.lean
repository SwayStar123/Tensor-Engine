/- History statistics: the central limit theorem for NETSOR programs in which every matrix is used once and
   each instruction reads all previous G-vars (`Limits.gvars`; residual stacks are of this form). -/
import TensorEngine.Proofs.CLT.CondLyapunov
import TensorEngine.Proofs.CLT.FiniteGaussian
import TensorEngine.Proofs.CLT.NetsorCLTLaw
import TensorEngine.Proofs.CLT.NetsorCLTLinear
import TensorEngine.Proofs.CLT.NetsorCLTStep
import TensorEngine.Proofs.CLT.ScaledGaussianDerivative
import TensorEngine.Proofs.CLT.Transfer
import TensorEngine.Proofs.Limits.Netsor
import TensorEngine.Proofs.Rates.UsedOnceRate
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Blocks (PLx)
open Limits

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The limit variance of the G-var produced by instruction k. -/
def netsorVar (k : ℕ) : ℝ := σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)

/-- A test of k + 1 G-vars read on the first k: its conditional mean plus the fluctuation of the new
    G-var's variance, σ_k² φ_k², times the mean's derivative in that variance. -/
def netsorLift (k : ℕ) (ψ : (Fin (k + 1) → ℝ) → ℝ) (u : Fin k → ℝ) : ℝ :=
  condAvg ψ (netsorVar σ φ k).toNNReal u +
    gaussIter k (progVar σ φ k)
      (fun w => scaledGaussianSlope (fun y => ψ (Fin.snoc (α := fun _ => ℝ) w y)) 1 (netsorVar σ φ k)) *
      (σ k ^ 2 * φ k u ^ 2)

/-- The fresh conditional covariance of two tests given the history, averaged over the history. -/
def netsorFreshCov (k : ℕ) (ψ χ : (Fin (k + 1) → ℝ) → ℝ) : ℝ :=
  gaussIter k (progVar σ φ k) fun u =>
    condAvg (fun y => ψ y * χ y) (netsorVar σ φ k).toNNReal u -
      condAvg ψ (netsorVar σ φ k).toNNReal u * condAvg χ (netsorVar σ φ k).toNNReal u

/-- The limiting covariance of two test averages after k instructions. -/
def netsorCov : (k : ℕ) → ((Fin k → ℝ) → ℝ) → ((Fin k → ℝ) → ℝ) → ℝ
  | 0 => fun _ _ => 0
  | k + 1 => fun ψ χ =>
      netsorFreshCov σ φ k ψ χ + netsorCov k (netsorLift σ φ k ψ) (netsorLift σ φ k χ)

universe u

section Algebra

variable {σ φ} {k : ℕ}

lemma netsorLift_isPL (hφ : PLx (φ k)) {ψ : (Fin (k + 1) → ℝ) → ℝ} (hψ : PLx ψ) :
    PLx (netsorLift σ φ k ψ) :=
  (hψ.condAvg _).add ((PLx.const _).mul (hφ.sq.const_mul (σ k ^ 2)))

lemma netsorLift_sum {T : Type u} [Fintype T] (c : T → ℝ)
    {ψ : T → (Fin (k + 1) → ℝ) → ℝ} (hψ : ∀ t, PLx (ψ t)) :
    netsorLift σ φ k (fun y => ∑ t, c t * ψ t y) = fun u => ∑ t, c t * netsorLift σ φ k (ψ t) u := by
  funext u
  unfold netsorLift
  have hs : (fun w => scaledGaussianSlope
      (fun y => ∑ t, c t * ψ t (Fin.snoc (α := fun _ => ℝ) w y)) 1 (netsorVar σ φ k)) =
      fun w => ∑ t, c t * scaledGaussianSlope
        (fun y => ψ t (Fin.snoc (α := fun _ => ℝ) w y)) 1 (netsorVar σ φ k) :=
    funext fun w => slope_sum _ c hψ w
  rw [hs, gaussIter_sum _ c fun t => isPL_slope (hψ t) _, condAvg_sum _ c hψ, Finset.sum_mul,
    ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun t _ => by ring

lemma netsorFreshCov_sum {T : Type u} [Fintype T] (a b : T → ℝ) {ψ : T → (Fin (k + 1) → ℝ) → ℝ}
    (hψ : ∀ t, PLx (ψ t)) :
    netsorFreshCov σ φ k (fun y => ∑ s, a s * ψ s y) (fun y => ∑ t, b t * ψ t y) =
      ∑ s, ∑ t, a s * b t * netsorFreshCov σ φ k (ψ s) (ψ t) := by
  unfold netsorFreshCov
  set v := (netsorVar σ φ k).toNNReal
  have hprod : (fun y : Fin (k + 1) → ℝ => (∑ s, a s * ψ s y) * ∑ t, b t * ψ t y) =
      fun y => ∑ p : T × T, (a p.1 * b p.2) * (ψ p.1 y * ψ p.2 y) := by
    funext y
    rw [Finset.sum_mul_sum, Fintype.sum_prod_type]
    exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => by ring
  have hpt : ∀ u, condAvg (fun y => (∑ s, a s * ψ s y) * ∑ t, b t * ψ t y) v u -
      condAvg (fun y => ∑ s, a s * ψ s y) v u * condAvg (fun y => ∑ t, b t * ψ t y) v u =
      ∑ p : T × T, (a p.1 * b p.2) * (condAvg (fun y => ψ p.1 y * ψ p.2 y) v u -
        condAvg (ψ p.1) v u * condAvg (ψ p.2) v u) := by
    intro u
    rw [hprod, condAvg_sum v _ (fun p : T × T => (hψ p.1).mul (hψ p.2)), condAvg_sum v a hψ,
      condAvg_sum v b hψ, Finset.sum_mul_sum, Fintype.sum_prod_type]
    simp only [mul_sub, Finset.sum_sub_distrib, Fintype.sum_prod_type]
    refine congrArg₂ _ rfl (Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => by ring)
  have hg : ∀ p : T × T, PLx (fun u => condAvg (fun y => ψ p.1 y * ψ p.2 y) v u -
      condAvg (ψ p.1) v u * condAvg (ψ p.2) v u) := fun p =>
    ((((hψ p.1).mul (hψ p.2)).condAvg v).sub (((hψ p.1).condAvg v).mul ((hψ p.2).condAvg v)))
  simp_rw [hpt]
  rw [gaussIter_sum _ _ hg, Fintype.sum_prod_type]

end Algebra

section Covariance

variable {σ φ}

lemma netsorCov_comm (k : ℕ) (ψ χ : (Fin k → ℝ) → ℝ) :
    netsorCov σ φ k ψ χ = netsorCov σ φ k χ ψ := by
  induction k with
  | zero => rfl
  | succ k ih =>
      simp only [netsorCov, netsorFreshCov]
      rw [ih (netsorLift σ φ k ψ) (netsorLift σ φ k χ)]
      congr 2
      funext u
      rw [mul_comm (condAvg ψ _ u)]
      simp only [mul_comm (ψ _)]

lemma netsorCov_sum (hφ : ∀ k, PLx (φ k)) (k : ℕ) {T : Type u} [Fintype T] (a b : T → ℝ)
    {ψ : T → (Fin k → ℝ) → ℝ} (hψ : ∀ t, PLx (ψ t)) :
    netsorCov σ φ k (fun y => ∑ s, a s * ψ s y) (fun y => ∑ t, b t * ψ t y) =
      ∑ s, ∑ t, a s * b t * netsorCov σ φ k (ψ s) (ψ t) := by
  induction k with
  | zero => simp [netsorCov]
  | succ k ih =>
      simp only [netsorCov]
      rw [netsorLift_sum a hψ, netsorLift_sum b hψ,
        ih (ψ := fun t => netsorLift σ φ k (ψ t)) fun t => netsorLift_isPL (hφ k) (hψ t),
        netsorFreshCov_sum a b hψ]
      simp only [mul_add, Finset.sum_add_distrib]

lemma netsorCov_diag_nonneg (hφ : ∀ k, PLx (φ k)) (k : ℕ) {ψ : (Fin k → ℝ) → ℝ} (hψ : PLx ψ) :
    0 ≤ netsorCov σ φ k ψ ψ := by
  induction k with
  | zero => exact le_rfl
  | succ k ih =>
      simp only [netsorCov]
      refine add_nonneg (Rates.gaussIter_nonneg _ _ _ fun u => condVar_nonneg hψ _ u)
        (ih (netsorLift_isPL (hφ k) hψ))

lemma netsorCov_posSemidef (hφ : ∀ k, PLx (φ k)) (k : ℕ) {T : Type u} [Fintype T]
    {ψ : T → (Fin k → ℝ) → ℝ} (hψ : ∀ t, PLx (ψ t)) :
    (Matrix.of fun s t => netsorCov σ φ k (ψ s) (ψ t)).PosSemidef := by
  refine Matrix.posSemidef_iff_dotProduct_mulVec.2 ⟨?_, fun c => ?_⟩
  · ext s t
    simp [Matrix.conjTranspose_apply, netsorCov_comm k (ψ s) (ψ t)]
  · have h := netsorCov_sum (σ := σ) hφ k c c hψ
    have h2 : star c ⬝ᵥ (Matrix.of (fun s t => netsorCov σ φ k (ψ s) (ψ t)) *ᵥ c) =
        ∑ s, ∑ t, c s * c t * netsorCov σ φ k (ψ s) (ψ t) := by
      simp only [star_trivial, dotProduct, Matrix.mulVec, Matrix.of_apply, Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => by ring
    rw [h2, ← h]
    exact netsorCov_diag_nonneg hφ k (isPL_sum_smul c hψ)

end Covariance

section Scalar

variable {σ φ}

/-- The scalar history CLT, by induction on the number of instructions. -/
theorem netsor_clt_scalar (hφ : ∀ k, PLx (φ k)) (k : ℕ) (hv : ∀ m < k, 0 < netsorVar σ φ m)
    {ψ : (Fin k → ℝ) → ℝ} (hψ : PLx ψ) :
    TendstoInDistribution
      (fun (n : ℕ) (ω : PSpace n k) => Real.sqrt n *
        ((∑ i, ψ (gvars σ φ n k ω i)) / n - gaussIter k (progVar σ φ k) ψ))
      atTop id (fun n => progLaw n k) (gaussianReal 0 (netsorCov σ φ k ψ ψ).toNNReal) := by
  induction k with
  | zero =>
      have hzero : ∀ (n : ℕ) (ω : PSpace n 0), Real.sqrt n *
          ((∑ i, ψ (gvars σ φ n 0 ω i)) / n - gaussIter 0 (progVar σ φ 0) ψ) = 0 := by
        intro n ω
        rcases Nat.eq_zero_or_pos n with rfl | hn
        · simp
        · have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
          simp only [gvars, gaussIter, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          rw [mul_div_cancel_left₀ _ hn', sub_self, mul_zero]
      simp only [hzero]
      refine ⟨fun n => aemeasurable_const, aemeasurable_id, ?_⟩
      simp only [netsorCov, Real.toNNReal_zero, Measure.map_const, measure_univ, one_smul,
        gaussianReal_zero_var, Measure.map_id]
      exact tendsto_const_nhds
  | succ k ih =>
      have hcont : ∀ m, Continuous (φ m) := fun m => (hφ m).continuous
      have hLLN : ∀ f : (Fin k → ℝ) → ℝ, PLx f →
          Programs.CvP (fun n => progLaw n k) (fun n ω => (∑ i, f (gvars σ φ n k ω i)) / n)
            (gaussIter k (progVar σ φ k) f) := by
        intro f hf ε hε
        obtain ⟨L, p, h⟩ := hf
        exact netsor_master σ φ hφ k f L p h ε hε
      have hq : 0 < σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2) :=
        hv k (Nat.lt_succ_self k)
      have hstep := netsor_step_clt (μ := fun n => progLaw n k) (fun n => gvars σ φ n k)
        (fun n => measurable_gvars σ hcont n k) (gaussIter k (progVar σ φ k))
        (fun f => netsorCov σ φ k f f) (fun f g c hf hg => gaussIter_add_smul _ hf hg c) hLLN
        (fun f hf => ih (fun m hm => hv m (Nat.lt_succ_of_lt hm)) hf)
        (fun f hf => netsorCov_diag_nonneg hφ k hf) (σ k) (hφ k) hq hψ
      have hm : ∀ n, Measurable (fun ω : PSpace n (k + 1) => Real.sqrt n *
          ((∑ i, ψ (gvars σ φ n (k + 1) ω i)) / n - gaussIter (k + 1) (progVar σ φ (k + 1)) ψ)) :=
        fun n => by
          have : Continuous fun rows : Fin n → Fin (k + 1) → ℝ =>
              Real.sqrt n * ((∑ i, ψ (rows i)) / n - gaussIter (k + 1) (progVar σ φ (k + 1)) ψ) := by
            have := hψ.continuous
            fun_prop
          exact this.measurable.comp (measurable_gvars σ hcont n (k + 1))
      refine tendstoInDistribution_of_map_eq hstep (fun n => (hm n).aemeasurable) fun n => ?_
      rw [gaussIter_progVar_succ]
      exact gvars_step_law σ φ hcont hψ.continuous n _

end Scalar

/-- **History CLT.** For a used-once NETSOR program with pseudo-Lipschitz nonlinearities and positive
    limit variances, finitely many pseudo-Lipschitz test averages of the k G-vars converge jointly at
    rate √n to a centred Gaussian with covariance `netsorCov`. -/
theorem netsor_clt (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (k : ℕ)
    (hv : ∀ m < k, 0 < netsorVar σ φ m)
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ}
    (hψ : ∀ t, ∃ L p, PseudoLipschitz (ψ t) L p) :
    TendstoInDistribution
      (fun n (ω : PSpace n k) => (WithLp.toLp 2 fun t => Real.sqrt n *
        ((∑ i, ψ t (gvars σ φ n k ω i)) / n - gaussIter k (progVar σ φ k) (ψ t)) : EuclideanSpace ℝ T))
      atTop id (fun n => progLaw n k)
      (multivariateGaussian 0 (Matrix.of fun s t => netsorCov σ φ k (ψ s) (ψ t))) := by
  have hcont : ∀ m, Continuous (φ m) := fun m => PLx.continuous (hφ m)
  have hm : ∀ n, AEMeasurable (fun ω : PSpace n k => (WithLp.toLp 2 fun t => Real.sqrt n *
      ((∑ i, ψ t (gvars σ φ n k ω i)) / n - gaussIter k (progVar σ φ k) (ψ t)) :
        EuclideanSpace ℝ T)) (progLaw n k) := by
    intro n
    refine ((PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 fun t => ?_)).aemeasurable
    have : Continuous fun rows : Fin n → Fin k → ℝ => Real.sqrt n *
        ((∑ i, ψ t (rows i)) / n - gaussIter k (progVar σ φ k) (ψ t)) := by
      have := PLx.continuous (hψ t)
      fun_prop
    exact this.measurable.comp (measurable_gvars σ hcont n k)
  refine gaussian_vector_clt_of_projections (fun n => progLaw n k) hm
    (netsorCov_posSemidef hφ k hψ) fun c => ?_
  have h := netsor_clt_scalar hφ k hv (ψ := fun u => ∑ t, c.ofLp t * ψ t u) (isPL_sum_smul _ hψ)
  have hvar : netsorCov σ φ k (fun u => ∑ t, c.ofLp t * ψ t u) (fun u => ∑ t, c.ofLp t * ψ t u) =
      c.ofLp ⬝ᵥ (Matrix.of (fun s t => netsorCov σ φ k (ψ s) (ψ t)) *ᵥ c.ofLp) := by
    rw [netsorCov_sum hφ k _ _ hψ]
    simp only [dotProduct, Matrix.mulVec, Matrix.of_apply, Finset.mul_sum]
    exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => by ring
  rw [← hvar]
  rw [gaussIter_sum _ _ hψ] at h
  convert h using 2
  funext ω
  simp only [EuclideanSpace.inner_eq_star_dotProduct, star_trivial, dotProduct]
  conv_rhs => rw [Finset.sum_comm]
  simp only [mul_sub, Finset.mul_sum, Finset.sum_div, Finset.sum_sub_distrib]
  congr 1
  · exact Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun i _ => by ring
  · exact Finset.sum_congr rfl fun x _ => by ring

#print axioms netsorCov_posSemidef
#print axioms netsor_clt_scalar
#print axioms netsor_clt

end TensorEngine.CLT
