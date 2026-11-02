/- Linearity of the Gaussian iterated integral and of the conditional average on pseudo-Lipschitz tests, and
   positivity of conditional variances. -/
import TensorEngine.Proofs.CLT.NetsorCLTTaylor

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.CLT

open Limits

local notation "sn" => Fin.snoc (α := fun _ => ℝ)

lemma gaussIter_nonneg (k : ℕ) : ∀ (v : Fin k → NNReal) (ψ : (Fin k → ℝ) → ℝ), (∀ u, 0 ≤ ψ u) →
    0 ≤ gaussIter k v ψ := by
  induction k with
  | zero =>
      intro v ψ h
      exact h _
  | succ k ih =>
      intro v ψ h
      exact ih _ _ fun _ => integral_nonneg fun _ => h _

lemma isPL_sum_smul {k : ℕ} {T : Type*} [Fintype T] (c : T → ℝ) {f : T → (Fin k → ℝ) → ℝ}
    (hf : ∀ t, IsPL (f t)) : IsPL (fun u => ∑ t, c t * f t u) :=
  IsPL.sum _ fun t => (hf t).smul (c t)

lemma gaussIter_sum {k : ℕ} (v : Fin k → NNReal) {T : Type*} [Fintype T] (c : T → ℝ)
    {f : T → (Fin k → ℝ) → ℝ} (hf : ∀ t, IsPL (f t)) :
    gaussIter k v (fun u => ∑ t, c t * f t u) = ∑ t, c t * gaussIter k v (f t) := by
  choose L p hp using hf
  obtain ⟨L', p', h'⟩ := isPL_sum_smul c fun t => (⟨L t, p t, hp t⟩ : IsPL (f t))
  rw [gaussIter_eq_integral k v _ L' p' h', integral_finsetSum _ fun t _ =>
    (integrable_pi_gaussian (hp t) v).const_mul (c t)]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [integral_const_mul, gaussIter_eq_integral k v _ _ _ (hp t)]

lemma gaussIter_add_smul {k : ℕ} (v : Fin k → NNReal) {f g : (Fin k → ℝ) → ℝ} (hf : IsPL f) (hg : IsPL g)
    (c : ℝ) : gaussIter k v (fun u => f u + c * g u) = gaussIter k v f + c * gaussIter k v g := by
  obtain ⟨L'', p'', h''⟩ := hf.add (hg.smul c)
  obtain ⟨L, p, h⟩ := hf
  obtain ⟨L', p', h'⟩ := hg
  rw [gaussIter_eq_integral k v _ L'' p'' h'', gaussIter_eq_integral k v f L p h,
    gaussIter_eq_integral k v g L' p' h', integral_add (integrable_pi_gaussian h v)
      ((integrable_pi_gaussian h' v).const_mul c), integral_const_mul]

lemma condAvg_sum {k : ℕ} (v : NNReal) {T : Type*} [Fintype T] (c : T → ℝ)
    {ψ : T → (Fin (k + 1) → ℝ) → ℝ} (hψ : ∀ t, IsPL (ψ t)) (u : Fin k → ℝ) :
    condAvg (fun y => ∑ t, c t * ψ t y) v u = ∑ t, c t * condAvg (ψ t) v u := by
  unfold condAvg
  rw [integral_finsetSum _ fun t _ => by
    obtain ⟨L, p, h⟩ := hψ t
    exact (integrable_snoc h u v).const_mul (c t)]
  exact Finset.sum_congr rfl fun t _ => integral_const_mul _ _

lemma slope_sum {k : ℕ} (q : ℝ) {T : Type*} [Fintype T] (c : T → ℝ)
    {ψ : T → (Fin (k + 1) → ℝ) → ℝ} (hψ : ∀ t, IsPL (ψ t)) (u : Fin k → ℝ) :
    scaledGaussianSlope (fun y => ∑ t, c t * ψ t (sn u y)) 1 q =
      ∑ t, c t * scaledGaussianSlope (fun y => ψ t (sn u y)) 1 q := by
  have h := slope_eq_condAvg (fun y => ∑ t, c t * ψ t y) q u
  rw [h]
  have e : (fun y : Fin (k + 1) → ℝ => (1 / (2 * q ^ 2)) *
      ((∑ t, c t * ψ t y) * (y (Fin.last k) ^ 2 - q))) =
      fun y => ∑ t, c t * ((1 / (2 * q ^ 2)) * (ψ t y * (y (Fin.last k) ^ 2 - q))) := by
    funext y
    rw [Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun t _ => by ring
  rw [e, condAvg_sum _ c (fun t => ((hψ t).mul (isPL_last.sq.sub (IsPL.const q))).smul _)]
  exact Finset.sum_congr rfl fun t _ => by rw [slope_eq_condAvg]

/-- Conditional variances are nonnegative. -/
lemma condVar_nonneg {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hψ : IsPL ψ) (v : NNReal) (u : Fin k → ℝ) :
    0 ≤ condAvg (fun y => ψ y * ψ y) v u - condAvg ψ v u * condAvg ψ v u := by
  obtain ⟨L, p, h⟩ := hψ
  have hm := memLp_snoc h u v
  have := variance_nonneg (fun z => ψ (sn u z)) (gaussianReal 0 v)
  rw [variance_eq_sub hm] at this
  simpa only [condAvg, Pi.pow_apply, sq] using this

end TensorEngine.CLT
