/- How the activation moments enter the network's limit and its backward pass:
   * `vjp_sq_indep`: each executed backward map is dy · φ'(x), so for an incoming gradient G independent of the
     pre-activation X, E[vjp(G, X)²] = E[G²] · E[φ'(X)²] (the backward rule's [g] term with the constant E φ'(X)²);
   * `kernel_pos`: the Gaussian-process kernel recursion `Limits.kernel` (q_{l+1} = σ² E φ(√q_l Z)²) stays positive
     at every depth for any continuous, polynomially bounded φ that is not identically zero (σ ≠ 0, q_0 > 0): the
     integrand φ² is positive on a nonempty open set, which N(0, q) charges (q > 0). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

/-! ### Backward maps factor through dy -/

lemma reluVjp_eq_mul (dy x : ℝ) : reluVjp dy x = dy * reluVjp 1 x := by
  simp only [reluVjp_real]; split_ifs <;> ring

lemma tanhVjp_eq_mul (dy x : ℝ) : tanhVjp dy x = dy * tanhVjp 1 x := by
  simp only [tanhVjp_real]; ring

lemma sigmoidVjp_eq_mul (dy x : ℝ) : sigmoidVjp dy x = dy * sigmoidVjp 1 x := by
  simp only [sigmoidVjp_real]; ring

lemma siluVjp_eq_mul (dy x : ℝ) : siluVjp dy x = dy * siluVjp 1 x := by
  simp only [siluVjp_real]; ring

/-- E[(G f(X))²] = E[G²] E[f(X)²] for G independent of X (f measurable). -/
lemma mul_sq_indep {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (G X : Ω → ℝ) (hG : Measurable G) (hX : Measurable X) (hGX : IndepFun G X) (f : ℝ → ℝ) (hf : Measurable f) :
    ∫ ω, (G ω * f (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, f (X ω) ^ 2 := by
  have hind : IndepFun (fun ω => G ω ^ 2) (fun ω => f (X ω) ^ 2) :=
    hGX.comp (φ := fun g => g ^ 2) (ψ := fun x => f x ^ 2) (by fun_prop) (hf.pow_const 2)
  have := hind.integral_fun_mul_eq_mul_integral (hG.pow_const 2).aestronglyMeasurable
    ((hf.comp hX).pow_const 2).aestronglyMeasurable
  simp only [mul_pow]
  exact this

lemma measurable_reluVjp_one : Measurable fun x : ℝ => reluVjp 1 x := by
  have : (fun x : ℝ => reluVjp 1 x) = Set.indicator (Set.Ioi 0) (fun _ => (1 : ℝ)) := by
    ext x; simp only [reluVjp_real, Set.indicator, Set.mem_Ioi]
  rw [this]; exact measurable_const.indicator measurableSet_Ioi

/-- The four executed backward maps, for an incoming gradient G independent of the pre-activation X:
    E[vjp(G, X)²] = E[G²] · E[vjp(1, X)²]. -/
theorem vjp_sq_indep {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (G X : Ω → ℝ) (hG : Measurable G) (hX : Measurable X) (hGX : IndepFun G X) :
    ∫ ω, (reluVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (reluVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (tanhVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (tanhVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (sigmoidVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (sigmoidVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (siluVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (siluVjp 1 (X ω)) ^ 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp_rw [reluVjp_eq_mul (G _)]
    exact mul_sq_indep G X hG hX hGX _ measurable_reluVjp_one
  · simp_rw [tanhVjp_eq_mul (G _)]
    have e : (tanhVjp (1 : ℝ)) = fun x => 1 * (1 - Real.tanh x * Real.tanh x) :=
      funext fun x => tanhVjp_real 1 x
    exact mul_sq_indep G X hG hX hGX _ (by rw [e]; fun_prop)
  · simp_rw [sigmoidVjp_eq_mul (G _)]
    have e : (sigmoidVjp (1 : ℝ)) = fun x => 1 * (1 - Real.sigmoid x) * Real.sigmoid x :=
      funext fun x => sigmoidVjp_real 1 x
    exact mul_sq_indep G X hG hX hGX _ (by rw [e]; fun_prop)
  · simp_rw [siluVjp_eq_mul (G _)]
    have e : (siluVjp (1 : ℝ)) = fun x => 1 * Real.sigmoid x * (1 + x * (1 - Real.sigmoid x)) :=
      funext fun x => siluVjp_real 1 x
    exact mul_sq_indep G X hG hX hGX _ (by rw [e]; fun_prop)

/-! ### Positivity of the Gaussian-process kernel -/

/-- E φ(z)² > 0 for z ~ N(0, v), v ≠ 0, φ continuous, polynomially bounded and not identically zero. -/
lemma gaussAvg_sq_pos {φ : ℝ → ℝ} (hc : Continuous φ) {C : ℝ} {p : ℕ} (hφ : ∀ y, |φ y| ≤ C * (1 + |y| ^ p))
    (hne : ∃ z, φ z ≠ 0) {v : NNReal} (hv : v ≠ 0) : 0 < Limits.gaussAvg (fun z => φ z ^ 2) v := by
  unfold Limits.gaussAvg
  have hint : Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) :=
    Limits.integrable_of_growth (hc.pow 2).measurable (Limits.growth_sq hφ) v
  rw [integral_pos_iff_support_of_nonneg (fun z => sq_nonneg _) hint]
  obtain ⟨z, hz⟩ := hne
  have hopen : IsOpen (Function.support fun z => φ z ^ 2) := (hc.pow 2).isOpen_support
  have hvol : 0 < volume (Function.support fun z => φ z ^ 2) :=
    hopen.measure_pos volume ⟨z, by simpa using hz⟩
  rcases eq_or_ne (gaussianReal 0 v (Function.support fun z => φ z ^ 2)) 0 with h0 | h0
  · have := gaussianReal_absolutelyContinuous' 0 hv h0
    rw [this] at hvol
    exact absurd hvol (lt_irrefl 0)
  · exact pos_iff_ne_zero.mpr h0

/-- **Kernel positivity**: q_l = `Limits.kernel σ φ q0 l` > 0 for every l (σ ≠ 0, q0 > 0, φ continuous,
    polynomially bounded and not identically zero): the GP limit's "provided q_l > 0" discharged. -/
theorem kernel_pos (σ q0 : ℝ) (φ : ℝ → ℝ) (C : ℝ) (p : ℕ) (hσ : σ ≠ 0) (hq0 : 0 < q0) (hc : Continuous φ)
    (hφ : ∀ y, |φ y| ≤ C * (1 + |y| ^ p)) (hne : ∃ z, φ z ≠ 0) : ∀ l, 0 < Limits.kernel σ φ q0 l := by
  intro l
  induction l with
  | zero =>
    simp only [Limits.kernel]
    have : 0 < σ ^ 2 := by positivity
    positivity
  | succ l ih =>
    simp only [Limits.kernel]
    have hs : 0 < σ ^ 2 := by positivity
    refine mul_pos hs (gaussAvg_sq_pos hc hφ hne ?_)
    exact (Real.toNNReal_pos.mpr ih).ne'

end TensorEngine.ActLower
