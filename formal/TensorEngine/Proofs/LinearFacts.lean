/- The linear claims' certificate-fact forms (`Claim.facts`, `claims/linear.py`): each hypothesis is a fact the
   derivation's certificate carries (iid draws, a drawn weight, a graph input, the lookup law, the init law's kurtosis)
   or a stated premise, so the credit a read earns is read off the statement. Reductions to `Proofs/Linear.lean`. -/
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Probability.Moments.Variance
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Linear

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem linear_init_forward_iid_draws_holds : linear_init_forward_iid_draws := by
  intro Ω _ _ m n k s W x i hW hx hiid hdrawn hind
  exact linear_init_forward_identity_holds m n k s W x i hW hx
    (uncorrelated_of_iIndepFun (W i) hW hiid fun j => (hdrawn j).1) (fun j => (hdrawn j).2) hind

theorem linear_init_forward_graph_input_holds : linear_init_forward_graph_input := by
  intro Ω _ _ m n k s W x i hW hiid hdrawn
  exact linear_init_forward_independent m n k s W x i hW hiid (fun j => (hdrawn j).1) fun j => (hdrawn j).2

theorem linear_backward_random_iid_draws_holds : linear_backward_random_iid_draws := by
  intro Ω _ _ m n k s W g j hW hg hiid hdrawn hind
  exact linear_backward_random_identity_holds m n k s W g j hW hg
    (uncorrelated_of_iIndepFun (fun i => W i j) hW hiid fun i => (hdrawn i).1) (fun i => (hdrawn i).2) hind

theorem linear_lookup_rows_graph_input_holds : linear_lookup_rows_graph_input := by
  intro m V U k B N s u C ids g c hN hc hB hlaw t
  have hrow := (linear_lookup_rows_identity_holds m V U k B ids g c hc).2.1 hB.2 t
  have hshare : 0 ≤ (c t : ℝ) / (U : ℝ) := by positivity
  have hread := linear_lookup_rows_scaling_holds N s u C _ hN hshare (hlaw t)
  exact hrow.trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hshare hread 2)
    (mul_nonneg (sq_nonneg k) hB.1))

/-- (E w²)² ≤ E w⁴: the variance of w² is nonnegative. -/
theorem sq_integral_sq_le_integral_pow_four {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {w : Ω → ℝ} (hw : MemLp w 4) : (∫ ω, w ω ^ 2) ^ 2 ≤ ∫ ω, w ω ^ 4 := by
  have h2 := memLp_two_sq_of_memLp_four hw
  have hv := variance_nonneg (fun ω => w ω ^ 2) (volume : Measure Ω)
  rw [variance_eq_sub h2] at hv
  have e : ∫ ω, ((fun ω => w ω ^ 2) ^ 2) ω = ∫ ω, w ω ^ 4 :=
    integral_congr_ae (Filter.Eventually.of_forall fun ω => by simp only [Pi.pow_apply]; ring)
  rw [e] at hv
  linarith

theorem linear_init_coherent_second_moment_holds : linear_init_coherent_second_moment := by
  intro Ω _ _ m n k c s m4 C W i hW hiid hdrawn hkurt
  have hW2 : ∀ j, MemLp (W i j) 2 := fun j => (hW j).mono_exponent (by norm_num)
  have hsq : ∀ j j', j ≠ j' → ∫ ω, (W i j ω) ^ 2 * (W i j' ω) ^ 2 = s ^ 4 := fun j j' h => by
    have hind : IndepFun (fun ω => W i j ω ^ 2) (fun ω => W i j' ω ^ 2) :=
      (hiid.indepFun h).comp (measurable_id.pow_const 2) (measurable_id.pow_const 2)
    rw [hind.integral_fun_mul_eq_mul_integral ((hW j).aestronglyMeasurable.pow 2)
      ((hW j').aestronglyMeasurable.pow 2), (hdrawn j).2.1, (hdrawn j').2.1]
    ring
  have hid := (linear_init_coherent_identity_holds m n k c s m4 W (fun _ _ => 0) i hW (fun _ => memLp_const 0)
    (uncorrelated_of_iIndepFun (W i) hW2 hiid fun j => (hdrawn j).1) (fun j => (hdrawn j).2.1) hsq
    (fun j => (hdrawn j).2.2) (fun _ => by simp) (indepFun_const_right _ fun _ => (0 : ℝ))).2
  simp only [add_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, integral_zero,
    Finset.sum_const_zero, mul_zero] at hid
  rw [hid]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rcases Nat.eq_zero_or_pos n with rfl | hpos
  · simp
  have hjensen : s ^ 4 ≤ m4 := by
    have h := sq_integral_sq_le_integral_pow_four (hW ⟨0, hpos⟩)
    rw [(hdrawn ⟨0, hpos⟩).2.1, (hdrawn ⟨0, hpos⟩).2.2] at h
    calc s ^ 4 = (s ^ 2) ^ 2 := by ring
      _ ≤ m4 := h
  have hs : 0 ≤ s ^ 4 := by positivity
  have hkc : 0 ≤ k ^ 2 * c ^ 2 := by positivity
  constructor
  · have : k ^ 2 * c ^ 2 * ((n : ℝ) ^ 2 * s ^ 4) ≤ k ^ 2 * c ^ 2 * ((n : ℝ) * m4 + (n : ℝ) * ((n : ℝ) - 1) * s ^ 4) :=
      mul_le_mul_of_nonneg_left (by nlinarith [mul_le_mul_of_nonneg_left hjensen hn]) hkc
    nlinarith [this]
  · have : k ^ 2 * c ^ 2 * ((n : ℝ) * m4 + (n : ℝ) * ((n : ℝ) - 1) * s ^ 4)
        ≤ k ^ 2 * c ^ 2 * ((1 + C) * ((n : ℝ) ^ 2 * s ^ 4)) :=
      mul_le_mul_of_nonneg_left
        (by nlinarith [mul_le_mul_of_nonneg_left hkurt hn, mul_nonneg hn hs]) hkc
    nlinarith [this]

theorem linear_init_coherent_gaussian_kurtosis_holds : linear_init_coherent_gaussian_kurtosis := by
  intro v n
  rw [Limits.integral_pow_four_gaussianReal, integral_sq_gaussianReal_zero]
  refine ⟨rfl, ?_⟩
  have h1 : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le n)
  nlinarith [sq_nonneg (v.toNNReal : ℝ)]

theorem linear_init_coherent_uniform_kurtosis_holds : linear_init_coherent_uniform_kurtosis := by
  intro a n
  have e : (∫ x in (-a)..a, x ^ 4) / (2 * a) = 9 / 5 * ((∫ x in (-a)..a, x ^ 2) / (2 * a)) ^ 2 := by
    simp only [integral_pow]
    rcases eq_or_ne a 0 with rfl | ha
    · simp
    · field_simp
      ring
  refine ⟨e, ?_⟩
  rw [e]
  have h1 : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le n)
  nlinarith [sq_nonneg ((∫ x in (-a)..a, x ^ 2) / (2 * a))]

end TensorEngine
