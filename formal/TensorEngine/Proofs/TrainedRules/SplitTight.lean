/- The split gain is attained (claims.PROPAGATION_SPLIT, lower side).

   `propagation_split_bound` (Split.lean) bounds the init matrix's action on a change b + e from above, for ANY dependence of
   b on W: 128 k^2 (m + m^2/p) E ms(b) + 2 k^2 m E ms(e). Here the same two terms are attained, within the constant 128, by
   the canonical built part b = k W^T v (the backprop-built change of a layer's input, v fixed) and any independent mean-zero
   e: for independent entries with second moment s^2 and fourth moment mu4 >= s^4 (a Gaussian: s^2 = 1, mu4 = 3)
       E sum_i z_i^2 >= k^2 s^2 ((m + p - 1) E|b|^2 + p E|e|^2),   z = k W (b + e),  E|b|^2 = k^2 s^2 m |v|^2,
   i.e. E ms(z) >= k^2 s^2 ((m^2/p) E ms(b) + m E ms(e)) up to the lower-order m/p: the coherent term of the rule
   (`propagationGain`: fan_in - fan_out/2 + share, with share 0 for b = W^T v) and its CLT term, each with coefficient 1.
   So the rule's max is the scale of the operator, not only an upper bound (for the Z-dot limit: the built part's coherent
   gain is the Stein term, `netsor_yang_zdot`; here the finite-width moment form for the canonical built part).
   From `transpose_reuse_mixed` (the exact second moments) and s^4 <= mu4. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Steps

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem propagation_split_tight {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (m p : ℕ) (k s μ4 : ℝ) (W : Fin p → Fin m → Ω → ℝ) (v : Fin p → ℝ) (e : Fin m → Ω → ℝ)
    (hW : ∀ i j, MemLp (W i j) 4) (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (hmean : ∀ i j, ∫ ω, W i j ω = 0) (hvar : ∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2)
    (h4 : ∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4) (hμ : s ^ 4 ≤ μ4) (he2 : ∀ j, MemLp (e j) 2)
    (hWe : IndepFun (fun ω (q : Fin p × Fin m) => W q.1 q.2 ω) (fun ω j => e j ω)) (hemean : ∀ j, ∫ ω, e j ω = 0) :
    ∑ j, ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) v j) ^ 2 = k ^ 2 * (s ^ 2 * ((m : ℝ) * ∑ i, v i ^ 2)) ∧
    k ^ 2 * s ^ 2 * (((m : ℝ) + p - 1) * (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) v j) ^ 2)
        + p * (∑ j, ∫ ω, (e j ω) ^ 2))
      ≤ ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω)
          (fun j => Ops.linearT k (fun i' j' => W i' j' ω) v j + e j ω) i) ^ 2 := by
  have h0 := transpose_reuse_mixed_identity_holds m p k s μ4 W v (fun _ _ => 0) hW hind hmean hvar h4
    (fun j => MemLp.zero) (by simpa using indepFun_const_right _ _) (fun j => by simp)
  have hb : ∑ j, ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) v j) ^ 2
      = k ^ 2 * (s ^ 2 * ((m : ℝ) * ∑ i, v i ^ 2)) := by
    simpa using h0.1
  refine ⟨hb, ?_⟩
  have h1 := (transpose_reuse_mixed_identity_holds m p k s μ4 W v e hW hind hmean hvar h4 he2 hWe hemean).2
  have hv : 0 ≤ ∑ i, v i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg _
  have : 0 ≤ k ^ 4 * ((m : ℝ) * (∑ i, v i ^ 2)) * (μ4 - s ^ 4) :=
    mul_nonneg (mul_nonneg (by positivity) (mul_nonneg hm hv)) (sub_nonneg.2 hμ)
  set B := ∑ j, ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) v j) ^ 2 with hB
  set Z := ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω)
      (fun j => Ops.linearT k (fun i' j' => W i' j' ω) v j + e j ω) i) ^ 2 with hZ
  set Ee := ∑ j, ∫ ω, (e j ω) ^ 2 with hE
  have h1' : Z = k ^ 4 * ((m : ℝ) * ((((m : ℝ) + p - 2) * s ^ 4 + μ4) * ∑ i, v i ^ 2))
      + k ^ 2 * (s ^ 2 * ((p : ℝ) * Ee)) := h1
  rw [h1', hb]
  nlinarith [this]
