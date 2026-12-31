/- Replacing the random variance of the new coordinate by its limit changes the history average of the
   conditional mean by the variance fluctuation times the average slope, up to a term vanishing in probability. -/
import TensorEngine.Proofs.CLT.NetsorCLTTaylor
import TensorEngine.Proofs.CLT.VectorDelta

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Blocks (PLx)
open Limits Programs

local notation "sn" => Fin.snoc (α := fun _ => ℝ)

/-- The derivative in the variance q of the mean of ψ(u, ·), as a function of the history u. -/
def slopeTest {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (q : ℝ) (u : Fin k → ℝ) : ℝ :=
  scaledGaussianSlope (fun y => ψ (sn u y)) 1 q

variable {k : ℕ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
  [∀ n, IsProbabilityMeasure (μ n)]

/-- **Variance replacement.** If the new variance estimate fluctuates at rate √n around q > 0, the history
    average of the conditional mean at the estimate differs from its value at q by the fluctuation times the
    limit average slope, up to a remainder vanishing in probability. -/
theorem variance_replacement_cvp (G : ∀ n, Ω n → Fin n → Fin k → ℝ) (hG : ∀ n, Measurable (G n))
    (T : ((Fin k → ℝ) → ℝ) → ℝ)
    (hLLN : ∀ f, PLx f → CvP μ (fun n ω => (∑ i, f (G n ω i)) / n) (T f))
    {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) {q : ℝ} (hq : 0 < q)
    (vh : ∀ n, Ω n → ℝ) (hvhm : ∀ n, Measurable (vh n)) (hvh : CvP μ vh q)
    {Ξ : Type*} [MeasurableSpace Ξ] {ρ : Measure Ξ} [IsProbabilityMeasure ρ] {Z : Ξ → ℝ}
    (hA : TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n * (vh n ω - q)) atTop Z μ ρ) :
    CvP μ (fun n ω => Real.sqrt n * ((∑ i, scaleMean ψ (G n ω i) (Real.sqrt (vh n ω))) / n -
        (∑ i, scaleMean ψ (G n ω i) (Real.sqrt q)) / n) -
      T (slopeTest ψ q) * (Real.sqrt n * (vh n ω - q))) 0 := by
  obtain ⟨K, hK0, hK⟩ := scaleMean_taylor hψ hq
  have hS : PLx (slopeTest ψ q) := isPL_slope ⟨L, p, hψ⟩ q
  have hw : PLx (fun u : Fin k → ℝ => (1 + ‖u‖) ^ (p + 1)) := PLx.norm_pow p
  set d := T (slopeTest ψ q) with hd
  have hD : CvP μ (fun n ω => K * |vh n ω - q| * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n) +
      |(∑ i, slopeTest ψ q (G n ω i)) / n - d|) 0 := by
    have h1 := (hvh.sub (CvP.const (μ := μ) q)).comp (fun x => |x|) continuous_abs.continuousAt
    have h2 := ((CvP.const (μ := μ) K).mul h1).mul (hLLN _ hw)
    have h3 := ((hLLN _ hS).sub (CvP.const (μ := μ) d)).comp (fun x => |x|)
      continuous_abs.continuousAt
    exact (h2.add h3).congr_lim (by simp [hd])
  have hDm : ∀ n, Measurable (fun ω => K * |vh n ω - q| * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n) +
      |(∑ i, slopeTest ψ q (G n ω i)) / n - d|) := by
    intro n
    exact ((((hvhm n).sub_const q).abs.const_mul K).mul (measurable_avg (hG n) hw.continuous)).add
      (((measurable_avg (hG n) hS.continuous).sub_const d).abs)
  have hU := varying_continuous_comp_prodMk_const hA hDm hD
    (g := fun x : ℝ × ℝ => |x.1| * x.2) (by fun_prop)
  have hU0 : TendstoInDistribution (fun (n : ℕ) ω => |Real.sqrt n * (vh n ω - q)| *
      (K * |vh n ω - q| * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n) +
        |(∑ i, slopeTest ψ q (G n ω i)) / n - d|)) atTop (fun _ : Ξ => (0 : ℝ)) μ ρ := by
    simpa only [mul_zero] using hU
  have hUc := cvp_iff_cvpDist.2 (cvpDist_of_tendstoInDistribution_const hU0)
  refine Rate.CvI.of_dom Rate.rateClosed_probRate (hvh _ (half_pos hq)) (Rate.CvI.abs_sub hUc) fun n ω hω' => ?_
  have hω : |vh n ω - q| < q / 2 := not_le.1 hω'
  rw [sub_zero]
  set v := vh n ω with hv
  set E : Fin n → ℝ := fun i => scaleMean ψ (G n ω i) (Real.sqrt v) - scaleMean ψ (G n ω i) (Real.sqrt q) -
    slopeTest ψ q (G n ω i) * (v - q) with hE
  have hEb : ∀ i, |E i| ≤ K * (1 + ‖G n ω i‖) ^ (p + 1) * (v - q) ^ 2 := fun i =>
    hK (G n ω i) v hω.le
  have hsum : (∑ i, scaleMean ψ (G n ω i) (Real.sqrt v)) / n -
      (∑ i, scaleMean ψ (G n ω i) (Real.sqrt q)) / n =
      (∑ i, E i) / n + (v - q) * ((∑ i, slopeTest ψ q (G n ω i)) / n) := by
    simp only [hE, Finset.sum_sub_distrib, ← Finset.sum_mul]
    ring
  have hEs : |(∑ i, E i) / n| ≤ K * (v - q) ^ 2 * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n) := by
    rw [abs_div, Nat.abs_cast, mul_div_assoc']
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have := hEb i
    linarith
  have hsn : 0 ≤ Real.sqrt n := Real.sqrt_nonneg _
  set A := Real.sqrt n * (v - q) with hA'
  have hAabs : |A| = Real.sqrt n * |v - q| := by
    rw [hA', abs_mul, abs_of_nonneg hsn]
  have hR : Real.sqrt n * ((∑ i, scaleMean ψ (G n ω i) (Real.sqrt v)) / n -
        (∑ i, scaleMean ψ (G n ω i) (Real.sqrt q)) / n) - d * A =
      Real.sqrt n * ((∑ i, E i) / n) + A * ((∑ i, slopeTest ψ q (G n ω i)) / n - d) := by
    rw [hsum, hA']
    ring
  rw [hR]
  refine (abs_add_le _ _).trans ?_
  have h1 : |Real.sqrt n * ((∑ i, E i) / n)| ≤
      |A| * (K * |v - q| * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n)) := by
    rw [abs_mul, abs_of_nonneg hsn, hAabs]
    calc Real.sqrt n * |(∑ i, E i) / n|
        ≤ Real.sqrt n * (K * (v - q) ^ 2 * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n)) :=
          mul_le_mul_of_nonneg_left hEs hsn
      _ = _ := by
          rw [← sq_abs (v - q)]
          ring
  have h2 : |A * ((∑ i, slopeTest ψ q (G n ω i)) / n - d)| =
      |A| * |(∑ i, slopeTest ψ q (G n ω i)) / n - d| := abs_mul _ _
  have hDnn : 0 ≤ K * |v - q| * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n) +
      |(∑ i, slopeTest ψ q (G n ω i)) / n - d| := by positivity
  calc _ ≤ |A| * (K * |v - q| * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n)) +
        |A| * |(∑ i, slopeTest ψ q (G n ω i)) / n - d| := add_le_add h1 h2.le
    _ = |A| * (K * |v - q| * ((∑ i, (1 + ‖G n ω i‖) ^ (p + 1)) / n) +
        |(∑ i, slopeTest ψ q (G n ω i)) / n - d|) := by ring
    _ ≤ _ := le_abs_self _

end TensorEngine.CLT
