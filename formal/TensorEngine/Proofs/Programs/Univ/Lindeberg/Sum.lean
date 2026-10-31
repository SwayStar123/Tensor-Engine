/- Lindeberg replacement (task 41), step 6: `lindeberg_sum`. For a standardised law μ with every absolute moment
   finite and a C³ test function ψ on ℝ^B with ‖D³ψ‖ ≤ C (1 + ‖u‖)^p, the expectations of ψ(Σ_j w_j X_j) over iid μ
   and iid N(0, 1) weights differ by at most K C (1 + Σ_j ‖X_j‖²)^p Σ_j ‖X_j‖³ (K depends only on B, p, μ; sup norm
   on ℝ^B). Proof: telescoping over the hybrid laws (first j entries ~ μ, the rest Gaussian) with `swap_coord`. -/
import TensorEngine.Proofs.Programs.Univ.Laws
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Swap

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

/-- Entries i < j drawn from μ, the others from N(0, 1). -/
def sumHybrid (μ : Measure ℝ) {n : ℕ} (j : ℕ) : Fin n → Measure ℝ :=
  fun i => if i.val < j then μ else gaussianReal 0 1

instance (μ : Measure ℝ) [IsProbabilityMeasure μ] {n : ℕ} (j : ℕ) (i : Fin n) :
    IsProbabilityMeasure (sumHybrid μ j i) := by
  unfold sumHybrid
  split_ifs <;> infer_instance

lemma sumHybrid_zero (μ : Measure ℝ) (n : ℕ) : sumHybrid μ 0 = fun _ : Fin n => gaussianReal 0 1 := by
  funext i
  simp [sumHybrid]

lemma sumHybrid_self (μ : Measure ℝ) (n : ℕ) : sumHybrid μ n = fun _ : Fin n => μ := by
  funext i
  simp [sumHybrid, i.2]

/-- **Lindeberg replacement for weighted sums of iid vectors.** The exponent of (1 + Σ_j ‖X_j‖²) is p. -/
theorem lindeberg_sum (B p : ℕ) {μ : Measure ℝ} (hstd : Std μ) (hmom : ∀ k : ℕ, Integrable (fun x => |x| ^ k) μ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ {ψ : (Fin B → ℝ) → ℝ} {C : ℝ}, ContDiff ℝ 3 ψ →
      (∀ u, ‖iteratedFDeriv ℝ 3 ψ u‖ ≤ C * (1 + ‖u‖) ^ p) → ∀ (n : ℕ) (X : Fin n → Fin B → ℝ),
      |∫ w, ψ (fun b => ∑ j, w j * X j b) ∂Measure.pi (fun _ : Fin n => μ)
        - ∫ w, ψ (fun b => ∑ j, w j * X j b) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1)|
        ≤ K * C * (1 + ∑ j, ‖X j‖ ^ 2) ^ p * ∑ j, ‖X j‖ ^ 3 := by
  have := hstd.prob
  have hg := subG_gaussian.integrable_abs_pow (μ := gaussianReal 0 1)
  set m : ℕ → ℝ := fun k => ∫ x, |x| ^ k ∂μ + ∫ x, |x| ^ k ∂gaussianReal 0 1
  have hn0 : ∀ (κ : Measure ℝ) k, 0 ≤ ∫ x, |x| ^ k ∂κ := fun κ k => integral_nonneg fun x => by positivity
  have hμm : InClass m μ :=
    ⟨hstd.prob, hstd.mean, hstd.var.le, fun k => ⟨hmom k, by linarith [hn0 (gaussianReal 0 1) k]⟩⟩
  have hγm : InClass m (gaussianReal 0 1) :=
    ⟨inferInstance, std_gaussian.mean, std_gaussian.var.le, fun k => ⟨hg k, by linarith [hn0 μ k]⟩⟩
  have hhyb : ∀ {n : ℕ} (j : ℕ) (i : Fin n), InClass m (sumHybrid μ j i) := fun j i => by
    unfold sumHybrid
    split_ifs
    exacts [hμm, hγm]
  set Tμ := ∫ x, tailWeight p x ∂μ
  set Tγ := ∫ x, tailWeight p x ∂gaussianReal 0 1
  have hTμ : 0 ≤ Tμ := integral_nonneg (tailWeight_nonneg p)
  have hTγ : 0 ≤ Tγ := integral_nonneg (tailWeight_nonneg p)
  have hKc : 0 ≤ momentConst B p m := momentConst_nonneg _ _ _
  refine ⟨(Tμ + Tγ) / 6 * (2 ^ p * (momentConst B p m + 1)), by positivity, fun {ψ C} hψ hC n X => ?_⟩
  have hC0 := nonneg_of_deriv_bound hC
  set F : ℕ → ℝ := fun j => ∫ w, ψ (wsum X w) ∂Measure.pi (sumHybrid μ j) with hF
  have hFn : F n = ∫ w, ψ (wsum X w) ∂Measure.pi (fun _ : Fin n => μ) := by
    simp only [hF, sumHybrid_self]
  have hF0 : F 0 = ∫ w, ψ (wsum X w) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1) := by
    simp only [hF, sumHybrid_zero]
  have hstep : ∀ j ∈ Finset.range n, |F (j + 1) - F j| ≤
      (Tμ + Tγ) / 6 * (2 ^ p * (momentConst B p m + 1)) * C * (1 + ∑ i, ‖X i‖ ^ 2) ^ p *
        (if h : j < n then ‖X ⟨j, h⟩‖ ^ 3 else 0) := by
    intro j hj
    have hjn := Finset.mem_range.1 hj
    simp only [hjn, ↓reduceDIte]
    have := swap_coord hψ hC (ν₁ := sumHybrid μ (j + 1)) (ν₂ := sumHybrid μ j) (hhyb (j + 1)) (hhyb j) ⟨j, hjn⟩
      (fun i hi => by
        have : i.val ≠ j := fun h => hi (Fin.ext h)
        unfold sumHybrid
        have : (i.val < j + 1) ↔ (i.val < j) := by omega
        simp only [this])
      (by simp [sumHybrid, hstd.mean, integral_id_gaussianReal]) (by
        simp [sumHybrid]
        rw [hstd.var]
        exact std_gaussian.var.symm) X
    have e1 : sumHybrid μ (j + 1) ⟨j, hjn⟩ = μ := by simp [sumHybrid]
    have e2 : sumHybrid μ j ⟨j, hjn⟩ = gaussianReal 0 1 := by simp [sumHybrid]
    rw [e1, e2] at this
    exact this.trans_eq (by ring)
  have htel : F n - F 0 = ∑ j ∈ Finset.range n, (F (j + 1) - F j) := (Finset.sum_range_sub F n).symm
  have key : |F n - F 0| ≤ (Tμ + Tγ) / 6 * (2 ^ p * (momentConst B p m + 1)) * C *
      (1 + ∑ j, ‖X j‖ ^ 2) ^ p * ∑ j, ‖X j‖ ^ 3 := by
    rw [htel]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum hstep).trans (le_of_eq ?_))
    rw [← Finset.mul_sum]
    congr 1
    rw [← Fin.sum_univ_eq_sum_range (fun j => if h : j < n then ‖X ⟨j, h⟩‖ ^ 3 else 0) n]
    simp
  rw [hFn, hF0] at key
  exact key

end TensorEngine.Programs.Univ
