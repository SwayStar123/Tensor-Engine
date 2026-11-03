/- Cavity coordinate moments (task 41, C1): **every moment of every G-var coordinate of a general NETSOR⊤ program
   (transposes, reuse) with Lipschitz nonlinearities is bounded uniformly in the width n and the row γ**, under iid
   sub-Gaussian entries (`moment_gvarsT`). Induction over the instructions: the k-th G-var of row γ is its cavity part
   `cavA` (sub-Gaussian given the cavity program, `cavA_moment_le`) plus a remainder bounded by
   C Θ^(k+1) (1 + Σ_(s<k) |g^s_γ|) (`abs_gv_sub_cavA_le`), a product of arrays with bounded moments (`MomBdd`):
   the operator-norm bound Θ (`integral_theta_pow_le`) and the earlier G-vars of the same row. -/
import TensorEngine.Proofs.Programs.Univ.Cavity.Bdd
import TensorEngine.Proofs.Programs.Univ.Cavity.Mix

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {L : ℕ → ℝ}
  {μ : Measure ℝ} [IsProbabilityMeasure μ] {c : NNReal}

lemma measurable_gv (hφ : ∀ k, Measurable (φ k)) {n : ℕ} (s : ℕ) (α : Fin n) :
    Measurable fun W : Idx M n → ℝ => gv mat tr σ φ s W α := by
  unfold gv
  refine (Finset.measurable_sum (f := fun β (W : Idx M n → ℝ) => W (entryT mat tr s α β) * xv mat tr σ φ s W β)
    _ fun β _ => ?_).const_mul _
  exact (measurable_pi_apply _).mul (measurable_xv hφ s β)

/-- **The k-th G-var of every row has uniformly bounded moments.** -/
theorem momBdd_gv (hc : HasSubgaussianMGF id c μ) (hφ : ∀ k, Measurable (φ k))
    (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) {C₀ : ℝ} (h1 : 1 ≤ C₀) (h8 : 8 * Real.sqrt c ≤ C₀) (k : ℕ) :
    MomBdd μ (fun _ W γ => gv mat tr σ φ k W γ) := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    obtain ⟨C, hC0, hC⟩ := abs_gv_sub_cavA_le (mat := mat) (tr := tr) (σ := σ) (φ := φ) hL k
    have hA : MomBdd μ (fun n W γ => cavA mat tr σ φ k γ W) :=
      ⟨fun n γ => measurable_cavA hφ k γ, fun q => cavA_moment_le hφ hc hL h1 h8 k q⟩
    have hT : MomBdd μ (fun n (W : Idx M n → ℝ) (_ : Fin n) => Theta C₀ n W) := by
      refine ⟨fun n γ => measurable_theta C₀, fun q => ?_⟩
      obtain ⟨B, hB⟩ := integral_theta_pow_le (M := M) ⟨c, hc⟩ hc h1 h8 q
      refine ⟨B, fun n γ => ?_⟩
      have : ∀ W : Idx M n → ℝ, |Theta C₀ n W| = Theta C₀ n W := fun W =>
        abs_of_nonneg (by linarith [one_le_Theta h1 n W])
      simpa only [this] using hB n
    have hZ : MomBdd μ (fun n W γ => |cavA mat tr σ φ k γ W|
        + C * (Theta C₀ n W ^ (k + 1) * (1 + ∑ s ∈ range k, |gv mat tr σ φ s W γ|))) :=
      hA.abs.add ((MomBdd.const C).mul ((hT.pow (k + 1)).mul ((MomBdd.const 1).add
        (MomBdd.sum (range k) fun s hs => (ih s (mem_range.1 hs)).abs))))
    refine MomBdd.of_abs_le hZ (fun n γ => measurable_gv hφ k γ) fun n W γ => ?_
    have hΘ := one_le_Theta h1 n W
    have hB : EffBd mat tr W (Theta C₀ n W) := EffBd.of_blocks fun m => opNormLe_theta (by linarith) W m
    have h := hC n γ W (Theta C₀ n W) hΘ hB
    have h2 := abs_sub_abs_le_abs_sub (gv mat tr σ φ k W γ) (cavA mat tr σ φ k γ W)
    calc |gv mat tr σ φ k W γ| ≤ |cavA mat tr σ φ k γ W|
          + C * Theta C₀ n W ^ (k + 1) * (1 + ∑ s ∈ range k, |gv mat tr σ φ s W γ|) := by linarith
      _ = _ := by ring

/-- **Cavity coordinate moments** (Golikov–Yang's coordinate bound for Lipschitz nonlinearities): for iid
    sub-Gaussian entries every moment of every coordinate of the program's G-vars is integrable, with a bound
    uniform in the width n, the row γ and the instruction. -/
theorem moment_gvarsT (hc : HasSubgaussianMGF id c μ) (hφ : ∀ k, Measurable (φ k))
    (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) (K q : ℕ) :
    ∃ B : ℝ, ∀ (n : ℕ) (γ : Fin n) (k : Fin K),
      Integrable (fun W : Idx M n → ℝ => |gvarsT mat tr σ φ n K W γ k| ^ q) (iidLaw μ M n)
        ∧ ∫ W, |gvarsT mat tr σ φ n K W γ k| ^ q ∂iidLaw μ M n ≤ B := by
  have hm := fun s => momBdd_gv (mat := mat) (tr := tr) (σ := σ) hc hφ hL
    (C₀ := 1 + 8 * Real.sqrt c) (by linarith [Real.sqrt_nonneg (c : ℝ)]) (by linarith) s
  choose B hB using fun k : Fin K => (hm k).2 q
  refine ⟨∑ k, |B k|, fun n γ k => ?_⟩
  simp only [gvarsT_apply]
  refine ⟨(hB k n γ).1, (hB k n γ).2.trans ?_⟩
  exact (le_abs_self _).trans (single_le_sum (f := fun k => |B k|) (fun _ _ => abs_nonneg _) (mem_univ k))

end TensorEngine.Programs.Univ
