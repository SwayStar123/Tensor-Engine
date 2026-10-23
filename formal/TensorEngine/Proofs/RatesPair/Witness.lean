/- Non-vacuity of the RatesPair hypotheses: for φ = id (L = 1), σ = 1 and the two inputs e_0, e_1 of ℝ² the pair
   kernel is constant, Σ_l = diag(1/2, 1/2) at every depth (`kernel2_id`), so the nondegeneracy hypotheses of
   `mlp_pair_rate_unbounded` and (through `kpd_pair`) the `KPD` hypotheses of `mlp_kernel_rate` (K = 2) hold at every
   depth l, with lam_k = `pairLam` > 0; the width n is universally quantified in the theorems (every n >= 1, in
   particular any growing ray), so nothing else restricts it. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Rates.Pair
import TensorEngine.Proofs.RatesPair.Pair

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.RatesPair

/-- The first standard basis vector of ℝ². -/
def e0 : Fin 2 → ℝ := Pi.single 0 1

/-- The second standard basis vector of ℝ². -/
def e1 : Fin 2 → ℝ := Pi.single 1 1

lemma kernel2_id : ∀ l : ℕ, Rates.kernel2 1 (fun y : ℝ => y) e0 e1 l = ⟨1 / 2, 0, 1 / 2⟩
  | 0 => by
      have h1 : Ops.meanSquare 2 e0 = 1 / 2 := by
        simp [Ops.meanSquare_eq, e0, Fin.sum_univ_two, Pi.single_apply]
      have h2 : Ops.meanSquare 2 e1 = 1 / 2 := by
        simp [Ops.meanSquare_eq, e1, Fin.sum_univ_two, Pi.single_apply]
      have h3 : Rates.meanProd 2 e0 e1 = 0 := by
        simp [Rates.meanProd, e0, e1, Fin.sum_univ_two, Pi.single_apply]
      show (⟨1 ^ 2 * Ops.meanSquare 2 e0, 1 ^ 2 * Rates.meanProd 2 e0 e1, 1 ^ 2 * Ops.meanSquare 2 e1⟩ : Rates.Cov2)
        = ⟨1 / 2, 0, 1 / 2⟩
      rw [h1, h2, h3]
      norm_num
  | l + 1 => by
      have ih := kernel2_id l
      have hm := Rates.gauss2_moments (Rates.kernel2 1 (fun y : ℝ => y) e0 e1 l)
        (by rw [ih]; norm_num) (by rw [ih]; norm_num)
      show (⟨1 ^ 2 * Rates.gauss2 (fun y => (fun y : ℝ => y) y.1 ^ 2) (Rates.kernel2 1 (fun y : ℝ => y) e0 e1 l),
          1 ^ 2 * Rates.gauss2 (fun y => (fun y : ℝ => y) y.1 * (fun y : ℝ => y) y.2)
            (Rates.kernel2 1 (fun y : ℝ => y) e0 e1 l),
          1 ^ 2 * Rates.gauss2 (fun y => (fun y : ℝ => y) y.2 ^ 2) (Rates.kernel2 1 (fun y : ℝ => y) e0 e1 l)⟩
          : Rates.Cov2) = ⟨1 / 2, 0, 1 / 2⟩
      simp only [one_pow, one_mul]
      rw [hm.1, hm.2.1, hm.2.2, ih]

/-- **Non-vacuity witness.** There are inputs, σ and a Lipschitz φ (the identity, L = 1) whose pair kernels are
    nondegenerate at every depth and whose `KPD` hypotheses hold at every depth. -/
theorem nonvacuity :
    ∃ (x x' : Fin 2 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ), (∀ y y', |φ y - φ y'| ≤ L * |y - y'|) ∧
      ∀ l : ℕ, (0 < (Rates.kernel2 σ φ x x' l).a
          ∧ 0 < (Rates.kernel2 σ φ x x' l).b - (Rates.kernel2 σ φ x x' l).c ^ 2 / (Rates.kernel2 σ φ x x' l).a)
        ∧ KPD σ φ ![x, x'] (fun k => pairLam (Rates.kernel2 σ φ x x' k)) l := by
  refine ⟨e0, e1, 1, fun y => y, 1, fun y y' => by simp, fun l => ?_⟩
  have hnd : ∀ k : ℕ, 0 < (Rates.kernel2 1 (fun y : ℝ => y) e0 e1 k).a
      ∧ 0 < (Rates.kernel2 1 (fun y : ℝ => y) e0 e1 k).b
        - (Rates.kernel2 1 (fun y : ℝ => y) e0 e1 k).c ^ 2 / (Rates.kernel2 1 (fun y : ℝ => y) e0 e1 k).a := by
    intro k
    rw [kernel2_id k]
    norm_num
  refine ⟨hnd l, ?_⟩
  exact kpd_pair e0 e1 l (hnd l)
    (kernelK_pair 1 (φ := fun y : ℝ => y) (L := 1) (fun y y' => by simp) e0 e1 l fun j _ => hnd j)

end TensorEngine.RatesPair
