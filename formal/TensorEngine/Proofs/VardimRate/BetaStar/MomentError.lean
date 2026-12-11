import TensorEngine.Proofs.Limits.Defs

open Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Normalized finite row L^r norm (with r ≥ 1 at its uses). -/
def lpAvg {N : ℕ} (r : ℕ) (x : Fin N → ℝ) : ℝ :=
  ((∑ i, |x i| ^ r) / N) ^ (1 / (r : ℝ))

/-- Hölder transfer (2.10) at fixed scalar parameters. -/
def MomentTransfer : Prop :=
  ∀ {N d : ℕ}, 0 < N → ∀ (q : ℕ) (L : ℝ), 0 ≤ L →
    ∀ (f : (Fin d → ℝ) → ℝ), Limits.PseudoLipschitz f L q →
    ∀ (g r : Fin N → Fin d → ℝ),
    ((∑ i, |f (g i + r i) - f (g i)|) / N) ≤
      (2 : ℝ) ^ (q+1) * L * (∑ j, lpAvg (q+1) (fun i => r i j)) *
      (1 + ∑ j : Fin d, (lpAvg (q+1) (fun i => g i j)) ^ q +
        ∑ j : Fin d, (lpAvg (q+1) (fun i => r i j)) ^ q)

/-- For q = 0 the Hölder weights in (2.10) are constant. -/
theorem pl_average_error : MomentTransfer := by
  sorry

/-- Euclidean-to-normalized error conversion used for the nonlinear remainder. -/
theorem lpAvg_le_euclidean {N : ℕ} (x : Fin N → ℝ) (r : ℕ) (hr : 2 ≤ r) :
    lpAvg r x ≤ (N : ℝ) ^ (-(1 / (r : ℝ))) * ‖(WithLp.toLp 2 x : PiLp 2 (fun _ : Fin N => ℝ))‖ := by
  sorry

end TensorEngine.VardimReal.BetaStar
