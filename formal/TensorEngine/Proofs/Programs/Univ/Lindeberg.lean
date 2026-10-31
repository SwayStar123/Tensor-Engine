/- A quantitative Lindeberg replacement for weighted sums of iid vectors (task 41; Mathlib has no Lindeberg).
   `lindeberg_sum` (Lindeberg/Sum): E ψ(Σ_j w_j X_j) over iid standardised sub-Gaussian weights and over iid Gaussian
   weights differ by at most K C (1 + Σ_j ‖X_j‖²)^p Σ_j ‖X_j‖³ for every C³ ψ on ℝ^B with ‖D³ψ‖ ≤ C (1 + ‖u‖)^p.
   `lindeberg_sum_pl` (Lindeberg/PL): the same comparison for pseudo-Lipschitz ψ, in the limit form
   Σ_j ‖X_n j‖³ → 0, Σ_j ‖X_n j‖² bounded. The modules: Taylor (third-order remainder, growth), One (one-coordinate
   swap on ℝ), Moment (sub-Gaussian moments of the weighted sum), Split (a coordinate split of a product law), Swap
   (one-coordinate swap of the weighted sum), Sum, Approx (smooth compactly supported approximation), PL. -/
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Sum
import TensorEngine.Proofs.Programs.Univ.Lindeberg.PL
