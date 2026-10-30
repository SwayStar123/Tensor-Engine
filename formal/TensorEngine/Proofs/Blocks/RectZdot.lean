/- The rectangular-class Ż theorem for block programs, assembled from `RectZdot/`. Objects: `Defs.lean` (the class-level
   quantities of a block program's embedded limit) and `Ray.lean` (dimension-class programs of arbitrary class sizes).

   A use k (an instruction index) of the dense matrix w ((m dO) × (m dI), executed with the factor κ = 1/√(m dI) in both
   orientations) and the earlier uses t of w in the other orientation. In the embedded limit the Ż term of channel a of
   k is `bZdot`: the embedded row map's Ż terms summed over the input channels b, i.e. the Ż of the Gram-Schmidt residual
   of k's input, not the whole coherent part (which also carries the earlier same-class uses' Ż terms through the
   Cholesky factor).
   * `Channel`, `Coef`: `rect_res_channel`, `rect_zdot_coef` (the Ż term is Σ_t bZdotC_t D_t over the earlier opposite
     uses with class-filtered Gaussian projection coefficients), `rect_zdot_bessel`, `rect_zdot_gia`, `rect_zdot_gia_all`;
   * `Gain`: `rect_zdot_gain`, the coherent gain κ² n_in (n_in / n_out) at fixed block sizes;
   * `Class`, `ClassGauss`: the class-normalised Gram-Schmidt recursion (`rect_zdot_class`, `rect_class_gs`);
   * `Witness`, `Profile`, `TwoUses`: explicit programs attaining the bounds (`rect_zdot_witness`, `rect_zdot_profile`,
     `rect_zdot_two_uses`);
   * `RayWit`, `RayWit2`, `RayWitBlock`, `RayTransfer`: arbitrary class sizes (`rect_ray_witness`, `class_ray_witness`,
     `class_ray_witness_block`, `class_ray_transfer`); `class_ray_transfer_real` (real ratios) is stated here. -/
import TensorEngine.Proofs.Blocks.RectZdot.Witness
import TensorEngine.Proofs.Blocks.RectZdot.TwoUses
import TensorEngine.Proofs.Blocks.RectZdot.RayWitBlock

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-- **Transfer to real class ratios** (bounded Lipschitz nonlinearities, bounded Lipschitz test functions). For class
    sizes with n_c(N) / N → ρ_c > 0 (any reals) the class-c average converges in probability to a deterministic L, and
    L is the limit of the block limits of every rational approximation d_c(j) / q(j) → ρ_c. -/
theorem class_ray_transfer_real (P : CSpec) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (hφb : ∀ k, ∃ B : ℝ, ∀ u, |P.φ k u| ≤ B) (n : ℕ → Fin P.C → ℕ) (ρ : Fin P.C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c))) (K : ℕ) (c : Fin P.C)
    (f : (Fin K → ℝ) → ℝ) (Lf : NNReal) (hf : LipschitzWith Lf f) (hfb : ∃ B : ℝ, ∀ u, |f u| ≤ B) :
    ∃ L : ℝ, (∀ ε : ℝ, 0 < ε →
        Tendsto (fun N => cLaw P (n N) {W | ε ≤ |cAvg P (n N) W K c f - L|}) atTop (𝓝 0)) ∧
      ∀ (D : ℕ → ℕ) (d : ℕ → Fin P.C → ℕ) (q : ℕ → ℕ) (hD : ∀ j, 0 < D j) (hdD : ∀ j c, d j c ≤ D j),
        (∀ c, Tendsto (fun j => (d j c : ℝ) / q j) atTop (𝓝 (ρ c))) →
        Tendsto (fun j => blockLimit (toBlock P (d j) (hD j) (hdD j)) K (classTest P (d j) (hdD j) c f))
          atTop (𝓝 L) := by
  sorry

end TensorEngine.Blocks
