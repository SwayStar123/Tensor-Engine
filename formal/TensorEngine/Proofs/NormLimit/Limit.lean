/- The normalised MLP program's limit (`normNet_limit`): the NETSOR⊤+ master theorem for mean-square stable
   nonlinearities (`netsorGenM_master_frozen`) applied to the program of `Defs.lean`, so with no nondegeneracy or rank
   hypothesis: averages of degree-1 pseudo-Lipschitz functions of the G-vars and every moment (the outputs f_t, the norm's
   radial moments μ_t, τ_t, the gradient moments υ_t, D_t) converge in probability. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLimit.PL
import TensorEngine.Proofs.NormLimit.Stab
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX
open Limits (PseudoLipschitz)

/-- The limit moment m*_b of the program (E ψ_b at the earlier limit moments over the Gaussian limit row). -/
def momStarN (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T b : ℕ) : ℝ :=
  GenX.momStar (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T) (kN T) b

/-- The limit row map of the program at stage K (standard Gaussian ξ ∈ ℝ^K ↦ the limit G-vars). -/
def zStarN (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T : ℕ) (ξ : Fin (kN T) → ℝ) : Fin (kN T) → ℝ :=
  GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (kN T)
    (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T)
      (kN T) (kN T)) ξ

variable {act dact dl : ℝ → ℝ} {s : ℝ → ℝ} {B : ℝ}

/-- **The normalised MLP: the limit without nondegeneracy hypotheses.** -/
theorem normNet_limit (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (hs : Lip s)
    (η γ : ℝ) (T : ℕ) :
    (∀ (f : (Fin (kN T) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (kN T + 1) n {Ws | ε ≤ |(∑ i, f (GN act dact dl s η γ T Ws i)) / n
        - ∫ ξ, f (zStarN act dact dl s η γ T ξ) ∂(stdPi (kN T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ kN T, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (kN T + 1) n
        {Ws | ε ≤ |MoN act dact dl s η γ T Ws b - momStarN act dact dl s η γ T b|}) atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen (matN T) (trN T) (fun _ => 1)
    (jointPL_psiN (η := η) (γ := γ) (T := T) ha hd hl hs) (K := kN T)
    (fun k _ => msStab_phiN (η := η) (γ := γ) (T := T) ha hd hB hl.continuous hs.continuous _)
    (fun b _ => avgStab_psiN (η := η) (γ := γ) (T := T) ha hd hB hl.continuous hs.continuous _)
  exact ⟨fun f L hf ε hε => h.1 f L hf ε hε, fun b hb ε hε => h.2 b hb ε hε⟩

end TensorEngine.Programs.NormNet
