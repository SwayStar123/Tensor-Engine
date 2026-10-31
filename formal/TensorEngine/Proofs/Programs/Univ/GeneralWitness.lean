/- Non-vacuity of the universality theorem (task 41): programs with tanh nonlinearities under the uniform and
   Rademacher entry laws (`Witnesses.lean`). -/
import TensorEngine.Proofs.Programs.Univ.General
import TensorEngine.Proofs.Programs.Univ.Tanh
import TensorEngine.Proofs.Programs.Univ.Witnesses

open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

/-- The nonlinearity tanh of the previous pre-activation (0 for the empty prefix). -/
def tanhNl (k : ℕ) (u : Fin k → ℝ) : ℝ := Real.tanh (rd u (k - 1))

theorem polySmooth_tanhNl (k : ℕ) : PolySmooth (tanhNl k) := by
  by_cases h : k - 1 < k
  · have : tanhNl k = fun u => Real.tanh (u ⟨k - 1, h⟩) := funext fun u => by simp [tanhNl, rd, h]
    rw [this]
    exact polySmooth_comp_coord contDiff_tanh iteratedDeriv_tanh_bound _
  · have : tanhNl k = fun _ => Real.tanh 0 := funext fun u => by simp [tanhNl, rd, h]
    rw [this]
    exact polySmooth_const _

variable {M : ℕ}

/-- Tanh programs under iid uniform entries on [-√3, √3] have the Gaussian limit. -/
theorem netsor_tanh_uniform (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ)
    (p : ℕ) (hψ : PseudoLipschitz ψ L p) : MasterConcl (iidLaw (uniformLaw (√3)) M) mat tr σ tanhNl K ψ :=
  netsor_general_master_univ_subG std_subG_uniform.1 std_subG_uniform.2 mat tr σ tanhNl polySmooth_tanhNl K ψ L p hψ

/-- Tanh programs under iid Rademacher entries have the Gaussian limit. -/
theorem netsor_tanh_rademacher (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ)
    (L : ℝ) (p : ℕ) (hψ : PseudoLipschitz ψ L p) : MasterConcl (iidLaw rademacher M) mat tr σ tanhNl K ψ :=
  netsor_general_master_univ_subG std_subG_rademacher.1 std_subG_rademacher.2 mat tr σ tanhNl polySmooth_tanhNl K ψ
    L p hψ

end TensorEngine.Programs.Univ
