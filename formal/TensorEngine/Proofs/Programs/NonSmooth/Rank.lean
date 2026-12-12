/- Rank stability for piecewise programs with moment-free degenerate inputs. -/
import TensorEngine.Proofs.ParamControlled.Rank
import TensorEngine.Proofs.Programs.NonSmooth.ClassA

namespace TensorEngine.Programs.GenX.NonSmooth

open ParamControlled

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {eφ eψ : (a : ℕ) → PExpr (a + a)} {K : ℕ}
variable (hφ : PWF eφ) (hψ : PWF eψ) (hKO : KinksOK mat tr σ eφ eψ K)
include hφ hψ hKO

theorem rankStableG_pw (hMF : DegMomentFree mat tr σ (pwFun eφ) (pwFun eψ) K) :
    RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K := by
  let p : Spec M := ⟨mat, tr, σ, pwFun eφ, pwFun eψ, K⟩
  exact rankStableI_of_degMomentFree_A p Rate.rateIdeal_probRate
    (global_to_local p (classA_of_pw mat tr σ hφ hψ hKO)) hMF

end TensorEngine.Programs.GenX.NonSmooth
