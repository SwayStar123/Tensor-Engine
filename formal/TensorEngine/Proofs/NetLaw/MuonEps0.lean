/- The Muon ε0 = 0 witness (`muon_eps0_degenerate_no_limit`) under the iid network law `netLawD 2`: the executed output
   after one step has no limit in probability at ε0 = 0 and tends to 0 for every ε0 > 0. -/
import TensorEngine.Proofs.Programs.Muon.Eps0Limit

namespace TensorEngine.Programs.GenX.Muon

/-- **The ε0 = 0 degeneracy for the network's own initialization.** Setting of `muon_eps0_degenerate_no_limit`:
    T = 1, μ = 0, act = id, act' = 1, η = 0, ℓ' = id, λ ≠ 0. -/
theorem muon_eps0_network_law (ks : ℕ) {lam : ℝ} (hlam : lam ≠ 0) :
    (∀ c : ℝ, ¬ CvP (fun n => netLawD 2 n) (muOut1 ks id lam 0) c) ∧
    (∀ ε0 > 0, CvP (fun n => netLawD 2 n) (muOut1 ks id lam ε0) 0) :=
  ⟨muOut1_no_limit ks lam hlam, fun _ hε => muOut1_eps0_pos ks lam hε⟩

end TensorEngine.Programs.GenX.Muon
