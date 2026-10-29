/- Proofs of the generated claim statements of area MuonLimit (`TensorEngine/Generated/MuonLimit.lean`, generated
   from `tensor_engine/claims/muon_limit.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/Programs/Muon/`): `Core` (Newton–Schulz keeps the form A R Bᵀ; the executed orthogonalise of a
   rank-K momentum), `Defs` (the NETSOR⊤+ program of T Muon steps and the executed training), `Rows` (row functions,
   the program's G-vars and moments), `Exec` (the program IS the executed training), `PL` (joint pseudo-Lipschitz
   regularity; the clipped normalisation), `Cont` / `Stab` (continuity of the core; mean-square stability),
   `FrozenLimit` (the limit with no pivot condition, the trained averages), `Limit` (the limit of the clipped
   program), `Pivots` (nondegeneracy), `LimCongr` (equal limits, programs agreeing at the realised moments), `Final`
   (the clip internal), `TauGen` / `TauPos` (τ*_w > 0). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.MuonLimit
import TensorEngine.Proofs.Programs.Muon.TauPos

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Programs.GenX Programs.GenX.Muon

theorem muon_orthogonalise_core_identity_holds : muon_orthogonalise_core_identity :=
  ⟨fun a b c A B R => nsStep_core a b c A B R, fun hn steps ε0 A B C => orthogonalise_core hn steps ε0 A B C⟩

theorem muon_mlp_t_steps_executed_identity_holds : muon_mlp_t_steps_executed_identity :=
  fun _T _μ _ks _act _dact _dl _η _lam _ε0 _n _Ws _t ht => muState_out ht

theorem muon_mlp_t_steps_limit_identity_holds : muon_mlp_t_steps_limit_identity := by
  intro T μ ks act dact dl η lam ε0 ha hd hl ⟨B, hdB⟩ hε hτ
  exact muon_frozen_limit ha hd hdB hl hε hτ

theorem muon_mlp_trained_averages_identity_holds : muon_mlp_trained_averages_identity := by
  intro T μ ks act dact dl η lam ε0 ha hd hl ⟨B, hdB⟩ hε hτ t ht k φ hφ
  exact trained_avg_limit ha hd hdB hl hε hτ ht k hφ

theorem muon_mlp_t_steps_pivots_identity_holds : muon_mlp_t_steps_pivots_identity := by
  intro T μ ks act dact dl η lam ε0 ha hd hl hε hη hinj hdact hdact2 hdl hbd hμ
  exact muon_exec_limit_full ha hd hl hε hη hinj hdact hdact2 hdl hbd hμ

end TensorEngine
