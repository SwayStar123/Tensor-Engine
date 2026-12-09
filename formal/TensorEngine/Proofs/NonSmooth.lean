/- Proofs of the generated claim statements of area NonSmooth (`TensorEngine/Generated/NonSmooth.lean`, generated
   from `tensor_engine/claims/nonsmooth.py`). One `<claim>_identity_holds` per claim; the work is in
   `Proofs/Programs/NonSmooth/*.lean`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.NonSmooth
import TensorEngine.Proofs.Programs.NonSmooth.FrozenPW
import TensorEngine.Proofs.Programs.NonSmooth.ThmA
import TensorEngine.Proofs.Programs.NonSmooth.RankPWExample
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv
import TensorEngine.Proofs.Programs.NonSmooth.TrainThm

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Programs.GenX.NonSmooth in
theorem nonsmooth_no_atom_identity_holds : nonsmooth_no_atom_identity :=
  ⟨fun j _ hS h => stdPi_null_of_affine j hS h,
   fun j _ hκ h _ hN hN0 => stdPi_preimage_null_of_affine j hκ h hN hN0,
   fun mat tr σ φ hφ _ θ j hpiv _ hN hN0 => zG_noAtom mat tr σ φ hφ θ j hpiv hN hN0⟩

open Programs.GenX.NonSmooth in
theorem netsor_piecewise_master_theorem_identity_holds : netsor_piecewise_master_theorem_identity := by
  intro M mat tr σ eφ eψ hφ hψ K hRS hKO
  refine ⟨fun f hf hfk ε hε => netsorPW_master_pw mat tr σ hφ hψ K hRS hKO f hf hfk ε hε,
    fun f L p hf ε hε => netsorPW_master mat tr σ hφ hψ K hRS hKO f L p hf ε hε,
    fun b hb ε hε => netsorPW_moments mat tr σ hφ hψ K hRS hKO hb ε hε⟩

open Programs.GenX.NonSmooth in
theorem netsor_piecewise_rank_stable_identity_holds : netsor_piecewise_rank_stable_identity :=
  ⟨fun _ _ _ _ _ hφ hψ _ hKO hMF => rankStableG_pw hφ hψ hKO hMF, rankStableG_pw_ae⟩

open Programs.GenX.NonSmooth in
theorem netsor_piecewise_master_frozen_identity_holds : netsor_piecewise_master_frozen_identity :=
  fun _ _ _ _ _ _ hφ hψ hKO hφS hψS => netsorPW_master_frozen hφ hψ hKO hφS hψS

open Programs.GenX.NonSmooth in
theorem netsor_gia_diagonal_limit_identity_holds : netsor_gia_diagonal_limit_identity := by
  intro M mat tr σ φ K ℓ hcls hℓ hgia
  exact ⟨zG_star_diag mat tr σ φ ℓ hcls hℓ hgia, fun c hc => pivot_star_diag mat tr σ φ ℓ hcls hℓ hgia hc⟩

open Programs.GenX.NonSmooth in
theorem netsor_relu_mlp_init_identity_holds : netsor_relu_mlp_init_identity := by
  intro D s0 σw hs0 hσ
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := mlp_relu_init D hs0 hσ
  exact ⟨h1, h2, h3, h4, h5, h6, fun c ε hε => mlp_relu_init_ms D hs0 hσ c ε hε,
    fun c ε hε => mlp_relu_init_active D hs0 hσ c ε hε⟩

open Programs.GenX.NonSmooth in
theorem netsor_relu_mlp_t_steps_identity_holds : netsor_relu_mlp_t_steps_identity := by
  intro dl η T hl hdl hη
  have hND := relu_t_nonDegenerate (T := T) hl hη hdl
  have hlast := relu_t_last_pivot (T := T) hl hη hdl
  obtain ⟨-, -, -, h4⟩ := relu_t_steps_out hl hη hND
  obtain ⟨h1, h2, h3⟩ := relu_t_steps_full hl hη hND hlast
  exact ⟨hND, hlast, pwFun_tPhiE dl η T, pwFun_tPsiE dl η T, h1, h2, h3, h4⟩

open Programs.GenX.NonSmooth in
theorem netsor_param_controlled_master_identity_holds : netsor_param_controlled_master_identity :=
  ⟨fun mat tr σ _ _ _ hA hRS => ⟨fun _ hfm hf ε hε => netsorA_master mat tr σ hA hRS hfm hf ε hε,
    fun b hb ε hε => netsorA_moments mat tr σ hA hRS b hb ε hε⟩,
   fun hf0 hf hbar hctrl hu => continuousAt_stacked_of_paramCtrl hf0 hf hbar hctrl hu,
   fun mat tr σ _ _ hφ hψ _ hKO => classA_of_pw mat tr σ hφ hψ hKO⟩

end TensorEngine
