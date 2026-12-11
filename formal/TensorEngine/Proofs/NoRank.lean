/- Proofs of the generated claim statements of area NoRank (`TensorEngine/Generated/NoRank.lean`, generated from
   `tensor_engine/claims/no_rank.py`). One `<claim>_identity_holds` per claim. Lemmas under
   `Proofs/Programs/NoRank/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.NoRank
import TensorEngine.Proofs.NoRank.Initial.DependentWitness
import TensorEngine.Proofs.NoRank.Initial.Master
import TensorEngine.Proofs.Programs.ClipMom.Netsor
import TensorEngine.Proofs.Programs.NoRank.MlpStep
import TensorEngine.Proofs.Programs.NoRank.ScalarWitness
import TensorEngine.Proofs.Programs.NoRank.Stable
import TensorEngine.Proofs.Programs.NoRank.ZdotMaster
import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalLip

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem netsor_moment_master_moments_identity_holds : netsor_moment_master_moments_identity :=
  fun mat tr σ φ ψ K hφ hψ => ⟨Programs.NoRank.master_iff_momBdd mat tr σ φ ψ hφ hψ K,
    fun hB => (Programs.NoRank.master_of_momBdd mat tr σ φ ψ hφ hψ K hB).2,
    fun hB => Programs.NoRank.master_vectors_of_momBdd mat tr hφ hψ K hB⟩

theorem netsor_moment_master_joint_pl_identity_holds : netsor_moment_master_joint_pl_identity := by
  intro M mat tr σ φ ψ K hφ hψ
  have hB := Programs.NoRank.netsor_moment_mom_bdd_jointPL mat tr σ φ ψ hφ hψ K
  have hY := Programs.GenX.zdot_identification mat tr σ ψ hφ K
  refine ⟨hB, (Programs.NoRank.master_of_momBdd mat tr σ φ ψ hφ hψ K hB).1,
    (Programs.NoRank.master_of_momBdd mat tr σ φ ψ hφ hψ K hB).2, fun i j hi hj => by rw [hY.1 i j hi hj, one_mul],
    fun k hk a ha ξ => ?_⟩
  rw [one_mul]
  refine (hY.2.2 k hk).2.2.1 a (fun t ht htc => ?_) ξ
  rw [← ha t ht htc]
  refine Finset.sum_congr rfl fun t' _ => ?_
  split_ifs with htc'
  · rw [hY.1 t t' (ht.trans hk) (t'.isLt.trans hk), if_pos (htc.trans htc'.symm)]
  · rfl

theorem netsor_moment_master_rank_opp_identity_holds : netsor_moment_master_rank_opp_identity :=
  fun mat tr σ φ ψ K => ⟨Programs.NoRank.rankStableOpp_of_rankStableG mat tr σ φ ψ,
    Programs.NoRank.rankStableOpp_of_oneOrientation mat tr σ φ ψ,
    fun hφ hψ hRS => Programs.NoRank.momBdd_of_rankStableOpp mat tr σ φ ψ hφ hψ K hRS,
    fun hφ hψ hRS => Programs.NoRank.master_rankStableOpp mat tr σ φ ψ hφ hψ K hRS⟩

theorem netsor_moment_master_zdot_identity_holds : netsor_moment_master_zdot_identity :=
  fun mat tr K => ⟨fun _X hX hin hZ => Programs.NoRank.momBdd_of_zdotMom mat tr hX K hin hZ,
    fun _X hX hin hdir => Programs.NoRank.zdotMom_of_dir mat tr hX K hin hdir,
    fun X hone => Programs.NoRank.zdotMom_of_oneOrientation mat tr X hone,
    fun _σ _φ _ψ hφ hψ hZ => Programs.NoRank.master_of_zdotMom mat tr hφ hψ K hZ,
    fun σ φ ψ hφ hψ hRS => Programs.NoRank.zdotMom_of_rankStableOpp mat tr σ φ ψ hφ hψ K hRS⟩

theorem netsor_moment_rank_unstable_witness_identity_holds : netsor_moment_rank_unstable_witness_identity :=
  Programs.GenX.NoRankWitness.rank_unstable_witness

theorem netsor_moment_joint_pl_witness_identity_holds : netsor_moment_joint_pl_witness_identity :=
  open Programs.GenX.NoRankWitness in
  ⟨jointPL_wPhi, jointPL_wPsi, not_rankStableOpp, not_rankStableG,
    fun _ hI h => not_rankStableG (Rate.rankStableG_of_rankStableI _ _ _ hI h),
    (netsor_moment_master_joint_pl_identity_holds _ _ _ _ _ 4 jointPL_wPhi jointPL_wPsi).1,
    (netsor_moment_master_joint_pl_identity_holds _ _ _ _ _ 4 jointPL_wPhi jointPL_wPsi).2.1,
    (netsor_moment_master_joint_pl_identity_holds _ _ _ _ _ 4 jointPL_wPhi jointPL_wPsi).2.2.1⟩

theorem netsor_moment_stable_all_degrees_identity_holds : netsor_moment_stable_all_degrees_identity :=
  ⟨fun mat tr X K hX hone hin => Programs.NoRank.momBdd_oneOrientation mat tr X hX K hone hin,
   fun mat tr σ φ ψ _K hφS hψS hB p => Programs.NoRank.stable_master_all_degrees mat tr σ φ ψ hφS hψS hB p,
   fun mat tr σ φ ψ _K hφS hψS hX hone p =>
     Programs.NoRank.stable_master_oneOrientation mat tr σ φ ψ hφS hψS hX hone p⟩

theorem netsor_moment_factor_rewrite_identity_holds : netsor_moment_factor_rewrite_identity :=
  fun mat tr σ φ ψ ω u c hu =>
    ⟨fun _n K Ws => Programs.NoRank.gvarsT_rewrite u c mat tr hu Ws K,
     fun L p hc hφ hψ K hB =>
      Programs.NoRank.master_of_rewrite mat tr σ φ ψ ω u c hu hc hφ hψ K hB⟩

theorem netsor_mlp_sgd_step_all_degrees_identity_holds : netsor_mlp_sgd_step_all_degrees_identity :=
  fun act dact dl ρ s η ha hd hl => Programs.GenX.NoRankMlp.mlp_step_all_degrees act dact dl ρ s η ha hd hl

theorem netsor_moment_random_scalars_identity_holds : netsor_moment_random_scalars_identity :=
  open Programs.NoRank in
  ⟨⟨jointPLS_wPhi, jointPLS_wPsi, cvp_thetaW 0, fun _ hn B => thetaW_unbounded hn B,
    fun _ hn c => thetaW_ne hn c⟩,
   fun mat tr σ _φ _ψ K _θ hφ hψ => ⟨fun hθ => momBdd_random_scalars mat tr σ hφ hψ K hθ,
     fun _θ0 hθ => master_random_scalars mat tr σ hφ hψ K hθ⟩⟩

theorem master_initial_in_probability_identity_holds : master_initial_in_probability_identity :=
  @Programs.NoRank.Initial.master_initial_in_probability

theorem master_initial_ae_identity_holds : master_initial_ae_identity :=
  @Programs.NoRank.Initial.master_initial_ae

theorem master_initial_vectors_ae_identity_holds : master_initial_vectors_ae_identity :=
  @Programs.NoRank.Initial.master_initial_vectors_ae

theorem master_initial_complete_identity_holds : master_initial_complete_identity :=
  @Programs.NoRank.Initial.master_initial_complete

theorem master_initial_identification_identity_holds : master_initial_identification_identity :=
  @Programs.NoRank.Initial.master_initial_identification

theorem master_initial_dependent_witness_identity_holds : master_initial_dependent_witness_identity :=
  Programs.NoRank.Initial.master_initial_dependent_witness

theorem linear_rank_free_rate_identity_holds : linear_rank_free_rate_identity :=
  @Programs.RankFree.linear_rank_free_rate

theorem answer_moment_bound_identity_holds : answer_moment_bound_identity :=
  @Programs.RankFree.answer_moment_bound

theorem all_degree_reduction_identity_holds : all_degree_reduction_identity :=
  @Programs.RankFree.all_degree_reduction

theorem mixed_growth_rate_identity_holds : mixed_growth_rate_identity :=
  @Programs.RankFree.mixed_growth_rate

theorem local_joint_pl_rate_identity_holds : local_joint_pl_rate_identity :=
  @Programs.RankFree.local_joint_pl_rate

theorem local_joint_lip_rate_identity_holds : local_joint_lip_rate_identity :=
  @Programs.RankFree.local_joint_lip_rate

theorem exact_opposite_rate_identity_holds : exact_opposite_rate_identity :=
  @Programs.RankFree.exact_opposite_rate

end TensorEngine
