-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Degree
import TensorEngine.Proofs.RankFree.ExecMoments

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma prefix_from_all_moments (mode : Mode) (hm : P.Mixed Set.univ)
    (hb : P.momBdd mode Set.univ K) : P.prefix mode Set.univ K :=
  transfer_prefix P mode Set.univ hm fun _ hk _ _ _ => moments_restrict P mode Set.univ hk hb

lemma sum_from_all_moments (mode : Mode) (hm : P.Mixed Set.univ) (hb : P.momBdd mode Set.univ K)
    (hp : ∀ k < K, P.prefix mode Set.univ k)
    (hinput : ∀ k < K, P.prefix mode Set.univ k →
      mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k))) : P.zdotSumMom mode := by
  intro k hk
  exact (sum_moment_iff P mode hk (pivot_free_moments P mode (input_measurable P _ hm) hk
    (hinput k hk (hp k hk)) (fun s hs r hr => bdd_ans P mode (input_measurable P _ hm) (hs.trans_lt hk) hr))).mp
      (fun r hr => selected_column_bdd P mode Set.univ (Nat.lt_succ_self k) (Set.mem_univ _) hr
        (moments_restrict P mode Set.univ hk hb))

lemma prefix_at (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K)
    (h : P.prefix mode S K) : P.prefix mode S k := by
  sorry

lemma prefix_input_bdd (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (hm : P.Mixed S) (hp : P.prefix mode S k) :
    mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) :=
  (propagate_row P mode S hk fast_op_norm_eight hm hp
    (mixed_transfer P mode S hk.le (Or.inr rfl) (frozen_stats P hk.le (frozen_poly P S hm)) hp.1 hp.2.2
      (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
      (fun l => hp.2.1 l l.isLt) (P.φ k) (hm.gate k hk))).2

lemma all_moments_from_sum (mode : Mode) (hm : P.Mixed Set.univ) (hz : P.zdotSumMom mode) :
    P.momBdd mode Set.univ K :=
  (transfer_prefix P mode Set.univ hm fun k hk hp _ hx =>
    add_col_moments P mode Set.univ k hp.2.2 fun _ =>
      (sum_moment_iff P mode hk (pivot_free_moments P mode (input_measurable P _ hm) hk hx
        (fun _ hs _ hr => bdd_ans P mode (input_measurable P _ hm) (hs.trans_lt hk) hr))).mpr (hz k hk)).2.2

/-- P449 T2.2: the square equivalences in fast-tail and ordinary probability modes. -/
theorem all_degree_reduction (mode : Mode) (hφ : ∃ p, P.gateCont p) (hψ : ∃ p, P.scalarCont p) :
    (P.allDegree mode.rate ↔ P.momBdd mode Set.univ K) ∧
    (P.momBdd mode Set.univ K ↔ P.zdotSumMom mode) := by
  have hm := all_degree_program_mixed P hφ hψ
  refine ⟨⟨moments_of_all_degree P mode hφ, ?_⟩, ⟨?_, all_moments_from_sum P mode hm⟩⟩
  · intro hb
    have hp := prefix_from_all_moments P mode hm hb
    exact ⟨hp.1, hp.2.1, fun _ f hf =>
      transfer_test P mode Set.univ le_rfl hm hp f (all_degree_admissible Nat.one_pos hf)⟩
  · intro hb
    exact sum_from_all_moments P mode hm hb
      (fun _ hk => prefix_at P mode Set.univ hk.le (prefix_from_all_moments P mode hm hb))
      (fun _ hk => prefix_input_bdd P mode Set.univ hk hm)

end TensorEngine.Programs.RankFree
