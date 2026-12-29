import TensorEngine.Generated.DyckTracking
import TensorEngine.Proofs.DyckTracking.DichWitness
import TensorEngine.Proofs.DyckTracking.EmpWitness
import TensorEngine.Proofs.DyckTracking.PopGrams
import TensorEngine.Proofs.DyckTracking.ReuseRegion
import TensorEngine.Proofs.DyckTracking.RmsFit

namespace TensorEngine

theorem dyck_projected_exponential_identity_holds : dyck_projected_exponential_identity :=
  fun hs hP hd _ hn hf _ _ hB hb hη => DyckTracking.projected_exponential hs hP hd hn hf hB hb hη

theorem dyck_projected_variance_identity_holds : dyck_projected_variance_identity :=
  fun hs hP hd _ hf hi => DyckTracking.projected_variance hs hP hd hf hi

theorem dyck_projected_cube_identity_holds : dyck_projected_cube_identity :=
  fun hs hP hd hn h hm hq hi hM hη hL r => DyckTracking.projected_cube hs hP hd hn h hm hq hi hM hη hL r

theorem dyck_projected_floor_identity_holds : dyck_projected_floor_identity :=
  fun hs hP hd hn hm h hD s hi hM hη => DyckTracking.projected_floor hs hP hd hn hm h hD s hi hM hη

theorem dyck_population_identity_holds : dyck_population_identity :=
  fun h _ _ _ _ hk hJ hc hρ hbr =>
    let H := DyckTracking.dyck_population h hJ hc hbr hk hρ
    ⟨H, fun _ ht => DyckTracking.dyck_backward h H hk ht fun i => DyckTracking.one_le_size.trans (hρ i)⟩

theorem dyck_reuse_population_identity_holds : dyck_reuse_population_identity :=
  fun h _ _ _ _ hk hz hρ => ⟨DyckTracking.reuse_population h hk hz hρ,
    fun i => DyckTracking.lawAt_eq_hat h hk (hz i), DyckTracking.dual_reuse h hk hz hρ⟩

theorem dyck_source_obstruction_identity_holds : dyck_source_obstruction_identity :=
  DyckTracking.source_obstruction

theorem dyck_rate_uniform_identity_holds : dyck_rate_uniform_identity :=
  fun h hc hl hI hb _ hS₀ ht a A q e => DyckTracking.dyck_rate_uniform h hc hl hI hb hS₀ ht a A q e

theorem dyck_rate_subpoly_identity_holds : dyck_rate_subpoly_identity :=
  fun h hc hl hI hb _ hS₀ ht a A q e s => DyckTracking.dyck_rate_subpoly h hc hl hI hb hS₀ ht a A q e s

theorem dyck_feedback_rate_identity_holds : dyck_feedback_rate_identity :=
  fun h hl hm hd ht c _ hε F hF s => DyckTracking.dyck_feedback_rate h hl hm hd ht c hε F hF s

theorem dyck_dichotomy_identity_holds : dyck_dichotomy_identity := by
  intro C _ _ _ M L K R U h hl hd
  have hs (k : ℕ) (hk : k ≤ K) := DyckTracking.region_size h hl (fun j hj => hd j (hj.trans_le hk)) hk
  refine ⟨fun k hk => DyckTracking.pivot_zero_of_inactive h hl.frozenPoly hk (hs k hk.le).2.2.1,
    fun k hk => ?_, ?_, DyckTracking.inactive_radius_of_dich h hl hd⟩
  · obtain ⟨hB, -, w, hw⟩ := (hs k hk.le).2
    exact DyckTracking.pivot_floor_of_active h hl hk hw hB
  · obtain ⟨r, hr⟩ := (hs K le_rfl).1
    exact ⟨r, fun n hn => hr ⟨n, hn⟩⟩

theorem vardim_dyck_moment_free_rate_identity_holds : vardim_dyck_moment_free_rate_identity :=
  fun h hr c f hm hg _ hε s => DyckTracking.vardim_dyck_moment_free_rate h hr c f hm hg hε s

theorem dyck_schedule_as_identity_holds : dyck_schedule_as_identity :=
  fun h hr c f hm hg => DyckTracking.dyck_schedule_as h hr c f hm hg

theorem dyck_region_unbounded_witness_identity_holds : dyck_region_unbounded_witness_identity :=
  DyckTracking.example_y_witness

/-! The forward induction of Theorem 3. -/
#print axioms DyckTracking.theta_step
#print axioms DyckTracking.fb_record
#print axioms DyckTracking.fb_good_error
#print axioms DyckTracking.FitData.exists_fb_chains
#print axioms DyckTracking.fb_rate_core
#print axioms DyckTracking.chk_rate
#print axioms DyckTracking.rms_fb_chains

#print axioms DyckTracking.reuse_all_profiles
#print axioms DyckTracking.reuse_region
#print axioms DyckTracking.li_witness
#print axioms DyckTracking.li_fails_witness

/-! The null-set fact for dead steps (stage S6), used by the probability of the good event. -/
#print axioms DyckTracking.DeadNull.of_inactive

theorem dyck_reuse_region_identity_holds : dyck_reuse_region_identity :=
  fun h => ⟨fun n₀ => ⟨fun hp => DyckTracking.gateIndep_of_pivot h hp,
    fun hli => DyckTracking.pivot_pos_all_of_gateIndep h hli n₀⟩, fun ⟨n₀, hn₀⟩ =>
    ⟨DyckTracking.reuse_all_profiles h hn₀, fun R => DyckTracking.reuse_region h ⟨n₀, hn₀⟩ R⟩⟩

/-! The dichotomy of each gate on the Dyck region gives the uniform size and the inactivity radius. -/
#print axioms DyckTracking.pivot_zero_of_inactive
#print axioms DyckTracking.pivot_floor_of_active
#print axioms DyckTracking.region_size
#print axioms DyckTracking.dich_of_zero_iff
#print axioms DyckTracking.dich_zero
#print axioms DyckTracking.rms_dich
#print axioms DyckTracking.inactive_radius_of_dich
#print axioms DyckTracking.exp_gate_not_polyJet
#print axioms DyckTracking.LocalJets.jetBoxes
#print axioms DyckTracking.dich_usage_witness

theorem dyck_feedback_witness_identity_holds : dyck_feedback_witness_identity :=
  DyckTracking.rms_usage_witness

theorem dyck_cont_map_witness_identity_holds : dyck_cont_map_witness_identity :=
  fun c => DyckTracking.sqrt_usage_witness c

theorem dyck_local_jet_witness_identity_holds : dyck_local_jet_witness_identity :=
  DyckTracking.exp_usage_witness

theorem dyck_reuse_witness_identity_holds : dyck_reuse_witness_identity :=
  ⟨DyckTracking.li_witness.1, DyckTracking.li_witness.2, DyckTracking.li_fails_witness.1,
    fun n => (DyckTracking.li_fails_witness.2 n).2⟩

theorem dyck_reuse_zero_identity_holds : dyck_reuse_zero_identity :=
  fun h hl => ⟨DyckTracking.AllRoots.tree_bounds h hl, fun R => by
    obtain ⟨B, hB, hb⟩ := DyckTracking.AllRoots.reuse_zero_region h hl R
    refine ⟨B, hB, fun n hn k hk => ?_⟩
    obtain ⟨he, ht⟩ := hb n hn k hk
    exact ⟨he, he.row_ae h hk, ht⟩⟩

theorem dyck_reuse_zero_witness_identity_holds : dyck_reuse_zero_witness_identity :=
  DyckTracking.AllRoots.cancel_witness

#print axioms DyckTracking.AllRoots.retainedLink_eq_yangLink
#print axioms DyckTracking.AllRoots.tree_bounds
#print axioms DyckTracking.AllRoots.reuse_zero_region
#print axioms DyckTracking.AllRoots.cancel_witness

theorem dyck_path_jets_identity_holds : dyck_path_jets_identity := by
  intro C _ _ _ M K L U h B d R hc A c
  obtain ⟨hj, hp⟩ := DyckTracking.PathJet.usage_path_jets h hc A c
  exact ⟨hj, fun α p => or_iff_not_imp_left.mpr (hp α p)⟩

theorem dyck_path_jets_witness_identity_holds : dyck_path_jets_witness_identity :=
  DyckTracking.PathJet.repeat_witness

#print axioms DyckTracking.PathJet.usage_path_jets
#print axioms DyckTracking.PathJet.usage_face
#print axioms DyckTracking.PathJet.borel_vanish
#print axioms DyckTracking.PathJet.labelled_bound
#print axioms DyckTracking.PathJet.repeat_witness

theorem dyck_reuse_borel_identity_holds : dyck_reuse_borel_identity :=
  fun h R => by
    obtain ⟨B, hB, hb⟩ := DyckTracking.AllRoots.reuse_borel_region h R
    refine ⟨(DyckTracking.AllRoots.borel_population h R).2, B, hB, fun n hn k hk => ?_⟩
    obtain ⟨he, ht⟩ := hb n hn k hk
    exact ⟨he, he.row_ae h hk, ht⟩

theorem dyck_reuse_borel_witness_identity_holds : dyck_reuse_borel_witness_identity :=
  DyckTracking.AllRoots.borel_witness

#print axioms DyckTracking.AllRoots.controlled_population
#print axioms DyckTracking.AllRoots.Ready.adapt
#print axioms DyckTracking.AllRoots.Fits.respects
#print axioms DyckTracking.AllRoots.Adapted.source_moment
#print axioms DyckTracking.AllRoots.reuse_borel_regression
#print axioms DyckTracking.AllRoots.reuse_borel_floors

#print axioms DyckTracking.Empirical.Basis.active
#print axioms DyckTracking.Empirical.threshold_test
#print axioms DyckTracking.Empirical.frozen_witness
#print axioms DyckTracking.Empirical.relative_witness

theorem dyck_reuse_relative_identity_holds : dyck_reuse_relative_identity :=
  fun h hk R => DyckTracking.AllRoots.reuse_relative_region h hk R

theorem dyck_frozen_tracking_identity_holds : dyck_frozen_tracking_identity :=
  fun h hk R _ _ hm hp hr _ _ hl hB s =>
    DyckTracking.Empirical.frozen_tracking (R := R) h hk hm hp hr hl hB s

end TensorEngine
