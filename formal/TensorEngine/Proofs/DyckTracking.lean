import TensorEngine.Generated.DyckTracking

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
  fun h _ hk => ⟨DyckTracking.dyck_population h hk, fun _ ht => DyckTracking.dyck_backward h hk ht⟩

/-- Source normalization (Convention I), not the input-normalized theorem of P479. -/
theorem dyck_source_obstruction_identity_holds : dyck_source_obstruction_identity :=
  DyckTracking.source_obstruction

theorem dyck_profile_rate_identity_holds : dyck_profile_rate_identity :=
  fun h c _ hε F hm hg s => DyckTracking.dyck_profile_rate h c hε F hm hg s

theorem vardim_dyck_moment_free_rate_identity_holds : vardim_dyck_moment_free_rate_identity :=
  fun h c f hm hg _ hε s => DyckTracking.vardim_dyck_moment_free_rate h c f hm hg hε s

theorem dyck_schedule_as_identity_holds : dyck_schedule_as_identity :=
  fun h c f hm hg _ hn hs => DyckTracking.dyck_schedule_as h c f hm hg hn hs

theorem dyck_region_unbounded_witness_identity_holds : dyck_region_unbounded_witness_identity :=
  DyckTracking.example_y_witness

end TensorEngine
