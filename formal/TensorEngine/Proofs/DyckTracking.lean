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
  fun h hR _ hk => ⟨DyckTracking.dyck_population h hR hk, fun _ ht => DyckTracking.dyck_backward h hR hk ht⟩

/-- Source normalization (Convention I), not the input-normalized theorem of P479. -/
theorem dyck_source_obstruction_identity_holds : dyck_source_obstruction_identity :=
  DyckTracking.source_obstruction

theorem dyck_profile_rate_identity_holds : dyck_profile_rate_identity :=
  fun h hR c _ hε F hm hg s => DyckTracking.dyck_profile_rate h hR c hε F hm hg s

theorem vardim_dyck_moment_free_rate_identity_holds : vardim_dyck_moment_free_rate_identity :=
  fun h hR c f hm hg _ hε s => DyckTracking.vardim_dyck_moment_free_rate h hR c f hm hg hε s

end TensorEngine
