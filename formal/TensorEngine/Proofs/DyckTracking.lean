import TensorEngine.Generated.DyckTracking

namespace TensorEngine

theorem dyck_projected_exponential_identity_holds : dyck_projected_exponential_identity :=
  fun hs hP hd _ hn hf _ _ hB hb hη => DyckTracking.projected_exponential hs hP hd hn hf hB hb hη

theorem dyck_projected_variance_identity_holds : dyck_projected_variance_identity :=
  fun hs hP hd _ hf hi => DyckTracking.projected_variance hs hP hd hf hi

end TensorEngine
