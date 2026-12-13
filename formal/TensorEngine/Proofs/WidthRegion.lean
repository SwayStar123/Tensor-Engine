/- The two-use width region: tracking of every Borel polynomially bounded test at every polynomial rate, in
   probability, and the subpower condition log(1 + γ) = o(log ν) are equivalent. -/
import TensorEngine.Generated.WidthRegion

namespace TensorEngine

theorem two_use_width_region_identity_holds : two_use_width_region_identity :=
  ⟨fun ha hb hν => WidthRegion.width_region ha hb hν, WidthRegion.twoUseUniform⟩

end TensorEngine
