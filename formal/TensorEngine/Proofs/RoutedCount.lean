/- Proofs of the RoutedCount claims (`tensor_engine/claims/routed_count.py`): the routed product's member count and
   the reflection zero of an odd-even cross term. -/
import TensorEngine.Generated.RoutedCount
import TensorEngine.Proofs.RoutedCount.Count

namespace TensorEngine

theorem routed_count_bounds_identity_holds : routed_count_bounds_identity := RoutedCount.routed_count_bounds

theorem reflection_odd_cross_zero_identity_holds : reflection_odd_cross_zero_identity :=
  RoutedCount.reflection_odd_cross_zero

end TensorEngine
