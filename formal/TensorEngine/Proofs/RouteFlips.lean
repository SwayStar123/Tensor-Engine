/- Proofs of the RouteFlips claims (`tensor_engine/claims/route_flips.py`): the identity of each claim is the tuple of
   the theorems in `Proofs/RouteFlips/` it states. -/
import TensorEngine.Generated.RouteFlips
import TensorEngine.Proofs.RouteFlips.Bridge
import TensorEngine.Proofs.RouteFlips.FlipMoments
import TensorEngine.Proofs.RouteFlips.FlipRms

namespace TensorEngine

theorem route_change_split_identity_holds : route_change_split_identity :=
  ⟨RouteFlips.change_eq_smooth_add_flip, RouteFlips.smooth_part_le, RouteFlips.flip_part_le,
    RouteFlips.flip_part_le_diam, RouteFlips.boundary_jump, RouteFlips.boundary_weight_bounds,
    RouteFlips.single_swap, RouteFlips.single_swap_top1, RouteFlips.route_exp_eq_routed,
    RouteFlips.routeSel_exp_topK, RouteFlips.route_exp_change_split⟩

theorem route_flip_rms_identity_holds : route_flip_rms_identity :=
  ⟨RouteFlips.flip_rms_bounds, RouteFlips.flip_moment_le, RouteFlips.flip_part_sq_bounds,
    RouteFlips.token_flip_rms_bounds, RouteFlips.routed_flip_moment_le, RouteFlips.routed_flip_sq_moment_bounds,
    RouteFlips.onehot_gram, RouteFlips.route_exp_flip_sq_moment_bounds⟩

theorem route_flip_probability_identity_holds : route_flip_probability_identity :=
  ⟨RouteFlips.flip_iff, RouteFlips.flip_gap_lt, RouteFlips.oscillation_le_two_mul_maxAbs,
    RouteFlips.conditional_flip_exponent, RouteFlips.route_flip_probability_actual⟩

end TensorEngine
