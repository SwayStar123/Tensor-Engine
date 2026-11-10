/- Proofs of the StepShare claims (`tensor_engine/claims/step_share.py`): step-one entry share, damped entries, the
   Newton-Schulz rank window and fraction, and the relative-scale damping floor. -/
import TensorEngine.Proofs.StepShare.Criterion
import TensorEngine.Proofs.StepShare.DampedEntry
import TensorEngine.Proofs.StepShare.DampingFloor
import TensorEngine.Proofs.StepShare.RankFraction
import TensorEngine.Proofs.StepShare.RankWindow

namespace TensorEngine

theorem entry_attainment_criterion_identity_holds : entry_attainment_criterion_identity :=
  StepShare.entry_attainment_criterion

theorem damped_entry_share_identity_holds : damped_entry_share_identity := StepShare.damped_entry_share

theorem rank_window_identity_holds : rank_window_identity := StepShare.rank_window

theorem rank_fraction_spread_identity_holds : rank_fraction_spread_identity := StepShare.rank_fraction_spread

theorem damping_floor_limit_identity_holds : damping_floor_limit_identity := StepShare.damping_floor_limit

end TensorEngine
