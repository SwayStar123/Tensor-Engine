/- Proofs of the AdamKernel claims (`tensor_engine/claims/adam_kernel.py`): E[X psi(Y)] in closed form for jointly
   Gaussian X, Y, the damped derivative's half-line form and bounds, the damped step's gap from sign, and the damped
   sign as a sign mixture. -/
import TensorEngine.Generated.AdamKernel
import TensorEngine.Proofs.AdamKernel.Closed
import TensorEngine.Proofs.AdamKernel.Kernel
import TensorEngine.Proofs.AdamKernel.Gap

namespace TensorEngine

theorem gaussian_psi_closed_identity_holds : gaussian_psi_closed_identity := AdamKernel.gaussian_psi_closed

theorem damped_derivative_kernel_identity_holds : damped_derivative_kernel_identity :=
  AdamKernel.damped_derivative_kernel

theorem damped_sign_gap_identity_holds : damped_sign_gap_identity := AdamKernel.damped_sign_gap

theorem damped_sign_mixture_identity_holds : damped_sign_mixture_identity := AdamKernel.damped_sign_mixture

end TensorEngine
