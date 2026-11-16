/- Proofs of the KappaKernel claims (`tensor_engine/claims/kappa_kernel.py`): the batch contractions of the exact
   first-step gain and curvature, the Gaussian particle Gram's fourth moment, the cross-entropy Hessian's bounds and the
   readout sign-atom criterion; the readout parity of the jets and the explicit width transfer (P114). -/
import TensorEngine.Proofs.KappaKernel.Atoms
import TensorEngine.Proofs.KappaKernel.Gram
import TensorEngine.Proofs.KappaKernel.KernelBatch
import TensorEngine.Proofs.KappaKernel.Parity
import TensorEngine.Proofs.KappaKernel.Transfer

namespace TensorEngine

theorem kernel_batch_contractions_identity_holds : kernel_batch_contractions_identity :=
  KappaKernel.kernel_batch_contractions

theorem gram_gjg_moment_identity_holds : gram_gjg_moment_identity := KappaKernel.gram_gjg_moment

theorem softmax_hessian_lipschitz_identity_holds : softmax_hessian_lipschitz_identity :=
  KappaKernel.softmax_hessian_lipschitz

theorem psd_null_iff_identity_holds : psd_null_iff_identity := KappaKernel.psd_null_iff

theorem balanced_signature_gradient_zero_identity_holds : balanced_signature_gradient_zero_identity :=
  KappaKernel.balanced_signature_gradient_zero

theorem parity_t_even_w_odd_identity_holds : parity_t_even_w_odd_identity := KappaKernel.parity_t_even_w_odd

theorem transfer_explicit_identity_holds : transfer_explicit_identity := KappaKernel.transfer_explicit

end TensorEngine
