/- Proofs of the KappaKernel claims (`tensor_engine/claims/kappa_kernel.py`): the batch contractions of the exact
   first-step gain and curvature, the Gaussian particle Gram's fourth moment, the cross-entropy Hessian's bounds and the
   readout sign-atom criterion. -/
import TensorEngine.Proofs.KappaKernel.Atoms
import TensorEngine.Proofs.KappaKernel.Gram
import TensorEngine.Proofs.KappaKernel.KernelBatch
import TensorEngine.Proofs.KappaKernel.Softmax

namespace TensorEngine

theorem kernel_batch_contractions_identity_holds : kernel_batch_contractions_identity :=
  KappaKernel.kernel_batch_contractions

theorem gram_gjg_moment_identity_holds : gram_gjg_moment_identity := KappaKernel.gram_gjg_moment

theorem softmax_hessian_lipschitz_identity_holds : softmax_hessian_lipschitz_identity :=
  KappaKernel.softmax_hessian_lipschitz

theorem psd_null_iff_identity_holds : psd_null_iff_identity := KappaKernel.psd_null_iff

theorem balanced_signature_gradient_zero_identity_holds : balanced_signature_gradient_zero_identity :=
  KappaKernel.balanced_signature_gradient_zero

end TensorEngine
