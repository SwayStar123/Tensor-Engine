/- Proofs of the generated claim statements of area DepthRay (`TensorEngine/Generated/DepthRay.lean`, generated from
   `tensor_engine/claims/depth_ray.py`); each applies a module theorem of `Proofs/DepthRay/`. -/
import TensorEngine.Generated.DepthRay
import TensorEngine.Proofs.DepthRay.Exponents

namespace TensorEngine

theorem depth_ray_sgd_exponents_identity_holds : depth_ray_sgd_exponents_identity := by
  exact DepthRay.sgd_exponents_identity

end TensorEngine
